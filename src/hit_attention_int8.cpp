// Shared-read hit attention over engine-native KV.
//
// The kernel computes attention for requests with several new tokens (prefix-cache hits, prefill chunks, and batches
// that mix them with decode requests) over the INT8 KV cache of native_kv.cpp. AMX multiplies the cached keys and
// values as stored.
// Cache (the layouts of native_kv.cpp, written by its write_i8; one fp32 scale per (token, KV head) for K and for V):
//   kcache [nb, KVH, 128 x 128] int8, per (block, head) 8 token groups of 16, each 2 dim chunks of 64, each
//     [16 dim quads][16 tokens][4 dims]: one AMX B tile of Q K^T (16 rows x 64 B);
//   vcache [nb, KVH, 128 x 128] int8, per (block, head) 2 key halves of 64, each 8 dim groups of 16, each
//     [16 key quads][16 dims][4 keys]: one AMX B tile of P V;
//   kscale, vscale [nb, KVH, 128] fp32 (x = x_hat * scale).
// All four may be strided views of one INT8 tensor per layer, with 33,792 bytes per (block, KV head) laid out as
// K tiles | V tiles | K scales | V scales. Only the last dimension must be contiguous; the block and head strides are
// read from the tensors.
// Work is divided as in hit_attention_bf16.cpp. Rows are the new tokens times the query heads of a GQA group
// (row = token * G + head), padded to 32-row blocks (two A tiles). An item is (request, KV head, row chunk, range of
// keys). Each item reads its range in sub-ranges that stay in L2 while every 32-row block of the item reuses them. The
// partial results of the ranges are merged at the end, and the causal mask covers the keys of the chunk itself.
// Arithmetic. Each query row is quantized to INT8 as it is used (s_q = max|q| / 127). Q K^T runs on TDPBSSD
// (int8 x int8 -> int32) with s_q * s_k[t] applied to the int32 logits, because the scales factor out of the sum over
// the head dimension. Softmax runs online per super-block of keys, in base 2, in AVX-512 fp32. P V has two paths
// (p_group below). On the INT8 path, s_v[t] is folded into the probability (p'_t = p_t s_v[t]), p' is quantized to
// uint8 per row and group of keys, and TDPBUSD (u8 x s8 -> int32) multiplies it with the stored V. On the bf16 path, V
// is converted once per item and sub-range to bf16 with s_v[t] folded in, and TDPBF16PS multiplies it with p in bf16.
// The output is bf16.
#include <torch/extension.h>
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int HD = 128;     // head dim
constexpr int BS = 128;     // KV block size (tokens)
constexpr int RB = 32;      // rows per micro block (two A tiles)
constexpr int KB = 64;      // keys per inner block (one u8 P tile column range, one p' scale)
constexpr int NI = 4;       // inner blocks per super-block
constexpr int SK = KB * NI; // keys per super-block

struct alignas(64) TileCfg {
  uint8_t palette = 1, start_row = 0;
  uint8_t rsv[14] = {0};
  uint16_t colsb[16] = {0};
  uint8_t rows[16] = {0};
};

inline void config_tiles() {
  TileCfg c;
  for (int i = 0; i < 8; i++) { c.colsb[i] = 64; c.rows[i] = 16; }
  _tile_loadconfig(&c);
}

inline __m512 exp2_ps(__m512 x) {
  // 2^x = 2^n * 2^f with a degree-4 Taylor polynomial for 2^f, relative error below 5e-5
  x = _mm512_max_ps(x, _mm512_set1_ps(-127.f));
  const __m512 xi = _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512 f = _mm512_sub_ps(x, xi);
  __m512 p = _mm512_set1_ps(9.618129107628477e-3f);
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(5.550410866482158e-2f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(2.402265069591007e-1f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(6.931471805599453e-1f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0f));
  return _mm512_scalef_ps(p, xi);
}

inline __m512 exp2_ps3(__m512 x) {
  // degree-3 least-squares fit of 2^f on [-0.5, 0.5], maximum relative error 8.2e-5; p' is rounded to bf16 or uint8
  // afterwards
  x = _mm512_max_ps(x, _mm512_set1_ps(-127.f));
  const __m512 xi = _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512 f = _mm512_sub_ps(x, xi);
  __m512 p = _mm512_set1_ps(0.05539999421879531f);
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.24263216230414417f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.6932192785200393f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.9999255256527836f));
  return _mm512_scalef_ps(p, xi);
}

inline __mmask16 lane_mask(int j, int lim) {   // lanes j..j+15 below lim
  return (j + 16 <= lim) ? (__mmask16)0xFFFF : (j >= lim ? (__mmask16)0 : (__mmask16)((1u << (lim - j)) - 1));
}

struct Item {
  int req, h, r0, r1, split, k0, k1;  // rows [r0, r1) of (req, h); keys [k0, k1)
  double cost;
};

struct ReqInfo {
  int t0, q, seq, ctx, rpad, nsplit;
  int64_t part_off;  // offset (in rows) of this request's partials: KVH * nsplit * rpad rows
};

}  // namespace

// query [T, H, 128] bf16; kcache / vcache [nb, KVH, 16384] int8; kscale / vscale [nb, KVH, 128] fp32; output [T, H,
// 128] bf16; qsl int32 [R+1]; seq_lens int32 [R]; block_table int32 [R, maxb]. sub: keys read once per item and
// reused from L2 by its 32-row blocks (multiple of 128); row_chunk: max rows per item (multiple of 32); min_items: KV
// splits are added (down to 256 keys) until the items reach this count, in proportion to each request's work;
// p_group: keys per u8 p' scale (64 or 256); 0 = P V in bf16; -N = bf16 for items with >= N row blocks.
void hit_attention_i8(torch::Tensor query, torch::Tensor kcache, torch::Tensor vcache, torch::Tensor kscale,
                      torch::Tensor vscale, torch::Tensor output, torch::Tensor qsl, torch::Tensor seq_lens,
                      torch::Tensor block_table, double scale, int64_t sub, int64_t row_chunk, int64_t min_items,
                      int64_t p_group) {
  TORCH_CHECK(query.scalar_type() == at::kBFloat16 && output.scalar_type() == at::kBFloat16);
  TORCH_CHECK(kcache.scalar_type() == at::kChar && vcache.scalar_type() == at::kChar);
  TORCH_CHECK(kscale.scalar_type() == at::kFloat && vscale.scalar_type() == at::kFloat);
  TORCH_CHECK(kcache.stride(2) == 1 && vcache.stride(2) == 1 && kscale.stride(2) == 1 && vscale.stride(2) == 1);
  const int H = (int)query.size(1), KVH = (int)kcache.size(1), G = H / KVH;
  TORCH_CHECK(G * KVH == H && query.size(2) == HD && query.stride(2) == 1 && output.stride(2) == 1);
  TORCH_CHECK(kcache.size(2) == BS * HD && vcache.size(2) == BS * HD && kscale.size(2) == BS);
  const int R = (int)seq_lens.size(0);
  const int32_t* qs = qsl.data_ptr<int32_t>();
  const int32_t* sl = seq_lens.data_ptr<int32_t>();
  const int32_t* bt = block_table.data_ptr<int32_t>();
  const int64_t bt_stride = block_table.stride(0);
  const c10::BFloat16* qp = query.data_ptr<c10::BFloat16>();
  c10::BFloat16* op = output.data_ptr<c10::BFloat16>();
  const int64_t q_ts = query.stride(0), q_hs = query.stride(1), o_ts = output.stride(0), o_hs = output.stride(1);
  const int8_t* kc = kcache.data_ptr<int8_t>();
  const int8_t* vc = vcache.data_ptr<int8_t>();
  const float* ksc = kscale.data_ptr<float>();
  const float* vsc = vscale.data_ptr<float>();
  const int64_t k_bs = kcache.stride(0), k_hs = kcache.stride(1), v_bs = vcache.stride(0), v_hs = vcache.stride(1);
  const int64_t ks_bs = kscale.stride(0), ks_hs = kscale.stride(1), vs_bs = vscale.stride(0), vs_hs = vscale.stride(1);
  const float c = static_cast<float>(scale * 1.4426950408889634);
  const int nthr = omp_get_max_threads();
  const int64_t subl = std::max<int64_t>(BS, (sub / BS) * BS);
  const int rc = std::max<int>(RB, (int)((row_chunk / RB) * RB));
  // keys per p' scale: from 64 (one scale per inner block, as decode_i8) up to SK (one per super-block: the inner
  // blocks of a group accumulate in the int32 tiles, with one tile store and one fp32 update per group)
  const int pg = (int)std::max<int64_t>(KB, std::min<int64_t>(SK, (p_group / KB) * KB));
  // p_group <= 0 selects P V in bf16: V is converted from int8 to bf16 with its scale folded in (v_hat * s_v, rounded
  // to bf16) once per item and sub-range into a per-thread buffer that the row blocks of the item reuse, p is stored as
  // bf16 with no uint8 quantization and no max pass, and TDPBF16PS accumulates in the fp32 output tiles. p_group = 0:
  // every item; p_group = -N: items with at least N real 32-row blocks, the others on the uint8 path with 256-key
  // groups
  const int bf_min_rb = p_group == 0 ? 0 : (p_group < 0 ? (int)(-p_group) : 1 << 30);
  const int pg_u8 = p_group <= 0 ? SK : pg;

  // work items, as in hit_attention_bf16.cpp
  std::vector<ReqInfo> ri(R);
  int64_t part_rows = 0;
  double total = 0;
  for (int r = 0; r < R; r++) {
    ReqInfo& x = ri[r];
    x.t0 = qs[r]; x.q = qs[r + 1] - qs[r]; x.seq = sl[r]; x.ctx = x.seq - x.q;
    x.rpad = ((x.q * G + RB - 1) / RB) * RB;
    total += (double)x.rpad * x.seq;
  }
  std::vector<Item> items;
  for (int r = 0; r < R; r++) {
    ReqInfo& x = ri[r];
    if (x.q == 0) { x.nsplit = 0; x.part_off = part_rows; continue; }
    const double share = std::max(1.0, min_items * ((double)x.rpad * x.seq / std::max(1.0, total)));
    int nrc = (x.rpad + rc - 1) / rc, best_ns = 1;
    {
      double best = 1e300;
      int best_rc = nrc;
      for (int crc = nrc; crc <= x.rpad / RB; crc *= 2) {
        for (int ns = 1; ns <= 64; ns++) {
          if ((double)KVH * crc * ns < share && ns < 64 && (int64_t)((x.seq + ns) / (ns + 1)) >= 256) continue;
          // every row chunk streams the KV once (seq x 264 B per head: int8 K + V + scales), every KV split writes and
          // merges partials (rows x 1 KB per head)
          const double cost = (double)crc * x.seq * 264.0 + (ns > 1 ? (double)ns * x.rpad * 1024.0 : 0.0);
          if (cost < best) { best = cost; best_rc = crc; best_ns = ns; }
          break;
        }
      }
      nrc = best_rc;
    }
    const int rcx = ((x.rpad / RB + nrc - 1) / nrc) * RB;
    int64_t ls = (((x.seq + best_ns - 1) / best_ns + BS - 1) / BS) * BS;
    x.nsplit = (int)((x.seq + ls - 1) / ls);
    x.part_off = part_rows;
    part_rows += (int64_t)KVH * x.nsplit * x.rpad;
    for (int h = 0; h < KVH; h++)
      for (int s = 0; s < x.nsplit; s++)
        for (int r0 = 0; r0 < x.rpad; r0 += rcx) {
          const int r1 = std::min(x.rpad, r0 + rcx);
          const int k0 = (int)(s * ls), k1 = (int)std::min<int64_t>(x.seq, (s + 1) * ls);
          const int last_tok = std::min(x.q - 1, (r1 - 1) / G);
          const int kmax = std::min(k1, x.ctx + last_tok + 1);
          items.push_back({r, h, r0, r1, s, k0, k1, kmax > k0 ? (double)(r1 - r0) * (kmax - k0) : 0.0});
        }
  }
  std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.cost > b.cost; });
  static std::vector<float> PObuf, PMbuf, PLbuf;
  if (PObuf.size() < (size_t)part_rows * HD) PObuf.resize((size_t)part_rows * HD);
  if (PMbuf.size() < (size_t)part_rows) { PMbuf.resize(part_rows); PLbuf.resize(part_rows); }
  float* const POp = PObuf.data();
  float* const PMp = PMbuf.data();
  float* const PLp = PLbuf.data();
  const int nitems = (int)items.size();
  int64_t nrow_total = 0;
  for (int r = 0; r < R; r++) nrow_total += (int64_t)KVH * ri[r].q * G;

#pragma omp parallel num_threads(nthr)
  {
    config_tiles();
    alignas(64) int32_t Si[RB * SK];       // int32 logits of a 32-row block over one super-block
    alignas(64) uint8_t Pu[RB * SK];       // u8 p' (A operand of P V)
    alignas(64) uint16_t Pb[RB * SK];      // bf16 p' (A operand of P V)
    static thread_local std::vector<uint16_t> Vbv;   // bf16 V of the sub-range: per 64 keys 8 dim groups x 32 key pairs x 32
    alignas(64) int32_t Ci[RB * 32];       // P V of one 32-dim pass
    alignas(64) float SKc[SK], SVc[SK];    // the super-block's key / value scales
    alignas(64) float ps[RB * NI];         // p' scale per (row, inner block)
    static thread_local std::vector<int8_t> Qi;
    static thread_local std::vector<float> sq;   // per row: s_q * scale * log2 e
#pragma omp for schedule(dynamic, 1)
    for (int it = 0; it < nitems; it++) {
      const Item& w = items[it];
      const ReqInfo& x = ri[w.req];
      const int nrows = w.r1 - w.r0;
      const int64_t base = x.part_off + ((int64_t)w.h * x.nsplit + w.split) * x.rpad + w.r0;
      float* po = POp + (size_t)base * HD;
      float* pm = PMp + base;
      float* pl = PLp + base;
      for (int i = 0; i < nrows; i++) { pm[i] = -INFINITY; pl[i] = 0.f; }
      std::memset(po, 0, sizeof(float) * HD * nrows);
      if (w.cost == 0.0) continue;
      // quantize the item's query rows (token i, head g) -> row i * G + g, one scale per row
      Qi.resize((size_t)nrows * HD);
      sq.resize(nrows);
      for (int rr = 0; rr < nrows; rr++) {
        const int row = w.r0 + rr, i = row / G, g = row % G;
        int8_t* dst = Qi.data() + (size_t)rr * HD;
        if (i >= x.q) { std::memset(dst, 0, HD); sq[rr] = 0.f; continue; }
        const c10::BFloat16* src = qp + (int64_t)(x.t0 + i) * q_ts + (int64_t)(w.h * G + g) * q_hs;
        __m512 qv[8];
        __m512 amax = _mm512_setzero_ps();
        for (int v = 0; v < 8; v++) {
          const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + v * 16));
          qv[v] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
          amax = _mm512_max_ps(amax, _mm512_abs_ps(qv[v]));
        }
        const float am = _mm512_reduce_max_ps(amax);
        const __m512 vi = _mm512_set1_ps(am > 0.f ? 127.f / am : 0.f);
        sq[rr] = (am / 127.f) * c;
        for (int v = 0; v < 8; v++)
          _mm_store_si128(reinterpret_cast<__m128i*>(dst + v * 16),
                          _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(qv[v], vi))));
      }
      const int32_t* btr = bt + (int64_t)w.req * bt_stride;
      auto kptr = [&](int key) {   // the 16-token K group holding key (both 64-dim chunks follow it)
        return kc + (int64_t)btr[key / BS] * k_bs + (int64_t)w.h * k_hs + (int64_t)((key % BS) / 16) * 2048;
      };
      auto vptr = [&](int key) {   // the 64-key V half holding key (8 dim groups of 1 KB)
        return vc + (int64_t)btr[key / BS] * v_bs + (int64_t)w.h * v_hs + (int64_t)((key % BS) / KB) * 8192;
      };
      auto kscl = [&](int key) { return ksc + (int64_t)btr[key / BS] * ks_bs + (int64_t)w.h * ks_hs + key % BS; };
      auto vscl = [&](int key) { return vsc + (int64_t)btr[key / BS] * vs_bs + (int64_t)w.h * vs_hs + key % BS; };
      const int real_rb = (std::min(nrows, x.q * G - w.r0) + RB - 1) / RB;
      const bool bfv = real_rb >= bf_min_rb;
      const int pgi = bfv ? SK : pg_u8;
      if (bfv) Vbv.resize((size_t)(subl / KB) * 8 * 1024 + 32);
      uint16_t* const Vb = bfv ? reinterpret_cast<uint16_t*>((reinterpret_cast<uintptr_t>(Vbv.data()) + 63) & ~uintptr_t(63))
                               : nullptr;
      const int kneed = std::min(w.k1, x.ctx + std::min(x.q - 1, (w.r1 - 1) / G) + 1);   // keys any row of the item sees
      for (int sb = w.k0; sb < w.k1; sb += (int)subl) {
        const int se = std::min<int>(w.k1, sb + (int)subl);
        if (bfv) {   // V of [sb, min(se, kneed)) -> bf16 key-pair tiles (as variant 1 of decode_i8)
          // s_v[t] is folded into the bf16 V (v_hat * s_v rounded to bf16), so p' = p
          const __m256i perm = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
          for (int k = sb; k < std::min(se, kneed); k += KB) {
            const int8_t* vbase = vptr(k);
            const float* vsk = vscl(k);
            uint16_t* dsth = Vb + (size_t)((k - sb) / KB) * 8 * 1024;
            for (int kq = 0; kq < 16; kq++) {
              const __m128 s4 = _mm_loadu_ps(vsk + 4 * kq);   // the scales of keys 4kq .. 4kq + 3
              const __m512 sv4 = _mm512_broadcast_f32x4(s4);   // (s0, s1, s2, s3) x 4: a 16-byte chunk is 4 dims x 4 keys
              for (int dg = 0; dg < 8; dg++) {
                const int8_t* src = vbase + dg * 1024 + kq * 64;
                uint16_t* rowA = dsth + dg * 1024 + (2 * kq) * 32;
                uint16_t* rowB = rowA + 32;
                for (int q4 = 0; q4 < 4; q4++) {
                  const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + q4 * 16));
                  const __m256i h16 = (__m256i)_mm512_cvtneps_pbh(
                      _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b)), sv4));
                  const __m256i pr = _mm256_permutevar8x32_epi32(h16, perm);
                  _mm_storeu_si128(reinterpret_cast<__m128i*>(rowA + q4 * 8), _mm256_castsi256_si128(pr));
                  _mm_storeu_si128(reinterpret_cast<__m128i*>(rowB + q4 * 8), _mm256_extracti128_si256(pr, 1));
                }
              }
            }
          }
        }
        for (int rb = 0; rb < nrows; rb += RB) {
          const int row_base = w.r0 + rb;
          if (row_base >= x.q * G) break;   // padding rows only from here on
          const int8_t* Qr = Qi.data() + (size_t)rb * HD;
          const float* sqr = sq.data() + rb;
          const int tok_first = row_base / G, tok_last = std::min(x.q - 1, (row_base + RB - 1) / G);
          const int kend = std::min(se, x.ctx + tok_last + 1);
          if (kend <= sb) continue;
          const int kfull = x.ctx + tok_first + 1;   // keys every real row of the block sees
          float* O = po + (size_t)rb * HD;
          float* m = pm + rb;
          float* l = pl + rb;
          for (int kb = sb; kb < kend; kb += SK) {
            const int ncol = std::min(SK, kend - kb);   // keys of this super-block (multiple of 64 except at kend)
            const int nin = (ncol + KB - 1) / KB;
            const bool need_mask = (kb + ncol > kfull) || (ncol % KB) != 0;
            // Q K^T: per inner block of 64 keys, two 32-key pairs of 16-token groups, two 64-dim chunks each
            for (int j = 0; j < nin; j++) {
              const int k = kb + j * KB;
              std::memcpy(SKc + j * KB, kscl(k), KB * sizeof(float));
              std::memcpy(SVc + j * KB, vscl(k), KB * sizeof(float));
              for (int pr = 0; pr < 2; pr++) {
                const int8_t* K0 = kptr(k + pr * 32);
                const int8_t* K1 = K0 + 2048;
                _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
                for (int dc = 0; dc < 2; dc++) {
                  _tile_loadd(0, Qr + dc * 64, HD);
                  _tile_loadd(1, Qr + 16 * HD + dc * 64, HD);
                  _tile_loadd(2, K0 + dc * 1024, 64);
                  _tile_loadd(3, K1 + dc * 1024, 64);
                  _tile_dpbssd(4, 0, 2);
                  _tile_dpbssd(5, 0, 3);
                  _tile_dpbssd(6, 1, 2);
                  _tile_dpbssd(7, 1, 3);
                }
                int32_t* Sx = Si + j * KB + pr * 32;
                _tile_stored(4, Sx, SK * 4);
                _tile_stored(5, Sx + 16, SK * 4);
                _tile_stored(6, Sx + 16 * SK, SK * 4);
                _tile_stored(7, Sx + 16 * SK + 16, SK * 4);
              }
            }
            // softmax per row: s' = int32 * s_q * s_k (base 2, the scale folded into s_q), online against the running
            // max; p' = p * s_v quantized to u8 with one scale per (row, PG keys). A row that needs no mask takes a
            // one-pass path against the running max m (p = 2^(s' - m) may exceed 1; the row is redone with its new max
            // only if s' - m > 64). The two-pass path stores s' as fp32 in place of the int32.
            for (int r = 0; r < RB; r++) {
              const int i = (row_base + r) / G;
              uint8_t* Pr = Pu + (size_t)r * SK;
              int lim = ncol;
              if (need_mask || i >= x.q) {
                const int vis = (i < x.q) ? std::min(kend, x.ctx + i + 1) : 0;
                lim = std::max(0, std::min(ncol, vis - kb));
              }
              if (lim <= 0) {
                if (bfv) std::memset(Pb + (size_t)r * SK, 0, SK * 2);
                else std::memset(Pr, 0, SK);
                for (int j = 0; j < NI; j++) ps[r * NI + j] = 0.f;
                continue;
              }
              const __m512 cq = _mm512_set1_ps(sqr[r]);
              int32_t* Sr = Si + (size_t)r * SK;
              float* Sf = reinterpret_cast<float*>(Sr);
              const int nlane = nin * KB;
              // p' of lanes [col, col + 16) from fp32 logits s and max mm: returns p (for l), stores p' to pq
              auto quant_groups = [&](__m512* pq, float mm, bool from_int, __m512& vsum, __m512& vx) {
                const __m512 vm = _mm512_set1_ps(mm);
                for (int col = 0; col < nlane; col += 16) {
                  const __mmask16 km = lane_mask(col, lim);
                  // s' - m as one fused multiply-subtract, with s_q * s_k formed per 16 lanes
                  const bool full = col + 16 <= lim;
                  const __m512 d = from_int
                      ? _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Sr + col)), _mm512_mul_ps(_mm512_load_ps(SKc + col), cq), vm)
                      : _mm512_sub_ps(_mm512_load_ps(Sf + col), vm);
                  vx = full ? _mm512_max_ps(vx, d) : _mm512_mask_max_ps(vx, km, vx, d);
                  const __m512 p = full ? exp2_ps3(d) : _mm512_maskz_mov_ps(km, exp2_ps3(d));
                  vsum = _mm512_add_ps(vsum, p);
                  pq[col / 16] = bfv ? p : _mm512_mul_ps(p, _mm512_load_ps(SVc + col));
                }
              };
              __m512 pq[SK / 16];
              __m512 vsum = _mm512_setzero_ps(), vx = _mm512_set1_ps(-INFINITY);
              bool done = false;
              if (lim == ncol && m[r] != -INFINITY) {
                quant_groups(pq, m[r], true, vsum, vx);
                if (_mm512_reduce_max_ps(vx) <= 64.f) {
                  l[r] += _mm512_reduce_add_ps(vsum);
                  done = true;
                }
              }
              if (!done) {
                __m512 vmx = _mm512_set1_ps(-INFINITY);
                for (int col = 0; col < nlane; col += 16) {
                  const __mmask16 km = lane_mask(col, lim);
                  const __m512 sv = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Sr + col)), _mm512_mul_ps(_mm512_load_ps(SKc + col), cq));
                  _mm512_store_ps(Sf + col, sv);
                  vmx = _mm512_mask_max_ps(vmx, km, vmx, sv);
                }
                const float mnew = std::max(m[r], _mm512_reduce_max_ps(vmx));
                const float alpha = (m[r] == -INFINITY) ? 0.f : std::exp2(m[r] - mnew);
                vsum = _mm512_setzero_ps();
                vx = _mm512_set1_ps(-INFINITY);
                quant_groups(pq, mnew, false, vsum, vx);
                l[r] = l[r] * alpha + _mm512_reduce_add_ps(vsum);
                if (alpha != 1.f) {
                  const __m512 va = _mm512_set1_ps(alpha);
                  float* Or = O + r * HD;
                  for (int d = 0; d < HD; d += 16) _mm512_storeu_ps(Or + d, _mm512_mul_ps(_mm512_loadu_ps(Or + d), va));
                }
                m[r] = mnew;
              }
              if (bfv) {   // bf16 p', no scale
                uint16_t* Pbr = Pb + (size_t)r * SK;
                for (int col = 0; col < nlane; col += 32)
                  _mm512_store_si512(reinterpret_cast<void*>(Pbr + col),
                                     (__m512i)_mm512_cvtne2ps_pbh(pq[col / 16 + 1], pq[col / 16]));
                continue;
              }
              // u8 per (row, PG keys)
              for (int g0 = 0; g0 < nlane; g0 += pgi) {
                const int g1 = std::min(nlane, g0 + pgi);
                __m512 pmax = _mm512_setzero_ps();
                for (int col = g0; col < g1; col += 16) pmax = _mm512_max_ps(pmax, pq[col / 16]);
                const float pmx = _mm512_reduce_max_ps(pmax);
                ps[r * NI + g0 / KB] = pmx / 255.f;
                const __m512 vi = _mm512_set1_ps(pmx > 0.f ? 255.f / pmx : 0.f);
                for (int col = g0; col < g1; col += 16)
                  _mm_store_si128(reinterpret_cast<__m128i*>(Pr + col),
                                  _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(pq[col / 16], vi))));
              }
            }
            if (bfv) {   // P V in bf16: 4 passes of two 16-dim groups, 32-key chunks, fp32 output tiles
              for (int pass = 0; pass < 4; pass++) {
                float* O0 = O + pass * 32;
                _tile_loadd(4, O0, HD * 4);
                _tile_loadd(5, O0 + 16, HD * 4);
                _tile_loadd(6, O0 + 16 * HD, HD * 4);
                _tile_loadd(7, O0 + 16 * HD + 16, HD * 4);
                for (int tc = 0; tc < nin * 2; tc++) {
                  const int kk = kb - sb + tc * 32;
                  const uint16_t* V0 = Vb + (size_t)(kk / KB) * 8 * 1024 + (2 * pass) * 1024 + ((kk % KB) / 32) * 512;
                  _tile_loadd(0, Pb + tc * 32, SK * 2);
                  _tile_loadd(1, Pb + 16 * SK + tc * 32, SK * 2);
                  _tile_loadd(2, V0, 64);
                  _tile_loadd(3, V0 + 1024, 64);
                  _tile_dpbf16ps(4, 0, 2);
                  _tile_dpbf16ps(5, 0, 3);
                  _tile_dpbf16ps(6, 1, 2);
                  _tile_dpbf16ps(7, 1, 3);
                }
                _tile_stored(4, O0, HD * 4);
                _tile_stored(5, O0 + 16, HD * 4);
                _tile_stored(6, O0 + 16 * HD, HD * 4);
                _tile_stored(7, O0 + 16 * HD + 16, HD * 4);
              }
              continue;
            }
            // P V: per group of PG keys (one p' scale per row), 4 passes of two 16-dim groups; the inner blocks of a
            // group accumulate in the int32 tiles; int32 -> fp32 with the (row, group) scale
            for (int g0 = 0; g0 < nin * KB; g0 += pgi) {
              const int jn = std::min(nin, (g0 + pgi) / KB);
              for (int pass = 0; pass < 4; pass++) {
                _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
                for (int j = g0 / KB; j < jn; j++) {
                  const int8_t* Vh = vptr(kb + j * KB);
                  _tile_loadd(0, Pu + j * KB, SK);
                  _tile_loadd(1, Pu + 16 * SK + j * KB, SK);
                  _tile_loadd(2, Vh + (2 * pass) * 1024, 64);
                  _tile_loadd(3, Vh + (2 * pass + 1) * 1024, 64);
                  _tile_dpbusd(4, 0, 2);
                  _tile_dpbusd(5, 0, 3);
                  _tile_dpbusd(6, 1, 2);
                  _tile_dpbusd(7, 1, 3);
                }
                _tile_stored(4, Ci, 32 * 4);
                _tile_stored(5, Ci + 16, 32 * 4);
                _tile_stored(6, Ci + 16 * 32, 32 * 4);
                _tile_stored(7, Ci + 16 * 32 + 16, 32 * 4);
                for (int r = 0; r < RB; r++) {
                  const float sp = ps[r * NI + g0 / KB];   // the group's scale (stored at its first inner block)
                  if (sp == 0.f) continue;
                  const __m512 vs = _mm512_set1_ps(sp);
                  float* Or = O + r * HD + pass * 32;
                  _mm512_storeu_ps(Or, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Ci + r * 32)), vs,
                                                       _mm512_loadu_ps(Or)));
                  _mm512_storeu_ps(Or + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Ci + r * 32 + 16)), vs,
                                                            _mm512_loadu_ps(Or + 16)));
                }
              }
            }
          }
        }
      }
    }
    // merge the partials over KV splits, write bf16 output
#pragma omp for schedule(static)
    for (int64_t idx = 0; idx < nrow_total; idx++) {
      int64_t rem = idx;
      int r = 0;
      while (rem >= (int64_t)KVH * ri[r].q * G) { rem -= (int64_t)KVH * ri[r].q * G; r++; }
      const ReqInfo& x = ri[r];
      const int h = (int)(rem / (x.q * G)), row = (int)(rem % (x.q * G));
      float M = -INFINITY;
      for (int s = 0; s < x.nsplit; s++) M = std::max(M, PMp[x.part_off + ((int64_t)h * x.nsplit + s) * x.rpad + row]);
      alignas(64) float acc[HD];
      for (int d = 0; d < HD; d += 16) _mm512_store_ps(acc + d, _mm512_setzero_ps());
      float L = 0.f;
      for (int s = 0; s < x.nsplit; s++) {
        const int64_t pr = x.part_off + ((int64_t)h * x.nsplit + s) * x.rpad + row;
        const float lw = PLp[pr];
        if (lw == 0.f) continue;
        const float wgt = std::exp2(PMp[pr] - M);
        L += lw * wgt;
        const __m512 vw = _mm512_set1_ps(wgt);
        const float* src = POp + (size_t)pr * HD;
        for (int d = 0; d < HD; d += 16)
          _mm512_store_ps(acc + d, _mm512_fmadd_ps(_mm512_loadu_ps(src + d), vw, _mm512_load_ps(acc + d)));
      }
      const float inv = L > 0.f ? 1.f / L : 0.f;
      const int i = row / G, g = row % G;
      c10::BFloat16* dst = op + (int64_t)(x.t0 + i) * o_ts + (int64_t)(h * G + g) * o_hs;
      const __m512 vi = _mm512_set1_ps(inv);
      for (int d = 0; d < HD; d += 32) {
        const __m512bh b = _mm512_cvtne2ps_pbh(_mm512_mul_ps(_mm512_load_ps(acc + d + 16), vi),
                                               _mm512_mul_ps(_mm512_load_ps(acc + d), vi));
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + d), (__m512i)b);
      }
    }
    _tile_release();
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.def("hit_attention_i8", &hit_attention_i8,
          "AMX-INT8 attention (hits, prefill chunks, mixed batches) over the INT8 KV cache of native_kv.cpp");
}
