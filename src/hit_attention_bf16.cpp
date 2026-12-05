// Shared-read hit attention over vLLM's 16-bit KV cache.
//
// The kernel computes attention for requests with several new tokens (prefix-cache hits and prefill chunks, alone or
// mixed with decode requests) on Intel AMX. It reads the KV cache of vLLM's CPU backend in place, in the "amx" layout
// that vLLM 0.32 writes (csrc/cpu/cpu_attn_amx.hpp). Per (block, KV head):
//   K holds 8 token groups of 16 tokens, each [64 dim pairs][16 tokens][2] bf16: four B tiles of 16 rows x 64 B, one
//   per 32-dim chunk, the B operand of Q K^T;
//   V holds 8 dim groups of 16 dims, each [64 token pairs][16 dims][2] bf16: four B tiles of 32 tokens, the B operand
//   of P V.
// The kernel divides the work differently from vLLM's kernel:
//   - Rows. Every new token of a request times the query heads of one GQA group is one tile row, and rows are packed
//     into 32-row blocks. vLLM stacks the group only when the batch holds a decode request, 8 tokens per iteration,
//     and otherwise runs one query head at a time.
//   - Reads. A work item takes a chunk of rows and a range of the cached keys and values. It reads the range in
//     sub-ranges that fit in L2, and every 32-row block of the chunk reuses a sub-range from L2. vLLM reads the cached
//     keys and values again for every query tile of 8 to 32 rows.
//   - Cores. The cached range of a multi-token request is also split across threads, with the partial results merged
//     at the end, so that a single hit request uses every core. vLLM splits only single-token tiles.
// Softmax runs in base 2 with the scale folded into the logits (s' = (q.k) * scale * log2 e), online over one
// super-block of keys at a time, in AVX-512.
#include <torch/extension.h>
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr int HD = 128;        // head dim
constexpr int BS = 128;        // KV block size (tokens)
constexpr int RB = 32;         // rows per micro block (2 A tiles)
constexpr int NB = 4;          // KV blocks per super-block
constexpr int SK = NB * BS;    // keys per super-block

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
  // 2^x = 2^n * 2^f, n = round(x), f in [-0.5, 0.5]: degree-4 Taylor of e^(f ln 2), rel. error < 5e-5 (bf16: 4e-3)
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

struct Item {
  int req, h, r0, r1, split, k0, k1;  // rows [r0, r1) of (req, h); keys [k0, k1)
  double cost;
};

struct ReqInfo {
  int t0, q, seq, ctx, rpad, nsplit;
  int64_t part_off;  // offset (in rows) of this request's partials, per kv head: nsplit * rpad rows
};

}  // namespace

// query [T, H, 128] bf16; key_cache / value_cache: the backend's chunked views [nb, KVH, 128, 128] (strides as given);
// output [T, H, 128] bf16; qsl int32 [R+1]; seq_lens int32 [R]; block_table int32 [R, maxb].
// sub: tokens of KV streamed once and reused from L2 by every 32-row block of an item (multiple of 128);
// row_chunk: max rows per item (multiple of 32); min_items: KV splits are added (down to 256 tokens) until the items
// reach this count (in proportion to each request's work), for parallelism.
void hit_attention(torch::Tensor query, torch::Tensor key_cache, torch::Tensor value_cache, torch::Tensor output,
                   torch::Tensor qsl, torch::Tensor seq_lens, torch::Tensor block_table, double scale,
                   int64_t sub, int64_t row_chunk, int64_t min_items) {
  TORCH_CHECK(query.scalar_type() == at::kBFloat16 && key_cache.scalar_type() == at::kBFloat16);
  const int H = query.size(1), KVH = key_cache.size(1), G = H / KVH;
  TORCH_CHECK(query.size(2) == HD && key_cache.size(2) == BS && key_cache.size(3) == HD);
  const int R = seq_lens.size(0);
  const int32_t* qs = qsl.data_ptr<int32_t>();
  const int32_t* sl = seq_lens.data_ptr<int32_t>();
  const int32_t* bt = block_table.data_ptr<int32_t>();
  const int64_t bt_stride = block_table.stride(0);
  const c10::BFloat16* qp = query.data_ptr<c10::BFloat16>();
  c10::BFloat16* op = output.data_ptr<c10::BFloat16>();
  const int64_t q_ts = query.stride(0), q_hs = query.stride(1);
  const int64_t o_ts = output.stride(0), o_hs = output.stride(1);
  const c10::BFloat16* kc = key_cache.data_ptr<c10::BFloat16>();
  const c10::BFloat16* vc = value_cache.data_ptr<c10::BFloat16>();
  const int64_t k_bs = key_cache.stride(0), k_hs = key_cache.stride(1);
  const int64_t v_bs = value_cache.stride(0), v_hs = value_cache.stride(1);
  const float c = static_cast<float>(scale * 1.4426950408889634);
  const int nthr = omp_get_max_threads();
  const int64_t subl = std::max<int64_t>(BS, (sub / BS) * BS);
  const int rc = std::max<int>(RB, (int)((row_chunk / RB) * RB));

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
    // row chunks x KV splits: at least `share` items (this request's part of min_items), at the least memory traffic:
    // every row chunk streams the KV once (seq x 512 B per head), every KV split writes and merges partials
    // (rows x 1 KB per head)
    const double share = std::max(1.0, min_items * ((double)x.rpad * x.seq / std::max(1.0, total)));
    int nrc = (x.rpad + rc - 1) / rc, best_ns = 1;
    {
      double best = 1e300;
      int best_rc = nrc;
      for (int crc = nrc; crc <= x.rpad / RB; crc *= 2) {
        for (int ns = 1; ns <= 64; ns++) {
          if ((double)KVH * crc * ns < share && ns < 64 && (int64_t)((x.seq + ns) / (ns + 1)) >= 256) continue;
          const double cost = (double)crc * x.seq * 512.0 + (ns > 1 ? (double)ns * x.rpad * 1024.0 : 0.0);
          if (cost < best) { best = cost; best_rc = crc; best_ns = ns; }
          break;
        }
      }
      nrc = best_rc;
    }
    const int rcx = ((x.rpad / RB + nrc - 1) / nrc) * RB;  // rows per chunk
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
  // partial outputs (O, m, l per row and KV split): grown once and kept across calls, because the kernel runs once per
  // layer and step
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
    // S: logits of a 32-row block over one super-block of NB KV blocks (double-buffered); P: their probabilities
    // (bf16), row-major, the A operand of P V. Software pipeline per 32-row block: the softmax rows of super-block n
    // are issued between the AMX instructions of Q K^T for super-block n+1 (AVX-512 and AMX overlap), then P V of n.
    static thread_local std::vector<float> Sv((size_t)2 * RB * SK + 16);           // kept per OpenMP thread
    static thread_local std::vector<c10::BFloat16> Pv((size_t)RB * SK + 32);
    float* S0 = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(Sv.data()) + 63) & ~uintptr_t(63));
    float* S1 = S0 + (size_t)RB * SK;
    c10::BFloat16* P = reinterpret_cast<c10::BFloat16*>((reinterpret_cast<uintptr_t>(Pv.data()) + 63) & ~uintptr_t(63));
    static thread_local std::vector<c10::BFloat16> Qc;   // the item's packed Q rows (token i, head g) -> row i*G+g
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
      Qc.resize((size_t)nrows * HD);
      for (int rr = 0; rr < nrows; rr++) {
        const int row = w.r0 + rr, i = row / G, g = row % G;
        c10::BFloat16* dst = Qc.data() + (size_t)rr * HD;
        if (i < x.q)
          std::memcpy(dst, qp + (int64_t)(x.t0 + i) * q_ts + (int64_t)(w.h * G + g) * q_hs, HD * sizeof(c10::BFloat16));
        else
          std::memset(dst, 0, HD * sizeof(c10::BFloat16));
      }
      const int32_t* btr = bt + (int64_t)w.req * bt_stride;
      auto kptr = [&](int key) {  // first element of the 16-token K group holding key
        return kc + (int64_t)btr[key / BS] * k_bs + (int64_t)w.h * k_hs + (int64_t)((key % BS) / 16) * 2048;
      };
      auto vptr = [&](int key, int dg) {  // V tile of 32 tokens from key (32-aligned), 16-dim group dg
        return vc + (int64_t)btr[key / BS] * v_bs + (int64_t)w.h * v_hs + (int64_t)dg * 2048 +
               (int64_t)((key % BS) / 32) * 512;
      };
      const __m512 vc_ = _mm512_set1_ps(c);
      for (int sb = w.k0; sb < w.k1; sb += (int)subl) {
        const int se = std::min<int>(w.k1, sb + (int)subl);
        for (int rb = 0; rb < nrows; rb += RB) {
          const int row_base = w.r0 + rb;
          if (row_base >= x.q * G) break;  // padding rows only from here on
          const c10::BFloat16* Qr = Qc.data() + (size_t)rb * HD;
          const int tok_first = row_base / G, tok_last = std::min(x.q - 1, (row_base + RB - 1) / G);
          const int kend = std::min(se, x.ctx + tok_last + 1);
          if (kend <= sb) continue;
          const int kfull = x.ctx + tok_first + 1;  // keys every real row of the block sees
          float* O = po + (size_t)rb * HD;
          float* m = pm + rb;
          float* l = pl + rb;
          // one 32-key group of Q K^T into Sx (tiles 0-7)
          auto qk_group = [&](float* Sx, int kb, int kg) {
            _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
            const c10::BFloat16* K0 = kptr(kb + kg * 32);
            const c10::BFloat16* K1 = K0 + 2048;
            for (int dc = 0; dc < 4; dc++) {
              _tile_loadd(0, Qr + dc * 32, HD * 2);
              _tile_loadd(1, Qr + 16 * HD + dc * 32, HD * 2);
              _tile_loadd(2, K0 + dc * 512, 64);
              _tile_loadd(3, K1 + dc * 512, 64);
              _tile_dpbf16ps(4, 0, 2);
              _tile_dpbf16ps(5, 0, 3);
              _tile_dpbf16ps(6, 1, 2);
              _tile_dpbf16ps(7, 1, 3);
            }
            _tile_stored(4, Sx + kg * 32, SK * 4);
            _tile_stored(5, Sx + kg * 32 + 16, SK * 4);
            _tile_stored(6, Sx + 16 * SK + kg * 32, SK * 4);
            _tile_stored(7, Sx + 16 * SK + kg * 32 + 16, SK * 4);
          };
          // softmax of row r of Sx (super-block at kb with ncol computed keys) into P; online update of m, l, O
          auto softmax_row = [&](const float* Sx, int r, int kb, int ncol, bool need_mask) {
            const int i = (row_base + r) / G;
            const float* Sr = Sx + (size_t)r * SK;
            c10::BFloat16* Pr = P + (size_t)r * SK;
            int lim = ncol;
            if (need_mask) {
              const int vis = (i < x.q) ? std::min(kend, x.ctx + i + 1) : 0;
              lim = std::max(0, std::min(ncol, vis - kb));
            }
            if (lim <= 0) {
              std::memset(Pr, 0, ncol * sizeof(c10::BFloat16));
              return;
            }
            if (lim == ncol && m[r] != -INFINITY) {
              // one pass against the running max m (no max pass, no rescale of O): p = 2^(s' - m) may exceed 1; it is
              // kept unless it could overflow (s' - m > 64), then the row is redone below with its new max
              const __m512 vm = _mm512_set1_ps(m[r]);
              __m512 vsum = _mm512_setzero_ps(), vx = _mm512_set1_ps(-INFINITY);
              for (int j = 0; j < ncol; j += 32) {
                const __m512 x0 = _mm512_fmsub_ps(_mm512_loadu_ps(Sr + j), vc_, vm);
                const __m512 x1 = _mm512_fmsub_ps(_mm512_loadu_ps(Sr + j + 16), vc_, vm);
                vx = _mm512_max_ps(vx, _mm512_max_ps(x0, x1));
                const __m512 p0 = exp2_ps(x0), p1 = exp2_ps(x1);
                vsum = _mm512_add_ps(vsum, _mm512_add_ps(p0, p1));
                const __m512bh pb = _mm512_cvtne2ps_pbh(p1, p0);
                _mm512_storeu_si512(reinterpret_cast<void*>(Pr + j), (__m512i)pb);
              }
              if (_mm512_reduce_max_ps(vx) <= 64.f) {
                l[r] += _mm512_reduce_add_ps(vsum);
                return;
              }
            }
            __m512 vmx = _mm512_set1_ps(-INFINITY);
            for (int j = 0; j < ncol; j += 16) {
              const __mmask16 km = (j + 16 <= lim) ? (__mmask16)0xFFFF
                                   : (j >= lim ? (__mmask16)0 : (__mmask16)((1u << (lim - j)) - 1));
              vmx = _mm512_mask_max_ps(vmx, km, vmx, _mm512_loadu_ps(Sr + j));
            }
            const float mnew = std::max(m[r], _mm512_reduce_max_ps(vmx) * c);
            const float alpha = (m[r] == -INFINITY) ? 0.f : std::exp2(m[r] - mnew);
            const __m512 vm = _mm512_set1_ps(mnew);
            __m512 vsum = _mm512_setzero_ps();
            for (int j = 0; j < ncol; j += 32) {
              const __mmask16 k0m = (j + 16 <= lim) ? (__mmask16)0xFFFF
                                    : (j >= lim ? (__mmask16)0 : (__mmask16)((1u << (lim - j)) - 1));
              const __mmask16 k1m = (j + 32 <= lim) ? (__mmask16)0xFFFF
                                    : (j + 16 >= lim ? (__mmask16)0 : (__mmask16)((1u << (lim - j - 16)) - 1));
              const __m512 p0 = _mm512_maskz_mov_ps(k0m, exp2_ps(_mm512_fmsub_ps(_mm512_loadu_ps(Sr + j), vc_, vm)));
              const __m512 p1 = _mm512_maskz_mov_ps(k1m, exp2_ps(_mm512_fmsub_ps(_mm512_loadu_ps(Sr + j + 16), vc_, vm)));
              vsum = _mm512_add_ps(vsum, _mm512_add_ps(p0, p1));
              const __m512bh pb = _mm512_cvtne2ps_pbh(p1, p0);
              _mm512_storeu_si512(reinterpret_cast<void*>(Pr + j), (__m512i)pb);
            }
            l[r] = l[r] * alpha + _mm512_reduce_add_ps(vsum);
            if (alpha != 1.f) {
              const __m512 va = _mm512_set1_ps(alpha);
              float* Or = O + r * HD;
              for (int d = 0; d < HD; d += 16) _mm512_storeu_ps(Or + d, _mm512_mul_ps(_mm512_loadu_ps(Or + d), va));
            }
            m[r] = mnew;
          };
          auto pv = [&](int kb, int nk32) {
            for (int dp = 0; dp < 4; dp++) {
              float* O0 = O + dp * 32;
              _tile_loadd(4, O0, HD * 4);
              _tile_loadd(5, O0 + 16, HD * 4);
              _tile_loadd(6, O0 + 16 * HD, HD * 4);
              _tile_loadd(7, O0 + 16 * HD + 16, HD * 4);
              for (int tc = 0; tc < nk32; tc++) {
                _tile_loadd(0, P + tc * 32, SK * 2);
                _tile_loadd(1, P + 16 * SK + tc * 32, SK * 2);
                const c10::BFloat16* V0 = vptr(kb + tc * 32, 2 * dp);
                _tile_loadd(2, V0, 64);
                _tile_loadd(3, V0 + 2048, 64);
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
          };
          float* Scur = S0;
          float* Snxt = S1;
          int kb = sb;
          int nk32 = (std::min(SK, kend - kb) + 31) / 32;
          for (int kg = 0; kg < nk32; kg++) qk_group(Scur, kb, kg);
          while (kb < kend) {
            const int ncol = nk32 * 32;
            const bool need_mask = (kb + ncol > kfull) || (kb + ncol > kend);
            const int kbn = kb + SK;
            const int nk32n = kbn < kend ? (std::min(SK, kend - kbn) + 31) / 32 : 0;
            // interleave: Q K^T of the next super-block, group by group, with this one's softmax rows
            int r = 0;
            for (int kg = 0; kg < nk32n; kg++) {
              qk_group(Snxt, kbn, kg);
              const int rto = (int)(((int64_t)(kg + 1) * RB) / nk32n);
              for (; r < rto; r++) softmax_row(Scur, r, kb, ncol, need_mask);
            }
            for (; r < RB; r++) softmax_row(Scur, r, kb, ncol, need_mask);
            pv(kb, nk32);
            std::swap(Scur, Snxt);
            kb = kbn;
            nk32 = nk32n;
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
  mod.def("hit_attention", &hit_attention, "AMX attention over vLLM's CPU KV cache (hits)");
}
