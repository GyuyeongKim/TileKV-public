// Engine-native KV: an INT8 KV cache that AMX multiplies as stored, and decode attention over it.
//
// Cache format. Keys and values are INT8 with one fp32 scale per (token, KV head) for the keys and one for the values
// (x = x_hat * scale, x_hat = round(x / scale), scale = max|x| / 127):
//   kcache [num_blocks, KVH, 128 tokens x 128 dims] int8, per (block, head) 8 token groups of 16 tokens, each
//     2 dim chunks of 64 dims, each [16 dim quads][16 tokens][4 dims]: one AMX B tile (16 rows x 64 B) of Q K^T;
//   vcache [num_blocks, KVH, 128 x 128] int8, per (block, head) 2 key halves of 64 keys, each 8 dim groups of 16 dims,
//     each [16 key quads][16 dims][4 keys]: one AMX B tile of P V;
//   kscale, vscale [num_blocks, KVH, 128] fp32.
// decode_i8 computes attention for B requests with one query token each (4 query heads per KV head, head size 128).
// Q K^T: each query vector (token, head) is quantized to INT8 as it is used (s_q = max|q| / 127). TDPBSSD multiplies
//   int8 x int8 into int32 over the head dimension, so the per-token and per-head scales factor out of the sum:
//   logit = s_q * s_k[t] * (q_hat . k_hat[t]) * softmax scale. Softmax runs online per 64-key block, in base 2, in
//   AVX-512 fp32.
// P V: s_v[t] is folded into the probability, p'_t = p_t * s_v[t], so that out = sum_t p'_t v_hat[t] / sum_t p_t.
//   Variant 0 quantizes p' to uint8 per (row, 64-key block) with the block's max / 255 as its scale and multiplies on
//     TDPBUSD (u8 x s8 -> int32), accumulating in fp32 with that scale. Neither K nor V is converted.
//   Variant 1 converts V from int8 to bf16 in registers (exact for int8) and multiplies on TDPBF16PS with p' in bf16.
// Work items are (request, KV head, range of keys). The partial results (O, m, l) of the ranges are merged at the end.
// write_i8 stores the keys and values of new tokens in this format.
#include <torch/extension.h>
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int HD = 128;  // head dim
constexpr int BS = 128;  // KV block size (tokens)
constexpr int G = 4;     // query heads per KV head
constexpr int R = 4;     // rows per item: the 4 query heads of one decode token
constexpr int KB = 64;   // keys per inner block

struct alignas(64) TileCfg {
  uint8_t palette = 1, start_row = 0;
  uint8_t rsv[14] = {0};
  uint16_t colsb[16] = {0};
  uint8_t rows[16] = {0};
};

inline void config_tiles() {
  TileCfg c;
  // tmm0, tmm1: A (4 rows x 64 B); tmm2, tmm3: B (16 rows x 64 B); tmm4-7: C (4 rows x 16 x 4 B)
  for (int i = 0; i < 8; i++) { c.colsb[i] = 64; c.rows[i] = (i == 2 || i == 3) ? 16 : R; }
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

struct Item {
  int req, h, split, k0, k1;
};

}  // namespace

void decode_i8(torch::Tensor query, torch::Tensor kcache, torch::Tensor vcache, torch::Tensor kscale,
               torch::Tensor vscale, torch::Tensor output, torch::Tensor seq_lens, torch::Tensor block_table,
               double scale, int64_t variant, int64_t min_items) {
  TORCH_CHECK(query.scalar_type() == at::kBFloat16 && output.scalar_type() == at::kBFloat16);
  TORCH_CHECK(kcache.scalar_type() == at::kChar && vcache.scalar_type() == at::kChar);
  TORCH_CHECK(kscale.scalar_type() == at::kFloat && vscale.scalar_type() == at::kFloat);
  // The four tensors may be strided views of one INT8 tensor per layer that holds K, V and the two scale vectors of
  // each (block, head) in 33,792 bytes. Only the innermost dimension must be contiguous.
  TORCH_CHECK(kcache.stride(2) == 1 && vcache.stride(2) == 1 && kscale.stride(2) == 1 && vscale.stride(2) == 1);
  const int B = (int)query.size(0), H = (int)query.size(1), KVH = (int)kcache.size(1);
  TORCH_CHECK(H == KVH * G && query.size(2) == HD && query.stride(2) == 1 && output.stride(2) == 1);
  TORCH_CHECK(kcache.size(2) == BS * HD && vcache.size(2) == BS * HD && kscale.size(2) == BS);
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

  // KV splits per request: enough items for the threads, at least 256 keys each, splits on 64-key boundaries
  std::vector<int> nsplit(B), part_off(B + 1, 0);
  std::vector<Item> items;
  const int want = (int)std::max<int64_t>(1, (std::max<int64_t>(min_items, nthr) + (int64_t)B * KVH - 1) / ((int64_t)B * KVH));
  for (int r = 0; r < B; r++) {
    const int seq = sl[r];
    int ns = std::max(1, std::min(want, seq / 256));
    const int ls = (((seq + ns - 1) / ns + KB - 1) / KB) * KB;
    ns = (seq + ls - 1) / ls;
    nsplit[r] = ns;
    part_off[r + 1] = part_off[r] + KVH * ns * R;
    for (int h = 0; h < KVH; h++)
      for (int s = 0; s < ns; s++) items.push_back({r, h, s, s * ls, std::min(seq, (s + 1) * ls)});
  }
  const int nparts = part_off[B];
  static std::vector<float> PObuf, PMbuf, PLbuf;
  if (PObuf.size() < (size_t)nparts * HD) PObuf.resize((size_t)nparts * HD);
  if (PMbuf.size() < (size_t)nparts) { PMbuf.resize(nparts); PLbuf.resize(nparts); }
  float* const POp = PObuf.data();
  float* const PMp = PMbuf.data();
  float* const PLp = PLbuf.data();
  const int nitems = (int)items.size();
  const bool u8 = variant == 0;
  // Optional software prefetch of the keys and values |PF| 64-key steps ahead (TILEKV_PREFETCH: above 0 into L2, below
  // 0 into L1). The blocks of a request are scattered, so each step starts two new 8 KB streams (K and V) and two lines
  // of scales. Off by default.
  static const int PFv = [] { const char* e = std::getenv("TILEKV_PREFETCH"); return e ? std::atoi(e) : 0; }();
  const int PF = PFv < 0 ? -PFv : PFv;
  const int PFH = PFv < 0 ? _MM_HINT_T0 : _MM_HINT_T1;
  // TILEKV_PREFETCH_V=1 touches the V half-block of the current step before Q K^T, so that its reads overlap the K tile
  // loads, the scores and the softmax. Off by default.
  static const int PFV = [] { const char* e = std::getenv("TILEKV_PREFETCH_V"); return e ? std::atoi(e) : 0; }();

#pragma omp parallel num_threads(nthr)
  {
    config_tiles();
    alignas(64) int8_t Qi[R * HD];
    alignas(64) int32_t Si[R * KB];
    alignas(64) int32_t Ci[R * KB];
    alignas(64) uint8_t Pu[R * KB];
    alignas(64) uint16_t Pb[R * KB];
    alignas(64) uint16_t Vb[8 * 32 * 32];  // 8 dim groups x 32 key pairs x (16 dims x 2) bf16
    float sqc[R], spr[R];
#pragma omp for schedule(dynamic, 1)
    for (int it = 0; it < nitems; it++) {
      const Item& w = items[it];
      const int64_t pbase = part_off[w.req] + ((int64_t)w.h * nsplit[w.req] + w.split) * R;
      float* po = POp + (size_t)pbase * HD;
      float* pm = PMp + pbase;
      float* pl = PLp + pbase;
      std::memset(po, 0, sizeof(float) * R * HD);
      for (int r = 0; r < R; r++) { pm[r] = -INFINITY; pl[r] = 0.f; }
      // quantize the 4 query vectors of this (token, kv head) to int8, one scale each
      for (int r = 0; r < R; r++) {
        const c10::BFloat16* src = qp + (int64_t)w.req * q_ts + (int64_t)(w.h * G + r) * q_hs;
        __m512 qv[8];
        __m512 amax = _mm512_setzero_ps();
        for (int v = 0; v < 8; v++) {
          const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + v * 16));
          qv[v] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
          amax = _mm512_max_ps(amax, _mm512_abs_ps(qv[v]));
        }
        const float am = _mm512_reduce_max_ps(amax);
        const float inv = am > 0.f ? 127.f / am : 0.f;
        sqc[r] = (am / 127.f) * c;
        const __m512 vi = _mm512_set1_ps(inv);
        for (int v = 0; v < 8; v++)
          _mm_store_si128(reinterpret_cast<__m128i*>(Qi + r * HD + v * 16),
                          _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(qv[v], vi))));
      }
      const int32_t* btr = bt + (int64_t)w.req * bt_stride;
      for (int kb = w.k0; kb < w.k1; kb += KB) {
        const int n = std::min(KB, w.k1 - kb);
        const int64_t blk = btr[kb / BS];
        const int half = (kb % BS) / KB;
        const int8_t* kbase = kc + blk * k_bs + (int64_t)w.h * k_hs + (int64_t)half * 4 * 2048;
        const int8_t* vbase = vc + blk * v_bs + (int64_t)w.h * v_hs + (int64_t)half * 8192;
        const float* ks = ksc + blk * ks_bs + (int64_t)w.h * ks_hs + half * KB;
        const float* vs = vsc + blk * vs_bs + (int64_t)w.h * vs_hs + half * KB;
        if (PF > 0 && kb + PF * KB < w.k1) {
          const int kn = kb + PF * KB;
          const int64_t bn = btr[kn / BS];
          const int hn = (kn % BS) / KB;
          const int8_t* kp = kc + bn * k_bs + (int64_t)w.h * k_hs + (int64_t)hn * 8192;
          const int8_t* vp = vc + bn * v_bs + (int64_t)w.h * v_hs + (int64_t)hn * 8192;
          for (int l = 0; l < 8192; l += 64) {
            if (PFH == _MM_HINT_T0) {
              _mm_prefetch(reinterpret_cast<const char*>(kp + l), _MM_HINT_T0);
              _mm_prefetch(reinterpret_cast<const char*>(vp + l), _MM_HINT_T0);
            } else {
              _mm_prefetch(reinterpret_cast<const char*>(kp + l), _MM_HINT_T1);
              _mm_prefetch(reinterpret_cast<const char*>(vp + l), _MM_HINT_T1);
            }
          }
          _mm_prefetch(reinterpret_cast<const char*>(ksc + bn * ks_bs + (int64_t)w.h * ks_hs + hn * KB), _MM_HINT_T1);
          _mm_prefetch(reinterpret_cast<const char*>(ksc + bn * ks_bs + (int64_t)w.h * ks_hs + hn * KB + 16), _MM_HINT_T1);
          _mm_prefetch(reinterpret_cast<const char*>(vsc + bn * vs_bs + (int64_t)w.h * vs_hs + hn * KB), _MM_HINT_T1);
          _mm_prefetch(reinterpret_cast<const char*>(vsc + bn * vs_bs + (int64_t)w.h * vs_hs + hn * KB + 16), _MM_HINT_T1);
        }
        if (PFV)
          for (int l = 0; l < 8192; l += 64) _mm_prefetch(reinterpret_cast<const char*>(vbase + l), _MM_HINT_T0);
        // Q K^T: 4 token groups of 16, two 64-dim chunks each
        _tile_loadd(0, Qi, HD);
        _tile_loadd(1, Qi + 64, HD);
        _tile_zero(4); _tile_loadd(2, kbase + 0 * 2048, 64); _tile_loadd(3, kbase + 0 * 2048 + 1024, 64);
        _tile_dpbssd(4, 0, 2); _tile_dpbssd(4, 1, 3);
        _tile_zero(5); _tile_loadd(2, kbase + 1 * 2048, 64); _tile_loadd(3, kbase + 1 * 2048 + 1024, 64);
        _tile_dpbssd(5, 0, 2); _tile_dpbssd(5, 1, 3);
        _tile_zero(6); _tile_loadd(2, kbase + 2 * 2048, 64); _tile_loadd(3, kbase + 2 * 2048 + 1024, 64);
        _tile_dpbssd(6, 0, 2); _tile_dpbssd(6, 1, 3);
        _tile_zero(7); _tile_loadd(2, kbase + 3 * 2048, 64); _tile_loadd(3, kbase + 3 * 2048 + 1024, 64);
        _tile_dpbssd(7, 0, 2); _tile_dpbssd(7, 1, 3);
        _tile_stored(4, Si + 0, KB * 4);
        _tile_stored(5, Si + 16, KB * 4);
        _tile_stored(6, Si + 32, KB * 4);
        _tile_stored(7, Si + 48, KB * 4);
        // variant 1: V int8 -> bf16 key-pair layout (exact), while the softmax waits on nothing from it
        if (!u8) {
          const __m256i perm = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
          for (int dg = 0; dg < 8; dg++)
            for (int kq = 0; kq < 16; kq++) {
              const int8_t* src = vbase + dg * 1024 + kq * 64;
              uint16_t* rowA = Vb + dg * 1024 + (2 * kq) * 32;
              uint16_t* rowB = rowA + 32;
              for (int q4 = 0; q4 < 4; q4++) {
                const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + q4 * 16));
                const __m512 f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b));
                const __m256i h16 = (__m256i)_mm512_cvtneps_pbh(f);
                const __m256i pr = _mm256_permutevar8x32_epi32(h16, perm);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(rowA + q4 * 8), _mm256_castsi256_si128(pr));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(rowB + q4 * 8), _mm256_extracti128_si256(pr, 1));
              }
            }
        }
        // softmax per row (base 2), online against the running max; p' = p * s_v
        const __mmask16 km[4] = {
            (__mmask16)(n >= 16 ? 0xFFFF : (n > 0 ? (1u << n) - 1 : 0)),
            (__mmask16)(n >= 32 ? 0xFFFF : (n > 16 ? (1u << (n - 16)) - 1 : 0)),
            (__mmask16)(n >= 48 ? 0xFFFF : (n > 32 ? (1u << (n - 32)) - 1 : 0)),
            (__mmask16)(n >= 64 ? 0xFFFF : (n > 48 ? (1u << (n - 48)) - 1 : 0))};
        for (int r = 0; r < R; r++) {
          __m512 s[4];
          __m512 vmx = _mm512_set1_ps(-INFINITY);
          const __m512 cq = _mm512_set1_ps(sqc[r]);
          for (int v = 0; v < 4; v++) {
            const __m512 d = _mm512_cvtepi32_ps(_mm512_load_si512(Si + r * KB + v * 16));
            s[v] = _mm512_maskz_mul_ps(km[v], _mm512_mul_ps(d, cq), _mm512_maskz_loadu_ps(km[v], ks + v * 16));
            vmx = _mm512_mask_max_ps(vmx, km[v], vmx, s[v]);
          }
          const float mnew = std::max(pm[r], _mm512_reduce_max_ps(vmx));
          const float alpha = (pm[r] == -INFINITY) ? 0.f : std::exp2(pm[r] - mnew);
          const __m512 vm = _mm512_set1_ps(mnew);
          __m512 vsum = _mm512_setzero_ps(), pmax = _mm512_setzero_ps();
          __m512 pp[4];
          for (int v = 0; v < 4; v++) {
            const __m512 p = _mm512_maskz_mov_ps(km[v], exp2_ps(_mm512_sub_ps(s[v], vm)));
            vsum = _mm512_add_ps(vsum, p);
            pp[v] = _mm512_maskz_mul_ps(km[v], p, _mm512_maskz_loadu_ps(km[v], vs + v * 16));
            pmax = _mm512_max_ps(pmax, pp[v]);
          }
          pl[r] = pl[r] * alpha + _mm512_reduce_add_ps(vsum);
          if (alpha != 1.f) {
            const __m512 va = _mm512_set1_ps(alpha);
            float* Or = po + r * HD;
            for (int d = 0; d < HD; d += 16) _mm512_storeu_ps(Or + d, _mm512_mul_ps(_mm512_loadu_ps(Or + d), va));
          }
          pm[r] = mnew;
          if (u8) {
            const float pmx = _mm512_reduce_max_ps(pmax);
            const float inv = pmx > 0.f ? 255.f / pmx : 0.f;
            spr[r] = pmx / 255.f;
            const __m512 vi = _mm512_set1_ps(inv);
            for (int v = 0; v < 4; v++)
              _mm_store_si128(reinterpret_cast<__m128i*>(Pu + r * KB + v * 16),
                              _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(pp[v], vi))));
          } else {
            _mm512_store_si512(reinterpret_cast<void*>(Pb + r * KB), (__m512i)_mm512_cvtne2ps_pbh(pp[1], pp[0]));
            _mm512_store_si512(reinterpret_cast<void*>(Pb + r * KB + 32), (__m512i)_mm512_cvtne2ps_pbh(pp[3], pp[2]));
          }
        }
        // P V
        if (u8) {
          _tile_loadd(0, Pu, KB);
          for (int pass = 0; pass < 2; pass++) {
            const int8_t* v0 = vbase + pass * 4 * 1024;
            _tile_zero(4); _tile_loadd(2, v0 + 0 * 1024, 64); _tile_dpbusd(4, 0, 2);
            _tile_zero(5); _tile_loadd(3, v0 + 1 * 1024, 64); _tile_dpbusd(5, 0, 3);
            _tile_zero(6); _tile_loadd(2, v0 + 2 * 1024, 64); _tile_dpbusd(6, 0, 2);
            _tile_zero(7); _tile_loadd(3, v0 + 3 * 1024, 64); _tile_dpbusd(7, 0, 3);
            _tile_stored(4, Ci + 0, KB * 4);
            _tile_stored(5, Ci + 16, KB * 4);
            _tile_stored(6, Ci + 32, KB * 4);
            _tile_stored(7, Ci + 48, KB * 4);
            for (int r = 0; r < R; r++) {
              const __m512 sp = _mm512_set1_ps(spr[r]);
              float* Or = po + r * HD + pass * 64;
              for (int j = 0; j < 4; j++)
                _mm512_storeu_ps(Or + j * 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Ci + r * KB + j * 16)),
                                                              sp, _mm512_loadu_ps(Or + j * 16)));
            }
          }
        } else {
          _tile_loadd(0, Pb, KB * 2);
          _tile_loadd(1, Pb + 32, KB * 2);
          for (int pass = 0; pass < 2; pass++) {
            float* o0 = po + pass * 64;
            const uint16_t* vb = Vb + pass * 4 * 1024;
            _tile_loadd(4, o0 + 0, HD * 4); _tile_loadd(2, vb + 0 * 1024, 64); _tile_dpbf16ps(4, 0, 2);
            _tile_loadd(3, vb + 0 * 1024 + 512, 64); _tile_dpbf16ps(4, 1, 3);
            _tile_loadd(5, o0 + 16, HD * 4); _tile_loadd(2, vb + 1 * 1024, 64); _tile_dpbf16ps(5, 0, 2);
            _tile_loadd(3, vb + 1 * 1024 + 512, 64); _tile_dpbf16ps(5, 1, 3);
            _tile_loadd(6, o0 + 32, HD * 4); _tile_loadd(2, vb + 2 * 1024, 64); _tile_dpbf16ps(6, 0, 2);
            _tile_loadd(3, vb + 2 * 1024 + 512, 64); _tile_dpbf16ps(6, 1, 3);
            _tile_loadd(7, o0 + 48, HD * 4); _tile_loadd(2, vb + 3 * 1024, 64); _tile_dpbf16ps(7, 0, 2);
            _tile_loadd(3, vb + 3 * 1024 + 512, 64); _tile_dpbf16ps(7, 1, 3);
            _tile_stored(4, o0 + 0, HD * 4);
            _tile_stored(5, o0 + 16, HD * 4);
            _tile_stored(6, o0 + 32, HD * 4);
            _tile_stored(7, o0 + 48, HD * 4);
          }
        }
      }
    }
    // merge the partials of the KV splits; write bf16
    const int64_t nrows = (int64_t)B * KVH * R;
#pragma omp for schedule(static)
    for (int64_t idx = 0; idx < nrows; idx++) {
      const int r = (int)(idx / (KVH * R)), h = (int)((idx / R) % KVH), row = (int)(idx % R);
      const int ns = nsplit[r];
      float M = -INFINITY;
      for (int s = 0; s < ns; s++) M = std::max(M, PMp[part_off[r] + ((int64_t)h * ns + s) * R + row]);
      alignas(64) float acc[HD];
      for (int d = 0; d < HD; d += 16) _mm512_store_ps(acc + d, _mm512_setzero_ps());
      float L = 0.f;
      for (int s = 0; s < ns; s++) {
        const int64_t pr = part_off[r] + ((int64_t)h * ns + s) * R + row;
        if (PLp[pr] == 0.f) continue;
        const float wgt = std::exp2(PMp[pr] - M);
        L += PLp[pr] * wgt;
        const __m512 vw = _mm512_set1_ps(wgt);
        const float* src = POp + (size_t)pr * HD;
        for (int d = 0; d < HD; d += 16)
          _mm512_store_ps(acc + d, _mm512_fmadd_ps(_mm512_loadu_ps(src + d), vw, _mm512_load_ps(acc + d)));
      }
      const __m512 vi = _mm512_set1_ps(L > 0.f ? 1.f / L : 0.f);
      c10::BFloat16* dst = op + (int64_t)r * o_ts + (int64_t)(h * G + row) * o_hs;
      for (int d = 0; d < HD; d += 32) {
        const __m512bh b = _mm512_cvtne2ps_pbh(_mm512_mul_ps(_mm512_load_ps(acc + d + 16), vi),
                                               _mm512_mul_ps(_mm512_load_ps(acc + d), vi));
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + d), (__m512i)b);
      }
    }
    _tile_release();
  }
}

// key / value [T, KVH, 128] bf16 of the new tokens of a step, slot_mapping [T] int64 (block * 128 + offset,
// negative for padding) -> int8 K and V in the layouts above and one scale per (token, KV head) each. The quantization
// is symmetric: scale = max|x| / 127, x_hat = round(x / scale), rounding to nearest even.
void write_i8(torch::Tensor key, torch::Tensor value, torch::Tensor kcache, torch::Tensor vcache, torch::Tensor kscale,
              torch::Tensor vscale, torch::Tensor slot_mapping) {
  TORCH_CHECK(key.scalar_type() == at::kBFloat16 && value.scalar_type() == at::kBFloat16);
  TORCH_CHECK(key.dim() == 3 && key.size(2) == HD && key.stride(2) == 1 && value.stride(2) == 1);
  TORCH_CHECK(kcache.scalar_type() == at::kChar && kcache.stride(2) == 1 && vcache.stride(2) == 1);
  TORCH_CHECK(kscale.stride(2) == 1 && vscale.stride(2) == 1);
  const int64_t kc_bs = kcache.stride(0), kc_hs = kcache.stride(1), vc_bs = vcache.stride(0), vc_hs = vcache.stride(1);
  const int64_t ks_bs = kscale.stride(0), ks_hs = kscale.stride(1), vs_bs = vscale.stride(0), vs_hs = vscale.stride(1);
  TORCH_CHECK(slot_mapping.scalar_type() == at::kLong);
  const int64_t T = std::min<int64_t>(key.size(0), slot_mapping.size(0));
  const int KVH = (int)key.size(1);
  TORCH_CHECK(kcache.size(1) == KVH && kcache.size(2) == BS * HD);
  const int64_t* sm = slot_mapping.data_ptr<int64_t>();
  const c10::BFloat16* kp = key.data_ptr<c10::BFloat16>();
  const c10::BFloat16* vp = value.data_ptr<c10::BFloat16>();
  const int64_t k_ts = key.stride(0), k_hs = key.stride(1), v_ts = value.stride(0), v_hs = value.stride(1);
  int8_t* kc = kcache.data_ptr<int8_t>();
  int8_t* vc = vcache.data_ptr<int8_t>();
  float* ksc = kscale.data_ptr<float>();
  float* vsc = vscale.data_ptr<float>();
  const int64_t nblk = kcache.size(0);
#pragma omp parallel for schedule(static) collapse(2)
  for (int64_t i = 0; i < T; i++)
    for (int h = 0; h < KVH; h++) {
      const int64_t slot = sm[i];
      if (slot < 0) continue;
      const int64_t blk = slot / BS;
      const int t = (int)(slot % BS);
      if (blk >= nblk) continue;
      for (int which = 0; which < 2; which++) {
        const c10::BFloat16* src = which == 0 ? kp + i * k_ts + h * k_hs : vp + i * v_ts + h * v_hs;
        __m512 x[8];
        __m512 amax = _mm512_setzero_ps();
        for (int v = 0; v < 8; v++) {
          const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + v * 16));
          x[v] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
          amax = _mm512_max_ps(amax, _mm512_abs_ps(x[v]));
        }
        const float am = _mm512_reduce_max_ps(amax);
        const float s = std::max(am, 1e-12f) / 127.f;
        const __m512 vi = _mm512_set1_ps(1.f / s);
        alignas(64) int8_t qv[HD];
        for (int v = 0; v < 8; v++)
          _mm_store_si128(reinterpret_cast<__m128i*>(qv + v * 16),
                          _mm512_cvtsepi32_epi8(_mm512_cvt_roundps_epi32(_mm512_mul_ps(x[v], vi),
                                                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
        if (which == 0) {   // K: (tg, dc, dq, ti, dd)
          ksc[blk * ks_bs + h * ks_hs + t] = s;
          int8_t* dst = kc + blk * kc_bs + h * kc_hs + (t / 16) * 2048 + (t % 16) * 4;
          for (int d = 0; d < HD; d += 4) {
            int8_t* o = dst + (d / 64) * 1024 + ((d % 64) / 4) * 64;
            std::memcpy(o, qv + d, 4);
          }
        } else {            // V: (kh, dg, kq, d, k)
          vsc[blk * vs_bs + h * vs_hs + t] = s;
          int8_t* dst = vc + blk * vc_bs + h * vc_hs + (t / 64) * 8192 + ((t % 64) / 4) * 64 + (t % 4);
          for (int d = 0; d < HD; d++) dst[(d / 16) * 1024 + (d % 16) * 4] = qv[d];
        }
      }
    }
}

// The listed blocks of the INT8 cache -> a bf16 cache in vLLM 0.32's "amx" layout ([n, KVH, 256 x 128]:
// K then V per (block, head)), x = x_hat * scale. vLLM's K has 8 token groups, each [64 dim pairs][16 tokens][2], and
// its V has 8 dim groups, each [64 token pairs][16 dims][2]. The tests use it to read the INT8 cache back.
void dequant_blocks(torch::Tensor kcache, torch::Tensor vcache, torch::Tensor kscale, torch::Tensor vscale,
                    torch::Tensor blocks, torch::Tensor out) {
  TORCH_CHECK(blocks.scalar_type() == at::kLong && out.scalar_type() == at::kBFloat16 && out.is_contiguous());
  const int64_t n = blocks.size(0);
  const int KVH = (int)kcache.size(1);
  TORCH_CHECK(out.size(0) == n && out.size(1) == KVH && out.size(2) == 2 * BS * HD);
  const int64_t k_bs = kcache.stride(0), k_hs = kcache.stride(1), v_bs = vcache.stride(0), v_hs = vcache.stride(1);
  const int64_t ks_bs = kscale.stride(0), ks_hs = kscale.stride(1), vs_bs = vscale.stride(0), vs_hs = vscale.stride(1);
  const int64_t* bl = blocks.data_ptr<int64_t>();
  const int8_t* kc = kcache.data_ptr<int8_t>();
  const int8_t* vc = vcache.data_ptr<int8_t>();
  const float* ksc = kscale.data_ptr<float>();
  const float* vsc = vscale.data_ptr<float>();
  c10::BFloat16* o = out.data_ptr<c10::BFloat16>();
#pragma omp parallel for schedule(static) collapse(2)
  for (int64_t i = 0; i < n; i++)
    for (int h = 0; h < KVH; h++) {
      const int64_t b = bl[i];
      const int8_t* K = kc + b * k_bs + h * k_hs;
      const int8_t* V = vc + b * v_bs + h * v_hs;
      const float* sk = ksc + b * ks_bs + h * ks_hs;
      const float* sv = vsc + b * vs_bs + h * vs_hs;
      c10::BFloat16* ok = o + (i * KVH + h) * (int64_t)(2 * BS * HD);
      c10::BFloat16* ov = ok + BS * HD;
      for (int t = 0; t < BS; t++) {
        const float a = sk[t], c = sv[t];
        for (int d = 0; d < HD; d++) {
          const int8_t qk = K[(t / 16) * 2048 + (d / 64) * 1024 + ((d % 64) / 4) * 64 + (t % 16) * 4 + d % 4];
          ok[(t / 16) * 2048 + (d / 2) * 32 + (t % 16) * 2 + d % 2] = c10::BFloat16((float)qk * a);
          const int8_t qv = V[(t / 64) * 8192 + (d / 16) * 1024 + ((t % 64) / 4) * 64 + (d % 16) * 4 + t % 4];
          ov[(d / 16) * 2048 + (t / 2) * 32 + (d % 16) * 2 + t % 2] = c10::BFloat16((float)qv * c);
        }
      }
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.def("dequant_blocks", &dequant_blocks, "INT8 cache blocks -> bf16 in vLLM's amx layout");
  mod.def("decode_i8", &decode_i8, "AMX-INT8 decode attention over an int8 KV cache with per-(token, head) scales");
  mod.def("write_i8", &write_i8, "K, V of new tokens -> int8 + per-(token, head) scales in decode_i8's layouts");
}
