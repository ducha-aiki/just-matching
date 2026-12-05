// Metal backend kernels for the operations of core/ops.h. Tensors are token-major: element (token, channel)
// is at token * stride + offset + channel (contiguous tensors have offset = 0, stride = c).
//
// The source is compiled at run time (newLibraryWithSource), so building needs no Metal toolchain.
//
// Precision: `real` is the storage type of tensors and weights: float, or half when compiled with JMT_FP16.
// Values are converted to float when read for reductions/activations, and accumulation is float32.
//
// With JMT_MPP (Metal 4, macOS 26) the matrix products and attention are built on Metal Performance
// Primitives instead: matmul2d runs a product cooperatively on the threads of one or more SIMD groups, on
// whatever matrix hardware the GPU has.
#include <metal_stdlib>
#ifdef JMT_MPP
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

#ifdef JMT_FP16
typedef half real;
typedef packed_half2 real2;
typedef packed_half4 real4;
#else
typedef float real;
typedef packed_float2 real2;
typedef packed_float4 real4;
#endif

constant int kGelu = 0;
constant int kRelu = 1;
constant int kNone = 2;

// Function constants for specialized pipelines (avoid runtime branches and dead erf_approx registers).
constant bool kHasBias [[function_constant(0)]];
constant bool kHasRes [[function_constant(1)]];
constant int kAct [[function_constant(2)]];
constant bool kHasScale [[function_constant(3)]];

// erf by Abramowitz and Stegun 7.1.26: absolute error below 1.5e-7.
inline float erf_approx(float x) {
  const float a = fabs(x), t = 1.0f / (1.0f + 0.3275911f * a);
  const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
  const float y = 1.0f - poly * precise::exp(-a * a);
  return x < 0 ? -y : y;
}

inline float activate(float v, int act) {
  if (act == kGelu) return 0.5f * v * (1.0f + erf_approx(v * 0.70710678118654752440f));
  if (act == kRelu) return max(v, 0.0f);
  return v;
}

inline float4 activate4(float4 v, int act) {
  if (act == kGelu)
    return float4(activate(v.x, kGelu), activate(v.y, kGelu), activate(v.z, kGelu), activate(v.w, kGelu));
  if (act == kRelu) return max(v, float4(0.0f));
  return v;
}

// ---------------------------------------------------------------------------------------------
// Plain matrix product fallback (pre-macOS 26 or JMT_METAL_MPP=0):
// out (n, cout) = scale * x (n, cin) * W + bias.
// Weights are stored by output block: w[((o / T) * cin + i) * T + o % T], cout padded to T.
// ---------------------------------------------------------------------------------------------
template <int R, int T, typename O>
kernel void k_linear(device const real* x [[buffer(0)]], device const real4* w [[buffer(1)]],
                     device const real* bias [[buffer(2)]], constant int& has_bias [[buffer(3)]],
                     constant int& n [[buffer(4)]], constant int& cin [[buffer(5)]], constant int& cout [[buffer(6)]],
                     constant float& scale [[buffer(7)]], device O* out [[buffer(8)]],
                     uint gid [[thread_position_in_grid]]) {
  const int blocks = (cout + T - 1) / T, rblocks = (n + R - 1) / R;
  if (int(gid) >= blocks * rblocks) return;
  const int rb = int(gid) / blocks, ob = int(gid) % blocks;
  float4 acc[R][T / 4];
  uint row[R];
  for (int r = 0; r < R; ++r) {
    row[r] = uint(min(rb * R + r, n - 1)) * uint(cin / 4);
    for (int q = 0; q < T / 4; ++q) acc[r][q] = float4(0.0f);
  }
  device const real4* wp = w + size_t(ob) * size_t(cin) * (T / 4);
  device const real4* x4 = (device const real4*)x;
  for (uint i = 0, wi = 0; i < uint(cin / 4); ++i, wi += uint(T)) {
    float4 xv[R];
    for (int r = 0; r < R; ++r) xv[r] = float4(x4[row[r] + i]);
    for (int j = 0; j < 4; ++j) {
      float4 wv[T / 4];
      for (int q = 0; q < T / 4; ++q) wv[q] = float4(wp[wi + uint(j * (T / 4) + q)]);
      for (int r = 0; r < R; ++r) {
        const float4 v = float4(xv[r][j]);
        for (int q = 0; q < T / 4; ++q) acc[r][q] = fma(wv[q], v, acc[r][q]);
      }
    }
  }
  for (int r = 0; r < R; ++r) {
    const int tok = rb * R + r;
    if (tok >= n) break;
    for (int t = 0; t < T; ++t) {
      const int o = ob * T + t;
      if (o >= cout) break;
      float v = float(acc[r][t / 4][t % 4]) * scale;
      if (has_bias) v += float(bias[o]);
      out[size_t(tok) * size_t(cout) + size_t(o)] = O(v);
    }
  }
}

#define JMT_LINEAR(NAME, R, T, O)                                                                             \
  template [[host_name(NAME)]] kernel void k_linear<R, T, O>(                                                  \
      device const real*, device const real4*, device const real*, constant int&, constant int&, constant int&, \
      constant int&, constant float&, device O*, uint);
JMT_LINEAR("k_linear_r1_t8", 1, 8, real)
JMT_LINEAR("k_linear_r2_t8", 2, 8, real)
JMT_LINEAR("k_linear_r4_t8", 4, 8, real)
JMT_LINEAR("k_linear_r4_t16", 4, 16, real)
JMT_LINEAR("k_linear_r8_t8", 8, 8, real)
JMT_LINEAR("k_linear_r8_t4", 8, 4, real)
#ifdef JMT_FP16
JMT_LINEAR("k_linear_f32", 4, 8, float)
#endif

// Small-cout matrix product (cout <= 8, e.g. cout = 1 covisibility/confidence/matchability):
// One SIMD group per (row, output), 4 SIMD groups per threadgroup. Avoids wasting 63/64 columns of a GEMM tile.
kernel void k_matvec(device const real* x [[buffer(0)]], device const real* w [[buffer(1)]],
                     device const real* bias [[buffer(2)]], device const real* residual [[buffer(3)]],
                     constant int& n [[buffer(4)]], constant int& cin [[buffer(5)]], constant int& cout [[buffer(6)]],
                     constant float& scale [[buffer(7)]], device real* out [[buffer(8)]],
                     uint tg [[threadgroup_position_in_grid]], ushort sid [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
  const int idx = int(tg) * 4 + int(sid);
  if (idx >= n * cout) return;
  const int row = idx / cout, o = idx % cout;
  device const real* xr = x + size_t(row) * size_t(cin);
  device const real* wr = w + size_t(o) * size_t(cin);
  float acc = 0.0f;
  if ((cin & 3) == 0) {
    device const real4* x4 = (device const real4*)xr;
    device const real4* w4 = (device const real4*)wr;
    const int c4 = cin >> 2;
    float4 s4 = float4(0.0f);
    for (int i = int(lane); i < c4; i += 32) s4 = fma(float4(x4[i]), float4(w4[i]), s4);
    acc = (s4.x + s4.y) + (s4.z + s4.w);
  } else {
    for (int i = int(lane); i < cin; i += 32) acc = fma(float(xr[i]), float(wr[i]), acc);
  }
  acc = simd_sum(acc);
  if (lane == 0) {
    if (kHasScale) acc *= scale;
    if (kHasBias) acc += float(bias[o]);
    if (kAct != kNone) acc = activate(acc, kAct);
    if (kHasRes) acc += float(residual[idx]);
    out[idx] = real(acc);
  }
}

// (rows, cols) -> weights of k_linear with output r and input c; zeros for r >= rows.
kernel void k_as_weights(device const real* x [[buffer(0)]], constant int& rows [[buffer(1)]],
                         constant int& cols [[buffer(2)]], constant int& rpad [[buffer(3)]],
                         constant int& tile [[buffer(4)]], device real* out [[buffer(5)]],
                         uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= cols * rpad) return;
  const int t = int(gid) % tile, c = (int(gid) / tile) % cols, r = int(gid) / tile / cols * tile + t;
  out[gid] = r < rows ? x[size_t(r) * size_t(cols) + size_t(c)] : real(0);
}

// ---------------------------------------------------------------------------------------------
// Convolutions
// ---------------------------------------------------------------------------------------------

// Patches for a k x k convolution: out (oh * ow, k * k * c), ordered (ky, kx, channel); zeros outside.
kernel void k_patches(device const real* x [[buffer(0)]], constant int& h [[buffer(1)]], constant int& w [[buffer(2)]],
                      constant int& c [[buffer(3)]], constant int& k [[buffer(4)]], constant int& stride [[buffer(5)]],
                      constant int& pad [[buffer(6)]], constant int& oh [[buffer(7)]], constant int& ow [[buffer(8)]],
                      device real* out [[buffer(9)]], uint gid [[thread_position_in_grid]]) {
  const int cols = k * k * c;
  if (gid >= uint(oh * ow) * uint(cols)) return;
  const int tok = int(gid / uint(cols)), col = int(gid % uint(cols)), tap = col / c, ch = col % c;
  const int sy = (tok / ow) * stride - pad + tap / k, sx = (tok % ow) * stride - pad + tap % k;
  const bool inside = sy >= 0 && sy < h && sx >= 0 && sx < w;
  out[gid] = inside ? x[(size_t(sy) * size_t(w) + size_t(sx)) * size_t(c) + size_t(ch)] : real(0);
}

// Vectorized patches for c a multiple of 4. 3D grid: (c / 4, k * k, oh * ow), channels fastest.
kernel void k_patches_vec4(device const real4* x [[buffer(0)]], constant int& h [[buffer(1)]], constant int& w [[buffer(2)]],
                           constant int& c4 [[buffer(3)]], constant int& k [[buffer(4)]], constant int& stride [[buffer(5)]],
                           constant int& pad [[buffer(6)]], constant int& oh [[buffer(7)]], constant int& ow [[buffer(8)]],
                           device real4* out [[buffer(9)]], uint3 gid [[thread_position_in_grid]]) {
  const int q = int(gid.x), tap = int(gid.y), tok = int(gid.z);
  const int kk = k * k;
  if (q >= c4 || tap >= kk || tok >= oh * ow) return;
  const int sy = (tok / ow) * stride - pad + tap / k, sx = (tok % ow) * stride - pad + tap % k;
  const bool inside = sy >= 0 && sy < h && sx >= 0 && sx < w;
  out[(size_t(tok) * size_t(kk) + size_t(tap)) * size_t(c4) + size_t(q)] =
      inside ? x[(size_t(sy) * size_t(w) + size_t(sx)) * size_t(c4) + size_t(q)] : real4(0);
}

// Depthwise 7x7, padding 3. taps: (49, c). 3D grid: (c / 4, ceil(w / 4), h).
// Each thread computes 4 horizontal pixels x 4 channels, reusing input loads (10 vs 28) and taps (49 vs 196).
kernel void k_dwconv7(device const real4* x [[buffer(0)]], device const real4* taps [[buffer(1)]],
                      device const real4* bias [[buffer(2)]], constant int& h [[buffer(3)]], constant int& w [[buffer(4)]],
                      constant int& c [[buffer(5)]], device real4* out [[buffer(6)]],
                      uint3 gid [[thread_position_in_grid]]) {
  const int c4 = c >> 2;
  const int q = int(gid.x), x0 = int(gid.y) * 4, y = int(gid.z);
  if (q >= c4 || x0 >= w || y >= h) return;
  const float4 b = float4(bias[q]);
  float4 a0 = b, a1 = b, a2 = b, a3 = b;
  const size_t row_step = size_t(w) * size_t(c4);
  if (y >= 3 && y < h - 3 && x0 >= 3 && x0 + 3 < w - 3) {
    device const real4* xp = x + size_t((y - 3) * w + (x0 - 3)) * size_t(c4) + size_t(q);
    device const real4* tp = taps + size_t(q);
    for (int ky = 0; ky < 7; ++ky, xp += row_step) {
      float4 v0 = float4(xp[0]);
      float4 v1 = float4(xp[size_t(c4)]);
      float4 v2 = float4(xp[size_t(2) * size_t(c4)]);
      float4 v3 = float4(xp[size_t(3) * size_t(c4)]);
      float4 t = float4(*tp); tp += c4;
      a0 = fma(t, v0, a0); a1 = fma(t, v1, a1); a2 = fma(t, v2, a2); a3 = fma(t, v3, a3);
      float4 v4 = float4(xp[size_t(4) * size_t(c4)]);
      t = float4(*tp); tp += c4;
      a0 = fma(t, v1, a0); a1 = fma(t, v2, a1); a2 = fma(t, v3, a2); a3 = fma(t, v4, a3);
      float4 v5 = float4(xp[size_t(5) * size_t(c4)]);
      t = float4(*tp); tp += c4;
      a0 = fma(t, v2, a0); a1 = fma(t, v3, a1); a2 = fma(t, v4, a2); a3 = fma(t, v5, a3);
      float4 v6 = float4(xp[size_t(6) * size_t(c4)]);
      t = float4(*tp); tp += c4;
      a0 = fma(t, v3, a0); a1 = fma(t, v4, a1); a2 = fma(t, v5, a2); a3 = fma(t, v6, a3);
      float4 v7 = float4(xp[size_t(7) * size_t(c4)]);
      t = float4(*tp); tp += c4;
      a0 = fma(t, v4, a0); a1 = fma(t, v5, a1); a2 = fma(t, v6, a2); a3 = fma(t, v7, a3);
      float4 v8 = float4(xp[size_t(8) * size_t(c4)]);
      t = float4(*tp); tp += c4;
      a0 = fma(t, v5, a0); a1 = fma(t, v6, a1); a2 = fma(t, v7, a2); a3 = fma(t, v8, a3);
      float4 v9 = float4(xp[size_t(9) * size_t(c4)]);
      t = float4(*tp); tp += c4;
      a0 = fma(t, v6, a0); a1 = fma(t, v7, a1); a2 = fma(t, v8, a2); a3 = fma(t, v9, a3);
    }
    device real4* op = out + size_t(y * w + x0) * size_t(c4) + size_t(q);
    op[0] = real4(a0);
    op[size_t(c4)] = real4(a1);
    op[size_t(2) * size_t(c4)] = real4(a2);
    op[size_t(3) * size_t(c4)] = real4(a3);
  } else {
    for (int ky = 0; ky < 7; ++ky) {
      const int sy = y + ky - 3;
      if (sy < 0 || sy >= h) continue;
      for (int s = 0; s < 10; ++s) {
        const int sx = x0 - 3 + s;
        if (sx < 0 || sx >= w) continue;
        const float4 v = float4(x[size_t(sy * w + sx) * size_t(c4) + size_t(q)]);
        if (s < 7) a0 = fma(float4(taps[(ky * 7 + s) * c4 + q]), v, a0);
        if (s >= 1 && s < 8) a1 = fma(float4(taps[(ky * 7 + s - 1) * c4 + q]), v, a1);
        if (s >= 2 && s < 9) a2 = fma(float4(taps[(ky * 7 + s - 2) * c4 + q]), v, a2);
        if (s >= 3) a3 = fma(float4(taps[(ky * 7 + s - 3) * c4 + q]), v, a3);
      }
    }
    const size_t base = size_t(y * w + x0) * size_t(c4) + size_t(q);
    out[base] = real4(a0);
    if (x0 + 1 < w) out[base + size_t(c4)] = real4(a1);
    if (x0 + 2 < w) out[base + size_t(2) * size_t(c4)] = real4(a2);
    if (x0 + 3 < w) out[base + size_t(3) * size_t(c4)] = real4(a3);
  }
}

// ---------------------------------------------------------------------------------------------
// Normalization, rotary and elementwise operations (available on all Metal 2.0+ GPUs, no MPP needed)
// ---------------------------------------------------------------------------------------------

// Fallback LayerNorm over arbitrary group sizes g (supports strided inputs). Grid: n * (c / g).
kernel void k_layer_norm(device const real* x [[buffer(0)]], device const real* gain [[buffer(1)]],
                         device const real* bias [[buffer(2)]], constant int& n [[buffer(3)]], constant int& c [[buffer(4)]],
                         constant int& g [[buffer(5)]], constant int& x_off [[buffer(6)]], constant int& x_stride [[buffer(7)]],
                         constant float& eps [[buffer(8)]], device real* out [[buffer(9)]],
                         uint gid [[thread_position_in_grid]]) {
  const int gpc = c / g;
  if (int(gid) >= n * gpc) return;
  const int tok = int(gid) / gpc, sg = int(gid) % gpc;
  device const real* xr = x + size_t(tok) * size_t(x_stride) + size_t(x_off) + size_t(sg) * size_t(g);
  device real* orow = out + size_t(gid) * size_t(g);
  float mean = 0;
  for (int j = 0; j < g; ++j) mean += float(xr[j]);
  mean /= float(g);
  float var = 0;
  for (int j = 0; j < g; ++j) {
    const float d = float(xr[j]) - mean;
    var = fma(d, d, var);
  }
  const float inv = 1.0f / precise::sqrt(var / float(g) + eps);
  for (int j = 0; j < g; ++j) orow[j] = real(activate((float(xr[j]) - mean) * inv * float(gain[j]) + float(bias[j]), kAct));
}

// Vectorized LayerNorm over groups of G = 4 * NC * GL channels, coalesced real4 loads/stores, 4 SGs per TG.
// Supports strided input (x_off, x_stride multiples of 4) so sliced q/k need no copy.
template <int NC, int GL>
kernel void k_layer_norm_vec(device const real4* x [[buffer(0)]], device const real4* gain [[buffer(1)]],
                             device const real4* bias [[buffer(2)]], constant int& n [[buffer(3)]],
                             constant int& c4 [[buffer(4)]], constant int& x_off4 [[buffer(5)]],
                             constant int& x_stride4 [[buffer(6)]], constant float& eps [[buffer(7)]],
                             device real4* out [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                             ushort sid [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr int G4 = NC * GL;
  constexpr int G = G4 * 4;
  constexpr int GPS = 32 / GL;
  const int gpc = c4 / G4;
  const int groups = n * gpc;
  const int sub = int(lane) & (GL - 1);
  const int grp = (int(tg) * 4 + int(sid)) * GPS + (int(lane) / GL);
  const bool ok = grp < groups;
  const int gidx = ok ? grp : 0;
  const int tok = gidx / gpc, sg = gidx % gpc;
  device const real4* xr = x + size_t(tok) * size_t(x_stride4) + size_t(x_off4) + size_t(sg) * size_t(G4);
  float4 v[NC];
  float s = 0;
  #pragma unroll
  for (int i = 0; i < NC; ++i) {
    v[i] = float4(xr[i * GL + sub]);
    s += (v[i].x + v[i].y) + (v[i].z + v[i].w);
  }
  if constexpr (GL == 32) {
    s = simd_sum(s);
  } else {
    #pragma unroll
    for (int o = GL / 2; o > 0; o >>= 1) s += simd_shuffle_xor(s, ushort(o));
  }
  const float mean = s / float(G);
  float sq = 0;
  #pragma unroll
  for (int i = 0; i < NC; ++i) {
    v[i] -= mean;
    sq = fma(v[i].x, v[i].x, sq);
    sq = fma(v[i].y, v[i].y, sq);
    sq = fma(v[i].z, v[i].z, sq);
    sq = fma(v[i].w, v[i].w, sq);
  }
  if constexpr (GL == 32) {
    sq = simd_sum(sq);
  } else {
    #pragma unroll
    for (int o = GL / 2; o > 0; o >>= 1) sq += simd_shuffle_xor(sq, ushort(o));
  }
  const float inv = 1.0f / precise::sqrt(sq / float(G) + eps);
  if (!ok) return;
  device real4* orow = out + size_t(grp) * size_t(G4);
  #pragma unroll
  for (int i = 0; i < NC; ++i) {
    const int idx = i * GL + sub;
    float4 r = fma(v[i] * inv, float4(gain[idx]), float4(bias[idx]));
    if (kAct != kNone) r = activate4(r, kAct);
    orow[idx] = real4(r);
  }
}

#define JMT_LN_VEC(NAME, NC, GL)                                                                               \
  template [[host_name(NAME)]] kernel void k_layer_norm_vec<NC, GL>(                                           \
      device const real4*, device const real4*, device const real4*, constant int&, constant int&, constant int&, \
      constant int&, constant float&, device real4*, uint, ushort, ushort);
JMT_LN_VEC("k_ln_g64", 2, 8)
JMT_LN_VEC("k_ln_g128", 2, 16)
JMT_LN_VEC("k_ln_g256", 2, 32)
JMT_LN_VEC("k_ln_g512", 4, 32)
JMT_LN_VEC("k_ln_g1024", 8, 32)

// Generic SIMD-group vectorized LayerNorm for any g % 4 == 0 (e.g. g = 96, 192 in LighterGlue). 4 SGs per TG.
kernel void k_layer_norm_sg4(device const real4* x [[buffer(0)]], device const real4* gain [[buffer(1)]],
                             device const real4* bias [[buffer(2)]], constant int& n [[buffer(3)]],
                             constant int& c4 [[buffer(4)]], constant int& g4 [[buffer(5)]],
                             constant int& x_off4 [[buffer(6)]], constant int& x_stride4 [[buffer(7)]],
                             constant float& eps [[buffer(8)]], device real4* out [[buffer(9)]],
                             uint tg [[threadgroup_position_in_grid]], ushort sid [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
  const int gpc = c4 / g4;
  const int grp = int(tg) * 4 + int(sid);
  if (grp >= n * gpc) return;
  const int tok = grp / gpc, sg = grp % gpc;
  device const real4* xr = x + size_t(tok) * size_t(x_stride4) + size_t(x_off4) + size_t(sg) * size_t(g4);
  device real4* orow = out + size_t(grp) * size_t(g4);
  const float gf = float(g4 * 4);
  float s = 0;
  for (int idx = int(lane); idx < g4; idx += 32) {
    float4 v = float4(xr[idx]);
    s += (v.x + v.y) + (v.z + v.w);
  }
  const float mean = simd_sum(s) / gf;
  float sq = 0;
  for (int idx = int(lane); idx < g4; idx += 32) {
    float4 v = float4(xr[idx]) - mean;
    sq = fma(v.x, v.x, sq);
    sq = fma(v.y, v.y, sq);
    sq = fma(v.z, v.z, sq);
    sq = fma(v.w, v.w, sq);
  }
  const float inv = 1.0f / precise::sqrt(simd_sum(sq) / gf + eps);
  for (int idx = int(lane); idx < g4; idx += 32) {
    float4 r = fma((float4(xr[idx]) - mean) * inv, float4(gain[idx]), float4(bias[idx]));
    if (kAct != kNone) r = activate4(r, kAct);
    orow[idx] = real4(r);
  }
}

// Fused per-head LayerNorm (g = 64) + rotary encoding directly from strided qkv.
// GL = 8 lanes per head, NC = 2 real4 (8 channels = 4 rotary pairs) per lane; 4 SGs = 16 heads per TG.
kernel void k_ln_rotary_g64(device const real4* x [[buffer(0)]], device const real4* gain [[buffer(1)]],
                            device const real4* bias [[buffer(2)]], device const float2* cosv [[buffer(3)]],
                            device const float2* sinv [[buffer(4)]], constant int& n [[buffer(5)]],
                            constant int& heads [[buffer(6)]], constant int& x_off4 [[buffer(7)]],
                            constant int& x_stride4 [[buffer(8)]], constant float& eps [[buffer(9)]],
                            device real4* out [[buffer(10)]], uint tg [[threadgroup_position_in_grid]],
                            ushort sid [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr int GL = 8, NC = 2, G4 = 16, GPS = 4;
  const int groups = n * heads;
  const int sub = int(lane) & 7;
  const int grp = (int(tg) * 4 + int(sid)) * GPS + (int(lane) >> 3);
  const bool ok = grp < groups;
  const int gidx = ok ? grp : 0;
  const int tok = gidx / heads, hd = gidx % heads;
  device const real4* xr = x + size_t(tok) * size_t(x_stride4) + size_t(x_off4) + size_t(hd) * size_t(G4);
  float4 v[NC];
  float s = 0;
  #pragma unroll
  for (int i = 0; i < NC; ++i) {
    v[i] = float4(xr[i * GL + sub]);
    s += (v[i].x + v[i].y) + (v[i].z + v[i].w);
  }
  s += simd_shuffle_xor(s, 4);
  s += simd_shuffle_xor(s, 2);
  s += simd_shuffle_xor(s, 1);
  const float mean = s * (1.0f / 64.0f);
  float sq = 0;
  #pragma unroll
  for (int i = 0; i < NC; ++i) {
    v[i] -= mean;
    sq = fma(v[i].x, v[i].x, sq);
    sq = fma(v[i].y, v[i].y, sq);
    sq = fma(v[i].z, v[i].z, sq);
    sq = fma(v[i].w, v[i].w, sq);
  }
  sq += simd_shuffle_xor(sq, 4);
  sq += simd_shuffle_xor(sq, 2);
  sq += simd_shuffle_xor(sq, 1);
  const float inv = 1.0f / precise::sqrt(sq * (1.0f / 64.0f) + eps);
  if (!ok) return;
  device real4* orow = out + size_t(grp) * size_t(G4);
  // Each real4 holds 2 rotary pairs; 32 pairs per token = 16 float2 per token.
  device const float2* c2 = cosv + size_t(tok) * 16;
  device const float2* s2 = sinv + size_t(tok) * 16;
  #pragma unroll
  for (int i = 0; i < NC; ++i) {
    const int idx = i * GL + sub;
    float4 r = fma(v[i] * inv, float4(gain[idx]), float4(bias[idx]));
    const float2 cv = c2[idx], sv = s2[idx];
    orow[idx] = real4(r.x * cv.x - r.y * sv.x, r.y * cv.x + r.x * sv.x,
                      r.z * cv.y - r.w * sv.y, r.w * cv.y + r.z * sv.y);
  }
}

// Fused concat(a, layer_norm(b)) for b.c = 4 * NC * 32 (FlexGlue FFN: ca = cb = 512, NC = 4). 4 SGs per TG.
template <int NC>
kernel void k_concat_norm(device const real4* a [[buffer(0)]], device const real4* b [[buffer(1)]],
                          device const real4* gain [[buffer(2)]], device const real4* bias [[buffer(3)]],
                          constant int& n [[buffer(4)]], constant int& ca4 [[buffer(5)]],
                          constant float& eps [[buffer(6)]], device real4* out [[buffer(7)]],
                          uint tg [[threadgroup_position_in_grid]], ushort sid [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
  constexpr int CB4 = NC * 32;
  constexpr int CB = CB4 * 4;
  const int tok = int(tg) * 4 + int(sid);
  if (tok >= n) return;
  const int oc4 = ca4 + CB4;
  device const real4* ar = a + size_t(tok) * size_t(ca4);
  device const real4* br = b + size_t(tok) * size_t(CB4);
  device real4* orow = out + size_t(tok) * size_t(oc4);
  for (int i = int(lane); i < ca4; i += 32) orow[i] = ar[i];
  float4 v[NC];
  float s = 0;
  #pragma unroll
  for (int i = 0; i < NC; ++i) {
    v[i] = float4(br[i * 32 + int(lane)]);
    s += (v[i].x + v[i].y) + (v[i].z + v[i].w);
  }
  const float mean = simd_sum(s) / float(CB);
  float sq = 0;
  #pragma unroll
  for (int i = 0; i < NC; ++i) {
    v[i] -= mean;
    sq = fma(v[i].x, v[i].x, sq);
    sq = fma(v[i].y, v[i].y, sq);
    sq = fma(v[i].z, v[i].z, sq);
    sq = fma(v[i].w, v[i].w, sq);
  }
  const float inv = 1.0f / precise::sqrt(simd_sum(sq) / float(CB) + eps);
  device real4* ob = orow + ca4;
  #pragma unroll
  for (int i = 0; i < NC; ++i) {
    const int idx = i * 32 + int(lane);
    ob[idx] = real4(fma(v[i] * inv, float4(gain[idx]), float4(bias[idx])));
  }
}
template [[host_name("k_concat_norm_256")]] kernel void k_concat_norm<2>(
    device const real4*, device const real4*, device const real4*, device const real4*, constant int&, constant int&,
    constant float&, device real4*, uint, ushort, ushort);
template [[host_name("k_concat_norm_512")]] kernel void k_concat_norm<4>(
    device const real4*, device const real4*, device const real4*, device const real4*, constant int&, constant int&,
    constant float&, device real4*, uint, ushort, ushort);

kernel void k_unary(device const real* x [[buffer(0)]], constant int& count [[buffer(1)]], constant int& op [[buffer(2)]],
                    device real* out [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= count) return;
  out[gid] = real(activate(float(x[gid]), op));
}

kernel void k_unary_vec4(device const real4* x [[buffer(0)]], constant int& count4 [[buffer(1)]], constant int& op [[buffer(2)]],
                         device real4* out [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= count4) return;
  out[gid] = real4(activate4(float4(x[gid]), op));
}

kernel void k_add(device const real* a [[buffer(0)]], device const real* b [[buffer(1)]], constant int& count [[buffer(2)]],
                  device real* out [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= count) return;
  out[gid] = real(float(a[gid]) + float(b[gid]));
}

kernel void k_add_vec4(device const real4* a [[buffer(0)]], device const real4* b [[buffer(1)]], constant int& count4 [[buffer(2)]],
                       device real4* out [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= count4) return;
  out[gid] = real4(float4(a[gid]) + float4(b[gid]));
}

// Single-pass vectorized concat(a, b) for ca and cb multiples of 4. 2D grid: ((ca + cb) / 4, n).
kernel void k_concat_vec4(device const real4* a [[buffer(0)]], device const real4* b [[buffer(1)]],
                          constant int& n [[buffer(2)]], constant int& ca4 [[buffer(3)]], constant int& cb4 [[buffer(4)]],
                          device real4* out [[buffer(5)]], uint2 gid [[thread_position_in_grid]]) {
  const int oc4 = ca4 + cb4;
  const int q = int(gid.x), tok = int(gid.y);
  if (q >= oc4 || tok >= n) return;
  out[size_t(tok) * size_t(oc4) + size_t(q)] =
      q < ca4 ? a[size_t(tok) * size_t(ca4) + size_t(q)] : b[size_t(tok) * size_t(cb4) + size_t(q - ca4)];
}

// Copies channels [first, first + count) of x (c channels) to channels [at, at + count) of out (oc channels).
kernel void k_copy_channels(device const real* x [[buffer(0)]], constant int& n [[buffer(1)]], constant int& c [[buffer(2)]],
                            constant int& first [[buffer(3)]], constant int& count [[buffer(4)]],
                            constant int& at [[buffer(5)]], constant int& oc [[buffer(6)]], device real* out [[buffer(7)]],
                            uint gid [[thread_position_in_grid]]) {
  if (gid >= uint(n) * uint(count)) return;
  const size_t tok = gid / uint(count), j = gid % uint(count);
  out[tok * size_t(oc) + size_t(at) + j] = x[tok * size_t(c) + size_t(first) + j];
}

// (h, w, c) -> (h / 2, w / 2, 4c); output channel = c * 4 + dy * 2 + dx. Grid: output elements.
kernel void k_pixel_unshuffle2(device const real* x [[buffer(0)]], constant int& h [[buffer(1)]],
                               constant int& w [[buffer(2)]], constant int& c [[buffer(3)]], device real* out [[buffer(4)]],
                               uint gid [[thread_position_in_grid]]) {
  const int oc = 4 * c, ow = w / 2;
  if (gid >= uint(h / 2) * uint(ow) * uint(oc)) return;
  const int tok = int(gid / uint(oc)), j = int(gid % uint(oc)), ch = j / 4, dy = (j % 4) / 2, dx = j % 2;
  const int sy = 2 * (tok / ow) + dy, sx = 2 * (tok % ow) + dx;
  out[gid] = x[(size_t(sy) * size_t(w) + size_t(sx)) * size_t(c) + size_t(ch)];
}

// Vectorized (h, w, c) -> (h / 2, w / 2, 4c) for c a multiple of 4. 3D grid: (c / 4, w / 2, h / 2).
kernel void k_pixel_unshuffle2_vec4(device const real4* x [[buffer(0)]], constant int& h [[buffer(1)]],
                                    constant int& w [[buffer(2)]], constant int& c4 [[buffer(3)]],
                                    device real4* out [[buffer(4)]], uint3 gid [[thread_position_in_grid]]) {
  const int q = int(gid.x), xo = int(gid.y), y = int(gid.z);
  const int oh = h >> 1, ow = w >> 1;
  if (q >= c4 || xo >= ow || y >= oh) return;
  const real4 a = x[(size_t(2 * y) * size_t(w) + size_t(2 * xo)) * size_t(c4) + size_t(q)];
  const real4 b = x[(size_t(2 * y) * size_t(w) + size_t(2 * xo + 1)) * size_t(c4) + size_t(q)];
  const real4 c = x[(size_t(2 * y + 1) * size_t(w) + size_t(2 * xo)) * size_t(c4) + size_t(q)];
  const real4 d = x[(size_t(2 * y + 1) * size_t(w) + size_t(2 * xo + 1)) * size_t(c4) + size_t(q)];
  device real4* o = out + (size_t(y) * size_t(ow) + size_t(xo)) * size_t(c4) * 4 + size_t(q) * 4;
  o[0] = real4(a[0], b[0], c[0], d[0]);
  o[1] = real4(a[1], b[1], c[1], d[1]);
  o[2] = real4(a[2], b[2], c[2], d[2]);
  o[3] = real4(a[3], b[3], c[3], d[3]);
}

inline void resize_source(int i, int out, int in, thread int& i0, thread int& i1, thread float& t) {
  float s = (float(i) + 0.5f) * (float(in) / float(out)) - 0.5f;
  s = max(s, 0.0f);
  i0 = min(int(s), in - 1);
  i1 = min(i0 + 1, in - 1);
  t = s - float(i0);
}

// Bilinear resize (align_corners = false). Grid: oh * ow * c.
kernel void k_resize(device const real* x [[buffer(0)]], constant int& h [[buffer(1)]], constant int& w [[buffer(2)]],
                     constant int& c [[buffer(3)]], constant int& oh [[buffer(4)]], constant int& ow [[buffer(5)]],
                     device real* out [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= uint(oh * ow) * uint(c)) return;
  const int tok = int(gid / uint(c)), ch = int(gid % uint(c));
  int y0, y1, x0, x1;
  float ty, tx;
  resize_source(tok / ow, oh, h, y0, y1, ty);
  resize_source(tok % ow, ow, w, x0, x1, tx);
  const float p00 = float(x[size_t(y0 * w + x0) * size_t(c) + ch]), p01 = float(x[size_t(y0 * w + x1) * size_t(c) + ch]);
  const float p10 = float(x[size_t(y1 * w + x0) * size_t(c) + ch]), p11 = float(x[size_t(y1 * w + x1) * size_t(c) + ch]);
  out[gid] = real((p00 * (1 - tx) + p01 * tx) * (1 - ty) + (p10 * (1 - tx) + p11 * tx) * ty);
}

// Vectorized bilinear resize for c a multiple of 4. 3D grid: (c / 4, ow, oh).
kernel void k_resize_vec4(device const real4* x [[buffer(0)]], constant int& h [[buffer(1)]], constant int& w [[buffer(2)]],
                          constant int& c4 [[buffer(3)]], constant int& oh [[buffer(4)]], constant int& ow [[buffer(5)]],
                          device real4* out [[buffer(6)]], uint3 gid [[thread_position_in_grid]]) {
  const int q = int(gid.x), xo = int(gid.y), y = int(gid.z);
  if (q >= c4 || xo >= ow || y >= oh) return;
  int y0, y1, x0, x1;
  float ty, tx;
  resize_source(y, oh, h, y0, y1, ty);
  resize_source(xo, ow, w, x0, x1, tx);
  const float4 p00 = float4(x[size_t(y0 * w + x0) * size_t(c4) + size_t(q)]);
  const float4 p01 = float4(x[size_t(y0 * w + x1) * size_t(c4) + size_t(q)]);
  const float4 p10 = float4(x[size_t(y1 * w + x0) * size_t(c4) + size_t(q)]);
  const float4 p11 = float4(x[size_t(y1 * w + x1) * size_t(c4) + size_t(q)]);
  out[size_t(y * ow + xo) * size_t(c4) + size_t(q)] =
      real4((p00 * (1.0f - tx) + p01 * tx) * (1.0f - ty) + (p10 * (1.0f - tx) + p11 * tx) * ty);
}

// Per token: x / max(|x|, 1e-12). Fallback for arbitrary c.
kernel void k_l2_normalize(device const real* x [[buffer(0)]], constant int& n [[buffer(1)]], constant int& c [[buffer(2)]],
                           device real* out [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= n) return;
  const size_t base = size_t(gid) * size_t(c);
  float sq = 0;
  for (int j = 0; j < c; ++j) {
    const float v = float(x[base + j]);
    sq = fma(v, v, sq);
  }
  const float inv = 1.0f / max(precise::sqrt(sq), 1e-12f);
  for (int j = 0; j < c; ++j) out[base + j] = real(float(x[base + j]) * inv);
}

// Coalesced SIMD-group L2 normalize for c = 64 (8 lanes per token, 16 tokens per 4-SG TG).
kernel void k_l2_norm_64(device const real4* x [[buffer(0)]], constant int& n [[buffer(1)]], device real4* out [[buffer(2)]],
                         uint tg [[threadgroup_position_in_grid]], ushort sid [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
  const int sub = int(lane) & 7;
  const int tok = (int(tg) * 4 + int(sid)) * 4 + (int(lane) >> 3);
  const bool ok = tok < n;
  device const real4* xr = x + size_t(ok ? tok : 0) * 16;
  float4 v0 = float4(xr[sub]), v1 = float4(xr[8 + sub]);
  float sq = dot(v0, v0) + dot(v1, v1);
  sq += simd_shuffle_xor(sq, 4);
  sq += simd_shuffle_xor(sq, 2);
  sq += simd_shuffle_xor(sq, 1);
  if (!ok) return;
  const float inv = 1.0f / max(precise::sqrt(sq), 1e-12f);
  device real4* orow = out + size_t(tok) * 16;
  orow[sub] = real4(v0 * inv);
  orow[8 + sub] = real4(v1 * inv);
}

// Rotary encoding. cosv, sinv: (n, pairs) float. 3D grid: (pairs, heads, n). Supports strided x.
kernel void k_rotary(device const real* x [[buffer(0)]], device const float* cosv [[buffer(1)]],
                     device const float* sinv [[buffer(2)]], constant int& n [[buffer(3)]], constant int& heads [[buffer(4)]],
                     constant int& pairs [[buffer(5)]], constant int& x_off [[buffer(6)]], constant int& x_stride [[buffer(7)]],
                     device real* out [[buffer(8)]], uint3 gid [[thread_position_in_grid]]) {
  const int j = int(gid.x), hd = int(gid.y), tok = int(gid.z);
  if (j >= pairs || hd >= heads || tok >= n) return;
  const float c = cosv[size_t(tok) * size_t(pairs) + size_t(j)];
  const float s = sinv[size_t(tok) * size_t(pairs) + size_t(j)];
  const size_t in_idx = size_t(tok) * size_t(x_stride) + size_t(x_off) + (size_t(hd) * size_t(pairs) + size_t(j)) * 2;
  const size_t out_idx = (size_t(tok) * size_t(heads) + size_t(hd)) * size_t(pairs) * 2 + size_t(j) * 2;
  const float2 ab = float2(*(device const real2*)(x + in_idx));
  *(device real2*)(out + out_idx) = real2(ab.x * c - ab.y * s, ab.y * c + ab.x * s);
}

// Rotary encoding with tables in the storage type (LightGlue). 3D grid: (pairs, heads, n). Supports strided x.
kernel void k_rotary_t(device const real* x [[buffer(0)]], device const real* cosv [[buffer(1)]],
                       device const real* sinv [[buffer(2)]], constant int& n [[buffer(3)]], constant int& heads [[buffer(4)]],
                       constant int& pairs [[buffer(5)]], constant int& x_off [[buffer(6)]], constant int& x_stride [[buffer(7)]],
                       device real* out [[buffer(8)]], uint3 gid [[thread_position_in_grid]]) {
  const int j = int(gid.x), hd = int(gid.y), tok = int(gid.z);
  if (j >= pairs || hd >= heads || tok >= n) return;
  const float c = float(cosv[size_t(tok) * size_t(pairs) + size_t(j)]);
  const float s = float(sinv[size_t(tok) * size_t(pairs) + size_t(j)]);
  const size_t in_idx = size_t(tok) * size_t(x_stride) + size_t(x_off) + (size_t(hd) * size_t(pairs) + size_t(j)) * 2;
  const size_t out_idx = (size_t(tok) * size_t(heads) + size_t(hd)) * size_t(pairs) * 2 + size_t(j) * 2;
  const float2 ab = float2(*(device const real2*)(x + in_idx));
  *(device real2*)(out + out_idx) = real2(ab.x * c - ab.y * s, ab.y * c + ab.x * s);
}

// Vectorized rotary encoding (2 pairs = 4 channels per thread) when pairs % 2 == 0 and x_off/x_stride % 4 == 0.
// 3D grid: (pairs / 2, heads, n).
kernel void k_rotary_vec4(device const real4* x [[buffer(0)]], device const float2* cosv [[buffer(1)]],
                          device const float2* sinv [[buffer(2)]], constant int& n [[buffer(3)]],
                          constant int& heads [[buffer(4)]], constant int& pairs2 [[buffer(5)]],
                          constant int& x_off4 [[buffer(6)]], constant int& x_stride4 [[buffer(7)]],
                          device real4* out [[buffer(8)]], uint3 gid [[thread_position_in_grid]]) {
  const int j = int(gid.x), hd = int(gid.y), tok = int(gid.z);
  if (j >= pairs2 || hd >= heads || tok >= n) return;
  const float2 c = cosv[size_t(tok) * size_t(pairs2) + size_t(j)];
  const float2 s = sinv[size_t(tok) * size_t(pairs2) + size_t(j)];
  const float4 v = float4(x[size_t(tok) * size_t(x_stride4) + size_t(x_off4) + size_t(hd) * size_t(pairs2) + size_t(j)]);
  out[(size_t(tok) * size_t(heads) + size_t(hd)) * size_t(pairs2) + size_t(j)] =
      real4(v.x * c.x - v.y * s.x, v.y * c.x + v.x * s.x, v.z * c.y - v.w * s.y, v.w * c.y + v.z * s.y);
}

// Vectorized rotary encoding with tables in the storage type (LightGlue). 3D grid: (pairs / 2, heads, n).
kernel void k_rotary_t_vec4(device const real4* x [[buffer(0)]], device const real2* cosv [[buffer(1)]],
                            device const real2* sinv [[buffer(2)]], constant int& n [[buffer(3)]],
                            constant int& heads [[buffer(4)]], constant int& pairs2 [[buffer(5)]],
                            constant int& x_off4 [[buffer(6)]], constant int& x_stride4 [[buffer(7)]],
                            device real4* out [[buffer(8)]], uint3 gid [[thread_position_in_grid]]) {
  const int j = int(gid.x), hd = int(gid.y), tok = int(gid.z);
  if (j >= pairs2 || hd >= heads || tok >= n) return;
  const float2 c = float2(cosv[size_t(tok) * size_t(pairs2) + size_t(j)]);
  const float2 s = float2(sinv[size_t(tok) * size_t(pairs2) + size_t(j)]);
  const float4 v = float4(x[size_t(tok) * size_t(x_stride4) + size_t(x_off4) + size_t(hd) * size_t(pairs2) + size_t(j)]);
  out[(size_t(tok) * size_t(heads) + size_t(hd)) * size_t(pairs2) + size_t(j)] =
      real4(v.x * c.x - v.y * s.x, v.y * c.x + v.x * s.x, v.z * c.y - v.w * s.y, v.w * c.y + v.z * s.y);
}

// out[r] = x[rows[r]], whole rows of c values.
kernel void k_gather_rows(device const real* x [[buffer(0)]], device const int* rows [[buffer(1)]], constant int& c [[buffer(2)]],
                          constant int& count [[buffer(3)]], device real* out [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= uint(count) * uint(c)) return;
  const uint r = gid / uint(c), ch = gid % uint(c);
  out[gid] = x[size_t(rows[r]) * size_t(c) + ch];
}

// Vectorized gather_rows for c a multiple of 4. 2D grid: (c / 4, count).
kernel void k_gather_rows_vec4(device const real4* x [[buffer(0)]], device const int* rows [[buffer(1)]],
                               constant int& c4 [[buffer(2)]], constant int& count [[buffer(3)]],
                               device real4* out [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const int q = int(gid.x), r = int(gid.y);
  if (q >= c4 || r >= count) return;
  out[size_t(r) * size_t(c4) + size_t(q)] = x[size_t(rows[r]) * size_t(c4) + size_t(q)];
}

// ---------------------------------------------------------------------------------------------
// LightGlue's match assignment (core/ops.h) on s (M, N) float:
//   score(i, j) = ((s_ij - row_lse_i) + (s_ij - col_lse_j)) + (ls0_i + ls1_j)
// where ls0_i = log_sigmoid(za_i) and ls1_j = log_sigmoid(zb_j) are precomputed in the LSE passes.
// Column passes use 8 SIMD groups x 32 columns per threadgroup so the GPU stays saturated.
// ---------------------------------------------------------------------------------------------
inline float log_sigmoid(float z) { return min(z, 0.0f) - precise::log(1.0f + precise::exp(-fabs(z))); }

// 4 SIMD groups per TG (4 rows per TG). Also precomputes ls0[r] = log_sigmoid(za[r]).
kernel void k_lse_rows(device const float* s [[buffer(0)]], device const real* za [[buffer(1)]],
                       constant int& M [[buffer(2)]], constant int& N [[buffer(3)]], device float* lse [[buffer(4)]],
                       device float* ls0 [[buffer(5)]], uint tg [[threadgroup_position_in_grid]],
                       ushort sid [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const int r = int(tg) * 4 + int(sid);
  if (r >= M) return;
  device const float* row = s + size_t(r) * size_t(N);
  float top = -INFINITY;
  for (int j = int(lane); j < N; j += 32) top = max(top, row[j]);
  top = simd_max(top);
  float sum = 0;
  for (int j = int(lane); j < N; j += 32) sum += precise::exp(row[j] - top);
  sum = simd_sum(sum);
  if (lane == 0) {
    lse[r] = top + precise::log(sum);
    ls0[r] = log_sigmoid(float(za[r]));
  }
}

// Tiled column LSE: ceil(N / 32) threadgroups of 256 threads (8 SGs x 32 columns). Also precomputes ls1[col].
kernel void k_lse_cols(device const float* s [[buffer(0)]], device const real* zb [[buffer(1)]],
                       constant int& M [[buffer(2)]], constant int& N [[buffer(3)]], device float* lse [[buffer(4)]],
                       device float* ls1 [[buffer(5)]], uint tg [[threadgroup_position_in_grid]],
                       ushort sid [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float smax[8][32];
  threadgroup float ssum[8][32];
  const int col = int(tg) * 32 + int(lane);
  float top = -INFINITY;
  if (col < N) {
    for (int i = int(sid); i < M; i += 8) top = max(top, s[size_t(i) * size_t(N) + size_t(col)]);
  }
  smax[sid][lane] = top;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  top = max(max(max(smax[0][lane], smax[1][lane]), max(smax[2][lane], smax[3][lane])),
            max(max(smax[4][lane], smax[5][lane]), max(smax[6][lane], smax[7][lane])));
  float sum = 0.0f;
  if (col < N) {
    for (int i = int(sid); i < M; i += 8) sum += precise::exp(s[size_t(i) * size_t(N) + size_t(col)] - top);
  }
  ssum[sid][lane] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sid == 0 && col < N) {
    const float tot = (ssum[0][lane] + ssum[1][lane]) + (ssum[2][lane] + ssum[3][lane]) +
                      (ssum[4][lane] + ssum[5][lane]) + (ssum[6][lane] + ssum[7][lane]);
    lse[col] = top + precise::log(tot);
    ls1[col] = log_sigmoid(float(zb[col]));
  }
}

// Best column of every row. 4 SIMD groups per TG. Uses precomputed ls0/ls1.
kernel void k_best_rows(device const float* s [[buffer(0)]], constant int& M [[buffer(1)]], constant int& N [[buffer(2)]],
                        device const float* row_lse [[buffer(3)]], device const float* col_lse [[buffer(4)]],
                        device const float* ls0 [[buffer(5)]], device const float* ls1 [[buffer(6)]],
                        device float* best [[buffer(7)]], device float* value [[buffer(8)]],
                        uint tg [[threadgroup_position_in_grid]], ushort sid [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
  const int r = int(tg) * 4 + int(sid);
  if (r >= M) return;
  device const float* row = s + size_t(r) * size_t(N);
  const float lr = row_lse[r], l0 = ls0[r];
  float top = -INFINITY;
  int at = N;
  for (int j = int(lane); j < N; j += 32) {
    const float v = ((row[j] - lr) + (row[j] - col_lse[j])) + (l0 + ls1[j]);
    if (v > top) top = v, at = j;
  }
  const float m = simd_max(top);
  const int arg = simd_min(top == m ? at : N);
  if (lane == 0) best[r] = float(arg), value[r] = m;
}

// Tiled best row of every column: ceil(N / 32) threadgroups of 256 threads (8 SGs x 32 columns). Ties -> lower index.
kernel void k_best_cols(device const float* s [[buffer(0)]], constant int& M [[buffer(1)]], constant int& N [[buffer(2)]],
                        device const float* row_lse [[buffer(3)]], device const float* col_lse [[buffer(4)]],
                        device const float* ls0 [[buffer(5)]], device const float* ls1 [[buffer(6)]],
                        device float* best [[buffer(7)]], device float* value [[buffer(8)]],
                        uint tg [[threadgroup_position_in_grid]], ushort sid [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float sval[8][32];
  threadgroup int sarg[8][32];
  const int col = int(tg) * 32 + int(lane);
  float top = -INFINITY;
  int at = M;
  if (col < N) {
    const float lc = col_lse[col], l1 = ls1[col];
    for (int i = int(sid); i < M; i += 8) {
      const float sij = s[size_t(i) * size_t(N) + size_t(col)];
      const float v = ((sij - row_lse[i]) + (sij - lc)) + (ls0[i] + l1);
      if (v > top) top = v, at = i;
    }
  }
  sval[sid][lane] = top;
  sarg[sid][lane] = at;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sid == 0 && col < N) {
    float bv = sval[0][lane];
    int ba = sarg[0][lane];
    #pragma unroll
    for (int k = 1; k < 8; ++k) {
      const float v = sval[k][lane];
      const int a = sarg[k][lane];
      if (v > bv || (v == bv && a < ba)) bv = v, ba = a;
    }
    best[col] = float(ba);
    value[col] = bv;
  }
}

// Bilinear samples at points in [-1, 1], border clamped. Grid: n * c.
kernel void k_sample(device const real* x [[buffer(0)]], device const float* pts [[buffer(1)]], constant int& h [[buffer(2)]],
                     constant int& w [[buffer(3)]], constant int& c [[buffer(4)]], constant int& n [[buffer(5)]],
                     device real* out [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= uint(n) * uint(c)) return;
  const int i = int(gid / uint(c)), ch = int(gid % uint(c));
  float fx = (pts[2 * i] + 1.0f) * 0.5f * float(w) - 0.5f, fy = (pts[2 * i + 1] + 1.0f) * 0.5f * float(h) - 0.5f;
  fx = clamp(fx, 0.0f, float(w - 1)), fy = clamp(fy, 0.0f, float(h - 1));
  const int x0 = int(fx), y0 = int(fy), x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
  const float tx = fx - float(x0), ty = fy - float(y0);
  const float p00 = float(x[size_t(y0 * w + x0) * size_t(c) + ch]), p01 = float(x[size_t(y0 * w + x1) * size_t(c) + ch]);
  const float p10 = float(x[size_t(y1 * w + x0) * size_t(c) + ch]), p11 = float(x[size_t(y1 * w + x1) * size_t(c) + ch]);
  out[gid] = real(p00 * (1 - tx) * (1 - ty) + p01 * tx * (1 - ty) + p10 * (1 - tx) * ty + p11 * tx * ty);
}

// Vectorized bilinear samples for c a multiple of 4. 2D grid: (c / 4, n).
kernel void k_sample_vec4(device const real4* x [[buffer(0)]], device const float2* pts [[buffer(1)]],
                          constant int& h [[buffer(2)]], constant int& w [[buffer(3)]], constant int& c4 [[buffer(4)]],
                          constant int& n [[buffer(5)]], device real4* out [[buffer(6)]],
                          uint2 gid [[thread_position_in_grid]]) {
  const int q = int(gid.x), i = int(gid.y);
  if (q >= c4 || i >= n) return;
  const float2 pt = pts[i];
  float fx = clamp((pt.x + 1.0f) * 0.5f * float(w) - 0.5f, 0.0f, float(w - 1));
  float fy = clamp((pt.y + 1.0f) * 0.5f * float(h) - 0.5f, 0.0f, float(h - 1));
  const int x0 = int(fx), y0 = int(fy), x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
  const float tx = fx - float(x0), ty = fy - float(y0);
  const float4 p00 = float4(x[size_t(y0 * w + x0) * size_t(c4) + size_t(q)]);
  const float4 p01 = float4(x[size_t(y0 * w + x1) * size_t(c4) + size_t(q)]);
  const float4 p10 = float4(x[size_t(y1 * w + x0) * size_t(c4) + size_t(q)]);
  const float4 p11 = float4(x[size_t(y1 * w + x1) * size_t(c4) + size_t(q)]);
  out[size_t(i) * size_t(c4) + size_t(q)] =
      real4(p00 * (1.0f - tx) * (1.0f - ty) + p01 * tx * (1.0f - ty) + p10 * (1.0f - tx) * ty + p11 * tx * ty);
}

// ---------------------------------------------------------------------------------------------
// Match read-out on the device (3-pass 256-bin histogram + threadgroup Newton, 4 SIMD groups/TG).
// Coalesced reads (lane, lane + 32, ...), only 4 global passes instead of up to 72.
// Works on all Metal 2.0+ GPUs (no MPP dependency).
// ---------------------------------------------------------------------------------------------
inline int readout_key(float y) {
  float f = (y + 1.0f) * 256.0f;
  const int b0 = min(255, int(f));
  f = (f - float(b0)) * 256.0f;
  const int b1 = min(255, int(f));
  f = (f - float(b1)) * 256.0f;
  const int b2 = min(255, int(f));
  return (b0 << 16) | (b1 << 8) | b2;
}

kernel void k_readout(device const float* logits [[buffer(0)]], constant int& N [[buffer(1)]],
                      constant int& h [[buffer(2)]], constant int& w [[buffer(3)]],
                      device float* coarse [[buffer(4)]], device float* mass [[buffer(5)]],
                      uint tg [[threadgroup_position_in_grid]], ushort sid [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float lists[4][512];
  threadgroup atomic_uint hists[4][256];
  const int q = int(tg) * 4 + int(sid);
  if (q >= N) return;
  const int P = h * w;
  device const float* row = logits + size_t(q) * size_t(P);
  threadgroup float* list = lists[sid];
  threadgroup atomic_uint* hist = hists[sid];

  // Largest logit and the first cell that has it (coalesced).
  float best = -INFINITY;
  int at = P;
  for (int s = int(lane); s < P; s += 32) {
    const float v = row[s];
    if (v > best) best = v, at = s;
  }
  const float top = simd_max(best);
  const int arg = simd_min(best == top ? at : P);

  int count = 0;
  for (int s = int(lane); s < P; s += 32) count += int((row[s] - top) * 0.5f > -1.0f);
  count = simd_sum(count);

  int cell = -1, above = 0;
  if (count > 512) {
    int prefix = 0;
    for (int level = 0; level < 3; ++level) {
      const int shift = 16 - 8 * level;
      for (int b = int(lane); b < 256; b += 32) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (int s = int(lane); s < P; s += 32) {
        const float y = (row[s] - top) * 0.5f;
        if (!(y > -1.0f)) continue;
        const int k = readout_key(y);
        if ((k >> (shift + 8)) == (prefix >> (shift + 8)))
          atomic_fetch_add_explicit(&hist[(k >> shift) & 255], 1u, memory_order_relaxed);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      int part[8], total = 0;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        part[j] = int(atomic_load_explicit(&hist[8 * int(lane) + j], memory_order_relaxed));
        total += part[j];
      }
      const int total_all = simd_sum(total);
      const int excl = total_all - simd_prefix_inclusive_sum(total);  // sum of lanes > lane
      const int incl = excl + total;                                   // sum of lanes >= lane
      const int need = 512 - above;
      int bin = -1, more = 0;
      if (excl < need && incl >= need) {
        int cum = excl;
        for (int j = 7; j >= 0; --j) {
          if (cum + part[j] >= need) {
            bin = 8 * int(lane) + j;
            more = cum;
            break;
          }
          cum += part[j];
        }
      }
      const int chosen_bin = simd_max(bin);
      const int chosen_more = simd_max(bin >= 0 ? more : 0);
      prefix |= chosen_bin << shift;
      above += chosen_more;
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    cell = prefix;
  }

  // Gather the <= 512 values strictly above `cell` into threadgroup memory, and track max y in `cell`.
  int n = 0;
  float tie = -INFINITY;
  for (int s0 = 0; s0 < P; s0 += 32) {
    const int s = s0 + int(lane);
    bool take = false;
    float y = -2.0f;
    if (s < P) {
      y = (row[s] - top) * 0.5f;
      if (y > -1.0f) {
        if (cell < 0) {
          take = true;
        } else {
          const int k = readout_key(y);
          if (k > cell) take = true;
          else if (k == cell) tie = max(tie, y);
        }
      }
    }
    const int pos = n + int(simd_prefix_exclusive_sum(uint(take)));
    if (take && pos < 512) list[pos] = y;
    n += int(simd_sum(uint(take)));
  }
  tie = simd_max(tie);
  const int extra = cell < 0 ? 0 : max(0, 512 - n);
  simdgroup_barrier(mem_flags::mem_threadgroup);

  // Newton's method purely in threadgroup memory over <= 512 entries.
  float tau = -1.0f;
  for (int it = 0; it < 40; ++it) {
    float a = 0, b = 0;
    for (int i = int(lane); i < n; i += 32) {
      const float d = max(list[i] - tau, 0.0f);
      a += d;
      b = fma(d, d, b);
    }
    const float de = extra > 0 ? max(tie - tau, 0.0f) * float(extra) : 0.0f;
    a = simd_sum(a) + de;
    b = simd_sum(b) + (extra > 0 ? de * max(tie - tau, 0.0f) : 0.0f);
    const float next = tau + (b - 1.0f) / (2.0f * a);
    if (!(next > tau)) break;
    tau = next;
  }

  if (lane != 0) return;
  const int by = arg / w, bx = arg % w;
  float px = 0, py = 0, total = 0, inside = 0;
  for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx) {
      int ny = by + dy, nx = bx + dx;
      const bool in = ny >= 0 && ny < h && nx >= 0 && nx < w;
      ny = clamp(ny, 0, h - 1), nx = clamp(nx, 0, w - 1);
      float p = max((row[ny * w + nx] - top) * 0.5f - tau, 0.0f);
      p *= p;
      px += p * ((float(nx) + 0.5f) / float(w) * 2.0f - 1.0f);
      py += p * ((float(ny) + 0.5f) / float(h) * 2.0f - 1.0f);
      total += p;
      if (in) inside += p;
    }
  coarse[2 * q] = px / total;
  coarse[2 * q + 1] = py / total;
  mass[q] = inside;
}

// Network input from 8-bit pixels (no MPP dependency). Grid: oh * ow.
kernel void k_preprocess(device const uchar* img [[buffer(0)]], device const float* taps [[buffer(1)]],
                         constant int& stride [[buffer(2)]], constant int& ch [[buffer(3)]], constant int& oh [[buffer(4)]],
                         constant int& ow [[buffer(5)]], constant float3& mean [[buffer(6)]], constant float3& stdev [[buffer(7)]],
                         device real* out [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= oh * ow) return;
  device const float* ty3 = taps + 3 * (int(gid) / ow);
  device const float* tx3 = taps + 3 * (oh + int(gid) % ow);
  const int y0 = int(ty3[0]), y1 = int(ty3[1]), x0 = int(tx3[0]), x1 = int(tx3[1]);
  const float ty = ty3[2], tx = tx3[2];
  for (int c = 0; c < 3; ++c) {
    const int o = ch == 1 ? 0 : c;
    const float p00 = float(img[size_t(y0) * stride + size_t(x0 * ch + o)]) / 255.0f;
    const float p01 = float(img[size_t(y0) * stride + size_t(x1 * ch + o)]) / 255.0f;
    const float p10 = float(img[size_t(y1) * stride + size_t(x0 * ch + o)]) / 255.0f;
    const float p11 = float(img[size_t(y1) * stride + size_t(x1 * ch + o)]) / 255.0f;
    const float top = p00 * (1 - tx) + p01 * tx, bottom = p10 * (1 - tx) + p11 * tx;
    out[size_t(gid) * 3 + c] = real(((top * (1 - ty) + bottom * ty) - mean[c]) / stdev[c]);
  }
}

// ---------------------------------------------------------------------------------------------
// Plain attention fallback (pre-macOS 26 or JMT_METAL_MPP=0)
// ---------------------------------------------------------------------------------------------
#ifdef JMT_FP16
typedef half wreal;
#else
typedef float wreal;
#endif

template <int D>
kernel void k_attn_keys(device const real* k [[buffer(0)]], constant int& S [[buffer(1)]], constant int& heads [[buffer(2)]],
                        constant int& spad [[buffer(3)]], device real* kt [[buffer(4)]],
                        uint gid [[thread_position_in_grid]]) {
  if (gid >= uint(heads) * uint(D) * uint(spad)) return;
  const int s = int(gid % uint(spad)), ch = int(gid / uint(spad));
  kt[gid] = s < S ? k[size_t(s) * size_t(heads) * D + size_t(ch)] : real(0);
}
template [[host_name("k_attn_keys")]] kernel void k_attn_keys<64>(device const real*, constant int&, constant int&,
                                                                   constant int&, device real*, uint);
template [[host_name("k_attn_keys_d96")]] kernel void k_attn_keys<96>(device const real*, constant int&, constant int&,
                                                                       constant int&, device real*, uint);

constant int kReduce = 32;

template <int D>
kernel void k_attn_weights(device const real* q [[buffer(0)]], device const real4* kt [[buffer(1)]],
                           constant int& P [[buffer(2)]], constant int& S [[buffer(3)]], constant int& heads [[buffer(4)]],
                           constant int& spad [[buffer(5)]], device wreal* weights [[buffer(6)]],
                           device float* inv [[buffer(7)]], constant int& p0 [[buffer(8)]],
                           uint group [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
  threadgroup float4 part[1024];
  threadgroup float4 folded[kReduce];
  const int pblocks = (P + 3) / 4, sblocks = spad / 8, sb = int(lid);
  const int pb = int(group % uint(pblocks)), hd = int(group / uint(pblocks));
  const int folds = min(kReduce, sblocks);
  uint qrow[4];
  float4 acc[4][2];
  for (int r = 0; r < 4; ++r) {
    qrow[r] = (uint(p0 + min(pb * 4 + r, P - 1)) * uint(heads) + uint(hd)) * uint(D / 4);
    acc[r][0] = float4(0.0f), acc[r][1] = float4(0.0f);
  }
  device const real4* q4 = (device const real4*)q;
  device const real4* wp = kt + (size_t(hd) * D * size_t(spad)) / 4 + size_t(sb) * 2;
  const uint wstep = uint(spad) / 4u;
  for (uint c = 0, wi = 0; c < uint(D / 4); ++c) {
    float4 qv[4];
    for (int r = 0; r < 4; ++r) qv[r] = float4(q4[qrow[r] + c]);
    for (int j = 0; j < 4; ++j, wi += wstep) {
      const float4 w0 = float4(wp[wi]), w1 = float4(wp[wi + 1u]);
      for (int r = 0; r < 4; ++r) {
        const float4 v = float4(qv[r][j]);
        acc[r][0] = fma(w0, v, acc[r][0]);
        acc[r][1] = fma(w1, v, acc[r][1]);
      }
    }
  }
  const int4 s0 = int4(sb * 8) + int4(0, 1, 2, 3);
  const bool4 in0 = s0 < int4(S), in1 = (s0 + 4) < int4(S);
  float4 mine = float4(-INFINITY);
  const float scale = D == 64 ? 0.125f : 1.0f / precise::sqrt(float(D));
  for (int r = 0; r < 4; ++r) {
    acc[r][0] = select(float4(-INFINITY), acc[r][0] * scale, in0);
    acc[r][1] = select(float4(-INFINITY), acc[r][1] * scale, in1);
    const float4 m = max(acc[r][0], acc[r][1]);
    mine[r] = max(max(m.x, m.y), max(m.z, m.w));
  }
  part[lid] = mine;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(lid) < folds) {
    float4 m = part[lid];
    for (int j = int(lid) + folds; j < sblocks; j += folds) m = max(m, part[j]);
    folded[lid] = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float4 top = folded[0];
  for (int j = 1; j < folds; ++j) top = max(top, folded[j]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float4 sums = float4(0.0f);
  for (int r = 0; r < 4; ++r) {
    const float4 e0 = exp(acc[r][0] - top[r]), e1 = exp(acc[r][1] - top[r]);
    sums[r] = (e0.x + e0.y + e0.z + e0.w) + (e1.x + e1.y + e1.z + e1.w);
    const int p = pb * 4 + r;
    if (p >= P) continue;
    const size_t base = (size_t(hd) * size_t(P) + size_t(p)) * size_t(S) + size_t(sb) * 8;
    for (int t = 0; t < 4; ++t) {
      if (in0[t]) weights[base + size_t(t)] = wreal(e0[t]);
      if (in1[t]) weights[base + size_t(4 + t)] = wreal(e1[t]);
    }
  }
  part[lid] = sums;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(lid) < folds) {
    float4 m = part[lid];
    for (int j = int(lid) + folds; j < sblocks; j += folds) m += part[j];
    folded[lid] = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    float4 total = folded[0];
    for (int j = 1; j < folds; ++j) total += folded[j];
    for (int r = 0; r < 4; ++r)
      if (pb * 4 + r < P) inv[hd * P + pb * 4 + r] = 1.0f / total[r];
  }
}

#define JMT_ATTN_WEIGHTS(NAME, D)                                                                                  \
  template [[host_name(NAME)]] kernel void k_attn_weights<D>(device const real*, device const real4*, constant int&, \
      constant int&, constant int&, constant int&, device wreal*, device float*, constant int&, uint, uint);
JMT_ATTN_WEIGHTS("k_attn_weights", 64)
JMT_ATTN_WEIGHTS("k_attn_weights_d96", 96)

template <int R, int T, int D>
kernel void k_attn_apply(device const wreal* weights [[buffer(0)]], device const real4* v [[buffer(1)]],
                         constant int& P [[buffer(2)]], constant int& S [[buffer(3)]], constant int& heads [[buffer(4)]],
                         device const float* inv [[buffer(5)]], device real4* out [[buffer(6)]],
                         constant int& p0 [[buffer(7)]], uint gid [[thread_position_in_grid]]) {
  const int pblocks = (P + R - 1) / R, oblocks = D / T;
  if (gid >= uint(heads) * uint(pblocks) * uint(oblocks)) return;
  const int ob = int(gid % uint(oblocks)), pb = int((gid / uint(oblocks)) % uint(pblocks));
  const int hd = int(gid / uint(oblocks) / uint(pblocks));
  device const wreal* wh = weights + size_t(hd) * size_t(P) * size_t(S);
  uint row[R];
  float4 acc[R][T / 4];
  for (int r = 0; r < R; ++r) {
    row[r] = uint(min(pb * R + r, P - 1)) * uint(S);
    for (int j = 0; j < T / 4; ++j) acc[r][j] = float4(0.0f);
  }
  device const real4* vp = v + size_t(hd) * (D / 4) + size_t(ob) * (T / 4);
  const uint vstep = uint(heads) * uint(D / 4);
  for (uint s = 0, vi = 0; s < uint(S); ++s, vi += vstep) {
    float4 vv[T / 4];
    for (int j = 0; j < T / 4; ++j) vv[j] = float4(vp[vi + uint(j)]);
    for (int r = 0; r < R; ++r) {
      const float4 a = float4(float(wh[row[r] + s]));
      for (int j = 0; j < T / 4; ++j) acc[r][j] = fma(vv[j], a, acc[r][j]);
    }
  }
  for (int r = 0; r < R; ++r) {
    const int p = pb * R + r;
    if (p >= P) break;
    const float scale = inv[hd * P + p];
    const size_t base = (size_t(p0 + p) * size_t(heads) + size_t(hd)) * (D / 4) + size_t(ob) * (T / 4);
    for (int j = 0; j < T / 4; ++j) out[base + j] = real4(acc[r][j] * scale);
  }
}
#define JMT_APPLY(NAME, R, T, D)                                                                                  \
  template [[host_name(NAME)]] kernel void k_attn_apply<R, T, D>(                                                 \
      device const wreal*, device const real4*, constant int&, constant int&, constant int&, device const float*, \
      device real4*, constant int&, uint);
JMT_APPLY("k_attn_apply_r4_t8", 4, 8, 64)
JMT_APPLY("k_attn_apply_r2_t16", 2, 16, 64)
JMT_APPLY("k_attn_apply_r4_t8_d96", 4, 8, 96)
JMT_APPLY("k_attn_apply_r2_t16_d96", 2, 16, 96)

#ifdef JMT_MPP
// ---------------------------------------------------------------------------------------------
// Kernels on Metal Performance Primitives (Metal 4, macOS 26+).
// ---------------------------------------------------------------------------------------------
using namespace mpp::tensor_ops;
typedef dextents<int32_t, 2> ext2;

// Product: out (n, cout) = act(scale * x (n, cin) W^T + bias) + residual, with W (cout, cin).
// Function constants kHasBias, kHasRes, kAct, kHasScale eliminate epilogue branches and dead erf_approx registers.
// Interior tiles use static extents and cooperative_tensor::store for wide coalesced writes.
template <typename O, int MR, int NR, int NG>
kernel void k_mm_t(device real* x [[buffer(0)]], device real* w [[buffer(1)]], device const real* bias [[buffer(2)]],
                   device const real* residual [[buffer(3)]], constant int& n [[buffer(4)]], constant int& cin [[buffer(5)]],
                   constant int& cout [[buffer(6)]], constant float& scale [[buffer(7)]], device O* out [[buffer(8)]],
                   uint2 tg [[threadgroup_position_in_grid]]) {
  constexpr auto desc = matmul2d_descriptor(MR, NR, static_cast<int>(dynamic_extent), false, true);
  matmul2d<desc, execution_simdgroups<NG>> op;
  auto X = tensor<device real, ext2, tensor_inline>(x, ext2(cin, n));
  auto W = tensor<device real, ext2, tensor_inline>(w, ext2(cin, cout));
  auto C = tensor<device O, ext2, tensor_inline>(out, ext2(cout, n));
  const int r0 = int(tg.y) * MR, c0 = int(tg.x) * NR;
  const bool interior = (r0 + MR <= n) && (c0 + NR <= cout);

  if (!kHasBias && !kHasRes && kAct == kNone && !kHasScale) {
    if (interior) {
      auto tX = X.template slice<dynamic_extent, MR>(0, r0);
      auto tW = W.template slice<dynamic_extent, NR>(0, c0);
      auto tC = C.template slice<NR, MR>(c0, r0);
      op.run(tX, tW, tC);
    } else {
      auto tX = X.slice(0, r0);
      auto tW = W.slice(0, c0);
      auto tC = C.slice(c0, r0);
      op.run(tX, tW, tC);
    }
    return;
  }

  if (interior) {
    auto tX = X.template slice<dynamic_extent, MR>(0, r0);
    auto tW = W.template slice<dynamic_extent, NR>(0, c0);
    auto tC = C.template slice<NR, MR>(c0, r0);
    auto tile = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    op.run(tX, tW, tile);
    auto out_tile = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), O>();
    #pragma unroll
    for (ushort i = 0; i < tile.get_capacity(); ++i) {
      if (!tile.is_valid_element(i)) continue;
      float v = tile[i];
      if (kHasScale) v *= scale;
      if (kHasBias || kHasRes) {
        const auto at = tile.get_multidimensional_index(i);
        const int col = c0 + at[0];
        if (kHasBias) v += float(bias[col]);
        if (kAct != kNone) v = activate(v, kAct);
        if (kHasRes) v += float(residual[size_t(r0 + at[1]) * size_t(cout) + size_t(col)]);
      } else if (kAct != kNone) {
        v = activate(v, kAct);
      }
      out_tile[i] = O(v);
    }
    out_tile.store(tC);
  } else {
    auto tX = X.slice(0, r0);
    auto tW = W.slice(0, c0);
    auto tile = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    op.run(tX, tW, tile);
    #pragma unroll
    for (ushort i = 0; i < tile.get_capacity(); ++i) {
      if (!tile.is_valid_element(i)) continue;
      const auto at = tile.get_multidimensional_index(i);
      const int col = c0 + at[0], row = r0 + at[1];
      if (col >= cout || row >= n) continue;
      float v = tile[i];
      if (kHasScale) v *= scale;
      if (kHasBias) v += float(bias[col]);
      if (kAct != kNone) v = activate(v, kAct);
      const size_t o = size_t(row) * size_t(cout) + size_t(col);
      if (kHasRes) v += float(residual[o]);
      out[o] = O(v);
    }
  }
}

#define JMT_MM_INST(NAME, O, MR, NR, NG)                                                                     \
  template [[host_name(NAME)]] kernel void k_mm_t<O, MR, NR, NG>(                                            \
      device real*, device real*, device const real*, device const real*, constant int&, constant int&,      \
      constant int&, constant float&, device O*, uint2);
JMT_MM_INST("k_mm", real, 32, 64, 2)
#ifdef JMT_FP16
JMT_MM_INST("k_mm_wide", real, 32, 128, 4)
JMT_MM_INST("k_mm_f32", float, 32, 64, 2)
#else
JMT_MM_INST("k_mm_32", real, 32, 32, 2)
#endif

// Flash attention with D channels per head, NSG independent SIMD groups per TG (sharing K/V in L1 cache).
template <int D, int RM, int RN, int NSG>
kernel void k_attn_t(device real* q [[buffer(0)]], device real* k [[buffer(1)]], device real* v [[buffer(2)]],
                     constant int& P [[buffer(3)]], constant int& S [[buffer(4)]], constant int& heads [[buffer(5)]],
                     constant int& q_off [[buffer(6)]], constant int& q_stride [[buffer(7)]],
                     constant int& k_off [[buffer(8)]], constant int& k_stride [[buffer(9)]],
                     constant int& v_off [[buffer(10)]], constant int& v_stride [[buffer(11)]],
                     device real* out [[buffer(12)]], uint tg [[threadgroup_position_in_grid]],
                     ushort sid [[simdgroup_index_in_threadgroup]]) {
  const int C = heads * D, pblocks = (P + RM * NSG - 1) / (RM * NSG);
  const int pb = int(tg) % pblocks, hd = int(tg) / pblocks;
  const int r0 = (pb * NSG + int(sid)) * RM;
  if (r0 >= P) return;
  constexpr auto logits_desc = matmul2d_descriptor(RM, RN, D, false, true);
  constexpr auto apply_desc =
      matmul2d_descriptor(RM, D, RN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<logits_desc, execution_simdgroup> logits_op;
  matmul2d<apply_desc, execution_simdgroup> apply_op;

  auto Q = tensor<device real, ext2, tensor_inline>(q, ext2(q_stride, P));
  auto K = tensor<device real, ext2, tensor_inline>(k, ext2(k_stride, S));
  auto V = tensor<device real, ext2, tensor_inline>(v, ext2(v_stride, S));

  const float scale2 = (D == 64 ? 0.125f : 1.0f / precise::sqrt(float(D))) * 1.4426950408889634f;
  const real scale2_r = real(scale2);
  auto q_coop = logits_op.template get_left_input_cooperative_tensor<real, real, real>();
  if (r0 + RM <= P) {
    q_coop.load(Q.template slice<D, RM>(q_off + hd * D, r0));
  } else {
    q_coop.load(Q.slice(q_off + hd * D, r0));
  }
  #pragma unroll
  for (ushort i = 0; i < q_coop.get_capacity(); ++i)
    if (q_coop.is_valid_element(i)) q_coop[i] *= scale2_r;

  typedef decltype(K.template slice<D, RN>(0, 0)) kstatic_t;
  auto tile = logits_op.template get_destination_cooperative_tensor<decltype(q_coop), kstatic_t, real>();
  auto top = logits_op.template get_row_reduction_destination_cooperative_tensor<decltype(q_coop), kstatic_t, real>();
  auto part = logits_op.template get_row_reduction_destination_cooperative_tensor<decltype(q_coop), kstatic_t, real>();
  auto sum = logits_op.template get_row_reduction_destination_cooperative_tensor<decltype(q_coop), kstatic_t, float>();
  auto shrink = logits_op.template get_row_reduction_destination_cooperative_tensor<decltype(q_coop), kstatic_t, float>();
  auto acc = apply_op.template get_destination_cooperative_tensor<decltype(tile), kstatic_t, float>();

  const real lowest = real(-1e30f);
  #pragma unroll
  for (ushort i = 0; i < top.get_capacity(); ++i)
    if (top.is_valid_element(i)) top[i] = lowest, sum[i] = 0.0f;
  #pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) acc[i] = 0.0f;

  int s = 0;
  for (; s + RN <= S; s += RN) {
    auto tK = K.template slice<D, RN>(k_off + hd * D, s);
    auto tV = V.template slice<D, RN>(v_off + hd * D, s);
    logits_op.run(q_coop, tK, tile);
    reduce_rows(tile, part, reduction_operation::max, lowest);
    bool grew = false;
    #pragma unroll
    for (ushort i = 0; i < top.get_capacity(); ++i)
      if (top.is_valid_element(i)) {
        const real t = max(top[i], part[i]);
        shrink[i] = t > top[i] ? exp2(float(top[i]) - float(t)) : 1.0f;
        grew = grew || t > top[i];
        sum[i] *= shrink[i];
        top[i] = t;
      }
    if (simd_any(grew))
      for (auto it = acc.begin(); it != acc.end(); it++) *it *= *shrink.map_iterator(it);
    for (auto it = tile.begin(); it != tile.end(); it++) *it = exp2(*it - *top.map_iterator(it));
    reduce_rows(tile, part, reduction_operation::sum, real(0));
    #pragma unroll
    for (ushort i = 0; i < sum.get_capacity(); ++i)
      if (sum.is_valid_element(i)) sum[i] += float(part[i]);
    auto weights = apply_op.template get_left_input_cooperative_tensor<real, real, float>(tile);
    apply_op.run(weights, tV, acc);
  }

  if (s < S) {
    auto tK = K.slice(k_off + hd * D, s);
    auto tV = V.slice(v_off + hd * D, s);
    logits_op.run(q_coop, tK, tile);
    for (auto it = tile.begin(); it != tile.end(); it++)
      if (tile.is_valid_element(it) && s + tile.get_multidimensional_index(it)[0] >= S) *it = lowest;
    reduce_rows(tile, part, reduction_operation::max, lowest);
    bool grew = false;
    #pragma unroll
    for (ushort i = 0; i < top.get_capacity(); ++i)
      if (top.is_valid_element(i)) {
        const real t = max(top[i], part[i]);
        shrink[i] = t > top[i] ? exp2(float(top[i]) - float(t)) : 1.0f;
        grew = grew || t > top[i];
        sum[i] *= shrink[i];
        top[i] = t;
      }
    if (simd_any(grew))
      for (auto it = acc.begin(); it != acc.end(); it++) *it *= *shrink.map_iterator(it);
    for (auto it = tile.begin(); it != tile.end(); it++) *it = exp2(*it - *top.map_iterator(it));
    for (auto it = tile.begin(); it != tile.end(); it++)
      if (tile.is_valid_element(it) && s + tile.get_multidimensional_index(it)[0] >= S) *it = real(0);
    reduce_rows(tile, part, reduction_operation::sum, real(0));
    #pragma unroll
    for (ushort i = 0; i < sum.get_capacity(); ++i)
      if (sum.is_valid_element(i)) sum[i] += float(part[i]);
    auto weights = apply_op.template get_left_input_cooperative_tensor<real, real, float>(tile);
    apply_op.run(weights, tV, acc);
  }

  for (auto it = acc.begin(); it != acc.end(); it++) {
    if (!acc.is_valid_element(it)) continue;
    const auto at = acc.get_multidimensional_index(it);
    const int row = r0 + at[1];
    if (row < P) out[size_t(row) * size_t(C) + size_t(hd * D + at[0])] = real(*it / *sum.map_iterator(it));
  }
}

#define JMT_ATTN_INST(NAME, D, RM, RN, NSG)                                                                         \
  template [[host_name(NAME)]] kernel void k_attn_t<D, RM, RN, NSG>(                                                \
      device real*, device real*, device real*, constant int&, constant int&, constant int&, constant int&,         \
      constant int&, constant int&, constant int&, constant int&, constant int&, device real*, uint, ushort);
JMT_ATTN_INST("k_attn", 64, 16, 32, 2)
JMT_ATTN_INST("k_attn_rn64", 64, 16, 64, 2)
JMT_ATTN_INST("k_attn_d96", 96, 16, 32, 2)
#endif  // JMT_MPP
