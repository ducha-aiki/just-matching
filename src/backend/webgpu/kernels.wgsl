// WebGPU backend kernels (WGSL) for the operations of core/ops.h. Tensors are token-major: element
// (token, channel) is at token * stride + offset + channel (contiguous tensors have offset = 0, stride = c).
//
// Layout of this file (read by webgpu_ops.cpp):
// - Everything before the first `//@kernel` line is the prelude, included in every kernel's module.
// - `//@kernel NAME` starts a kernel section. Each kernel is compiled as its own module (prelude +
//   section), so sections declare their own bindings and may reuse names and binding numbers.
// - Optional feature pragmas inside a section:
//   - `//@subgroups`: prepends `enable subgroups;`
//   - `//@sgm`: prepends `enable subgroups;` and `enable chromium_experimental_subgroup_matrix;`
// - Entry point pragmas:
//   - Default: `fn run(i: u32)` over a 1-D grid of 256-thread workgroups.
//   - `//@group N`: `fn group(g: u32, li: u32)` over N-thread workgroups.
//   - `//@group_sg N`: `fn group(g: u32, li: u32, sg: u32, lane: u32)` over N-thread workgroups.
// - Template tokens replaced by module_source():
//   - `$O`: output type (`real`, or `f32` for `_f32`).
//   - `$R`, `$C`: tile parameters for `_r{R}c{C}`.
//   - `$BIAS`, `$RES`, `$SCALE`, `$ACT`: compile-time `const` epilogue flags for `_ep{N}`.
// - Binding 0 holds the kernel's scalar arguments (`P`, 64 words, read with pi / pu / pf by position).
//   Buffers bind to 1, 2, ... in the order the host passes them.

struct Params {
  v: array<vec4<u32>, 16>,
}
@group(0) @binding(0) var<uniform> P: Params;

fn pu(i: u32) -> u32 { return P.v[i >> 2u][i & 3u]; }
fn pi(i: u32) -> i32 { return bitcast<i32>(pu(i)); }
fn pf(i: u32) -> f32 { return bitcast<f32>(pu(i)); }

const kGelu = 0;
const kRelu = 1;
const kNone = 2;
const kLowest = -3.4028234663852886e38;

// erf by Abramowitz and Stegun 7.1.26: absolute error below 1.5e-7.
fn erf_approx(x: f32) -> f32 {
  let a = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * a);
  let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  let y = 1.0 - poly * exp(-a * a);
  return select(y, -y, x < 0.0);
}

fn activate(v: f32, act: i32) -> f32 {
  if (act == kGelu) { return 0.5 * v * (1.0 + erf_approx(v * 0.70710678118654752440)); }
  if (act == kRelu) { return max(v, 0.0); }
  return v;
}

fn activate4(v: vec4<f32>, act: i32) -> vec4<f32> {
  if (act == kGelu) {
    return vec4<f32>(activate(v.x, kGelu), activate(v.y, kGelu), activate(v.z, kGelu), activate(v.w, kGelu));
  }
  if (act == kRelu) { return max(v, vec4<f32>(0.0)); }
  return v;
}

// a / b rounded to nearest (WGSL division may be approximate on Dawn's Metal path).
fn div_rn(a: f32, b: f32) -> f32 {
  let y = 1.0 / b;
  var q = a * y;
  q = fma(fma(-q, b, a), y, q);
  return fma(fma(-q, b, a), y, q);
}

fn log_sigmoid(z: f32) -> f32 { return min(z, 0.0) - log(1.0 + exp(-abs(z))); }

//@kernel k_mm_f16_outer8
// Fast FP16 matrix product using 16-byte loads (8 halves per vec4<u32>) and unrolled vec4<f16> outer-product
// FMAs with periodic f32 accumulation (every 32 inputs). Works in standard WebGPU (Dawn and browsers).
// W is pre-transposed as (cin, cout) -> (cin, cout / 8) vec4<u32>. Requires cin % 8 == 0, cout % 8 == 0.
// Workgroup: 8 x 16 = 128 threads, tile 64 x 64 (each thread computes 4 rows x 8 cols = two vec4<f16>).
// Scalars: n, cin, cout, scale. Groups: ceil(cout / 64) * ceil(n / 64), channel tile fastest.
//@group 128
@group(0) @binding(1) var<storage, read> x: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> wt: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> residual: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> out: array<vec4<u32>>;
const kHasBias: bool = $BIAS;
const kHasRes: bool = $RES;
const kHasScale: bool = $SCALE;
const kAct: i32 = $ACT;

fn h0(v: vec4<u32>) -> vec4<f16> { return bitcast<vec4<f16>>(v.xy); }
fn h1(v: vec4<u32>) -> vec4<f16> { return bitcast<vec4<f16>>(v.zw); }
fn pack8(a: vec4<f16>, b: vec4<f16>) -> vec4<u32> { return vec4<u32>(bitcast<vec2<u32>>(a), bitcast<vec2<u32>>(b)); }

fn group(g: u32, li: u32) {
  let n = pu(0u);
  let cin = pu(1u);
  let cout = pu(2u);
  let cin8 = cin >> 3u;
  let cout8 = cout >> 3u;
  let ctiles = (cout + 63u) >> 6u;
  let rtiles = (n + 63u) >> 6u;
  if (g >= ctiles * rtiles) { return; }
  let tx = li & 7u;
  let ty = li >> 3u;
  let c8 = (g % ctiles) * 8u + tx;
  let r0 = (g / ctiles) * 64u + ty;
  let col_ok = c8 < cout8;
  let csafe = min(c8, cout8 - 1u);
  let xb0 = min(r0 + 0u, n - 1u) * cin8;
  let xb1 = min(r0 + 16u, n - 1u) * cin8;
  let xb2 = min(r0 + 32u, n - 1u) * cin8;
  let xb3 = min(r0 + 48u, n - 1u) * cin8;

  var a00 = vec4<f32>(0.0); var a01 = vec4<f32>(0.0);
  var a10 = vec4<f32>(0.0); var a11 = vec4<f32>(0.0);
  var a20 = vec4<f32>(0.0); var a21 = vec4<f32>(0.0);
  var a30 = vec4<f32>(0.0); var a31 = vec4<f32>(0.0);

  for (var k = 0u; k < cin8; k++) {
    let xv0 = x[xb0 + k]; let xv1 = x[xb1 + k]; let xv2 = x[xb2 + k]; let xv3 = x[xb3 + k];
    let p0a = h0(xv0); let p0b = h1(xv0);
    let p1a = h0(xv1); let p1b = h1(xv1);
    let p2a = h0(xv2); let p2b = h1(xv2);
    let p3a = h0(xv3); let p3b = h1(xv3);
    let kb = k * 8u;
    var s00 = vec4<f16>(0.0h); var s01 = vec4<f16>(0.0h);
    var s10 = vec4<f16>(0.0h); var s11 = vec4<f16>(0.0h);
    var s20 = vec4<f16>(0.0h); var s21 = vec4<f16>(0.0h);
    var s30 = vec4<f16>(0.0h); var s31 = vec4<f16>(0.0h);
    { let bv = wt[(kb + 0u) * cout8 + csafe]; let b0 = h0(bv); let b1 = h1(bv);
      s00 = vec4<f16>(p0a.x) * b0; s01 = vec4<f16>(p0a.x) * b1;
      s10 = vec4<f16>(p1a.x) * b0; s11 = vec4<f16>(p1a.x) * b1;
      s20 = vec4<f16>(p2a.x) * b0; s21 = vec4<f16>(p2a.x) * b1;
      s30 = vec4<f16>(p3a.x) * b0; s31 = vec4<f16>(p3a.x) * b1; }
    { let bv = wt[(kb + 1u) * cout8 + csafe]; let b0 = h0(bv); let b1 = h1(bv);
      s00 = fma(vec4<f16>(p0a.y), b0, s00); s01 = fma(vec4<f16>(p0a.y), b1, s01);
      s10 = fma(vec4<f16>(p1a.y), b0, s10); s11 = fma(vec4<f16>(p1a.y), b1, s11);
      s20 = fma(vec4<f16>(p2a.y), b0, s20); s21 = fma(vec4<f16>(p2a.y), b1, s21);
      s30 = fma(vec4<f16>(p3a.y), b0, s30); s31 = fma(vec4<f16>(p3a.y), b1, s31); }
    { let bv = wt[(kb + 2u) * cout8 + csafe]; let b0 = h0(bv); let b1 = h1(bv);
      s00 = fma(vec4<f16>(p0a.z), b0, s00); s01 = fma(vec4<f16>(p0a.z), b1, s01);
      s10 = fma(vec4<f16>(p1a.z), b0, s10); s11 = fma(vec4<f16>(p1a.z), b1, s11);
      s20 = fma(vec4<f16>(p2a.z), b0, s20); s21 = fma(vec4<f16>(p2a.z), b1, s21);
      s30 = fma(vec4<f16>(p3a.z), b0, s30); s31 = fma(vec4<f16>(p3a.z), b1, s31); }
    { let bv = wt[(kb + 3u) * cout8 + csafe]; let b0 = h0(bv); let b1 = h1(bv);
      s00 = fma(vec4<f16>(p0a.w), b0, s00); s01 = fma(vec4<f16>(p0a.w), b1, s01);
      s10 = fma(vec4<f16>(p1a.w), b0, s10); s11 = fma(vec4<f16>(p1a.w), b1, s11);
      s20 = fma(vec4<f16>(p2a.w), b0, s20); s21 = fma(vec4<f16>(p2a.w), b1, s21);
      s30 = fma(vec4<f16>(p3a.w), b0, s30); s31 = fma(vec4<f16>(p3a.w), b1, s31); }
    { let bv = wt[(kb + 4u) * cout8 + csafe]; let b0 = h0(bv); let b1 = h1(bv);
      s00 = fma(vec4<f16>(p0b.x), b0, s00); s01 = fma(vec4<f16>(p0b.x), b1, s01);
      s10 = fma(vec4<f16>(p1b.x), b0, s10); s11 = fma(vec4<f16>(p1b.x), b1, s11);
      s20 = fma(vec4<f16>(p2b.x), b0, s20); s21 = fma(vec4<f16>(p2b.x), b1, s21);
      s30 = fma(vec4<f16>(p3b.x), b0, s30); s31 = fma(vec4<f16>(p3b.x), b1, s31); }
    { let bv = wt[(kb + 5u) * cout8 + csafe]; let b0 = h0(bv); let b1 = h1(bv);
      s00 = fma(vec4<f16>(p0b.y), b0, s00); s01 = fma(vec4<f16>(p0b.y), b1, s01);
      s10 = fma(vec4<f16>(p1b.y), b0, s10); s11 = fma(vec4<f16>(p1b.y), b1, s11);
      s20 = fma(vec4<f16>(p2b.y), b0, s20); s21 = fma(vec4<f16>(p2b.y), b1, s21);
      s30 = fma(vec4<f16>(p3b.y), b0, s30); s31 = fma(vec4<f16>(p3b.y), b1, s31); }
    { let bv = wt[(kb + 6u) * cout8 + csafe]; let b0 = h0(bv); let b1 = h1(bv);
      s00 = fma(vec4<f16>(p0b.z), b0, s00); s01 = fma(vec4<f16>(p0b.z), b1, s01);
      s10 = fma(vec4<f16>(p1b.z), b0, s10); s11 = fma(vec4<f16>(p1b.z), b1, s11);
      s20 = fma(vec4<f16>(p2b.z), b0, s20); s21 = fma(vec4<f16>(p2b.z), b1, s21);
      s30 = fma(vec4<f16>(p3b.z), b0, s30); s31 = fma(vec4<f16>(p3b.z), b1, s31); }
    { let bv = wt[(kb + 7u) * cout8 + csafe]; let b0 = h0(bv); let b1 = h1(bv);
      s00 = fma(vec4<f16>(p0b.w), b0, s00); s01 = fma(vec4<f16>(p0b.w), b1, s01);
      s10 = fma(vec4<f16>(p1b.w), b0, s10); s11 = fma(vec4<f16>(p1b.w), b1, s11);
      s20 = fma(vec4<f16>(p2b.w), b0, s20); s21 = fma(vec4<f16>(p2b.w), b1, s21);
      s30 = fma(vec4<f16>(p3b.w), b0, s30); s31 = fma(vec4<f16>(p3b.w), b1, s31); }
    a00 += vec4<f32>(s00); a01 += vec4<f32>(s01);
    a10 += vec4<f32>(s10); a11 += vec4<f32>(s11);
    a20 += vec4<f32>(s20); a21 += vec4<f32>(s21);
    a30 += vec4<f32>(s30); a31 += vec4<f32>(s31);
  }
  if (!col_ok) { return; }
  let scale = pf(3u);
  var bi0 = vec4<f32>(0.0);
  var bi1 = vec4<f32>(0.0);
  if (kHasBias) {
    let bv = bias[c8];
    bi0 = vec4<f32>(h0(bv));
    bi1 = vec4<f32>(h1(bv));
  }
  if (r0 + 0u < n) {
    var v0 = a00; var v1 = a01;
    if (kHasScale) { v0 *= scale; v1 *= scale; }
    if (kHasBias) { v0 += bi0; v1 += bi1; }
    if (kAct != kNone) { v0 = activate4(v0, kAct); v1 = activate4(v1, kAct); }
    let oi = (r0 + 0u) * cout8 + c8;
    if (kHasRes) { let rv = residual[oi]; v0 += vec4<f32>(h0(rv)); v1 += vec4<f32>(h1(rv)); }
    out[oi] = pack8(vec4<f16>(v0), vec4<f16>(v1));
  }
  if (r0 + 16u < n) {
    var v0 = a10; var v1 = a11;
    if (kHasScale) { v0 *= scale; v1 *= scale; }
    if (kHasBias) { v0 += bi0; v1 += bi1; }
    if (kAct != kNone) { v0 = activate4(v0, kAct); v1 = activate4(v1, kAct); }
    let oi = (r0 + 16u) * cout8 + c8;
    if (kHasRes) { let rv = residual[oi]; v0 += vec4<f32>(h0(rv)); v1 += vec4<f32>(h1(rv)); }
    out[oi] = pack8(vec4<f16>(v0), vec4<f16>(v1));
  }
  if (r0 + 32u < n) {
    var v0 = a20; var v1 = a21;
    if (kHasScale) { v0 *= scale; v1 *= scale; }
    if (kHasBias) { v0 += bi0; v1 += bi1; }
    if (kAct != kNone) { v0 = activate4(v0, kAct); v1 = activate4(v1, kAct); }
    let oi = (r0 + 32u) * cout8 + c8;
    if (kHasRes) { let rv = residual[oi]; v0 += vec4<f32>(h0(rv)); v1 += vec4<f32>(h1(rv)); }
    out[oi] = pack8(vec4<f16>(v0), vec4<f16>(v1));
  }
  if (r0 + 48u < n) {
    var v0 = a30; var v1 = a31;
    if (kHasScale) { v0 *= scale; v1 *= scale; }
    if (kHasBias) { v0 += bi0; v1 += bi1; }
    if (kAct != kNone) { v0 = activate4(v0, kAct); v1 = activate4(v1, kAct); }
    let oi = (r0 + 48u) * cout8 + c8;
    if (kHasRes) { let rv = residual[oi]; v0 += vec4<f32>(h0(rv)); v1 += vec4<f32>(h1(rv)); }
    out[oi] = pack8(vec4<f16>(v0), vec4<f16>(v1));
  }
}

//@kernel k_mm_f32_outer4
// Fast standard-WebGPU FP32 outer-product GEMM (when subgroup_matrix is unavailable).
// W is pre-transposed as (cin, cout / 4) vec4<f32>. Requires cin % 4 == 0, cout % 4 == 0.
// Workgroup: 16 x 16 = 256 threads, tile 64 x 64 (each thread: 4 rows x 4 cols = one vec4<f32>).
// Scalars: n, cin, cout, scale. Groups: ceil(cout / 64) * ceil(n / 64).
//@group 256
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wt: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> residual: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out: array<vec4<f32>>;
const kHasBias: bool = $BIAS;
const kHasRes: bool = $RES;
const kHasScale: bool = $SCALE;
const kAct: i32 = $ACT;

fn group(g: u32, li: u32) {
  let n = pu(0u);
  let cin = pu(1u);
  let cout = pu(2u);
  let cin4 = cin >> 2u;
  let cout4 = cout >> 2u;
  let ctiles = (cout + 63u) >> 6u;
  let rtiles = (n + 63u) >> 6u;
  if (g >= ctiles * rtiles) { return; }
  let tx = li & 15u;
  let ty = li >> 4u;
  let c4 = (g % ctiles) * 16u + tx;
  let r0 = (g / ctiles) * 64u + ty;
  let col_ok = c4 < cout4;
  let csafe = min(c4, cout4 - 1u);
  let xb0 = min(r0 + 0u, n - 1u) * cin4;
  let xb1 = min(r0 + 16u, n - 1u) * cin4;
  let xb2 = min(r0 + 32u, n - 1u) * cin4;
  let xb3 = min(r0 + 48u, n - 1u) * cin4;
  var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
  for (var k = 0u; k < cin4; k++) {
    let p0 = x[xb0 + k]; let p1 = x[xb1 + k]; let p2 = x[xb2 + k]; let p3 = x[xb3 + k];
    let kb = k * 4u;
    let b0 = wt[(kb + 0u) * cout4 + csafe];
    a0 = fma(vec4<f32>(p0.x), b0, a0); a1 = fma(vec4<f32>(p1.x), b0, a1);
    a2 = fma(vec4<f32>(p2.x), b0, a2); a3 = fma(vec4<f32>(p3.x), b0, a3);
    let b1 = wt[(kb + 1u) * cout4 + csafe];
    a0 = fma(vec4<f32>(p0.y), b1, a0); a1 = fma(vec4<f32>(p1.y), b1, a1);
    a2 = fma(vec4<f32>(p2.y), b1, a2); a3 = fma(vec4<f32>(p3.y), b1, a3);
    let b2 = wt[(kb + 2u) * cout4 + csafe];
    a0 = fma(vec4<f32>(p0.z), b2, a0); a1 = fma(vec4<f32>(p1.z), b2, a1);
    a2 = fma(vec4<f32>(p2.z), b2, a2); a3 = fma(vec4<f32>(p3.z), b2, a3);
    let b3 = wt[(kb + 3u) * cout4 + csafe];
    a0 = fma(vec4<f32>(p0.w), b3, a0); a1 = fma(vec4<f32>(p1.w), b3, a1);
    a2 = fma(vec4<f32>(p2.w), b3, a2); a3 = fma(vec4<f32>(p3.w), b3, a3);
  }
  if (!col_ok) { return; }
  let scale = pf(3u);
  var bi = vec4<f32>(0.0);
  if (kHasBias) { bi = bias[c4]; }
  if (r0 + 0u < n) {
    var v = a0;
    if (kHasScale) { v *= scale; }
    if (kHasBias) { v += bi; }
    if (kAct != kNone) { v = activate4(v, kAct); }
    let oi = (r0 + 0u) * cout4 + c4;
    if (kHasRes) { v += residual[oi]; }
    out[oi] = v;
  }
  if (r0 + 16u < n) {
    var v = a1;
    if (kHasScale) { v *= scale; }
    if (kHasBias) { v += bi; }
    if (kAct != kNone) { v = activate4(v, kAct); }
    let oi = (r0 + 16u) * cout4 + c4;
    if (kHasRes) { v += residual[oi]; }
    out[oi] = v;
  }
  if (r0 + 32u < n) {
    var v = a2;
    if (kHasScale) { v *= scale; }
    if (kHasBias) { v += bi; }
    if (kAct != kNone) { v = activate4(v, kAct); }
    let oi = (r0 + 32u) * cout4 + c4;
    if (kHasRes) { v += residual[oi]; }
    out[oi] = v;
  }
  if (r0 + 48u < n) {
    var v = a3;
    if (kHasScale) { v *= scale; }
    if (kHasBias) { v += bi; }
    if (kAct != kNone) { v = activate4(v, kAct); }
    let oi = (r0 + 48u) * cout4 + c4;
    if (kHasRes) { v += residual[oi]; }
    out[oi] = v;
  }
}

//@kernel k_mm_sgm_f32
// Hardware subgroup_matrix FP32 GEMM (Dawn / adapters with chromium_experimental_subgroup_matrix F32 8x8x8).
// 4 SGs (128 threads), tile 64 x 64 (each SG: 32 x 32 = 4x4 8x8 tiles, unrolled 2x along K).
// W stored as (cout, cin) row-major (no transpose). Requires cin % 16 == 0, n >= 8, cout >= 8.
// Handles arbitrary n >= 8, cout >= 8 with zero race via clamped 8-row/8-col windows and disjoint write-back.
// Scalars: n, cin, cout, scale. Groups: ceil(cout / 64) * ceil(n / 64).
//@sgm
//@group_sg 128
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read> residual: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
const kHasBias: bool = $BIAS;
const kHasRes: bool = $RES;
const kHasScale: bool = $SCALE;
const kAct: i32 = $ACT;
// Staging buffer for epilogue / boundary writeback: 4 SGs x 16 rows x 32 cols = 2048 floats (8 KB).
var<workgroup> cs: array<f32, 4 * 16 * 32>;

fn flush_half(sg_off: u32, lane: u32, m0: subgroup_matrix_result<f32, 8, 8>, m1: subgroup_matrix_result<f32, 8, 8>,
              m2: subgroup_matrix_result<f32, 8, 8>, m3: subgroup_matrix_result<f32, 8, 8>,
              m4: subgroup_matrix_result<f32, 8, 8>, m5: subgroup_matrix_result<f32, 8, 8>,
              m6: subgroup_matrix_result<f32, 8, 8>, m7: subgroup_matrix_result<f32, 8, 8>,
              row_base: u32, col_base: u32, cout: u32, scale: f32) {
  subgroupMatrixStore(&cs, sg_off + 0u * 32u + 0u, m0, false, 32u);
  subgroupMatrixStore(&cs, sg_off + 0u * 32u + 8u, m1, false, 32u);
  subgroupMatrixStore(&cs, sg_off + 0u * 32u + 16u, m2, false, 32u);
  subgroupMatrixStore(&cs, sg_off + 0u * 32u + 24u, m3, false, 32u);
  subgroupMatrixStore(&cs, sg_off + 8u * 32u + 0u, m4, false, 32u);
  subgroupMatrixStore(&cs, sg_off + 8u * 32u + 8u, m5, false, 32u);
  subgroupMatrixStore(&cs, sg_off + 8u * 32u + 16u, m6, false, 32u);
  subgroupMatrixStore(&cs, sg_off + 8u * 32u + 24u, m7, false, 32u);
  workgroupBarrier();
  let col = col_base + lane;
  var bi = 0.0;
  if (kHasBias) { bi = bias[col]; }
  for (var r = 0u; r < 16u; r++) {
    var v = cs[sg_off + r * 32u + lane];
    if (kHasScale) { v *= scale; }
    if (kHasBias) { v += bi; }
    if (kAct != kNone) { v = activate(v, kAct); }
    let o = (row_base + r) * cout + col;
    if (kHasRes) { v += residual[o]; }
    out[o] = v;
  }
  workgroupBarrier();
}

fn flush_tile_edge(sg_off: u32, lane: u32, m: subgroup_matrix_result<f32, 8, 8>,
                   r_load: u32, c_load: u32, r_orig: u32, c_orig: u32, n: u32, cout: u32, scale: f32) {
  subgroupMatrixStore(&cs, sg_off, m, false, 8u);
  workgroupBarrier();
  if (r_orig < n && c_orig < cout) {
    for (var e = lane; e < 64u; e += 32u) {
      let lr = e >> 3u;
      let lc = e & 7u;
      let row = r_load + lr;
      let col = c_load + lc;
      if (row >= r_orig && row < n && col >= c_orig && col < cout) {
        var v = cs[sg_off + e];
        if (kHasScale) { v *= scale; }
        if (kHasBias) { v += bias[col]; }
        if (kAct != kNone) { v = activate(v, kAct); }
        let o = row * cout + col;
        if (kHasRes) { v += residual[o]; }
        out[o] = v;
      }
    }
  }
  workgroupBarrier();
}

fn group(g: u32, li: u32, sg: u32, lane: u32) {
  let n = pu(0u);
  let cin = pu(1u);
  let cout = pu(2u);
  let ctiles = (cout + 63u) >> 6u;
  let rtiles = (n + 63u) >> 6u;
  if (g >= ctiles * rtiles) { return; }
  let r_wg = (g / ctiles) * 64u;
  let c_wg = (g % ctiles) * 64u;
  let sgr = (sg >> 1u) * 32u;
  let sgc = (sg & 1u) * 32u;
  let r_sg = r_wg + sgr;
  let c_sg = c_wg + sgc;

  let r0 = min(r_sg + 0u, n - 8u);
  let r1 = min(r_sg + 8u, n - 8u);
  let r2 = min(r_sg + 16u, n - 8u);
  let r3 = min(r_sg + 24u, n - 8u);
  let c0 = min(c_sg + 0u, cout - 8u);
  let c1 = min(c_sg + 8u, cout - 8u);
  let c2 = min(c_sg + 16u, cout - 8u);
  let c3 = min(c_sg + 24u, cout - 8u);

  var m00 = subgroup_matrix_result<f32, 8, 8>(); var m01 = subgroup_matrix_result<f32, 8, 8>();
  var m02 = subgroup_matrix_result<f32, 8, 8>(); var m03 = subgroup_matrix_result<f32, 8, 8>();
  var m10 = subgroup_matrix_result<f32, 8, 8>(); var m11 = subgroup_matrix_result<f32, 8, 8>();
  var m12 = subgroup_matrix_result<f32, 8, 8>(); var m13 = subgroup_matrix_result<f32, 8, 8>();
  var m20 = subgroup_matrix_result<f32, 8, 8>(); var m21 = subgroup_matrix_result<f32, 8, 8>();
  var m22 = subgroup_matrix_result<f32, 8, 8>(); var m23 = subgroup_matrix_result<f32, 8, 8>();
  var m30 = subgroup_matrix_result<f32, 8, 8>(); var m31 = subgroup_matrix_result<f32, 8, 8>();
  var m32 = subgroup_matrix_result<f32, 8, 8>(); var m33 = subgroup_matrix_result<f32, 8, 8>();

  for (var k = 0u; k < cin; k += 16u) {
    let a0 = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&x, r0 * cin + k, false, cin);
    let a1 = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&x, r1 * cin + k, false, cin);
    let a2 = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&x, r2 * cin + k, false, cin);
    let a3 = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&x, r3 * cin + k, false, cin);
    let b0 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&w, c0 * cin + k, true, cin);
    let b1 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&w, c1 * cin + k, true, cin);
    let b2 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&w, c2 * cin + k, true, cin);
    let b3 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&w, c3 * cin + k, true, cin);
    m00 = subgroupMatrixMultiplyAccumulate(a0, b0, m00); m01 = subgroupMatrixMultiplyAccumulate(a0, b1, m01);
    m02 = subgroupMatrixMultiplyAccumulate(a0, b2, m02); m03 = subgroupMatrixMultiplyAccumulate(a0, b3, m03);
    m10 = subgroupMatrixMultiplyAccumulate(a1, b0, m10); m11 = subgroupMatrixMultiplyAccumulate(a1, b1, m11);
    m12 = subgroupMatrixMultiplyAccumulate(a1, b2, m12); m13 = subgroupMatrixMultiplyAccumulate(a1, b3, m13);
    m20 = subgroupMatrixMultiplyAccumulate(a2, b0, m20); m21 = subgroupMatrixMultiplyAccumulate(a2, b1, m21);
    m22 = subgroupMatrixMultiplyAccumulate(a2, b2, m22); m23 = subgroupMatrixMultiplyAccumulate(a2, b3, m23);
    m30 = subgroupMatrixMultiplyAccumulate(a3, b0, m30); m31 = subgroupMatrixMultiplyAccumulate(a3, b1, m31);
    m32 = subgroupMatrixMultiplyAccumulate(a3, b2, m32); m33 = subgroupMatrixMultiplyAccumulate(a3, b3, m33);

    let k2 = k + 8u;
    let a0b = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&x, r0 * cin + k2, false, cin);
    let a1b = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&x, r1 * cin + k2, false, cin);
    let a2b = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&x, r2 * cin + k2, false, cin);
    let a3b = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&x, r3 * cin + k2, false, cin);
    let b0b = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&w, c0 * cin + k2, true, cin);
    let b1b = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&w, c1 * cin + k2, true, cin);
    let b2b = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&w, c2 * cin + k2, true, cin);
    let b3b = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&w, c3 * cin + k2, true, cin);
    m00 = subgroupMatrixMultiplyAccumulate(a0b, b0b, m00); m01 = subgroupMatrixMultiplyAccumulate(a0b, b1b, m01);
    m02 = subgroupMatrixMultiplyAccumulate(a0b, b2b, m02); m03 = subgroupMatrixMultiplyAccumulate(a0b, b3b, m03);
    m10 = subgroupMatrixMultiplyAccumulate(a1b, b0b, m10); m11 = subgroupMatrixMultiplyAccumulate(a1b, b1b, m11);
    m12 = subgroupMatrixMultiplyAccumulate(a1b, b2b, m12); m13 = subgroupMatrixMultiplyAccumulate(a1b, b3b, m13);
    m20 = subgroupMatrixMultiplyAccumulate(a2b, b0b, m20); m21 = subgroupMatrixMultiplyAccumulate(a2b, b1b, m21);
    m22 = subgroupMatrixMultiplyAccumulate(a2b, b2b, m22); m23 = subgroupMatrixMultiplyAccumulate(a2b, b3b, m23);
    m30 = subgroupMatrixMultiplyAccumulate(a3b, b0b, m30); m31 = subgroupMatrixMultiplyAccumulate(a3b, b1b, m31);
    m32 = subgroupMatrixMultiplyAccumulate(a3b, b2b, m32); m33 = subgroupMatrixMultiplyAccumulate(a3b, b3b, m33);
  }

  let scale = pf(3u);
  let interior = (r_wg + 64u <= n) && (c_wg + 64u <= cout);
  if (interior && !kHasBias && !kHasRes && !kHasScale && kAct == kNone) {
    subgroupMatrixStore(&out, (r_sg + 0u) * cout + c_sg + 0u, m00, false, cout);
    subgroupMatrixStore(&out, (r_sg + 0u) * cout + c_sg + 8u, m01, false, cout);
    subgroupMatrixStore(&out, (r_sg + 0u) * cout + c_sg + 16u, m02, false, cout);
    subgroupMatrixStore(&out, (r_sg + 0u) * cout + c_sg + 24u, m03, false, cout);
    subgroupMatrixStore(&out, (r_sg + 8u) * cout + c_sg + 0u, m10, false, cout);
    subgroupMatrixStore(&out, (r_sg + 8u) * cout + c_sg + 8u, m11, false, cout);
    subgroupMatrixStore(&out, (r_sg + 8u) * cout + c_sg + 16u, m12, false, cout);
    subgroupMatrixStore(&out, (r_sg + 8u) * cout + c_sg + 24u, m13, false, cout);
    subgroupMatrixStore(&out, (r_sg + 16u) * cout + c_sg + 0u, m20, false, cout);
    subgroupMatrixStore(&out, (r_sg + 16u) * cout + c_sg + 8u, m21, false, cout);
    subgroupMatrixStore(&out, (r_sg + 16u) * cout + c_sg + 16u, m22, false, cout);
    subgroupMatrixStore(&out, (r_sg + 16u) * cout + c_sg + 24u, m23, false, cout);
    subgroupMatrixStore(&out, (r_sg + 24u) * cout + c_sg + 0u, m30, false, cout);
    subgroupMatrixStore(&out, (r_sg + 24u) * cout + c_sg + 8u, m31, false, cout);
    subgroupMatrixStore(&out, (r_sg + 24u) * cout + c_sg + 16u, m32, false, cout);
    subgroupMatrixStore(&out, (r_sg + 24u) * cout + c_sg + 24u, m33, false, cout);
    return;
  }
  let sg_off = sg * 512u;
  if (interior) {
    flush_half(sg_off, lane, m00, m01, m02, m03, m10, m11, m12, m13, r_sg, c_sg, cout, scale);
    flush_half(sg_off, lane, m20, m21, m22, m23, m30, m31, m32, m33, r_sg + 16u, c_sg, cout, scale);
  } else {
    flush_tile_edge(sg_off, lane, m00, r0, c0, r_sg + 0u, c_sg + 0u, n, cout, scale);
    flush_tile_edge(sg_off, lane, m01, r0, c1, r_sg + 0u, c_sg + 8u, n, cout, scale);
    flush_tile_edge(sg_off, lane, m02, r0, c2, r_sg + 0u, c_sg + 16u, n, cout, scale);
    flush_tile_edge(sg_off, lane, m03, r0, c3, r_sg + 0u, c_sg + 24u, n, cout, scale);
    flush_tile_edge(sg_off, lane, m10, r1, c0, r_sg + 8u, c_sg + 0u, n, cout, scale);
    flush_tile_edge(sg_off, lane, m11, r1, c1, r_sg + 8u, c_sg + 8u, n, cout, scale);
    flush_tile_edge(sg_off, lane, m12, r1, c2, r_sg + 8u, c_sg + 16u, n, cout, scale);
    flush_tile_edge(sg_off, lane, m13, r1, c3, r_sg + 8u, c_sg + 24u, n, cout, scale);
    flush_tile_edge(sg_off, lane, m20, r2, c0, r_sg + 16u, c_sg + 0u, n, cout, scale);
    flush_tile_edge(sg_off, lane, m21, r2, c1, r_sg + 16u, c_sg + 8u, n, cout, scale);
    flush_tile_edge(sg_off, lane, m22, r2, c2, r_sg + 16u, c_sg + 16u, n, cout, scale);
    flush_tile_edge(sg_off, lane, m23, r2, c3, r_sg + 16u, c_sg + 24u, n, cout, scale);
    flush_tile_edge(sg_off, lane, m30, r3, c0, r_sg + 24u, c_sg + 0u, n, cout, scale);
    flush_tile_edge(sg_off, lane, m31, r3, c1, r_sg + 24u, c_sg + 8u, n, cout, scale);
    flush_tile_edge(sg_off, lane, m32, r3, c2, r_sg + 24u, c_sg + 16u, n, cout, scale);
    flush_tile_edge(sg_off, lane, m33, r3, c3, r_sg + 24u, c_sg + 24u, n, cout, scale);
  }
}

//@kernel k_matvec_sg
// Narrow-output matrix product (cout <= 8, e.g. cout = 1 covisibility/confidence/matchability) with subgroups.
// 4 SGs (128 threads) per WG, 1 SG per (row, col) output. Scalars: n, cin, cout, scale.
//@subgroups
//@group_sg 128
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read> w: array<real>;
@group(0) @binding(3) var<storage, read> bias: array<real>;
@group(0) @binding(4) var<storage, read> residual: array<real>;
@group(0) @binding(5) var<storage, read_write> out: array<$O>;
const kHasBias: bool = $BIAS;
const kHasRes: bool = $RES;
const kHasScale: bool = $SCALE;
const kAct: i32 = $ACT;

fn group(g: u32, li: u32, sg: u32, lane: u32) {
  let n = pu(0u);
  let cin = pu(1u);
  let cout = pu(2u);
  let idx = g * 4u + sg;
  if (idx >= n * cout) { return; }
  let row = idx / cout;
  let o = idx % cout;
  let xb = row * cin;
  let wb = o * cin;
  var acc = 0.0;
  for (var i = lane; i < cin; i += 32u) { acc = fma(f32(x[xb + i]), f32(w[wb + i]), acc); }
  acc = subgroupAdd(acc);
  if (lane == 0u) {
    if (kHasScale) { acc *= pf(3u); }
    if (kHasBias) { acc += f32(bias[o]); }
    if (kAct != kNone) { acc = activate(acc, kAct); }
    if (kHasRes) { acc += f32(residual[idx]); }
    out[idx] = $O(acc);
  }
}

//@kernel k_mm
// General matrix product fallback for arbitrary cin, cout. Scalars: n, cin, cout, flags, act, scale.
//@group 256
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read> wt: array<real>;
@group(0) @binding(3) var<storage, read> bias: array<real>;
@group(0) @binding(4) var<storage, read> residual: array<real>;
@group(0) @binding(5) var<storage, read_write> out: array<$O>;
const TR = $Ru;
const TC = $Cu;
const BR = 16u * TR;
const BC = 16u * TC;
const SV = 5u;
var<workgroup> xs: array<vec4<f32>, BR * SV>;
var<workgroup> ws: array<vec4<f32>, BC * SV>;

fn load4x(base: u32, k: u32, cin: u32) -> vec4<f32> {
  var r = vec4<f32>(0.0);
  for (var j = 0u; j < 4u; j++) { if (k + j < cin) { r[j] = f32(x[base + k + j]); } }
  return r;
}
fn load4w(base: u32, k: u32, cin: u32) -> vec4<f32> {
  var r = vec4<f32>(0.0);
  for (var j = 0u; j < 4u; j++) { if (k + j < cin) { r[j] = f32(wt[base + k + j]); } }
  return r;
}

fn group(g: u32, li: u32) {
  let n = pu(0u);
  let cin = pu(1u);
  let cout = pu(2u);
  let flags = pu(3u);
  let ctiles = (cout + BC - 1u) / BC;
  if (g >= ctiles * ((n + BR - 1u) / BR)) { return; }
  let c0 = (g % ctiles) * BC;
  let r0 = (g / ctiles) * BR;
  let tx = li % 16u;
  let ty = li / 16u;
  var acc: array<f32, TR * TC>;
  for (var i = 0u; i < TR * TC; i++) { acc[i] = 0.0; }
  for (var k0 = 0u; k0 < cin; k0 += 16u) {
    workgroupBarrier();
    for (var i = 0u; i < TR / 4u; i++) {
      let e = li + 256u * i;
      xs[(e / 4u) * SV + e % 4u] = load4x(min(r0 + e / 4u, n - 1u) * cin, k0 + (e % 4u) * 4u, cin);
    }
    for (var i = 0u; i < TC / 4u; i++) {
      let e = li + 256u * i;
      ws[(e / 4u) * SV + e % 4u] = load4w(min(c0 + e / 4u, cout - 1u) * cin, k0 + (e % 4u) * 4u, cin);
    }
    workgroupBarrier();
    for (var q = 0u; q < 4u; q++) {
      var b: array<vec4<f32>, TC>;
      for (var c = 0u; c < TC; c++) { b[c] = ws[(tx + 16u * c) * SV + q]; }
      for (var r = 0u; r < TR; r++) {
        let a = xs[(ty + 16u * r) * SV + q];
        for (var c = 0u; c < TC; c++) { acc[r * TC + c] += dot(a, b[c]); }
      }
    }
  }
  let scale = pf(5u);
  let act = pi(4u);
  for (var r = 0u; r < TR; r++) {
    let row = r0 + ty + 16u * r;
    if (row >= n) { break; }
    for (var c = 0u; c < TC; c++) {
      let col = c0 + tx + 16u * c;
      if (col >= cout) { break; }
      var v = acc[r * TC + c] * scale;
      if ((flags & 1u) != 0u) { v += f32(bias[col]); }
      v = activate(v, act);
      let o = row * cout + col;
      if ((flags & 2u) != 0u) { v += f32(residual[o]); }
      out[o] = $O(v);
    }
  }
}

//@kernel k_mmh
// Direct FP16 dot-8 GEMM for cin % 8 == 0 when cout is not a multiple of 8 (or JMT_WEBGPU_MM override).
//@group 256
@group(0) @binding(1) var<storage, read> x: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> wt: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> bias: array<real>;
@group(0) @binding(4) var<storage, read> residual: array<real>;
@group(0) @binding(5) var<storage, read_write> out: array<$O>;
const TR = $Ru;
const TC = $Cu;
const BR = 16u * TR;
const BC = 16u * TC;
const kHasBias: bool = $BIAS;
const kHasRes: bool = $RES;
const kHasScale: bool = $SCALE;
const kAct: i32 = $ACT;

fn group(g: u32, li: u32) {
  let n = pu(0u);
  let cin = pu(1u);
  let cout = pu(2u);
  let ctiles = (cout + BC - 1u) / BC;
  if (g >= ctiles * ((n + BR - 1u) / BR)) { return; }
  let c0 = (g % ctiles) * BC;
  let r0 = (g / ctiles) * BR;
  let tx = li % 16u;
  let ty = li / 16u;
  var acc: array<f32, TR * TC>;
  for (var i = 0u; i < TR * TC; i++) { acc[i] = 0.0; }
  var xb: array<u32, TR>;
  var wb: array<u32, TC>;
  for (var r = 0u; r < TR; r++) { xb[r] = min(r0 + ty + 16u * r, n - 1u) * (cin / 8u); }
  for (var c = 0u; c < TC; c++) { wb[c] = min(c0 + tx + 16u * c, cout - 1u) * (cin / 8u); }
  for (var k0 = 0u; k0 < cin / 8u; k0 += 1u) {
    var b: array<vec4<u32>, TC>;
    for (var c = 0u; c < TC; c++) { b[c] = wt[wb[c] + k0]; }
    for (var r = 0u; r < TR; r++) {
      let a = x[xb[r] + k0];
      let a0 = bitcast<vec4<f16>>(a.xy);
      let a1 = bitcast<vec4<f16>>(a.zw);
      for (var c = 0u; c < TC; c++) { acc[r * TC + c] += f32(dot(a0, bitcast<vec4<f16>>(b[c].xy)) + dot(a1, bitcast<vec4<f16>>(b[c].zw))); }
    }
  }
  let scale = pf(3u);
  for (var r = 0u; r < TR; r++) {
    let row = r0 + ty + 16u * r;
    if (row >= n) { break; }
    for (var c = 0u; c < TC; c++) {
      let col = c0 + tx + 16u * c;
      if (col >= cout) { break; }
      var v = acc[r * TC + c];
      if (kHasScale) { v *= scale; }
      if (kHasBias) { v += f32(bias[col]); }
      if (kAct != kNone) { v = activate(v, kAct); }
      let o = row * cout + col;
      if (kHasRes) { v += f32(residual[o]); }
      out[o] = $O(v);
    }
  }
}

//@kernel k_mmd
// Direct f32-arithmetic GEMM for cin % 4 == 0 (used for FP16->f32 readout logits and non-aligned fallbacks).
//@group 256
@group(0) @binding(1) var<storage, read> x: array<vec4<real>>;
@group(0) @binding(2) var<storage, read> wt: array<vec4<real>>;
@group(0) @binding(3) var<storage, read> bias: array<real>;
@group(0) @binding(4) var<storage, read> residual: array<real>;
@group(0) @binding(5) var<storage, read_write> out: array<$O>;
const TR = $Ru;
const TC = $Cu;
const BR = 16u * TR;
const BC = 16u * TC;
const kHasBias: bool = $BIAS;
const kHasRes: bool = $RES;
const kHasScale: bool = $SCALE;
const kAct: i32 = $ACT;

fn group(g: u32, li: u32) {
  let n = pu(0u);
  let cin = pu(1u);
  let cout = pu(2u);
  let ctiles = (cout + BC - 1u) / BC;
  if (g >= ctiles * ((n + BR - 1u) / BR)) { return; }
  let c0 = (g % ctiles) * BC;
  let r0 = (g / ctiles) * BR;
  let tx = li % 16u;
  let ty = li / 16u;
  var acc: array<f32, TR * TC>;
  for (var i = 0u; i < TR * TC; i++) { acc[i] = 0.0; }
  var xb: array<u32, TR>;
  var wb: array<u32, TC>;
  for (var r = 0u; r < TR; r++) { xb[r] = min(r0 + ty + 16u * r, n - 1u) * (cin / 4u); }
  for (var c = 0u; c < TC; c++) { wb[c] = min(c0 + tx + 16u * c, cout - 1u) * (cin / 4u); }
  for (var k0 = 0u; k0 < cin / 4u; k0 += 1u) {
    var b: array<vec4<f32>, TC>;
    for (var c = 0u; c < TC; c++) { b[c] = vec4<f32>(wt[wb[c] + k0]); }
    for (var r = 0u; r < TR; r++) {
      let a = vec4<f32>(x[xb[r] + k0]);
      for (var c = 0u; c < TC; c++) { acc[r * TC + c] += dot(a, b[c]); }
    }
  }
  let scale = pf(3u);
  for (var r = 0u; r < TR; r++) {
    let row = r0 + ty + 16u * r;
    if (row >= n) { break; }
    for (var c = 0u; c < TC; c++) {
      let col = c0 + tx + 16u * c;
      if (col >= cout) { break; }
      var v = acc[r * TC + c];
      if (kHasScale) { v *= scale; }
      if (kHasBias) { v += f32(bias[col]); }
      if (kAct != kNone) { v = activate(v, kAct); }
      let o = row * cout + col;
      if (kHasRes) { v += f32(residual[o]); }
      out[o] = $O(v);
    }
  }
}

//@kernel k_patches
// Patches for a k x k convolution: out (oh * ow, k * k * c), ordered (ky, kx, channel); zeros outside.
// Scalars: h, w, c, k, stride, pad, oh, ow.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read_write> out: array<real>;

fn run(gid: u32) {
  let h = pi(0u);
  let w = pi(1u);
  let c = pi(2u);
  let k = pi(3u);
  let ow = pi(7u);
  let cols = u32(k * k * c);
  if (gid >= u32(pi(6u) * ow) * cols) { return; }
  let tok = i32(gid / cols);
  let col = i32(gid % cols);
  let tap = col / c;
  let ch = col % c;
  let sy = (tok / ow) * pi(4u) - pi(5u) + tap / k;
  let sx = (tok % ow) * pi(4u) - pi(5u) + tap % k;
  if (sy >= 0 && sy < h && sx >= 0 && sx < w) {
    out[gid] = x[u32((sy * w + sx) * c + ch)];
  } else {
    out[gid] = real(0.0);
  }
}

//@kernel k_patches_vec4
// Vectorized patches for c a multiple of 4. Scalars: h, w, c4, k, stride, pad, oh, ow.
@group(0) @binding(1) var<storage, read> x: array<vec4<real>>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<real>>;

fn run(gid: u32) {
  let h = pi(0u);
  let w = pi(1u);
  let c4 = pi(2u);
  let k = pi(3u);
  let ow = pi(7u);
  let cols4 = u32(k * k * c4);
  if (gid >= u32(pi(6u) * ow) * cols4) { return; }
  let tok = i32(gid / cols4);
  let col = i32(gid % cols4);
  let tap = col / c4;
  let q = col % c4;
  let sy = (tok / ow) * pi(4u) - pi(5u) + tap / k;
  let sx = (tok % ow) * pi(4u) - pi(5u) + tap % k;
  if (sy >= 0 && sy < h && sx >= 0 && sx < w) {
    out[gid] = x[u32((sy * w + sx) * c4 + q)];
  } else {
    out[gid] = vec4<real>(real(0.0));
  }
}

//@kernel k_dwconv7
// Depthwise 7x7, padding 3 with interior fast path. taps: (49, c). 4 horizontal pixels x 4 channels per thread.
// Scalars: h, w, c. Grid: h * ceil(w / 4) * (c / 4).
@group(0) @binding(1) var<storage, read> x: array<vec4<real>>;
@group(0) @binding(2) var<storage, read> taps: array<vec4<real>>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<real>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<real>>;

fn run(gid: u32) {
  let h = pi(0u);
  let w = pi(1u);
  let c = pi(2u);
  let c4 = c >> 2;
  let wq = (w + 3) >> 2;
  if (gid >= u32(h * wq * c4)) { return; }
  let q = i32(gid) % c4;
  let rest = i32(gid) / c4;
  let x0 = (rest % wq) * 4;
  let y = rest / wq;
  let b = vec4<f32>(bias[q]);
  var a0 = b; var a1 = b; var a2 = b; var a3 = b;
  if (y >= 3 && y < h - 3 && x0 >= 3 && x0 + 3 < w - 3) {
    let row_step = u32(w * c4);
    var xp = u32(((y - 3) * w + (x0 - 3)) * c4 + q);
    var tp = u32(q);
    let uc4 = u32(c4);
    for (var ky = 0; ky < 7; ky++) {
      let v0 = vec4<f32>(x[xp]);
      let v1 = vec4<f32>(x[xp + uc4]);
      let v2 = vec4<f32>(x[xp + 2u * uc4]);
      let v3 = vec4<f32>(x[xp + 3u * uc4]);
      var t = vec4<f32>(taps[tp]); tp += uc4;
      a0 = fma(t, v0, a0); a1 = fma(t, v1, a1); a2 = fma(t, v2, a2); a3 = fma(t, v3, a3);
      let v4 = vec4<f32>(x[xp + 4u * uc4]);
      t = vec4<f32>(taps[tp]); tp += uc4;
      a0 = fma(t, v1, a0); a1 = fma(t, v2, a1); a2 = fma(t, v3, a2); a3 = fma(t, v4, a3);
      let v5 = vec4<f32>(x[xp + 5u * uc4]);
      t = vec4<f32>(taps[tp]); tp += uc4;
      a0 = fma(t, v2, a0); a1 = fma(t, v3, a1); a2 = fma(t, v4, a2); a3 = fma(t, v5, a3);
      let v6 = vec4<f32>(x[xp + 6u * uc4]);
      t = vec4<f32>(taps[tp]); tp += uc4;
      a0 = fma(t, v3, a0); a1 = fma(t, v4, a1); a2 = fma(t, v5, a2); a3 = fma(t, v6, a3);
      let v7 = vec4<f32>(x[xp + 7u * uc4]);
      t = vec4<f32>(taps[tp]); tp += uc4;
      a0 = fma(t, v4, a0); a1 = fma(t, v5, a1); a2 = fma(t, v6, a2); a3 = fma(t, v7, a3);
      let v8 = vec4<f32>(x[xp + 8u * uc4]);
      t = vec4<f32>(taps[tp]); tp += uc4;
      a0 = fma(t, v5, a0); a1 = fma(t, v6, a1); a2 = fma(t, v7, a2); a3 = fma(t, v8, a3);
      let v9 = vec4<f32>(x[xp + 9u * uc4]);
      t = vec4<f32>(taps[tp]); tp += uc4;
      a0 = fma(t, v6, a0); a1 = fma(t, v7, a1); a2 = fma(t, v8, a2); a3 = fma(t, v9, a3);
      xp += row_step;
    }
    let ob = u32((y * w + x0) * c4 + q);
    out[ob] = vec4<real>(a0);
    out[ob + uc4] = vec4<real>(a1);
    out[ob + 2u * uc4] = vec4<real>(a2);
    out[ob + 3u * uc4] = vec4<real>(a3);
  } else {
    for (var ky = 0; ky < 7; ky++) {
      let sy = y + ky - 3;
      if (sy < 0 || sy >= h) { continue; }
      for (var s = 0; s < 10; s++) {
        let sx = x0 - 3 + s;
        if (sx < 0 || sx >= w) { continue; }
        let v = vec4<f32>(x[u32((sy * w + sx) * c4 + q)]);
        if (s < 7) { a0 = fma(vec4<f32>(taps[u32((ky * 7 + s) * c4 + q)]), v, a0); }
        if (s >= 1 && s < 8) { a1 = fma(vec4<f32>(taps[u32((ky * 7 + s - 1) * c4 + q)]), v, a1); }
        if (s >= 2 && s < 9) { a2 = fma(vec4<f32>(taps[u32((ky * 7 + s - 2) * c4 + q)]), v, a2); }
        if (s >= 3) { a3 = fma(vec4<f32>(taps[u32((ky * 7 + s - 3) * c4 + q)]), v, a3); }
      }
    }
    let ob = u32((y * w + x0) * c4 + q);
    let uc4 = u32(c4);
    out[ob] = vec4<real>(a0);
    if (x0 + 1 < w) { out[ob + uc4] = vec4<real>(a1); }
    if (x0 + 2 < w) { out[ob + 2u * uc4] = vec4<real>(a2); }
    if (x0 + 3 < w) { out[ob + 3u * uc4] = vec4<real>(a3); }
  }
}

//@kernel k_ln_sg
// Subgroup-vectorized LayerNorm + optional activation, supporting strided x (x_off4, x_stride4).
// 4 SGs (128 threads) per WG, 1 SG per group of g4 vec4s (any g4 <= 256, i.e. g <= 1024).
// Scalars: n, c4, g4, x_off4, x_stride4, eps. Groups: ceil(n * (c4 / g4) / 4).
//@subgroups
//@group_sg 128
@group(0) @binding(1) var<storage, read> x: array<vec4<real>>;
@group(0) @binding(2) var<storage, read> gain: array<vec4<real>>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<real>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<real>>;
const kAct: i32 = $ACT;

fn group(g: u32, li: u32, sg: u32, lane: u32) {
  let n = pu(0u);
  let c4 = pu(1u);
  let g4 = pu(2u);
  let x_off4 = pu(3u);
  let x_stride4 = pu(4u);
  let eps = pf(5u);
  let gpc = c4 / g4;
  let grp = g * 4u + sg;
  if (grp >= n * gpc) { return; }
  let tok = grp / gpc;
  let subg = grp % gpc;
  let xbase = tok * x_stride4 + x_off4 + subg * g4;
  let obase = grp * g4;
  var vals: array<vec4<f32>, 8>;
  var s = 0.0;
  var j = 0u;
  for (var idx = lane; idx < g4; idx += 32u) {
    let v = vec4<f32>(x[xbase + idx]);
    vals[j] = v;
    s += (v.x + v.y) + (v.z + v.w);
    j++;
  }
  let gf = f32(g4 * 4u);
  let mean = subgroupAdd(s) / gf;
  var sq = 0.0;
  for (var i = 0u; i < j; i++) {
    let d = vals[i] - vec4<f32>(mean);
    vals[i] = d;
    sq += dot(d, d);
  }
  let inv = 1.0 / sqrt(subgroupAdd(sq) / gf + eps);
  j = 0u;
  for (var idx = lane; idx < g4; idx += 32u) {
    var r = fma(vals[j] * inv, vec4<f32>(gain[idx]), vec4<f32>(bias[idx]));
    if (kAct != kNone) { r = activate4(r, kAct); }
    out[obase + idx] = vec4<real>(r);
    j++;
  }
}

//@kernel k_ln_g64_sg
// Subgroup-vectorized LayerNorm for g = 64 (8 lanes per head, 4 heads per SG = 16 heads per 128-thread WG).
// Supports strided x (x_off4, x_stride4). Scalars: n, c4, x_off4, x_stride4, eps.
//@subgroups
//@group_sg 128
@group(0) @binding(1) var<storage, read> x: array<vec4<real>>;
@group(0) @binding(2) var<storage, read> gain: array<vec4<real>>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<real>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<real>>;
const kAct: i32 = $ACT;

fn sum8(v: f32) -> f32 {
  var r = v + subgroupShuffleXor(v, 4u);
  r = r + subgroupShuffleXor(r, 2u);
  return r + subgroupShuffleXor(r, 1u);
}

fn group(g: u32, li: u32, sg: u32, lane: u32) {
  let n = pu(0u);
  let c4 = pu(1u);
  let x_off4 = pu(2u);
  let x_stride4 = pu(3u);
  let eps = pf(4u);
  let gpc = c4 >> 4u;
  let groups = n * gpc;
  let sub = li & 7u;
  let grp = g * 16u + (li >> 3u);
  let ok = grp < groups;
  let gidx = select(0u, grp, ok);
  let tok = gidx / gpc;
  let subg = gidx % gpc;
  let xb = tok * x_stride4 + x_off4 + (subg << 4u);
  let v0 = vec4<f32>(x[xb + sub]);
  let v1 = vec4<f32>(x[xb + 8u + sub]);
  let s = (v0.x + v0.y) + (v0.z + v0.w) + (v1.x + v1.y) + (v1.z + v1.w);
  let mean = sum8(s) * (1.0 / 64.0);
  let d0 = v0 - vec4<f32>(mean);
  let d1 = v1 - vec4<f32>(mean);
  let inv = 1.0 / sqrt(sum8(dot(d0, d0) + dot(d1, d1)) * (1.0 / 64.0) + eps);
  if (!ok) { return; }
  let ob = grp << 4u;
  var r0 = fma(d0 * inv, vec4<f32>(gain[sub]), vec4<f32>(bias[sub]));
  var r1 = fma(d1 * inv, vec4<f32>(gain[8u + sub]), vec4<f32>(bias[8u + sub]));
  if (kAct != kNone) { r0 = activate4(r0, kAct); r1 = activate4(r1, kAct); }
  out[ob + sub] = vec4<real>(r0);
  out[ob + 8u + sub] = vec4<real>(r1);
}

//@kernel k_ln_rotary_g64_sg
// Fused per-head LayerNorm (g = 64) + rotary encoding directly from strided qkv.
// 8 lanes per head, 16 heads per 128-thread WG. Scalars: n, heads, x_off4, x_stride4, eps.
//@subgroups
//@group_sg 128
@group(0) @binding(1) var<storage, read> x: array<vec4<real>>;
@group(0) @binding(2) var<storage, read> gain: array<vec4<real>>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<real>>;
@group(0) @binding(4) var<storage, read> cosv: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> sinv: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> out: array<vec4<real>>;

fn sum8(v: f32) -> f32 {
  var r = v + subgroupShuffleXor(v, 4u);
  r = r + subgroupShuffleXor(r, 2u);
  return r + subgroupShuffleXor(r, 1u);
}

fn group(g: u32, li: u32, sg: u32, lane: u32) {
  let n = pu(0u);
  let heads = pu(1u);
  let x_off4 = pu(2u);
  let x_stride4 = pu(3u);
  let eps = pf(4u);
  let groups = n * heads;
  let sub = li & 7u;
  let grp = g * 16u + (li >> 3u);
  let ok = grp < groups;
  let gidx = select(0u, grp, ok);
  let tok = gidx / heads;
  let hd = gidx % heads;
  let xb = tok * x_stride4 + x_off4 + (hd << 4u);
  let v0 = vec4<f32>(x[xb + sub]);
  let v1 = vec4<f32>(x[xb + 8u + sub]);
  let s = (v0.x + v0.y) + (v0.z + v0.w) + (v1.x + v1.y) + (v1.z + v1.w);
  let mean = sum8(s) * (1.0 / 64.0);
  let d0 = v0 - vec4<f32>(mean);
  let d1 = v1 - vec4<f32>(mean);
  let inv = 1.0 / sqrt(sum8(dot(d0, d0) + dot(d1, d1)) * (1.0 / 64.0) + eps);
  if (!ok) { return; }
  let r0 = fma(d0 * inv, vec4<f32>(gain[sub]), vec4<f32>(bias[sub]));
  let r1 = fma(d1 * inv, vec4<f32>(gain[8u + sub]), vec4<f32>(bias[8u + sub]));
  let c0 = cosv[tok * 16u + sub]; let s0 = sinv[tok * 16u + sub];
  let c1 = cosv[tok * 16u + 8u + sub]; let s1 = sinv[tok * 16u + 8u + sub];
  let ob = grp << 4u;
  out[ob + sub] = vec4<real>(real(r0.x * c0.x - r0.y * s0.x), real(r0.y * c0.x + r0.x * s0.x),
                             real(r0.z * c0.y - r0.w * s0.y), real(r0.w * c0.y + r0.z * s0.y));
  out[ob + 8u + sub] = vec4<real>(real(r1.x * c1.x - r1.y * s1.x), real(r1.y * c1.x + r1.x * s1.x),
                                  real(r1.z * c1.y - r1.w * s1.y), real(r1.w * c1.y + r1.z * s1.y));
}

//@kernel k_concat_norm_sg
// Fused concat(a, layer_norm(b)) for a.c % 4 == 0 and b.c = g <= 1024 (b.c % 4 == 0).
// 4 SGs (128 threads) per WG, 1 SG per token. Scalars: n, ca4, cb4, eps.
//@subgroups
//@group_sg 128
@group(0) @binding(1) var<storage, read> a: array<vec4<real>>;
@group(0) @binding(2) var<storage, read> b: array<vec4<real>>;
@group(0) @binding(3) var<storage, read> gain: array<vec4<real>>;
@group(0) @binding(4) var<storage, read> bias: array<vec4<real>>;
@group(0) @binding(5) var<storage, read_write> out: array<vec4<real>>;

fn group(g: u32, li: u32, sg: u32, lane: u32) {
  let n = pu(0u);
  let ca4 = pu(1u);
  let cb4 = pu(2u);
  let eps = pf(3u);
  let tok = g * 4u + sg;
  if (tok >= n) { return; }
  let oc4 = ca4 + cb4;
  let ab = tok * ca4;
  let bb = tok * cb4;
  let ob = tok * oc4;
  for (var i = lane; i < ca4; i += 32u) { out[ob + i] = a[ab + i]; }
  var vals: array<vec4<f32>, 8>;
  var s = 0.0;
  var j = 0u;
  for (var i = lane; i < cb4; i += 32u) {
    let v = vec4<f32>(b[bb + i]);
    vals[j] = v;
    s += (v.x + v.y) + (v.z + v.w);
    j++;
  }
  let cbf = f32(cb4 * 4u);
  let mean = subgroupAdd(s) / cbf;
  var sq = 0.0;
  for (var k = 0u; k < j; k++) {
    let d = vals[k] - vec4<f32>(mean);
    vals[k] = d;
    sq += dot(d, d);
  }
  let inv = 1.0 / sqrt(subgroupAdd(sq) / cbf + eps);
  j = 0u;
  for (var i = lane; i < cb4; i += 32u) {
    out[ob + ca4 + i] = vec4<real>(fma(vals[j] * inv, vec4<f32>(gain[i]), vec4<f32>(bias[i])));
    j++;
  }
}

//@kernel k_layer_norm
// Fallback LayerNorm over arbitrary groups of g channels (g <= 1024), supports strided x (x_off, x_stride).
// Scalars: n, c, g, x_off, x_stride, eps, act, L.
//@group 256
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read> gain: array<real>;
@group(0) @binding(3) var<storage, read> bias: array<real>;
@group(0) @binding(4) var<storage, read_write> out: array<real>;
var<workgroup> part: array<f32, 256>;

fn reduce(v: f32, li: u32, L: u32) -> f32 {
  part[li] = v;
  workgroupBarrier();
  for (var s = L / 2u; s > 0u; s >>= 1u) {
    if (li % L < s) { part[li] += part[li + s]; }
    workgroupBarrier();
  }
  let total = part[li - li % L];
  workgroupBarrier();
  return total;
}

fn group(g: u32, li: u32) {
  let n = pu(0u);
  let c = pu(1u);
  let gs = pu(2u);
  let x_off = pu(3u);
  let x_stride = pu(4u);
  let L = pu(7u);
  let gpc = c / gs;
  let groups = n * gpc;
  if (g * (256u / L) >= groups) { return; }
  let mine = g * (256u / L) + li / L;
  let lane = li % L;
  let valid = mine < groups;
  let gidx = min(mine, groups - 1u);
  let tok = gidx / gpc;
  let sg = gidx % gpc;
  let xbase = tok * x_stride + x_off + sg * gs;
  let obase = gidx * gs;
  var vals: array<f32, 16>;
  var s = 0.0;
  for (var j = 0u; j < 16u; j++) {
    let at = lane + j * L;
    if (at < gs) {
      vals[j] = f32(x[xbase + at]);
      s += vals[j];
    }
  }
  let mean = reduce(s, li, L) / f32(gs);
  var sq = 0.0;
  for (var j = 0u; j < 16u; j++) {
    if (lane + j * L < gs) {
      vals[j] -= mean;
      sq = fma(vals[j], vals[j], sq);
    }
  }
  let inv = 1.0 / sqrt(reduce(sq, li, L) / f32(gs) + pf(5u));
  let act = pi(6u);
  if (!valid) { return; }
  for (var j = 0u; j < 16u; j++) {
    let at = lane + j * L;
    if (at < gs) { out[obase + at] = real(activate(vals[j] * inv * f32(gain[at]) + f32(bias[at]), act)); }
  }
}

//@kernel k_unary
// Scalars: count, op.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read_write> out: array<real>;

fn run(gid: u32) {
  if (gid >= pu(0u)) { return; }
  out[gid] = real(activate(f32(x[gid]), pi(1u)));
}

//@kernel k_unary_vec4
// Scalars: count4, op.
@group(0) @binding(1) var<storage, read> x: array<vec4<real>>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<real>>;

fn run(gid: u32) {
  if (gid >= pu(0u)) { return; }
  out[gid] = vec4<real>(activate4(vec4<f32>(x[gid]), pi(1u)));
}

//@kernel k_add
// Scalars: count.
@group(0) @binding(1) var<storage, read> a: array<real>;
@group(0) @binding(2) var<storage, read> b: array<real>;
@group(0) @binding(3) var<storage, read_write> out: array<real>;

fn run(gid: u32) {
  if (gid >= pu(0u)) { return; }
  out[gid] = real(f32(a[gid]) + f32(b[gid]));
}

//@kernel k_add_vec4
// Scalars: count4.
@group(0) @binding(1) var<storage, read> a: array<vec4<real>>;
@group(0) @binding(2) var<storage, read> b: array<vec4<real>>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<real>>;

fn run(gid: u32) {
  if (gid >= pu(0u)) { return; }
  out[gid] = vec4<real>(vec4<f32>(a[gid]) + vec4<f32>(b[gid]));
}

//@kernel k_concat_vec4
// Single-pass vectorized concat(a, b) for ca and cb multiples of 4. Scalars: n, ca4, cb4.
@group(0) @binding(1) var<storage, read> a: array<vec4<real>>;
@group(0) @binding(2) var<storage, read> b: array<vec4<real>>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<real>>;

fn run(gid: u32) {
  let n = pu(0u);
  let ca4 = pu(1u);
  let cb4 = pu(2u);
  let oc4 = ca4 + cb4;
  if (gid >= n * oc4) { return; }
  let tok = gid / oc4;
  let q = gid % oc4;
  out[gid] = select(b[tok * cb4 + (q - ca4)], a[tok * ca4 + q], q < ca4);
}

//@kernel k_copy_channels
// Copies channels [first, first + count) of x (stride c) to channels [at, at + count) of out (oc).
// Scalars: n, c, first, count, at, oc.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read_write> out: array<real>;

fn run(gid: u32) {
  let count = pu(3u);
  if (gid >= pu(0u) * count) { return; }
  let tok = gid / count;
  let j = gid % count;
  out[tok * pu(5u) + pu(4u) + j] = x[tok * pu(1u) + pu(2u) + j];
}

//@kernel k_pixel_unshuffle2
// (h, w, c) -> (h / 2, w / 2, 4c). Scalars: h, w, c.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read_write> out: array<real>;

fn run(gid: u32) {
  let h = pu(0u);
  let w = pu(1u);
  let c = pu(2u);
  let oc = 4u * c;
  let ow = w / 2u;
  if (gid >= (h / 2u) * ow * oc) { return; }
  let tok = gid / oc;
  let j = gid % oc;
  let sy = 2u * (tok / ow) + (j % 4u) / 2u;
  let sx = 2u * (tok % ow) + j % 2u;
  out[gid] = x[(sy * w + sx) * c + j / 4u];
}

//@kernel k_pixel_unshuffle2_vec4
// Vectorized pixel_unshuffle2 for c % 4 == 0. Scalars: h, w, c4. Grid: (h/2) * (w/2) * c4.
@group(0) @binding(1) var<storage, read> x: array<vec4<real>>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<real>>;

fn run(gid: u32) {
  let h = pu(0u);
  let w = pu(1u);
  let c4 = pu(2u);
  let ow = w >> 1u;
  if (gid >= (h >> 1u) * ow * c4) { return; }
  let tok = gid / c4;
  let q = gid % c4;
  let y = tok / ow;
  let xo = tok % ow;
  let a = x[((2u * y) * w + 2u * xo) * c4 + q];
  let b = x[((2u * y) * w + 2u * xo + 1u) * c4 + q];
  let c = x[((2u * y + 1u) * w + 2u * xo) * c4 + q];
  let d = x[((2u * y + 1u) * w + 2u * xo + 1u) * c4 + q];
  let ob = (tok * c4 + q) * 4u;
  out[ob + 0u] = vec4<real>(a.x, b.x, c.x, d.x);
  out[ob + 1u] = vec4<real>(a.y, b.y, c.y, d.y);
  out[ob + 2u] = vec4<real>(a.z, b.z, c.z, d.z);
  out[ob + 3u] = vec4<real>(a.w, b.w, c.w, d.w);
}

//@kernel k_resize
// Bilinear resize (align_corners = false). Scalars: h, w, c, oh, ow.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read_write> out: array<real>;

struct Taps { i0: i32, i1: i32, t: f32 }
fn source(i: i32, o: i32, n: i32) -> Taps {
  let s = max((f32(i) + 0.5) * (f32(n) / f32(o)) - 0.5, 0.0);
  let i0 = min(i32(s), n - 1);
  return Taps(i0, min(i0 + 1, n - 1), s - f32(i0));
}

fn run(gid: u32) {
  let h = pi(0u);
  let w = pi(1u);
  let c = pi(2u);
  let oh = pi(3u);
  let ow = pi(4u);
  if (gid >= u32(oh * ow * c)) { return; }
  let tok = i32(gid) / c;
  let ch = i32(gid) % c;
  let ty = source(tok / ow, oh, h);
  let tx = source(tok % ow, ow, w);
  let p00 = f32(x[u32((ty.i0 * w + tx.i0) * c + ch)]);
  let p01 = f32(x[u32((ty.i0 * w + tx.i1) * c + ch)]);
  let p10 = f32(x[u32((ty.i1 * w + tx.i0) * c + ch)]);
  let p11 = f32(x[u32((ty.i1 * w + tx.i1) * c + ch)]);
  out[gid] = real((p00 * (1.0 - tx.t) + p01 * tx.t) * (1.0 - ty.t) + (p10 * (1.0 - tx.t) + p11 * tx.t) * ty.t);
}

//@kernel k_resize_vec4
// Vectorized bilinear resize for c % 4 == 0. Scalars: h, w, c4, oh, ow.
@group(0) @binding(1) var<storage, read> x: array<vec4<real>>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<real>>;

struct Taps { i0: i32, i1: i32, t: f32 }
fn source(i: i32, o: i32, n: i32) -> Taps {
  let s = max((f32(i) + 0.5) * (f32(n) / f32(o)) - 0.5, 0.0);
  let i0 = min(i32(s), n - 1);
  return Taps(i0, min(i0 + 1, n - 1), s - f32(i0));
}

fn run(gid: u32) {
  let h = pi(0u);
  let w = pi(1u);
  let c4 = pi(2u);
  let oh = pi(3u);
  let ow = pi(4u);
  if (gid >= u32(oh * ow * c4)) { return; }
  let tok = i32(gid) / c4;
  let q = i32(gid) % c4;
  let ty = source(tok / ow, oh, h);
  let tx = source(tok % ow, ow, w);
  let p00 = vec4<f32>(x[u32((ty.i0 * w + tx.i0) * c4 + q)]);
  let p01 = vec4<f32>(x[u32((ty.i0 * w + tx.i1) * c4 + q)]);
  let p10 = vec4<f32>(x[u32((ty.i1 * w + tx.i0) * c4 + q)]);
  let p11 = vec4<f32>(x[u32((ty.i1 * w + tx.i1) * c4 + q)]);
  out[gid] = vec4<real>((p00 * (1.0 - tx.t) + p01 * tx.t) * (1.0 - ty.t) + (p10 * (1.0 - tx.t) + p11 * tx.t) * ty.t);
}

//@kernel k_l2_normalize
// Per token: x / max(|x|, 1e-12). Scalars: n, c.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read_write> out: array<real>;

fn run(gid: u32) {
  let c = pu(1u);
  if (gid >= pu(0u)) { return; }
  let base = gid * c;
  var sq = 0.0;
  for (var j = 0u; j < c; j++) {
    let v = f32(x[base + j]);
    sq = fma(v, v, sq);
  }
  let inv = 1.0 / max(sqrt(sq), 1e-12);
  for (var j = 0u; j < c; j++) { out[base + j] = real(f32(x[base + j]) * inv); }
}

//@kernel k_l2_norm_64_sg
// Coalesced subgroup L2 normalize for c = 64 (8 lanes per token, 16 tokens per 128-thread WG). Scalars: n.
//@subgroups
//@group_sg 128
@group(0) @binding(1) var<storage, read> x: array<vec4<real>>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<real>>;

fn sum8(v: f32) -> f32 {
  var r = v + subgroupShuffleXor(v, 4u);
  r = r + subgroupShuffleXor(r, 2u);
  return r + subgroupShuffleXor(r, 1u);
}

fn group(g: u32, li: u32, sg: u32, lane: u32) {
  let n = pu(0u);
  let sub = li & 7u;
  let tok = g * 16u + (li >> 3u);
  let ok = tok < n;
  let base = select(0u, tok, ok) << 4u;
  let v0 = vec4<f32>(x[base + sub]);
  let v1 = vec4<f32>(x[base + 8u + sub]);
  let sq = sum8(dot(v0, v0) + dot(v1, v1));
  if (!ok) { return; }
  let inv = 1.0 / max(sqrt(sq), 1e-12);
  out[base + sub] = vec4<real>(v0 * inv);
  out[base + 8u + sub] = vec4<real>(v1 * inv);
}

//@kernel k_rotary
// Rotary encoding supporting strided x (x_off, x_stride). cosv, sinv: (n, pairs) f32.
// Scalars: n, heads, pairs, x_off, x_stride.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read> cosv: array<f32>;
@group(0) @binding(3) var<storage, read> sinv: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<real>;

fn run(gid: u32) {
  let pairs = pu(2u);
  let per_token = pu(1u) * pairs;
  if (gid >= pu(0u) * per_token) { return; }
  let tok = gid / per_token;
  let rem = gid % per_token;
  let j = rem % pairs;
  let c = cosv[tok * pairs + j];
  let s = sinv[tok * pairs + j];
  let in_idx = tok * pu(4u) + pu(3u) + 2u * rem;
  let a = f32(x[in_idx]);
  let b = f32(x[in_idx + 1u]);
  out[2u * gid] = real(a * c - b * s);
  out[2u * gid + 1u] = real(b * c + a * s);
}

//@kernel k_rotary_vec4
// Vectorized rotary encoding (2 pairs = 4 channels per thread), strided x.
// Scalars: n, heads, pairs2, x_off4, x_stride4.
@group(0) @binding(1) var<storage, read> x: array<vec4<real>>;
@group(0) @binding(2) var<storage, read> cosv: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> sinv: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<real>>;

fn run(gid: u32) {
  let pairs2 = pu(2u);
  let per_token = pu(1u) * pairs2;
  if (gid >= pu(0u) * per_token) { return; }
  let tok = gid / per_token;
  let rem = gid % per_token;
  let j = rem % pairs2;
  let c = cosv[tok * pairs2 + j];
  let s = sinv[tok * pairs2 + j];
  let v = vec4<f32>(x[tok * pu(4u) + pu(3u) + rem]);
  out[gid] = vec4<real>(real(v.x * c.x - v.y * s.x), real(v.y * c.x + v.x * s.x),
                        real(v.z * c.y - v.w * s.y), real(v.w * c.y + v.z * s.y));
}

//@kernel k_rotary_t
// Rotary encoding with tables in storage type (LightGlue), strided x.
// Scalars: n, heads, pairs, x_off, x_stride.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read> cosv: array<real>;
@group(0) @binding(3) var<storage, read> sinv: array<real>;
@group(0) @binding(4) var<storage, read_write> out: array<real>;

fn run(gid: u32) {
  let pairs = pu(2u);
  let per_token = pu(1u) * pairs;
  if (gid >= pu(0u) * per_token) { return; }
  let tok = gid / per_token;
  let rem = gid % per_token;
  let j = rem % pairs;
  let c = f32(cosv[tok * pairs + j]);
  let s = f32(sinv[tok * pairs + j]);
  let in_idx = tok * pu(4u) + pu(3u) + 2u * rem;
  let a = f32(x[in_idx]);
  let b = f32(x[in_idx + 1u]);
  out[2u * gid] = real(a * c - b * s);
  out[2u * gid + 1u] = real(b * c + a * s);
}

//@kernel k_rotary_t_vec4
// Vectorized rotary encoding with storage-type tables (LightGlue), strided x.
// Scalars: n, heads, pairs2, x_off4, x_stride4.
@group(0) @binding(1) var<storage, read> x: array<vec4<real>>;
@group(0) @binding(2) var<storage, read> cosv: array<vec2<real>>;
@group(0) @binding(3) var<storage, read> sinv: array<vec2<real>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<real>>;

fn run(gid: u32) {
  let pairs2 = pu(2u);
  let per_token = pu(1u) * pairs2;
  if (gid >= pu(0u) * per_token) { return; }
  let tok = gid / per_token;
  let rem = gid % per_token;
  let j = rem % pairs2;
  let c = vec2<f32>(cosv[tok * pairs2 + j]);
  let s = vec2<f32>(sinv[tok * pairs2 + j]);
  let v = vec4<f32>(x[tok * pu(4u) + pu(3u) + rem]);
  out[gid] = vec4<real>(real(v.x * c.x - v.y * s.x), real(v.y * c.x + v.x * s.x),
                        real(v.z * c.y - v.w * s.y), real(v.w * c.y + v.z * s.y));
}

//@kernel k_gather_rows
// out[r] = x[rows[r]], whole rows of c values. Scalars: c, count.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read> rows: array<i32>;
@group(0) @binding(3) var<storage, read_write> out: array<real>;

fn run(gid: u32) {
  let c = pu(0u);
  if (gid >= c * pu(1u)) { return; }
  out[gid] = x[u32(rows[gid / c]) * c + gid % c];
}

//@kernel k_gather_rows_vec4
// Vectorized gather_rows for c % 4 == 0. Scalars: c4, count.
@group(0) @binding(1) var<storage, read> x: array<vec4<real>>;
@group(0) @binding(2) var<storage, read> rows: array<i32>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<real>>;

fn run(gid: u32) {
  let c4 = pu(0u);
  if (gid >= c4 * pu(1u)) { return; }
  out[gid] = x[u32(rows[gid / c4]) * c4 + gid % c4];
}

//@kernel k_lse_rows_sg
// Subgroup row LSE + precomputed ls0[r] = log_sigmoid(za[r]). 4 SGs (128 threads) = 4 rows/WG. Scalars: M, N.
//@subgroups
//@group_sg 128
@group(0) @binding(1) var<storage, read> s: array<f32>;
@group(0) @binding(2) var<storage, read> za: array<real>;
@group(0) @binding(3) var<storage, read_write> lse: array<f32>;
@group(0) @binding(4) var<storage, read_write> ls0: array<f32>;

fn group(g: u32, li: u32, sg: u32, lane: u32) {
  let M = pu(0u);
  let N = pu(1u);
  let r = g * 4u + sg;
  if (r >= M) { return; }
  let row = r * N;
  var top = kLowest;
  for (var j = lane; j < N; j += 32u) { top = max(top, s[row + j]); }
  top = subgroupMax(top);
  var sum = 0.0;
  for (var j = lane; j < N; j += 32u) { sum += exp(s[row + j] - top); }
  sum = subgroupAdd(sum);
  if (lane == 0u) {
    lse[r] = top + log(sum);
    ls0[r] = log_sigmoid(f32(za[r]));
  }
}

//@kernel k_lse_rows
// Fallback row LSE + ls0 without subgroups. Scalars: M, N. Groups: M.
//@group 128
@group(0) @binding(1) var<storage, read> s: array<f32>;
@group(0) @binding(2) var<storage, read> za: array<real>;
@group(0) @binding(3) var<storage, read_write> lse: array<f32>;
@group(0) @binding(4) var<storage, read_write> ls0: array<f32>;
var<workgroup> part: array<f32, 128>;
var<workgroup> result: f32;

fn reduce(v: f32, li: u32, take_max: bool) -> f32 {
  part[li] = v;
  workgroupBarrier();
  for (var k = 64u; k > 0u; k >>= 1u) {
    if (li < k) { part[li] = select(part[li] + part[li + k], max(part[li], part[li + k]), take_max); }
    workgroupBarrier();
  }
  if (li == 0u) { result = part[0]; }
  return workgroupUniformLoad(&result);
}

fn group(g: u32, li: u32) {
  let M = pu(0u);
  let N = pu(1u);
  if (g >= M) { return; }
  let row = g * N;
  var top = kLowest;
  for (var j = li; j < N; j += 128u) { top = max(top, s[row + j]); }
  top = reduce(top, li, true);
  var sum = 0.0;
  for (var j = li; j < N; j += 128u) { sum += exp(s[row + j] - top); }
  sum = reduce(sum, li, false);
  if (li == 0u) {
    lse[g] = top + log(sum);
    ls0[g] = log_sigmoid(f32(za[g]));
  }
}

//@kernel k_lse_cols
// Tiled column LSE + precomputed ls1[col]: ceil(N / 32) WGs of 256 threads (8 rows-slices x 32 coalesced cols).
// Scalars: M, N.
//@group 256
@group(0) @binding(1) var<storage, read> s: array<f32>;
@group(0) @binding(2) var<storage, read> zb: array<real>;
@group(0) @binding(3) var<storage, read_write> lse: array<f32>;
@group(0) @binding(4) var<storage, read_write> ls1: array<f32>;
var<workgroup> smax: array<f32, 256>;
var<workgroup> ssum: array<f32, 256>;

fn group(g: u32, li: u32) {
  let M = pu(0u);
  let N = pu(1u);
  let sid = li >> 5u;
  let lane = li & 31u;
  let col = g * 32u + lane;
  var top = kLowest;
  if (col < N) {
    for (var i = sid; i < M; i += 8u) { top = max(top, s[i * N + col]); }
  }
  smax[li] = top;
  workgroupBarrier();
  top = max(max(max(smax[lane], smax[32u + lane]), max(smax[64u + lane], smax[96u + lane])),
            max(max(smax[128u + lane], smax[160u + lane]), max(smax[192u + lane], smax[224u + lane])));
  var sum = 0.0;
  if (col < N) {
    for (var i = sid; i < M; i += 8u) { sum += exp(s[i * N + col] - top); }
  }
  ssum[li] = sum;
  workgroupBarrier();
  if (sid == 0u && col < N) {
    let tot = (ssum[lane] + ssum[32u + lane]) + (ssum[64u + lane] + ssum[96u + lane]) +
              (ssum[128u + lane] + ssum[160u + lane]) + (ssum[192u + lane] + ssum[224u + lane]);
    lse[col] = top + log(tot);
    ls1[col] = log_sigmoid(f32(zb[col]));
  }
}

//@kernel k_best_rows_sg
// Subgroup best column per row, writing into packed output buffer at offsets off_arg, off_val.
// 4 SGs (128 threads) = 4 rows/WG. Scalars: M, N, off_arg, off_val.
//@subgroups
//@group_sg 128
@group(0) @binding(1) var<storage, read> s: array<f32>;
@group(0) @binding(2) var<storage, read> row_lse: array<f32>;
@group(0) @binding(3) var<storage, read> col_lse: array<f32>;
@group(0) @binding(4) var<storage, read> ls0: array<f32>;
@group(0) @binding(5) var<storage, read> ls1: array<f32>;
@group(0) @binding(6) var<storage, read_write> packed: array<f32>;

fn group(g: u32, li: u32, sg: u32, lane: u32) {
  let M = pu(0u);
  let N = pu(1u);
  let r = g * 4u + sg;
  if (r >= M) { return; }
  let row = r * N;
  let lr = row_lse[r];
  let l0 = ls0[r];
  var top = kLowest;
  var at = N;
  for (var j = lane; j < N; j += 32u) {
    let sij = s[row + j];
    let v = ((sij - lr) + (sij - col_lse[j])) + (l0 + ls1[j]);
    if (v > top) { top = v; at = j; }
  }
  let m = subgroupMax(top);
  let arg = subgroupMin(select(N, at, top == m));
  if (lane == 0u) {
    packed[pu(2u) + r] = f32(arg);
    packed[pu(3u) + r] = m;
  }
}

//@kernel k_best_rows
// Fallback best column per row without subgroups, writing into packed output buffer.
// Scalars: M, N, off_arg, off_val. Groups: M.
//@group 128
@group(0) @binding(1) var<storage, read> s: array<f32>;
@group(0) @binding(2) var<storage, read> row_lse: array<f32>;
@group(0) @binding(3) var<storage, read> col_lse: array<f32>;
@group(0) @binding(4) var<storage, read> ls0: array<f32>;
@group(0) @binding(5) var<storage, read> ls1: array<f32>;
@group(0) @binding(6) var<storage, read_write> packed: array<f32>;
var<workgroup> fpart: array<f32, 128>;
var<workgroup> ipart: array<u32, 128>;

fn group(g: u32, li: u32) {
  let M = pu(0u);
  let N = pu(1u);
  if (g >= M) { return; }
  let row = g * N;
  let lr = row_lse[g];
  let l0 = ls0[g];
  var top = kLowest;
  var at = N;
  for (var j = li; j < N; j += 128u) {
    let sij = s[row + j];
    let v = ((sij - lr) + (sij - col_lse[j])) + (l0 + ls1[j]);
    if (v > top) { top = v; at = j; }
  }
  fpart[li] = top;
  ipart[li] = at;
  workgroupBarrier();
  for (var k = 64u; k > 0u; k >>= 1u) {
    if (li < k) {
      let o = li + k;
      if (fpart[o] > fpart[li] || (fpart[o] == fpart[li] && ipart[o] < ipart[li])) {
        fpart[li] = fpart[o];
        ipart[li] = ipart[o];
      }
    }
    workgroupBarrier();
  }
  if (li == 0u) {
    packed[pu(2u) + g] = f32(ipart[0]);
    packed[pu(3u) + g] = fpart[0];
  }
}

//@kernel k_best_cols
// Tiled best row per column (8 row-slices x 32 coalesced cols), writing into packed output buffer.
// Scalars: M, N, off_arg, off_val. Groups: ceil(N / 32).
//@group 256
@group(0) @binding(1) var<storage, read> s: array<f32>;
@group(0) @binding(2) var<storage, read> row_lse: array<f32>;
@group(0) @binding(3) var<storage, read> col_lse: array<f32>;
@group(0) @binding(4) var<storage, read> ls0: array<f32>;
@group(0) @binding(5) var<storage, read> ls1: array<f32>;
@group(0) @binding(6) var<storage, read_write> packed: array<f32>;
var<workgroup> sval: array<f32, 256>;
var<workgroup> sarg: array<u32, 256>;

fn group(g: u32, li: u32) {
  let M = pu(0u);
  let N = pu(1u);
  let sid = li >> 5u;
  let lane = li & 31u;
  let col = g * 32u + lane;
  var top = kLowest;
  var at = M;
  if (col < N) {
    let lc = col_lse[col];
    let l1 = ls1[col];
    for (var i = sid; i < M; i += 8u) {
      let sij = s[i * N + col];
      let v = ((sij - row_lse[i]) + (sij - lc)) + (ls0[i] + l1);
      if (v > top) { top = v; at = i; }
    }
  }
  sval[li] = top;
  sarg[li] = at;
  workgroupBarrier();
  if (sid == 0u && col < N) {
    var bv = sval[lane];
    var ba = sarg[lane];
    for (var k = 1u; k < 8u; k++) {
      let v = sval[k * 32u + lane];
      let a = sarg[k * 32u + lane];
      if (v > bv || (v == bv && a < ba)) { bv = v; ba = a; }
    }
    packed[pu(2u) + col] = f32(ba);
    packed[pu(3u) + col] = bv;
  }
}

//@kernel k_sample
// Bilinear samples at points in [-1, 1], border clamped. Scalars: h, w, c, n.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read> pts: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<real>;

fn run(gid: u32) {
  let h = pi(0u);
  let w = pi(1u);
  let c = pi(2u);
  if (gid >= u32(pi(3u) * c)) { return; }
  let i = i32(gid) / c;
  let ch = i32(gid) % c;
  let fx = clamp((pts[2 * i] + 1.0) * 0.5 * f32(w) - 0.5, 0.0, f32(w - 1));
  let fy = clamp((pts[2 * i + 1] + 1.0) * 0.5 * f32(h) - 0.5, 0.0, f32(h - 1));
  let x0 = i32(fx);
  let y0 = i32(fy);
  let x1 = min(x0 + 1, w - 1);
  let y1 = min(y0 + 1, h - 1);
  let tx = fx - f32(x0);
  let ty = fy - f32(y0);
  let p00 = f32(x[u32((y0 * w + x0) * c + ch)]);
  let p01 = f32(x[u32((y0 * w + x1) * c + ch)]);
  let p10 = f32(x[u32((y1 * w + x0) * c + ch)]);
  let p11 = f32(x[u32((y1 * w + x1) * c + ch)]);
  out[gid] = real(p00 * (1.0 - tx) * (1.0 - ty) + p01 * tx * (1.0 - ty) + p10 * (1.0 - tx) * ty + p11 * tx * ty);
}

//@kernel k_sample_vec4
// Vectorized bilinear samples for c % 4 == 0. Scalars: h, w, c4, n.
@group(0) @binding(1) var<storage, read> x: array<vec4<real>>;
@group(0) @binding(2) var<storage, read> pts: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<real>>;

fn run(gid: u32) {
  let h = pi(0u);
  let w = pi(1u);
  let c4 = pi(2u);
  if (gid >= u32(pi(3u) * c4)) { return; }
  let i = i32(gid) / c4;
  let q = i32(gid) % c4;
  let pt = pts[i];
  let fx = clamp((pt.x + 1.0) * 0.5 * f32(w) - 0.5, 0.0, f32(w - 1));
  let fy = clamp((pt.y + 1.0) * 0.5 * f32(h) - 0.5, 0.0, f32(h - 1));
  let x0 = i32(fx);
  let y0 = i32(fy);
  let x1 = min(x0 + 1, w - 1);
  let y1 = min(y0 + 1, h - 1);
  let tx = fx - f32(x0);
  let ty = fy - f32(y0);
  let p00 = vec4<f32>(x[u32((y0 * w + x0) * c4 + q)]);
  let p01 = vec4<f32>(x[u32((y0 * w + x1) * c4 + q)]);
  let p10 = vec4<f32>(x[u32((y1 * w + x0) * c4 + q)]);
  let p11 = vec4<f32>(x[u32((y1 * w + x1) * c4 + q)]);
  out[gid] = vec4<real>(p00 * (1.0 - tx) * (1.0 - ty) + p01 * tx * (1.0 - ty) + p10 * (1.0 - tx) * ty + p11 * tx * ty);
}

//@kernel k_attnh_fast
// Zero-transpose FP16 Flash Attention (D = 64) with subgroups + outer-product vec4<f16> FMA.
// Supports strided q, k, v (offsets/strides in units of 8 halves = 16 bytes) so zero-copy slices need no copy.
// 8 x 16 = 128 threads/WG: 64 queries x 64 keys/tile. Scalars: P, S, heads, q_off8, q_str8, k_off8, k_str8, v_off8, v_str8.
//@subgroups
//@group_sg 128
@group(0) @binding(1) var<storage, read> q: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> k: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> v: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<u32>>;
var<workgroup> sw: array<vec4<u32>, 64 * 8>;

fn h0(x: vec4<u32>) -> vec4<f16> { return bitcast<vec4<f16>>(x.xy); }
fn h1(x: vec4<u32>) -> vec4<f16> { return bitcast<vec4<f16>>(x.zw); }
fn pack8(a: vec4<f16>, b: vec4<f16>) -> vec4<u32> { return vec4<u32>(bitcast<vec2<u32>>(a), bitcast<vec2<u32>>(b)); }

fn max8(v: vec4<f32>) -> vec4<f32> {
  var r = max(v, subgroupShuffleXor(v, 4u));
  r = max(r, subgroupShuffleXor(r, 2u));
  return max(r, subgroupShuffleXor(r, 1u));
}
fn sum8(v: vec4<f32>) -> vec4<f32> {
  var r = v + subgroupShuffleXor(v, 4u);
  r = r + subgroupShuffleXor(r, 2u);
  return r + subgroupShuffleXor(r, 1u);
}

fn group(g: u32, li: u32, sg: u32, lane: u32) {
  let Pq = pu(0u);
  let S = pu(1u);
  let heads = pu(2u);
  let q_off8 = pu(3u); let q_str8 = pu(4u);
  let k_off8 = pu(5u); let k_str8 = pu(6u);
  let v_off8 = pu(7u); let v_str8 = pu(8u);
  let pblocks = (Pq + 63u) >> 6u;
  if (g >= heads * pblocks) { return; }
  let hd = g / pblocks;
  let p0 = (g % pblocks) * 64u;
  let tx = li & 7u;
  let ty = li >> 3u;
  let qh = q_off8 + hd * 8u;
  let kh = k_off8 + hd * 8u;
  let vh = v_off8 + hd * 8u;

  let qb0 = min(p0 + ty + 0u, Pq - 1u) * q_str8 + qh;
  let qb1 = min(p0 + ty + 16u, Pq - 1u) * q_str8 + qh;
  let qb2 = min(p0 + ty + 32u, Pq - 1u) * q_str8 + qh;
  let qb3 = min(p0 + ty + 48u, Pq - 1u) * q_str8 + qh;

  var o0a = vec4<f32>(0.0); var o0b = vec4<f32>(0.0);
  var o1a = vec4<f32>(0.0); var o1b = vec4<f32>(0.0);
  var o2a = vec4<f32>(0.0); var o2b = vec4<f32>(0.0);
  var o3a = vec4<f32>(0.0); var o3b = vec4<f32>(0.0);
  var top = vec4<f32>(kLowest);
  var part = vec4<f32>(0.0);
  let sc = 0.125;

  for (var s0 = 0u; s0 < S; s0 += 64u) {
    let kbase = s0 + tx * 8u;
    let kb0 = min(kbase + 0u, S - 1u) * k_str8 + kh;
    let kb1 = min(kbase + 1u, S - 1u) * k_str8 + kh;
    let kb2 = min(kbase + 2u, S - 1u) * k_str8 + kh;
    let kb3 = min(kbase + 3u, S - 1u) * k_str8 + kh;
    let kb4 = min(kbase + 4u, S - 1u) * k_str8 + kh;
    let kb5 = min(kbase + 5u, S - 1u) * k_str8 + kh;
    let kb6 = min(kbase + 6u, S - 1u) * k_str8 + kh;
    let kb7 = min(kbase + 7u, S - 1u) * k_str8 + kh;

    var l0a = vec4<f32>(0.0); var l0b = vec4<f32>(0.0);
    var l1a = vec4<f32>(0.0); var l1b = vec4<f32>(0.0);
    var l2a = vec4<f32>(0.0); var l2b = vec4<f32>(0.0);
    var l3a = vec4<f32>(0.0); var l3b = vec4<f32>(0.0);
    for (var j = 0u; j < 8u; j++) {
      let a0 = q[qb0 + j]; let a1 = q[qb1 + j]; let a2 = q[qb2 + j]; let a3 = q[qb3 + j];
      let a0_0 = h0(a0); let a0_1 = h1(a0); let a1_0 = h0(a1); let a1_1 = h1(a1);
      let a2_0 = h0(a2); let a2_1 = h1(a2); let a3_0 = h0(a3); let a3_1 = h1(a3);
      let b0 = k[kb0 + j]; let b1 = k[kb1 + j]; let b2 = k[kb2 + j]; let b3 = k[kb3 + j];
      let b0_0 = h0(b0); let b0_1 = h1(b0); let b1_0 = h0(b1); let b1_1 = h1(b1);
      let b2_0 = h0(b2); let b2_1 = h1(b2); let b3_0 = h0(b3); let b3_1 = h1(b3);
      l0a += vec4<f32>(f32(dot(a0_0,b0_0)+dot(a0_1,b0_1)), f32(dot(a0_0,b1_0)+dot(a0_1,b1_1)), f32(dot(a0_0,b2_0)+dot(a0_1,b2_1)), f32(dot(a0_0,b3_0)+dot(a0_1,b3_1)));
      l1a += vec4<f32>(f32(dot(a1_0,b0_0)+dot(a1_1,b0_1)), f32(dot(a1_0,b1_0)+dot(a1_1,b1_1)), f32(dot(a1_0,b2_0)+dot(a1_1,b2_1)), f32(dot(a1_0,b3_0)+dot(a1_1,b3_1)));
      l2a += vec4<f32>(f32(dot(a2_0,b0_0)+dot(a2_1,b0_1)), f32(dot(a2_0,b1_0)+dot(a2_1,b1_1)), f32(dot(a2_0,b2_0)+dot(a2_1,b2_1)), f32(dot(a2_0,b3_0)+dot(a2_1,b3_1)));
      l3a += vec4<f32>(f32(dot(a3_0,b0_0)+dot(a3_1,b0_1)), f32(dot(a3_0,b1_0)+dot(a3_1,b1_1)), f32(dot(a3_0,b2_0)+dot(a3_1,b2_1)), f32(dot(a3_0,b3_0)+dot(a3_1,b3_1)));
      let b4 = k[kb4 + j]; let b5 = k[kb5 + j]; let b6 = k[kb6 + j]; let b7 = k[kb7 + j];
      let b4_0 = h0(b4); let b4_1 = h1(b4); let b5_0 = h0(b5); let b5_1 = h1(b5);
      let b6_0 = h0(b6); let b6_1 = h1(b6); let b7_0 = h0(b7); let b7_1 = h1(b7);
      l0b += vec4<f32>(f32(dot(a0_0,b4_0)+dot(a0_1,b4_1)), f32(dot(a0_0,b5_0)+dot(a0_1,b5_1)), f32(dot(a0_0,b6_0)+dot(a0_1,b6_1)), f32(dot(a0_0,b7_0)+dot(a0_1,b7_1)));
      l1b += vec4<f32>(f32(dot(a1_0,b4_0)+dot(a1_1,b4_1)), f32(dot(a1_0,b5_0)+dot(a1_1,b5_1)), f32(dot(a1_0,b6_0)+dot(a1_1,b6_1)), f32(dot(a1_0,b7_0)+dot(a1_1,b7_1)));
      l2b += vec4<f32>(f32(dot(a2_0,b4_0)+dot(a2_1,b4_1)), f32(dot(a2_0,b5_0)+dot(a2_1,b5_1)), f32(dot(a2_0,b6_0)+dot(a2_1,b6_1)), f32(dot(a2_0,b7_0)+dot(a2_1,b7_1)));
      l3b += vec4<f32>(f32(dot(a3_0,b4_0)+dot(a3_1,b4_1)), f32(dot(a3_0,b5_0)+dot(a3_1,b5_1)), f32(dot(a3_0,b6_0)+dot(a3_1,b6_1)), f32(dot(a3_0,b7_0)+dot(a3_1,b7_1)));
    }
    let val_a = vec4<u32>(kbase) + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(S);
    let val_b = vec4<u32>(kbase) + vec4<u32>(4u, 5u, 6u, 7u) < vec4<u32>(S);
    let f0a = select(vec4<f32>(kLowest), l0a * sc, val_a);
    let f0b = select(vec4<f32>(kLowest), l0b * sc, val_b);
    let f1a = select(vec4<f32>(kLowest), l1a * sc, val_a);
    let f1b = select(vec4<f32>(kLowest), l1b * sc, val_b);
    let f2a = select(vec4<f32>(kLowest), l2a * sc, val_a);
    let f2b = select(vec4<f32>(kLowest), l2b * sc, val_b);
    let f3a = select(vec4<f32>(kLowest), l3a * sc, val_a);
    let f3b = select(vec4<f32>(kLowest), l3b * sc, val_b);
    let m0 = max(f0a, f0b); let m1 = max(f1a, f1b); let m2 = max(f2a, f2b); let m3 = max(f3a, f3b);
    let rmax = vec4<f32>(max(max(m0.x,m0.y),max(m0.z,m0.w)), max(max(m1.x,m1.y),max(m1.z,m1.w)),
                         max(max(m2.x,m2.y),max(m2.z,m2.w)), max(max(m3.x,m3.y),max(m3.z,m3.w)));
    let grown = max(top, max8(rmax));
    let shrink = exp(top - grown);
    top = grown;
    part *= shrink;
    o0a *= shrink.x; o0b *= shrink.x; o1a *= shrink.y; o1b *= shrink.y;
    o2a *= shrink.z; o2b *= shrink.z; o3a *= shrink.w; o3b *= shrink.w;
    let w0a = select(vec4<f32>(0.0), exp(f0a - vec4<f32>(top.x)), val_a);
    let w0b = select(vec4<f32>(0.0), exp(f0b - vec4<f32>(top.x)), val_b);
    let w1a = select(vec4<f32>(0.0), exp(f1a - vec4<f32>(top.y)), val_a);
    let w1b = select(vec4<f32>(0.0), exp(f1b - vec4<f32>(top.y)), val_b);
    let w2a = select(vec4<f32>(0.0), exp(f2a - vec4<f32>(top.z)), val_a);
    let w2b = select(vec4<f32>(0.0), exp(f2b - vec4<f32>(top.z)), val_b);
    let w3a = select(vec4<f32>(0.0), exp(f3a - vec4<f32>(top.w)), val_a);
    let w3b = select(vec4<f32>(0.0), exp(f3b - vec4<f32>(top.w)), val_b);
    part += vec4<f32>(dot(w0a + w0b, vec4<f32>(1.0)), dot(w1a + w1b, vec4<f32>(1.0)),
                      dot(w2a + w2b, vec4<f32>(1.0)), dot(w3a + w3b, vec4<f32>(1.0)));
    sw[(ty + 0u) * 8u + tx] = pack8(vec4<f16>(w0a), vec4<f16>(w0b));
    sw[(ty + 16u) * 8u + tx] = pack8(vec4<f16>(w1a), vec4<f16>(w1b));
    sw[(ty + 32u) * 8u + tx] = pack8(vec4<f16>(w2a), vec4<f16>(w2b));
    sw[(ty + 48u) * 8u + tx] = pack8(vec4<f16>(w3a), vec4<f16>(w3b));
    workgroupBarrier();

    let vcol = vh + tx;
    let t_end = min(8u, (S - s0 + 7u) >> 3u);
    for (var t = 0u; t < t_end; t++) {
      var s0a = vec4<f16>(0.0h); var s0b = vec4<f16>(0.0h);
      var s1a = vec4<f16>(0.0h); var s1b = vec4<f16>(0.0h);
      var s2a = vec4<f16>(0.0h); var s2b = vec4<f16>(0.0h);
      var s3a = vec4<f16>(0.0h); var s3b = vec4<f16>(0.0h);
      let p0v = sw[(ty + 0u) * 8u + t]; let p1v = sw[(ty + 16u) * 8u + t];
      let p2v = sw[(ty + 32u) * 8u + t]; let p3v = sw[(ty + 48u) * 8u + t];
      let p0_0 = h0(p0v); let p0_1 = h1(p0v); let p1_0 = h0(p1v); let p1_1 = h1(p1v);
      let p2_0 = h0(p2v); let p2_1 = h1(p2v); let p3_0 = h0(p3v); let p3_1 = h1(p3v);
      let sb = s0 + t * 8u;
      if (sb + 8u <= S) {
        { let vv = v[(sb+0u)*v_str8+vcol]; let va = h0(vv); let vb = h1(vv);
          s0a=vec4<f16>(p0_0.x)*va; s0b=vec4<f16>(p0_0.x)*vb;
          s1a=vec4<f16>(p1_0.x)*va; s1b=vec4<f16>(p1_0.x)*vb;
          s2a=vec4<f16>(p2_0.x)*va; s2b=vec4<f16>(p2_0.x)*vb;
          s3a=vec4<f16>(p3_0.x)*va; s3b=vec4<f16>(p3_0.x)*vb; }
        { let vv = v[(sb+1u)*v_str8+vcol]; let va = h0(vv); let vb = h1(vv);
          s0a=fma(vec4<f16>(p0_0.y),va,s0a); s0b=fma(vec4<f16>(p0_0.y),vb,s0b);
          s1a=fma(vec4<f16>(p1_0.y),va,s1a); s1b=fma(vec4<f16>(p1_0.y),vb,s1b);
          s2a=fma(vec4<f16>(p2_0.y),va,s2a); s2b=fma(vec4<f16>(p2_0.y),vb,s2b);
          s3a=fma(vec4<f16>(p3_0.y),va,s3a); s3b=fma(vec4<f16>(p3_0.y),vb,s3b); }
        { let vv = v[(sb+2u)*v_str8+vcol]; let va = h0(vv); let vb = h1(vv);
          s0a=fma(vec4<f16>(p0_0.z),va,s0a); s0b=fma(vec4<f16>(p0_0.z),vb,s0b);
          s1a=fma(vec4<f16>(p1_0.z),va,s1a); s1b=fma(vec4<f16>(p1_0.z),vb,s1b);
          s2a=fma(vec4<f16>(p2_0.z),va,s2a); s2b=fma(vec4<f16>(p2_0.z),vb,s2b);
          s3a=fma(vec4<f16>(p3_0.z),va,s3a); s3b=fma(vec4<f16>(p3_0.z),vb,s3b); }
        { let vv = v[(sb+3u)*v_str8+vcol]; let va = h0(vv); let vb = h1(vv);
          s0a=fma(vec4<f16>(p0_0.w),va,s0a); s0b=fma(vec4<f16>(p0_0.w),vb,s0b);
          s1a=fma(vec4<f16>(p1_0.w),va,s1a); s1b=fma(vec4<f16>(p1_0.w),vb,s1b);
          s2a=fma(vec4<f16>(p2_0.w),va,s2a); s2b=fma(vec4<f16>(p2_0.w),vb,s2b);
          s3a=fma(vec4<f16>(p3_0.w),va,s3a); s3b=fma(vec4<f16>(p3_0.w),vb,s3b); }
        { let vv = v[(sb+4u)*v_str8+vcol]; let va = h0(vv); let vb = h1(vv);
          s0a=fma(vec4<f16>(p0_1.x),va,s0a); s0b=fma(vec4<f16>(p0_1.x),vb,s0b);
          s1a=fma(vec4<f16>(p1_1.x),va,s1a); s1b=fma(vec4<f16>(p1_1.x),vb,s1b);
          s2a=fma(vec4<f16>(p2_1.x),va,s2a); s2b=fma(vec4<f16>(p2_1.x),vb,s2b);
          s3a=fma(vec4<f16>(p3_1.x),va,s3a); s3b=fma(vec4<f16>(p3_1.x),vb,s3b); }
        { let vv = v[(sb+5u)*v_str8+vcol]; let va = h0(vv); let vb = h1(vv);
          s0a=fma(vec4<f16>(p0_1.y),va,s0a); s0b=fma(vec4<f16>(p0_1.y),vb,s0b);
          s1a=fma(vec4<f16>(p1_1.y),va,s1a); s1b=fma(vec4<f16>(p1_1.y),vb,s1b);
          s2a=fma(vec4<f16>(p2_1.y),va,s2a); s2b=fma(vec4<f16>(p2_1.y),vb,s2b);
          s3a=fma(vec4<f16>(p3_1.y),va,s3a); s3b=fma(vec4<f16>(p3_1.y),vb,s3b); }
        { let vv = v[(sb+6u)*v_str8+vcol]; let va = h0(vv); let vb = h1(vv);
          s0a=fma(vec4<f16>(p0_1.z),va,s0a); s0b=fma(vec4<f16>(p0_1.z),vb,s0b);
          s1a=fma(vec4<f16>(p1_1.z),va,s1a); s1b=fma(vec4<f16>(p1_1.z),vb,s1b);
          s2a=fma(vec4<f16>(p2_1.z),va,s2a); s2b=fma(vec4<f16>(p2_1.z),vb,s2b);
          s3a=fma(vec4<f16>(p3_1.z),va,s3a); s3b=fma(vec4<f16>(p3_1.z),vb,s3b); }
        { let vv = v[(sb+7u)*v_str8+vcol]; let va = h0(vv); let vb = h1(vv);
          s0a=fma(vec4<f16>(p0_1.w),va,s0a); s0b=fma(vec4<f16>(p0_1.w),vb,s0b);
          s1a=fma(vec4<f16>(p1_1.w),va,s1a); s1b=fma(vec4<f16>(p1_1.w),vb,s1b);
          s2a=fma(vec4<f16>(p2_1.w),va,s2a); s2b=fma(vec4<f16>(p2_1.w),vb,s2b);
          s3a=fma(vec4<f16>(p3_1.w),va,s3a); s3b=fma(vec4<f16>(p3_1.w),vb,s3b); }
      } else {
        for (var u = 0u; u < S - sb; u++) {
          let vv = v[(sb + u) * v_str8 + vcol]; let va = h0(vv); let vb = h1(vv);
          let w0 = select(p0_1[u & 3u], p0_0[u & 3u], u < 4u);
          let w1 = select(p1_1[u & 3u], p1_0[u & 3u], u < 4u);
          let w2 = select(p2_1[u & 3u], p2_0[u & 3u], u < 4u);
          let w3 = select(p3_1[u & 3u], p3_0[u & 3u], u < 4u);
          s0a=fma(vec4<f16>(w0),va,s0a); s0b=fma(vec4<f16>(w0),vb,s0b);
          s1a=fma(vec4<f16>(w1),va,s1a); s1b=fma(vec4<f16>(w1),vb,s1b);
          s2a=fma(vec4<f16>(w2),va,s2a); s2b=fma(vec4<f16>(w2),vb,s2b);
          s3a=fma(vec4<f16>(w3),va,s3a); s3b=fma(vec4<f16>(w3),vb,s3b);
        }
      }
      o0a += vec4<f32>(s0a); o0b += vec4<f32>(s0b);
      o1a += vec4<f32>(s1a); o1b += vec4<f32>(s1b);
      o2a += vec4<f32>(s2a); o2b += vec4<f32>(s2b);
      o3a += vec4<f32>(s3a); o3b += vec4<f32>(s3b);
    }
    workgroupBarrier();
  }
  let inv = vec4<f32>(1.0) / sum8(part);
  let C8 = heads * 8u;
  if (p0 + ty + 0u < Pq) { out[(p0 + ty + 0u) * C8 + hd * 8u + tx] = pack8(vec4<f16>(o0a * inv.x), vec4<f16>(o0b * inv.x)); }
  if (p0 + ty + 16u < Pq) { out[(p0 + ty + 16u) * C8 + hd * 8u + tx] = pack8(vec4<f16>(o1a * inv.y), vec4<f16>(o1b * inv.y)); }
  if (p0 + ty + 32u < Pq) { out[(p0 + ty + 32u) * C8 + hd * 8u + tx] = pack8(vec4<f16>(o2a * inv.z), vec4<f16>(o2b * inv.z)); }
  if (p0 + ty + 48u < Pq) { out[(p0 + ty + 48u) * C8 + hd * 8u + tx] = pack8(vec4<f16>(o3a * inv.w), vec4<f16>(o3b * inv.w)); }
}

//@kernel k_attn_sgm_f32
// Hardware subgroup_matrix FP32 Flash Attention (D = 64, P >= 16, S >= 64), zero V transpose, supports strided q/k/v.
// 1 SG (32 threads) per WG computes 16 queries x 64 head dim, walking 64 keys per tile.
// Scalars: P, S, heads, q_off, q_stride, k_off, k_stride, v_off, v_stride. Groups: heads * ceil(P / 16).
//@sgm
//@group_sg 32
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
var<workgroup> sm_p: array<f32, 16 * 64>;
var<workgroup> sm_o: array<f32, 8 * 32>;
var<workgroup> rtop: array<f32, 16>;
var<workgroup> rsum: array<f32, 16>;
var<workgroup> rsh: array<f32, 16>;
var<workgroup> wg_grew: u32;

fn rescale4(a: subgroup_matrix_result<f32, 8, 8>, b: subgroup_matrix_result<f32, 8, 8>,
            c: subgroup_matrix_result<f32, 8, 8>, d: subgroup_matrix_result<f32, 8, 8>,
            rbase: u32, lane: u32) {
  subgroupMatrixStore(&sm_o, 0u, a, false, 32u);
  subgroupMatrixStore(&sm_o, 8u, b, false, 32u);
  subgroupMatrixStore(&sm_o, 16u, c, false, 32u);
  subgroupMatrixStore(&sm_o, 24u, d, false, 32u);
  workgroupBarrier();
  for (var r = 0u; r < 8u; r++) { sm_o[r * 32u + lane] *= rsh[rbase + r]; }
  workgroupBarrier();
}

fn group(g: u32, li: u32, sg: u32, lane: u32) {
  let Pq = pu(0u);
  let S = pu(1u);
  let heads = pu(2u);
  let q_off = pu(3u); let q_str = pu(4u);
  let k_off = pu(5u); let k_str = pu(6u);
  let v_off = pu(7u); let v_str = pu(8u);
  let C = heads * 64u;
  let pblocks = (Pq + 15u) >> 4u;
  if (g >= heads * pblocks) { return; }
  let hd = g / pblocks;
  let pb = g % pblocks;
  let r_orig = pb * 16u;
  let r_load = min(r_orig, Pq - 16u);
  let qh = q_off + hd * 64u;
  let kh = k_off + hd * 64u;
  let vh = v_off + hd * 64u;

  var o00 = subgroup_matrix_result<f32, 8, 8>(); var o01 = subgroup_matrix_result<f32, 8, 8>();
  var o02 = subgroup_matrix_result<f32, 8, 8>(); var o03 = subgroup_matrix_result<f32, 8, 8>();
  var o04 = subgroup_matrix_result<f32, 8, 8>(); var o05 = subgroup_matrix_result<f32, 8, 8>();
  var o06 = subgroup_matrix_result<f32, 8, 8>(); var o07 = subgroup_matrix_result<f32, 8, 8>();
  var o10 = subgroup_matrix_result<f32, 8, 8>(); var o11 = subgroup_matrix_result<f32, 8, 8>();
  var o12 = subgroup_matrix_result<f32, 8, 8>(); var o13 = subgroup_matrix_result<f32, 8, 8>();
  var o14 = subgroup_matrix_result<f32, 8, 8>(); var o15 = subgroup_matrix_result<f32, 8, 8>();
  var o16 = subgroup_matrix_result<f32, 8, 8>(); var o17 = subgroup_matrix_result<f32, 8, 8>();

  if (lane < 16u) { rtop[lane] = kLowest; rsum[lane] = 0.0; }
  workgroupBarrier();
  let sc = 0.125;

  for (var s0 = 0u; s0 < S; s0 += 64u) {
    let s_load = min(s0, S - 64u);
    // Keys 0..31
    {
      var l00 = subgroup_matrix_result<f32, 8, 8>(); var l01 = subgroup_matrix_result<f32, 8, 8>();
      var l02 = subgroup_matrix_result<f32, 8, 8>(); var l03 = subgroup_matrix_result<f32, 8, 8>();
      var l10 = subgroup_matrix_result<f32, 8, 8>(); var l11 = subgroup_matrix_result<f32, 8, 8>();
      var l12 = subgroup_matrix_result<f32, 8, 8>(); var l13 = subgroup_matrix_result<f32, 8, 8>();
      for (var d = 0u; d < 64u; d += 16u) {
        let qa0 = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&q, (r_load + 0u) * q_str + qh + d, false, q_str);
        let qa1 = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&q, (r_load + 8u) * q_str + qh + d, false, q_str);
        let kb0 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&k, (s_load + 0u) * k_str + kh + d, true, k_str);
        let kb1 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&k, (s_load + 8u) * k_str + kh + d, true, k_str);
        let kb2 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&k, (s_load + 16u) * k_str + kh + d, true, k_str);
        let kb3 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&k, (s_load + 24u) * k_str + kh + d, true, k_str);
        l00 = subgroupMatrixMultiplyAccumulate(qa0, kb0, l00); l01 = subgroupMatrixMultiplyAccumulate(qa0, kb1, l01);
        l02 = subgroupMatrixMultiplyAccumulate(qa0, kb2, l02); l03 = subgroupMatrixMultiplyAccumulate(qa0, kb3, l03);
        l10 = subgroupMatrixMultiplyAccumulate(qa1, kb0, l10); l11 = subgroupMatrixMultiplyAccumulate(qa1, kb1, l11);
        l12 = subgroupMatrixMultiplyAccumulate(qa1, kb2, l12); l13 = subgroupMatrixMultiplyAccumulate(qa1, kb3, l13);

        let d2 = d + 8u;
        let qa0b = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&q, (r_load + 0u) * q_str + qh + d2, false, q_str);
        let qa1b = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&q, (r_load + 8u) * q_str + qh + d2, false, q_str);
        let kb0b = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&k, (s_load + 0u) * k_str + kh + d2, true, k_str);
        let kb1b = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&k, (s_load + 8u) * k_str + kh + d2, true, k_str);
        let kb2b = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&k, (s_load + 16u) * k_str + kh + d2, true, k_str);
        let kb3b = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&k, (s_load + 24u) * k_str + kh + d2, true, k_str);
        l00 = subgroupMatrixMultiplyAccumulate(qa0b, kb0b, l00); l01 = subgroupMatrixMultiplyAccumulate(qa0b, kb1b, l01);
        l02 = subgroupMatrixMultiplyAccumulate(qa0b, kb2b, l02); l03 = subgroupMatrixMultiplyAccumulate(qa0b, kb3b, l03);
        l10 = subgroupMatrixMultiplyAccumulate(qa1b, kb0b, l10); l11 = subgroupMatrixMultiplyAccumulate(qa1b, kb1b, l11);
        l12 = subgroupMatrixMultiplyAccumulate(qa1b, kb2b, l12); l13 = subgroupMatrixMultiplyAccumulate(qa1b, kb3b, l13);
      }
      subgroupMatrixStore(&sm_p, 0u * 64u + 0u, l00, false, 64u);
      subgroupMatrixStore(&sm_p, 0u * 64u + 8u, l01, false, 64u);
      subgroupMatrixStore(&sm_p, 0u * 64u + 16u, l02, false, 64u);
      subgroupMatrixStore(&sm_p, 0u * 64u + 24u, l03, false, 64u);
      subgroupMatrixStore(&sm_p, 8u * 64u + 0u, l10, false, 64u);
      subgroupMatrixStore(&sm_p, 8u * 64u + 8u, l11, false, 64u);
      subgroupMatrixStore(&sm_p, 8u * 64u + 16u, l12, false, 64u);
      subgroupMatrixStore(&sm_p, 8u * 64u + 24u, l13, false, 64u);
    }
    // Keys 32..63
    {
      var l00 = subgroup_matrix_result<f32, 8, 8>(); var l01 = subgroup_matrix_result<f32, 8, 8>();
      var l02 = subgroup_matrix_result<f32, 8, 8>(); var l03 = subgroup_matrix_result<f32, 8, 8>();
      var l10 = subgroup_matrix_result<f32, 8, 8>(); var l11 = subgroup_matrix_result<f32, 8, 8>();
      var l12 = subgroup_matrix_result<f32, 8, 8>(); var l13 = subgroup_matrix_result<f32, 8, 8>();
      for (var d = 0u; d < 64u; d += 16u) {
        let qa0 = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&q, (r_load + 0u) * q_str + qh + d, false, q_str);
        let qa1 = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&q, (r_load + 8u) * q_str + qh + d, false, q_str);
        let kb0 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&k, (s_load + 32u) * k_str + kh + d, true, k_str);
        let kb1 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&k, (s_load + 40u) * k_str + kh + d, true, k_str);
        let kb2 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&k, (s_load + 48u) * k_str + kh + d, true, k_str);
        let kb3 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&k, (s_load + 56u) * k_str + kh + d, true, k_str);
        l00 = subgroupMatrixMultiplyAccumulate(qa0, kb0, l00); l01 = subgroupMatrixMultiplyAccumulate(qa0, kb1, l01);
        l02 = subgroupMatrixMultiplyAccumulate(qa0, kb2, l02); l03 = subgroupMatrixMultiplyAccumulate(qa0, kb3, l03);
        l10 = subgroupMatrixMultiplyAccumulate(qa1, kb0, l10); l11 = subgroupMatrixMultiplyAccumulate(qa1, kb1, l11);
        l12 = subgroupMatrixMultiplyAccumulate(qa1, kb2, l12); l13 = subgroupMatrixMultiplyAccumulate(qa1, kb3, l13);

        let d2 = d + 8u;
        let qa0b = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&q, (r_load + 0u) * q_str + qh + d2, false, q_str);
        let qa1b = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&q, (r_load + 8u) * q_str + qh + d2, false, q_str);
        let kb0b = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&k, (s_load + 32u) * k_str + kh + d2, true, k_str);
        let kb1b = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&k, (s_load + 40u) * k_str + kh + d2, true, k_str);
        let kb2b = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&k, (s_load + 48u) * k_str + kh + d2, true, k_str);
        let kb3b = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&k, (s_load + 56u) * k_str + kh + d2, true, k_str);
        l00 = subgroupMatrixMultiplyAccumulate(qa0b, kb0b, l00); l01 = subgroupMatrixMultiplyAccumulate(qa0b, kb1b, l01);
        l02 = subgroupMatrixMultiplyAccumulate(qa0b, kb2b, l02); l03 = subgroupMatrixMultiplyAccumulate(qa0b, kb3b, l03);
        l10 = subgroupMatrixMultiplyAccumulate(qa1b, kb0b, l10); l11 = subgroupMatrixMultiplyAccumulate(qa1b, kb1b, l11);
        l12 = subgroupMatrixMultiplyAccumulate(qa1b, kb2b, l12); l13 = subgroupMatrixMultiplyAccumulate(qa1b, kb3b, l13);
      }
      subgroupMatrixStore(&sm_p, 0u * 64u + 32u, l00, false, 64u);
      subgroupMatrixStore(&sm_p, 0u * 64u + 40u, l01, false, 64u);
      subgroupMatrixStore(&sm_p, 0u * 64u + 48u, l02, false, 64u);
      subgroupMatrixStore(&sm_p, 0u * 64u + 56u, l03, false, 64u);
      subgroupMatrixStore(&sm_p, 8u * 64u + 32u, l10, false, 64u);
      subgroupMatrixStore(&sm_p, 8u * 64u + 40u, l11, false, 64u);
      subgroupMatrixStore(&sm_p, 8u * 64u + 48u, l12, false, 64u);
      subgroupMatrixStore(&sm_p, 8u * 64u + 56u, l13, false, 64u);
    }
    workgroupBarrier();

    let cv0 = (s_load + lane) >= s0;
    let cv1 = (s_load + 32u + lane) >= s0;
    var any_grew = false;
    for (var r = 0u; r < 16u; r++) {
      let v0 = select(kLowest, sm_p[r * 64u + lane] * sc, cv0);
      let v1 = select(kLowest, sm_p[r * 64u + 32u + lane] * sc, cv1);
      let tmax = subgroupMax(max(v0, v1));
      let old_top = rtop[r];
      let ntop = max(old_top, tmax);
      let grew = ntop > old_top;
      let sh = select(1.0, exp(old_top - ntop), grew);
      any_grew = any_grew || (grew && s0 > 0u);
      let w0 = select(0.0, exp(v0 - ntop), cv0);
      let w1 = select(0.0, exp(v1 - ntop), cv1);
      sm_p[r * 64u + lane] = w0;
      sm_p[r * 64u + 32u + lane] = w1;
      let sr = subgroupAdd(w0 + w1);
      if (lane == 0u) {
        rsh[r] = sh;
        rtop[r] = ntop;
        rsum[r] = rsum[r] * sh + sr;
      }
    }
    if (lane == 0u) { wg_grew = select(0u, 1u, any_grew); }
    let do_rescale = workgroupUniformLoad(&wg_grew) != 0u;

    if (do_rescale) {
      rescale4(o00, o01, o02, o03, 0u, lane);
      o00 = subgroupMatrixLoad<subgroup_matrix_result<f32, 8, 8>>(&sm_o, 0u, false, 32u);
      o01 = subgroupMatrixLoad<subgroup_matrix_result<f32, 8, 8>>(&sm_o, 8u, false, 32u);
      o02 = subgroupMatrixLoad<subgroup_matrix_result<f32, 8, 8>>(&sm_o, 16u, false, 32u);
      o03 = subgroupMatrixLoad<subgroup_matrix_result<f32, 8, 8>>(&sm_o, 24u, false, 32u);
      workgroupBarrier();
      rescale4(o04, o05, o06, o07, 0u, lane);
      o04 = subgroupMatrixLoad<subgroup_matrix_result<f32, 8, 8>>(&sm_o, 0u, false, 32u);
      o05 = subgroupMatrixLoad<subgroup_matrix_result<f32, 8, 8>>(&sm_o, 8u, false, 32u);
      o06 = subgroupMatrixLoad<subgroup_matrix_result<f32, 8, 8>>(&sm_o, 16u, false, 32u);
      o07 = subgroupMatrixLoad<subgroup_matrix_result<f32, 8, 8>>(&sm_o, 24u, false, 32u);
      workgroupBarrier();
      rescale4(o10, o11, o12, o13, 8u, lane);
      o10 = subgroupMatrixLoad<subgroup_matrix_result<f32, 8, 8>>(&sm_o, 0u, false, 32u);
      o11 = subgroupMatrixLoad<subgroup_matrix_result<f32, 8, 8>>(&sm_o, 8u, false, 32u);
      o12 = subgroupMatrixLoad<subgroup_matrix_result<f32, 8, 8>>(&sm_o, 16u, false, 32u);
      o13 = subgroupMatrixLoad<subgroup_matrix_result<f32, 8, 8>>(&sm_o, 24u, false, 32u);
      workgroupBarrier();
      rescale4(o14, o15, o16, o17, 8u, lane);
      o14 = subgroupMatrixLoad<subgroup_matrix_result<f32, 8, 8>>(&sm_o, 0u, false, 32u);
      o15 = subgroupMatrixLoad<subgroup_matrix_result<f32, 8, 8>>(&sm_o, 8u, false, 32u);
      o16 = subgroupMatrixLoad<subgroup_matrix_result<f32, 8, 8>>(&sm_o, 16u, false, 32u);
      o17 = subgroupMatrixLoad<subgroup_matrix_result<f32, 8, 8>>(&sm_o, 24u, false, 32u);
    }

    for (var ks = 0u; ks < 64u; ks += 8u) {
      let p0 = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&sm_p, 0u * 64u + ks, false, 64u);
      let p1 = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>>(&sm_p, 8u * 64u + ks, false, 64u);
      let vb = (s_load + ks) * v_str + vh;
      let v0 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&v, vb + 0u, false, v_str);
      let v1 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&v, vb + 8u, false, v_str);
      let v2 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&v, vb + 16u, false, v_str);
      let v3 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&v, vb + 24u, false, v_str);
      o00 = subgroupMatrixMultiplyAccumulate(p0, v0, o00); o01 = subgroupMatrixMultiplyAccumulate(p0, v1, o01);
      o02 = subgroupMatrixMultiplyAccumulate(p0, v2, o02); o03 = subgroupMatrixMultiplyAccumulate(p0, v3, o03);
      o10 = subgroupMatrixMultiplyAccumulate(p1, v0, o10); o11 = subgroupMatrixMultiplyAccumulate(p1, v1, o11);
      o12 = subgroupMatrixMultiplyAccumulate(p1, v2, o12); o13 = subgroupMatrixMultiplyAccumulate(p1, v3, o13);
      let v4 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&v, vb + 32u, false, v_str);
      let v5 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&v, vb + 40u, false, v_str);
      let v6 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&v, vb + 48u, false, v_str);
      let v7 = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>>(&v, vb + 56u, false, v_str);
      o04 = subgroupMatrixMultiplyAccumulate(p0, v4, o04); o05 = subgroupMatrixMultiplyAccumulate(p0, v5, o05);
      o06 = subgroupMatrixMultiplyAccumulate(p0, v6, o06); o07 = subgroupMatrixMultiplyAccumulate(p0, v7, o07);
      o14 = subgroupMatrixMultiplyAccumulate(p1, v4, o14); o15 = subgroupMatrixMultiplyAccumulate(p1, v5, o15);
      o16 = subgroupMatrixMultiplyAccumulate(p1, v6, o16); o17 = subgroupMatrixMultiplyAccumulate(p1, v7, o17);
    }
    workgroupBarrier();
  }

  subgroupMatrixStore(&sm_p, 0u * 64u + 0u, o00, false, 64u);
  subgroupMatrixStore(&sm_p, 0u * 64u + 8u, o01, false, 64u);
  subgroupMatrixStore(&sm_p, 0u * 64u + 16u, o02, false, 64u);
  subgroupMatrixStore(&sm_p, 0u * 64u + 24u, o03, false, 64u);
  subgroupMatrixStore(&sm_p, 0u * 64u + 32u, o04, false, 64u);
  subgroupMatrixStore(&sm_p, 0u * 64u + 40u, o05, false, 64u);
  subgroupMatrixStore(&sm_p, 0u * 64u + 48u, o06, false, 64u);
  subgroupMatrixStore(&sm_p, 0u * 64u + 56u, o07, false, 64u);
  subgroupMatrixStore(&sm_p, 8u * 64u + 0u, o10, false, 64u);
  subgroupMatrixStore(&sm_p, 8u * 64u + 8u, o11, false, 64u);
  subgroupMatrixStore(&sm_p, 8u * 64u + 16u, o12, false, 64u);
  subgroupMatrixStore(&sm_p, 8u * 64u + 24u, o13, false, 64u);
  subgroupMatrixStore(&sm_p, 8u * 64u + 32u, o14, false, 64u);
  subgroupMatrixStore(&sm_p, 8u * 64u + 40u, o15, false, 64u);
  subgroupMatrixStore(&sm_p, 8u * 64u + 48u, o16, false, 64u);
  subgroupMatrixStore(&sm_p, 8u * 64u + 56u, o17, false, 64u);
  workgroupBarrier();
  for (var r = 0u; r < 16u; r++) {
    let row = r_load + r;
    if (row >= r_orig && row < Pq) {
      let inv = 1.0 / rsum[r];
      let ob = row * C + hd * 64u;
      out[ob + lane] = sm_p[r * 64u + lane] * inv;
      out[ob + 32u + lane] = sm_p[r * 64u + 32u + lane] * inv;
    }
  }
}

//@kernel k_tokens_t
// Values of attention, transposed and packed for fallback k_attnh / k_attnh96.
// Supports strided x (x_off, x_stride). Scalars: S, C, S8, x_off, x_stride.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<u32>>;

fn run(gid: u32) {
  let S = pu(0u);
  let C = pu(1u);
  let S8 = pu(2u);
  let x_off = pu(3u);
  let x_str = pu(4u);
  if (gid >= C * S8) { return; }
  let ch = gid / S8;
  let s = (gid % S8) * 8u;
  var h: array<real, 8>;
  for (var j = 0u; j < 8u; j++) {
    h[j] = real(0.0);
    if (s + j < S) { h[j] = x[(s + j) * x_str + x_off + ch]; }
  }
  out[gid] = vec4<u32>(bitcast<vec2<u32>>(vec4<real>(h[0], h[1], h[2], h[3])), bitcast<vec2<u32>>(vec4<real>(h[4], h[5], h[6], h[7])));
}

//@kernel k_attnh
// Fallback FP16 attention (D = 64) when subgroups are unavailable. Supports strided q/k.
// Scalars: P, S, heads, q_off8, q_str8, k_off8, k_str8. Groups: heads * ceil(P / 64).
//@group 256
@group(0) @binding(1) var<storage, read> q: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> k: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> vt: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f16>>;
var<workgroup> sw: array<vec4<f16>, 1024>;
var<workgroup> red: array<vec4<f32>, 256>;

fn h0(v: vec4<u32>) -> vec4<f16> { return bitcast<vec4<f16>>(v.xy); }
fn h1(v: vec4<u32>) -> vec4<f16> { return bitcast<vec4<f16>>(v.zw); }
fn dot8(a: vec4<u32>, b: vec4<u32>) -> f16 { return dot(h0(a), h0(b)) + dot(h1(a), h1(b)); }

fn group(g: u32, li: u32) {
  let Pq = pu(0u);
  let S = pu(1u);
  let heads = pu(2u);
  let q_off8 = pu(3u); let q_str8 = pu(4u);
  let k_off8 = pu(5u); let k_str8 = pu(6u);
  let S8 = (S + 7u) / 8u;
  let pblocks = (Pq + 63u) / 64u;
  if (g >= heads * pblocks) { return; }
  let hd = g / pblocks;
  let p0 = (g % pblocks) * 64u;
  let tx = li % 16u;
  let ty = li / 16u;
  var qb: array<u32, 4>;
  for (var r = 0u; r < 4u; r++) { qb[r] = min(p0 + ty + 16u * r, Pq - 1u) * q_str8 + q_off8 + hd * 8u; }
  let vbase = (hd * 64u + 4u * tx) * S8;
  var o: array<vec4<f32>, 4>;
  var top = vec4<f32>(kLowest);
  var part = vec4<f32>(0.0);
  for (var r = 0u; r < 4u; r++) { o[r] = vec4<f32>(0.0); }
  for (var s0 = 0u; s0 < S; s0 += 64u) {
    var kb: array<u32, 4>;
    for (var c = 0u; c < 4u; c++) { kb[c] = min(s0 + 4u * tx + c, S - 1u) * k_str8 + k_off8 + hd * 8u; }
    var l: array<vec4<f32>, 4>;
    for (var r = 0u; r < 4u; r++) { l[r] = vec4<f32>(0.0); }
    for (var j = 0u; j < 8u; j++) {
      let b0 = k[kb[0] + j]; let b1 = k[kb[1] + j]; let b2 = k[kb[2] + j]; let b3 = k[kb[3] + j];
      for (var r = 0u; r < 4u; r++) {
        let a = q[qb[r] + j];
        l[r] += vec4<f32>(vec4<f16>(dot8(a, b0), dot8(a, b1), dot8(a, b2), dot8(a, b3)));
      }
    }
    let valid = vec4<u32>(s0 + tx * 4u) + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(S);
    for (var r = 0u; r < 4u; r++) { l[r] = select(vec4<f32>(kLowest), l[r] * 0.125, valid); }
    red[li] = vec4<f32>(max(max(l[0].x, l[0].y), max(l[0].z, l[0].w)), max(max(l[1].x, l[1].y), max(l[1].z, l[1].w)),
                        max(max(l[2].x, l[2].y), max(l[2].z, l[2].w)), max(max(l[3].x, l[3].y), max(l[3].z, l[3].w)));
    workgroupBarrier();
    var grown = top;
    for (var t = 0u; t < 16u; t++) { grown = max(grown, red[ty * 16u + t]); }
    let shrink = exp(top - grown);
    top = grown;
    part *= shrink;
    for (var r = 0u; r < 4u; r++) {
      o[r] *= shrink[r];
      l[r] = select(vec4<f32>(0.0), exp(l[r] - vec4<f32>(top[r])), valid);
      part[r] += (l[r].x + l[r].y) + (l[r].z + l[r].w);
      sw[(ty + 16u * r) * 16u + tx] = vec4<f16>(l[r]);
    }
    workgroupBarrier();
    for (var t = 0u; t < 8u; t++) {
      let at = s0 / 8u + t;
      if (at >= S8) { break; }
      let v0 = vt[vbase + at]; let v1 = vt[vbase + S8 + at];
      let v2 = vt[vbase + 2u * S8 + at]; let v3 = vt[vbase + 3u * S8 + at];
      for (var r = 0u; r < 4u; r++) {
        let wa = sw[(ty + 16u * r) * 16u + 2u * t];
        let wb = sw[(ty + 16u * r) * 16u + 2u * t + 1u];
        o[r] += vec4<f32>(vec4<f16>(dot(wa, h0(v0)) + dot(wb, h1(v0)), dot(wa, h0(v1)) + dot(wb, h1(v1)),
                                    dot(wa, h0(v2)) + dot(wb, h1(v2)), dot(wa, h0(v3)) + dot(wb, h1(v3))));
      }
    }
    workgroupBarrier();
  }
  red[li] = part;
  workgroupBarrier();
  var sum = vec4<f32>(0.0);
  for (var t = 0u; t < 16u; t++) { sum += red[ty * 16u + t]; }
  for (var r = 0u; r < 4u; r++) {
    let p = p0 + ty + 16u * r;
    if (p < Pq) { out[p * heads * 16u + hd * 16u + tx] = vec4<f16>(o[r] / sum[r]); }
  }
}

//@kernel k_tokens_t4
// Values of attention, transposed for k_attnd / k_attnd96. Supports strided x.
// Scalars: S, C, S4, x_off, x_stride.
@group(0) @binding(1) var<storage, read> x: array<real>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<real>>;

fn run(gid: u32) {
  let S = pu(0u);
  let C = pu(1u);
  let S4 = pu(2u);
  let x_off = pu(3u);
  let x_str = pu(4u);
  if (gid >= C * S4) { return; }
  let ch = gid / S4;
  let s = (gid % S4) * 4u;
  var h: array<real, 4>;
  for (var j = 0u; j < 4u; j++) {
    h[j] = real(0.0);
    if (s + j < S) { h[j] = x[(s + j) * x_str + x_off + ch]; }
  }
  out[gid] = vec4<real>(h[0], h[1], h[2], h[3]);
}

//@kernel k_attnd
// Standard FP32 attention (D = 64) when subgroup_matrix is unavailable. Supports strided q/k.
// Scalars: P, S, heads, q_off4, q_str4, k_off4, k_str4. Groups: heads * ceil(P / 64).
//@group 256
@group(0) @binding(1) var<storage, read> q: array<vec4<real>>;
@group(0) @binding(2) var<storage, read> k: array<vec4<real>>;
@group(0) @binding(3) var<storage, read> vt: array<vec4<real>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<real>>;
var<workgroup> sw: array<vec4<f32>, 1024>;

fn group(g: u32, li: u32) {
  let Pq = pu(0u);
  let S = pu(1u);
  let heads = pu(2u);
  let q_off4 = pu(3u); let q_str4 = pu(4u);
  let k_off4 = pu(5u); let k_str4 = pu(6u);
  let S4 = (S + 3u) / 4u;
  let pblocks = (Pq + 63u) / 64u;
  if (g >= heads * pblocks) { return; }
  let hd = g / pblocks;
  let p0 = (g % pblocks) * 64u;
  let tx = li % 16u;
  let ty = li / 16u;
  var qb: array<u32, 4>;
  for (var r = 0u; r < 4u; r++) { qb[r] = min(p0 + ty + 16u * r, Pq - 1u) * q_str4 + q_off4 + hd * 16u; }
  let vbase = (hd * 64u + 4u * tx) * S4;
  var o: array<vec4<f32>, 4>;
  var top = vec4<f32>(kLowest);
  var part = vec4<f32>(0.0);
  for (var r = 0u; r < 4u; r++) { o[r] = vec4<f32>(0.0); }
  for (var s0 = 0u; s0 < S; s0 += 64u) {
    var kb: array<u32, 4>;
    for (var c = 0u; c < 4u; c++) { kb[c] = min(s0 + 4u * tx + c, S - 1u) * k_str4 + k_off4 + hd * 16u; }
    var l: array<vec4<f32>, 4>;
    for (var r = 0u; r < 4u; r++) { l[r] = vec4<f32>(0.0); }
    for (var j = 0u; j < 16u; j++) {
      let b0 = vec4<f32>(k[kb[0] + j]); let b1 = vec4<f32>(k[kb[1] + j]);
      let b2 = vec4<f32>(k[kb[2] + j]); let b3 = vec4<f32>(k[kb[3] + j]);
      for (var r = 0u; r < 4u; r++) {
        let a = vec4<f32>(q[qb[r] + j]);
        l[r] += vec4<f32>(dot(a, b0), dot(a, b1), dot(a, b2), dot(a, b3));
      }
    }
    let valid = vec4<u32>(s0 + tx * 4u) + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(S);
    for (var r = 0u; r < 4u; r++) { l[r] = select(vec4<f32>(kLowest), l[r] * 0.125, valid); }
    sw[li] = vec4<f32>(max(max(l[0].x, l[0].y), max(l[0].z, l[0].w)), max(max(l[1].x, l[1].y), max(l[1].z, l[1].w)),
                        max(max(l[2].x, l[2].y), max(l[2].z, l[2].w)), max(max(l[3].x, l[3].y), max(l[3].z, l[3].w)));
    workgroupBarrier();
    var grown = top;
    for (var t = 0u; t < 16u; t++) { grown = max(grown, sw[ty * 16u + t]); }
    workgroupBarrier();
    let shrink = exp(top - grown);
    top = grown;
    part *= shrink;
    for (var r = 0u; r < 4u; r++) {
      o[r] *= shrink[r];
      l[r] = select(vec4<f32>(0.0), exp(l[r] - vec4<f32>(top[r])), valid);
      part[r] += (l[r].x + l[r].y) + (l[r].z + l[r].w);
      sw[(ty + 16u * r) * 16u + tx] = l[r];
    }
    workgroupBarrier();
    for (var t = 0u; t < 16u; t++) {
      let at = s0 / 4u + t;
      if (at >= S4) { break; }
      let v0 = vec4<f32>(vt[vbase + at]); let v1 = vec4<f32>(vt[vbase + S4 + at]);
      let v2 = vec4<f32>(vt[vbase + 2u * S4 + at]); let v3 = vec4<f32>(vt[vbase + 3u * S4 + at]);
      for (var r = 0u; r < 4u; r++) {
        let w = sw[(ty + 16u * r) * 16u + t];
        o[r] += vec4<f32>(dot(w, v0), dot(w, v1), dot(w, v2), dot(w, v3));
      }
    }
    workgroupBarrier();
  }
  sw[li] = part;
  workgroupBarrier();
  var sum = vec4<f32>(0.0);
  for (var t = 0u; t < 16u; t++) { sum += sw[ty * 16u + t]; }
  for (var r = 0u; r < 4u; r++) {
    let p = p0 + ty + 16u * r;
    if (p < Pq) { out[p * heads * 16u + hd * 16u + tx] = vec4<real>(o[r] / sum[r]); }
  }
}

//@kernel k_attnd96
// FP32 attention for 96 channels per head (LighterGlue). Supports strided q/k.
// Scalars: P, S, heads, q_off4, q_str4, k_off4, k_str4.
//@group 256
@group(0) @binding(1) var<storage, read> q: array<vec4<real>>;
@group(0) @binding(2) var<storage, read> k: array<vec4<real>>;
@group(0) @binding(3) var<storage, read> vt: array<vec4<real>>;
@group(0) @binding(4) var<storage, read_write> out: array<real>;
var<workgroup> sw: array<vec4<f32>, 1024>;

fn group(g: u32, li: u32) {
  let Pq = pu(0u);
  let S = pu(1u);
  let heads = pu(2u);
  let q_off4 = pu(3u); let q_str4 = pu(4u);
  let k_off4 = pu(5u); let k_str4 = pu(6u);
  let S4 = (S + 3u) / 4u;
  let pblocks = (Pq + 63u) / 64u;
  if (g >= heads * pblocks) { return; }
  let hd = g / pblocks;
  let p0 = (g % pblocks) * 64u;
  let tx = li % 16u;
  let ty = li / 16u;
  var qb: array<u32, 4>;
  for (var r = 0u; r < 4u; r++) { qb[r] = min(p0 + ty + 16u * r, Pq - 1u) * q_str4 + q_off4 + hd * 24u; }
  let vbase = (hd * 96u + 6u * tx) * S4;
  var o: array<vec4<f32>, 4>;
  var o2: array<vec2<f32>, 4>;
  var top = vec4<f32>(kLowest);
  var part = vec4<f32>(0.0);
  for (var r = 0u; r < 4u; r++) { o[r] = vec4<f32>(0.0); o2[r] = vec2<f32>(0.0); }
  for (var s0 = 0u; s0 < S; s0 += 64u) {
    var kb: array<u32, 4>;
    for (var c = 0u; c < 4u; c++) { kb[c] = min(s0 + 4u * tx + c, S - 1u) * k_str4 + k_off4 + hd * 24u; }
    var l: array<vec4<f32>, 4>;
    for (var r = 0u; r < 4u; r++) { l[r] = vec4<f32>(0.0); }
    for (var j = 0u; j < 24u; j++) {
      let b0 = vec4<f32>(k[kb[0] + j]); let b1 = vec4<f32>(k[kb[1] + j]);
      let b2 = vec4<f32>(k[kb[2] + j]); let b3 = vec4<f32>(k[kb[3] + j]);
      for (var r = 0u; r < 4u; r++) {
        let a = vec4<f32>(q[qb[r] + j]);
        l[r] += vec4<f32>(dot(a, b0), dot(a, b1), dot(a, b2), dot(a, b3));
      }
    }
    let valid = vec4<u32>(s0 + tx * 4u) + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(S);
    for (var r = 0u; r < 4u; r++) { l[r] = select(vec4<f32>(kLowest), l[r] * 0.10206207261596575, valid); }
    sw[li] = vec4<f32>(max(max(l[0].x, l[0].y), max(l[0].z, l[0].w)), max(max(l[1].x, l[1].y), max(l[1].z, l[1].w)),
                        max(max(l[2].x, l[2].y), max(l[2].z, l[2].w)), max(max(l[3].x, l[3].y), max(l[3].z, l[3].w)));
    workgroupBarrier();
    var grown = top;
    for (var t = 0u; t < 16u; t++) { grown = max(grown, sw[ty * 16u + t]); }
    workgroupBarrier();
    let shrink = exp(top - grown);
    top = grown;
    part *= shrink;
    for (var r = 0u; r < 4u; r++) {
      o[r] *= shrink[r]; o2[r] *= shrink[r];
      l[r] = select(vec4<f32>(0.0), exp(l[r] - vec4<f32>(top[r])), valid);
      part[r] += (l[r].x + l[r].y) + (l[r].z + l[r].w);
      sw[(ty + 16u * r) * 16u + tx] = l[r];
    }
    workgroupBarrier();
    for (var t = 0u; t < 16u; t++) {
      let at = s0 / 4u + t;
      if (at >= S4) { break; }
      let v0 = vec4<f32>(vt[vbase + at]); let v1 = vec4<f32>(vt[vbase + S4 + at]);
      let v2 = vec4<f32>(vt[vbase + 2u * S4 + at]); let v3 = vec4<f32>(vt[vbase + 3u * S4 + at]);
      let v4 = vec4<f32>(vt[vbase + 4u * S4 + at]); let v5 = vec4<f32>(vt[vbase + 5u * S4 + at]);
      for (var r = 0u; r < 4u; r++) {
        let w = sw[(ty + 16u * r) * 16u + t];
        o[r] += vec4<f32>(dot(w, v0), dot(w, v1), dot(w, v2), dot(w, v3));
        o2[r] += vec2<f32>(dot(w, v4), dot(w, v5));
      }
    }
    workgroupBarrier();
  }
  sw[li] = part;
  workgroupBarrier();
  var sum = vec4<f32>(0.0);
  for (var t = 0u; t < 16u; t++) { sum += sw[ty * 16u + t]; }
  for (var r = 0u; r < 4u; r++) {
    let p = p0 + ty + 16u * r;
    if (p < Pq) {
      let b = p * heads * 96u + hd * 96u + 6u * tx;
      let a = o[r] / sum[r];
      let c = o2[r] / sum[r];
      out[b] = real(a.x); out[b + 1u] = real(a.y); out[b + 2u] = real(a.z); out[b + 3u] = real(a.w);
      out[b + 4u] = real(c.x); out[b + 5u] = real(c.y);
    }
  }
}

//@kernel k_attnh96
// FP16 attention for 96 channels per head (LighterGlue). Supports strided q/k.
// Scalars: P, S, heads, q_off8, q_str8, k_off8, k_str8.
//@group 256
@group(0) @binding(1) var<storage, read> q: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> k: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> vt: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> out: array<f16>;
var<workgroup> sw: array<vec4<f16>, 1024>;
var<workgroup> red: array<vec4<f32>, 256>;

fn h0(v: vec4<u32>) -> vec4<f16> { return bitcast<vec4<f16>>(v.xy); }
fn h1(v: vec4<u32>) -> vec4<f16> { return bitcast<vec4<f16>>(v.zw); }
fn dot8f(a: vec4<u32>, b: vec4<u32>) -> f32 {
  return dot(vec4<f32>(h0(a)), vec4<f32>(h0(b))) + dot(vec4<f32>(h1(a)), vec4<f32>(h1(b)));
}
fn wdot(wa: vec4<f16>, wb: vec4<f16>, v: vec4<u32>) -> f16 { return dot(wa, h0(v)) + dot(wb, h1(v)); }

fn group(g: u32, li: u32) {
  let Pq = pu(0u);
  let S = pu(1u);
  let heads = pu(2u);
  let q_off8 = pu(3u); let q_str8 = pu(4u);
  let k_off8 = pu(5u); let k_str8 = pu(6u);
  let S8 = (S + 7u) / 8u;
  let pblocks = (Pq + 63u) / 64u;
  if (g >= heads * pblocks) { return; }
  let hd = g / pblocks;
  let p0 = (g % pblocks) * 64u;
  let tx = li % 16u;
  let ty = li / 16u;
  var qb: array<u32, 4>;
  for (var r = 0u; r < 4u; r++) { qb[r] = min(p0 + ty + 16u * r, Pq - 1u) * q_str8 + q_off8 + hd * 12u; }
  let vbase = (hd * 96u + 6u * tx) * S8;
  var o: array<vec4<f32>, 4>;
  var o2: array<vec2<f32>, 4>;
  var top = vec4<f32>(kLowest);
  var part = vec4<f32>(0.0);
  for (var r = 0u; r < 4u; r++) { o[r] = vec4<f32>(0.0); o2[r] = vec2<f32>(0.0); }
  for (var s0 = 0u; s0 < S; s0 += 64u) {
    var kb: array<u32, 4>;
    for (var c = 0u; c < 4u; c++) { kb[c] = min(s0 + 4u * tx + c, S - 1u) * k_str8 + k_off8 + hd * 12u; }
    var l: array<vec4<f32>, 4>;
    for (var r = 0u; r < 4u; r++) { l[r] = vec4<f32>(0.0); }
    for (var j = 0u; j < 12u; j++) {
      let b0 = k[kb[0] + j]; let b1 = k[kb[1] + j]; let b2 = k[kb[2] + j]; let b3 = k[kb[3] + j];
      for (var r = 0u; r < 4u; r++) {
        let a = q[qb[r] + j];
        l[r] += vec4<f32>(dot8f(a, b0), dot8f(a, b1), dot8f(a, b2), dot8f(a, b3));
      }
    }
    let valid = vec4<u32>(s0 + tx * 4u) + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(S);
    for (var r = 0u; r < 4u; r++) { l[r] = select(vec4<f32>(kLowest), l[r] * 0.10206207261596575, valid); }
    red[li] = vec4<f32>(max(max(l[0].x, l[0].y), max(l[0].z, l[0].w)), max(max(l[1].x, l[1].y), max(l[1].z, l[1].w)),
                        max(max(l[2].x, l[2].y), max(l[2].z, l[2].w)), max(max(l[3].x, l[3].y), max(l[3].z, l[3].w)));
    workgroupBarrier();
    var grown = top;
    for (var t = 0u; t < 16u; t++) { grown = max(grown, red[ty * 16u + t]); }
    let shrink = exp(top - grown);
    top = grown;
    part *= shrink;
    for (var r = 0u; r < 4u; r++) {
      o[r] *= shrink[r]; o2[r] *= shrink[r];
      l[r] = select(vec4<f32>(0.0), exp(l[r] - vec4<f32>(top[r])), valid);
      part[r] += (l[r].x + l[r].y) + (l[r].z + l[r].w);
      sw[(ty + 16u * r) * 16u + tx] = vec4<f16>(l[r]);
    }
    workgroupBarrier();
    for (var t = 0u; t < 8u; t++) {
      let at = s0 / 8u + t;
      if (at >= S8) { break; }
      let v0 = vt[vbase + at]; let v1 = vt[vbase + S8 + at];
      let v2 = vt[vbase + 2u * S8 + at]; let v3 = vt[vbase + 3u * S8 + at];
      let v4 = vt[vbase + 4u * S8 + at]; let v5 = vt[vbase + 5u * S8 + at];
      for (var r = 0u; r < 4u; r++) {
        let wa = sw[(ty + 16u * r) * 16u + 2u * t];
        let wb = sw[(ty + 16u * r) * 16u + 2u * t + 1u];
        o[r] += vec4<f32>(vec4<f16>(wdot(wa, wb, v0), wdot(wa, wb, v1), wdot(wa, wb, v2), wdot(wa, wb, v3)));
        o2[r] += vec2<f32>(vec2<f16>(wdot(wa, wb, v4), wdot(wa, wb, v5)));
      }
    }
    workgroupBarrier();
  }
  red[li] = part;
  workgroupBarrier();
  var sum = vec4<f32>(0.0);
  for (var t = 0u; t < 16u; t++) { sum += red[ty * 16u + t]; }
  for (var r = 0u; r < 4u; r++) {
    let p = p0 + ty + 16u * r;
    if (p < Pq) {
      let b = p * heads * 96u + hd * 96u + 6u * tx;
      let a = o[r] / sum[r];
      let c = o2[r] / sum[r];
      out[b] = f16(a.x); out[b + 1u] = f16(a.y); out[b + 2u] = f16(a.z); out[b + 3u] = f16(a.w);
      out[b + 4u] = f16(c.x); out[b + 5u] = f16(c.y);
    }
  }
}

//@kernel k_readout_sg
// Subgroup-accelerated 1.5-entmax match read-out (4 SGs = 4 queries per 128-thread WG).
// Each SG holds up to 32 * 256 = 8192 cells (or falls back to host for P > 8192). Scalars: N, h, w.
//@subgroups
//@group_sg 128
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> coarse: array<f32>;
@group(0) @binding(3) var<storage, read_write> mass: array<f32>;

@diagnostic(off, subgroup_uniformity)
fn group(g: u32, li: u32, sg: u32, lane: u32) {
  let N = pu(0u);
  let h = pi(1u);
  let w = pi(2u);
  let q = g * 4u + sg;
  if (q >= N) { return; }
  let Pc = h * w;
  let row = q * u32(Pc);
  var best = kLowest;
  var at = Pc;
  for (var s = i32(lane); s < Pc; s += 32) {
    let val = logits[row + u32(s)];
    if (val > best) { best = val; at = s; }
  }
  let top = subgroupBroadcastFirst(subgroupMax(best));
  let arg = subgroupMin(select(Pc, at, best == top));
  var cut = -1.0;
  var c = 0;
  for (var s = i32(lane); s < Pc; s += 32) {
    if ((logits[row + u32(s)] - top) * 0.5 > cut) { c++; }
  }
  let count = subgroupBroadcastFirst(subgroupAdd(c));
  var extra = 0;
  if (count > 512) {
    var lo = -1.0;
    var hi = 0.0;
    for (var it = 0; it < 30; it++) {
      let mid = 0.5 * (lo + hi);
      c = 0;
      for (var s = i32(lane); s < Pc; s += 32) {
        if ((logits[row + u32(s)] - top) * 0.5 > mid) { c++; }
      }
      if (subgroupBroadcastFirst(subgroupAdd(c)) >= 512) { lo = mid; } else { hi = mid; }
    }
    c = 0;
    for (var s = i32(lane); s < Pc; s += 32) {
      if ((logits[row + u32(s)] - top) * 0.5 > hi) { c++; }
    }
    cut = hi;
    extra = 512 - subgroupBroadcastFirst(subgroupAdd(c));
  }
  var tau = -1.0;
  for (var it = 0; it < 40; it++) {
    var a = 0.0;
    var b = 0.0;
    for (var s = i32(lane); s < Pc; s += 32) {
      let y = (logits[row + u32(s)] - top) * 0.5;
      if (y > cut) {
        let d = max(y - tau, 0.0);
        a += d;
        b = fma(d, d, b);
      }
    }
    let de = max(cut - tau, 0.0) * f32(extra);
    let sa = subgroupBroadcastFirst(subgroupAdd(a)) + de;
    let sb = subgroupBroadcastFirst(subgroupAdd(b)) + de * max(cut - tau, 0.0);
    let next = subgroupBroadcastFirst(tau + (sb - 1.0) / (2.0 * sa));
    if (!(next > tau)) { break; }
    tau = next;
  }
  if (lane != 0u) { return; }
  let by = arg / w;
  let bx = arg % w;
  var px = 0.0; var py = 0.0; var total = 0.0; var inside = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let ny = by + dy;
      let nx = bx + dx;
      let isin = ny >= 0 && ny < h && nx >= 0 && nx < w;
      let cy = clamp(ny, 0, h - 1);
      let cx = clamp(nx, 0, w - 1);
      var pr = max((logits[row + u32(cy * w + cx)] - top) * 0.5 - tau, 0.0);
      pr *= pr;
      px += pr * ((f32(cx) + 0.5) / f32(w) * 2.0 - 1.0);
      py += pr * ((f32(cy) + 0.5) / f32(h) * 2.0 - 1.0);
      total += pr;
      if (isin) { inside += pr; }
    }
  }
  coarse[2u * q] = px / total;
  coarse[2u * q + 1u] = py / total;
  mass[q] = inside;
}

//@kernel k_readout
// Fallback match read-out without subgroups (128 threads/WG, P <= 8192). Scalars: N, h, w. Groups: N.
//@group 128
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> coarse: array<f32>;
@group(0) @binding(3) var<storage, read_write> mass: array<f32>;
var<workgroup> fpart: array<f32, 128>;
var<workgroup> ipart: array<i32, 128>;
var<workgroup> fpart2: array<f32, 128>;
var<workgroup> rf: f32;
var<workgroup> rf2: vec2<f32>;
var<workgroup> ri: i32;

fn sum2_f(a: f32, b: f32, li: u32) -> vec2<f32> {
  fpart[li] = a;
  fpart2[li] = b;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (li < s) {
      fpart[li] += fpart[li + s];
      fpart2[li] += fpart2[li + s];
    }
    workgroupBarrier();
  }
  if (li == 0u) { rf2 = vec2<f32>(fpart[0], fpart2[0]); }
  return workgroupUniformLoad(&rf2);
}

fn sum_i(v: i32, li: u32) -> i32 {
  ipart[li] = v;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (li < s) { ipart[li] += ipart[li + s]; }
    workgroupBarrier();
  }
  if (li == 0u) { ri = ipart[0]; }
  return workgroupUniformLoad(&ri);
}

fn group(g: u32, li: u32) {
  let N = pu(0u);
  let h = pi(1u);
  let w = pi(2u);
  if (g >= N) { return; }
  let Pc = h * w;
  let row = g * u32(Pc);
  var ys: array<f32, 64>;
  var best = kLowest;
  var at = Pc;
  for (var j = 0; j < 64; j++) {
    let s = i32(li) + j * 128;
    if (s < Pc) {
      let val = logits[row + u32(s)];
      ys[j] = val;
      if (val > best) { best = val; at = s; }
    }
  }
  fpart[li] = best;
  ipart[li] = at;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (li < s) {
      let o = li + s;
      if (fpart[o] > fpart[li] || (fpart[o] == fpart[li] && ipart[o] < ipart[li])) {
        fpart[li] = fpart[o];
        ipart[li] = ipart[o];
      }
    }
    workgroupBarrier();
  }
  if (li == 0u) { rf = fpart[0]; ri = ipart[0]; }
  let top = workgroupUniformLoad(&rf);
  let arg = workgroupUniformLoad(&ri);
  for (var j = 0; j < 64; j++) { ys[j] = (ys[j] - top) * 0.5; }
  var cut = -1.0;
  var c = 0;
  for (var j = 0; j < 64; j++) { if (i32(li) + j * 128 < Pc && ys[j] > cut) { c++; } }
  let count = sum_i(c, li);
  var extra = 0;
  if (count > 512) {
    var lo = -1.0;
    var hi = 0.0;
    for (var it = 0; it < 30; it++) {
      let mid = 0.5 * (lo + hi);
      c = 0;
      for (var j = 0; j < 64; j++) { if (i32(li) + j * 128 < Pc && ys[j] > mid) { c++; } }
      if (sum_i(c, li) >= 512) { lo = mid; } else { hi = mid; }
    }
    c = 0;
    for (var j = 0; j < 64; j++) { if (i32(li) + j * 128 < Pc && ys[j] > hi) { c++; } }
    cut = hi;
    extra = 512 - sum_i(c, li);
  }
  var tau = -1.0;
  for (var it = 0; it < 40; it++) {
    var a = 0.0; var b = 0.0;
    for (var j = 0; j < 64; j++) {
      if (i32(li) + j * 128 < Pc && ys[j] > cut) {
        let d = max(ys[j] - tau, 0.0);
        a += d;
        b = fma(d, d, b);
      }
    }
    let de = max(cut - tau, 0.0) * f32(extra);
    let ab = sum2_f(a, b, li);
    let sa = ab.x + de;
    let sb = ab.y + de * max(cut - tau, 0.0);
    let next = tau + (sb - 1.0) / (2.0 * sa);
    if (!(next > tau)) { break; }
    tau = next;
  }
  if (li != 0u) { return; }
  let by = arg / w; let bx = arg % w;
  var px = 0.0; var py = 0.0; var total = 0.0; var inside = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let ny = by + dy; let nx = bx + dx;
      let isin = ny >= 0 && ny < h && nx >= 0 && nx < w;
      let cy = clamp(ny, 0, h - 1); let cx = clamp(nx, 0, w - 1);
      var pr = max((logits[row + u32(cy * w + cx)] - top) * 0.5 - tau, 0.0);
      pr *= pr;
      px += pr * ((f32(cx) + 0.5) / f32(w) * 2.0 - 1.0);
      py += pr * ((f32(cy) + 0.5) / f32(h) * 2.0 - 1.0);
      total += pr;
      if (isin) { inside += pr; }
    }
  }
  coarse[2u * g] = px / total;
  coarse[2u * g + 1u] = py / total;
  mass[g] = inside;
}

//@kernel k_preprocess
// Network input from 8-bit pixels: bilinear resize to oh x ow of pixel / 255, then (v - mean) / std.
// Scalars: stride, ch, oh, ow, mean (3), std (3).
@group(0) @binding(1) var<storage, read> img: array<u32>;
@group(0) @binding(2) var<storage, read> taps: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<real>;

fn byte(at: u32) -> f32 { return f32((img[at / 4u] >> (8u * (at % 4u))) & 255u); }

fn run(gid: u32) {
  let stride = pu(0u);
  let ch = pu(1u);
  let oh = pu(2u);
  let ow = pu(3u);
  if (gid >= oh * ow) { return; }
  let ty3 = 3u * (gid / ow);
  let tx3 = 3u * (oh + gid % ow);
  let y0 = u32(taps[ty3]); let y1 = u32(taps[ty3 + 1u]); let ty = taps[ty3 + 2u];
  let x0 = u32(taps[tx3]); let x1 = u32(taps[tx3 + 1u]); let tx = taps[tx3 + 2u];
  for (var c = 0u; c < 3u; c++) {
    let o = select(c, 0u, ch == 1u);
    let p00 = div_rn(byte(y0 * stride + x0 * ch + o), 255.0);
    let p01 = div_rn(byte(y0 * stride + x1 * ch + o), 255.0);
    let p10 = div_rn(byte(y1 * stride + x0 * ch + o), 255.0);
    let p11 = div_rn(byte(y1 * stride + x1 * ch + o), 255.0);
    let top = p00 * (1.0 - tx) + p01 * tx;
    let bottom = p10 * (1.0 - tx) + p11 * tx;
    out[gid * 3u + c] = real(div_rn((top * (1.0 - ty) + bottom * ty) - pf(4u + c), pf(7u + c)));
  }
}

//@kernel k_attn_any
// Generic attention for arbitrary D (multiple of 4, <= 128), supports strided q/k/v.
// Scalars: P, S, heads, D, scale, q_off4, q_str4, k_off4, k_str4, v_off4, v_str4.
//@group 64
@group(0) @binding(1) var<storage, read> q: array<vec4<real>>;
@group(0) @binding(2) var<storage, read> k: array<vec4<real>>;
@group(0) @binding(3) var<storage, read> v: array<vec4<real>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<real>>;
var<workgroup> kt: array<vec4<f32>, 512>;
var<workgroup> vt: array<vec4<f32>, 512>;

fn group(g: u32, li: u32) {
  let Pq = pu(0u);
  let S = pu(1u);
  let heads = pu(2u);
  let D4 = pu(3u) / 4u;
  let scale = pf(4u);
  let q_off4 = pu(5u); let q_str4 = pu(6u);
  let k_off4 = pu(7u); let k_str4 = pu(8u);
  let v_off4 = pu(9u); let v_str4 = pu(10u);
  let C4 = heads * D4;
  let pblocks = (Pq + 63u) / 64u;
  if (g >= heads * pblocks) { return; }
  let hd = g / pblocks;
  let p = (g % pblocks) * 64u + li;
  let qb = min(p, Pq - 1u) * q_str4 + q_off4 + hd * D4;
  var o: array<vec4<f32>, 32>;
  for (var c = 0u; c < D4; c++) { o[c] = vec4<f32>(0.0); }
  var top = kLowest;
  var sum = 0.0;
  for (var s0 = 0u; s0 < S; s0 += 16u) {
    for (var e = li; e < 16u * D4; e += 64u) {
      let t = min(s0 + e / D4, S - 1u);
      kt[e] = vec4<f32>(k[t * k_str4 + k_off4 + hd * D4 + e % D4]);
      vt[e] = vec4<f32>(v[t * v_str4 + v_off4 + hd * D4 + e % D4]);
    }
    workgroupBarrier();
    let n = min(16u, S - s0);
    var l: array<f32, 16>;
    var grown = top;
    for (var t = 0u; t < n; t++) {
      var acc = 0.0;
      for (var c = 0u; c < D4; c++) { acc += dot(vec4<f32>(q[qb + c]), kt[t * D4 + c]); }
      l[t] = acc * scale;
      grown = max(grown, l[t]);
    }
    let shrink = exp(top - grown);
    top = grown;
    sum *= shrink;
    for (var c = 0u; c < D4; c++) { o[c] *= shrink; }
    for (var t = 0u; t < n; t++) {
      let w = exp(l[t] - top);
      sum += w;
      for (var c = 0u; c < D4; c++) { o[c] += w * vt[t * D4 + c]; }
    }
    workgroupBarrier();
  }
  if (p < Pq) {
    for (var c = 0u; c < D4; c++) { out[p * C4 + hd * D4 + c] = vec4<real>(o[c] / sum); }
  }
}
