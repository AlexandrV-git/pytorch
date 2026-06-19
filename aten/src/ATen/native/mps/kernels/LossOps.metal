// Shared fused pointwise-loss kernels (mse/bce/smooth_l1/huber):
// fused_loss_pass1 accumulates the elementwise loss in float32; pass 2 reuses
// sum_reduction.

#include <ATen/native/mps/kernels/LossOps.h>
#include <c10/metal/reduction_utils.h>
#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Per-op forward functors
// ============================================================================

struct MSEOp {
  static inline float fwd(float a, float b, constant FusedLossParams&) {
    float d = a - b;
    return d * d;
  }
};

struct BCEOp {
  // Unweighted per-element loss; fused_loss_pass1 applies the weight and pass 2
  // folds the mean divide. p0/p1 are the clamp bounds (eps, 1-eps).
  static inline float fwd(float a, float b, constant FusedLossParams& p) {
    float x = clamp(a, p.p0, p.p1);
    return -b * log(x) - (1.f - b) * log(1.f - x);
  }
};

// ============================================================================
// Pass 1: per-threadgroup float32 partial of the (weighted) elementwise loss
// ============================================================================

template <typename TI, typename Op>
kernel void fused_loss_pass1(
    constant TI* in0 [[buffer(0)]], // input
    constant TI* in1 [[buffer(1)]], // target
    constant TI* in2 [[buffer(2)]], // weight; null buffer when has_weight == 0
    device float* partials [[buffer(3)]], // one float per threadgroup
    constant FusedLossParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgsz [[threads_per_threadgroup]],
    uint gsz [[threads_per_grid]],
    uint tgid [[threadgroup_position_in_grid]]) {
  threadgroup float
      smem[32]; // up to MAX_THREADGROUP_SIZE(1024) / simdgroup(32)
  float acc = 0.f;

  using T4 = vec<TI, 4>;
  const uint aligned_N = p.aligned ? (p.numel / 4u) * 4u : 0u;
  const uint vec_stride = gsz * 4u;

  for (uint base = tid * 4u; base + 4u <= aligned_N; base += vec_stride) {
    const uint v = base / 4u;
    T4 a4 = reinterpret_cast<constant const T4*>(in0)[v];
    T4 b4 = reinterpret_cast<constant const T4*>(in1)[v];
    float l0 = Op::fwd(float(a4.x), float(b4.x), p);
    float l1 = Op::fwd(float(a4.y), float(b4.y), p);
    float l2 = Op::fwd(float(a4.z), float(b4.z), p);
    float l3 = Op::fwd(float(a4.w), float(b4.w), p);
    if (p.has_weight) {
      T4 w4 = reinterpret_cast<constant const T4*>(in2)[v];
      acc += float(w4.x) * l0 + float(w4.y) * l1 + float(w4.z) * l2 +
          float(w4.w) * l3;
    } else {
      acc += l0 + l1 + l2 + l3;
    }
  }
  for (uint i = aligned_N + tid; i < p.numel; i += gsz) {
    float l = Op::fwd(float(in0[i]), float(in1[i]), p);
    acc += p.has_weight ? float(in2[i]) * l : l;
  }

  float s = c10::metal::threadgroup_sum<float>(smem, acc, lid, tgsz);
  if (lid == 0)
    partials[tgid] = s;
}

#define INSTANTIATE_FUSED_LOSS(NAME, OP, TI)                \
  template [[host_name("fused_loss_pass1_" #NAME "_" #TI)]] \
  kernel void fused_loss_pass1<TI, OP>(                     \
      constant TI*,                                         \
      constant TI*,                                         \
      constant TI*,                                         \
      device float*,                                        \
      constant FusedLossParams&,                            \
      uint,                                                 \
      uint,                                                 \
      uint,                                                 \
      uint,                                                 \
      uint)

INSTANTIATE_FUSED_LOSS(mse, MSEOp, float);
INSTANTIATE_FUSED_LOSS(mse, MSEOp, half);
INSTANTIATE_FUSED_LOSS(mse, MSEOp, bfloat);

INSTANTIATE_FUSED_LOSS(bce, BCEOp, float);
INSTANTIATE_FUSED_LOSS(bce, BCEOp, half);
INSTANTIATE_FUSED_LOSS(bce, BCEOp, bfloat);

// ============================================================================
// BCE None-forward and backward keep their own elementwise kernels (the fused
// pass-1 path above replaces only the mean/sum reduce).
// ============================================================================

template <typename T>
kernel void bce_loss_fwd_none(
    device const T* input [[buffer(0)]],
    device const T* target [[buffer(1)]],
    device const T* weight [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant BCEParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  uint base = gid * 4u;
  if (base + 4u <= p.N) {
    using T4 = vec<T, 4>;
    T4 i4 = reinterpret_cast<device const T4*>(input)[gid];
    T4 t4 = reinterpret_cast<device const T4*>(target)[gid];
    T4 w4 = reinterpret_cast<device const T4*>(weight)[gid];
    T4 res;
    for (uint k = 0; k < 4u; k++) {
      float x = clamp(float(i4[k]), 1e-7f, 1.f - 1e-7f);
      float y = float(t4[k]);
      float l = -y * log(x) - (1.f - y) * log(1.f - x);
      res[k] = T(p.has_weight ? l * float(w4[k]) : l);
    }
    reinterpret_cast<device T4*>(out)[gid] = res;
  } else {
    for (uint i = base; i < p.N; i++) {
      float x = clamp(float(input[i]), 1e-7f, 1.f - 1e-7f);
      float y = float(target[i]);
      float l = -y * log(x) - (1.f - y) * log(1.f - x);
      out[i] = T(p.has_weight ? l * float(weight[i]) : l);
    }
  }
}

// Single backward kernel: 16-element hand-unrolled batched loads with a
// runtime branch on p.reduction. This is the tuned form; profile with a Metal
// frame capture before changing the unroll factor or splitting the kernel.
template <typename T>
kernel void bce_loss_bwd(
    device const T* grad_out [[buffer(0)]],
    device const T* input [[buffer(1)]],
    device const T* target [[buffer(2)]],
    device const T* weight [[buffer(3)]],
    device T* grad_in [[buffer(4)]],
    constant BCEParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  using T4 = vec<T, 4>;
  // dx = (x_raw - y) / (clamp(x_raw) * (1 - clamp(x_raw))). Numerator uses raw
  // x (so grad=0 at x=y=0 or x=y=1), denominator uses clamped x for stability.
  float g_scalar = (p.reduction != 0) ? float(grad_out[0]) * p.scale : 0.f;
  uint base = gid * 16u;
  if (base + 16u <= p.N) {
    uint t = gid * 4u;
    T4 i0 = reinterpret_cast<device const T4*>(input)[t + 0u];
    T4 i1 = reinterpret_cast<device const T4*>(input)[t + 1u];
    T4 i2 = reinterpret_cast<device const T4*>(input)[t + 2u];
    T4 i3 = reinterpret_cast<device const T4*>(input)[t + 3u];
    T4 a0 = reinterpret_cast<device const T4*>(target)[t + 0u];
    T4 a1 = reinterpret_cast<device const T4*>(target)[t + 1u];
    T4 a2 = reinterpret_cast<device const T4*>(target)[t + 2u];
    T4 a3 = reinterpret_cast<device const T4*>(target)[t + 3u];
    float4 xr0 = float4(i0), xr1 = float4(i1), xr2 = float4(i2),
           xr3 = float4(i3);
    float4 xc0 = clamp(xr0, 1e-7f, 1.f - 1e-7f);
    float4 xc1 = clamp(xr1, 1e-7f, 1.f - 1e-7f);
    float4 xc2 = clamp(xr2, 1e-7f, 1.f - 1e-7f);
    float4 xc3 = clamp(xr3, 1e-7f, 1.f - 1e-7f);
    float4 dx0 = (xr0 - float4(a0)) / (xc0 * (1.f - xc0));
    float4 dx1 = (xr1 - float4(a1)) / (xc1 * (1.f - xc1));
    float4 dx2 = (xr2 - float4(a2)) / (xc2 * (1.f - xc2));
    float4 dx3 = (xr3 - float4(a3)) / (xc3 * (1.f - xc3));
    if (p.has_weight) {
      dx0 *= float4(reinterpret_cast<device const T4*>(weight)[t + 0u]);
      dx1 *= float4(reinterpret_cast<device const T4*>(weight)[t + 1u]);
      dx2 *= float4(reinterpret_cast<device const T4*>(weight)[t + 2u]);
      dx3 *= float4(reinterpret_cast<device const T4*>(weight)[t + 3u]);
    }
    float4 g0, g1, g2, g3;
    if (p.reduction == 0) {
      g0 = float4(reinterpret_cast<device const T4*>(grad_out)[t + 0u]) * dx0;
      g1 = float4(reinterpret_cast<device const T4*>(grad_out)[t + 1u]) * dx1;
      g2 = float4(reinterpret_cast<device const T4*>(grad_out)[t + 2u]) * dx2;
      g3 = float4(reinterpret_cast<device const T4*>(grad_out)[t + 3u]) * dx3;
    } else {
      g0 = g_scalar * dx0;
      g1 = g_scalar * dx1;
      g2 = g_scalar * dx2;
      g3 = g_scalar * dx3;
    }
    reinterpret_cast<device T4*>(grad_in)[t + 0u] = T4(g0);
    reinterpret_cast<device T4*>(grad_in)[t + 1u] = T4(g1);
    reinterpret_cast<device T4*>(grad_in)[t + 2u] = T4(g2);
    reinterpret_cast<device T4*>(grad_in)[t + 3u] = T4(g3);
  } else {
    for (uint i = base; i < p.N; i++) {
      float x_raw = float(input[i]);
      float x = clamp(x_raw, 1e-7f, 1.f - 1e-7f);
      float dx = (x_raw - float(target[i])) / (x * (1.f - x));
      if (p.has_weight)
        dx *= float(weight[i]);
      float g = (p.reduction == 0) ? float(grad_out[i]) * dx : g_scalar * dx;
      grad_in[i] = T(g);
    }
  }
}

#define INSTANTIATE_BCE(T)                        \
  template [[host_name("bce_loss_fwd_none_" #T)]] \
  kernel void bce_loss_fwd_none<T>(               \
      device const T*,                            \
      device const T*,                            \
      device const T*,                            \
      device T*,                                  \
      constant BCEParams&,                        \
      uint);                                      \
  template [[host_name("bce_loss_bwd_" #T)]]      \
  kernel void bce_loss_bwd<T>(                    \
      device const T*,                            \
      device const T*,                            \
      device const T*,                            \
      device const T*,                            \
      device T*,                                  \
      constant BCEParams&,                        \
      uint);

INSTANTIATE_BCE(float)
INSTANTIATE_BCE(half)
INSTANTIATE_BCE(bfloat)
