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

struct SmoothHuberOp {
  // No weight. p0 = beta/delta, flag = is_huber (1=huber, 0=smooth_l1). pass 2
  // folds the mean divide.
  static inline float fwd(float a, float b, constant FusedLossParams& p) {
    float d = a - b;
    float ad = fabs(d);
    float beta = p.p0;
    if (p.flag) {
      return ad < beta ? 0.5f * d * d : beta * (ad - 0.5f * beta);
    } else {
      return ad < beta ? 0.5f * d * d / beta : ad - 0.5f * beta;
    }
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

INSTANTIATE_FUSED_LOSS(smooth_huber, SmoothHuberOp, float);
INSTANTIATE_FUSED_LOSS(smooth_huber, SmoothHuberOp, half);
INSTANTIATE_FUSED_LOSS(smooth_huber, SmoothHuberOp, bfloat);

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

// ============================================================================
// SmoothL1 / Huber Loss standalone kernels (is_huber flag selects formula).
// None-forward and backward keep their own elementwise kernels; mean/sum
// forward reuses the shared fused_loss_pass1 + sum_reduction path.
// The saved-gradient kernels below feed the autograd fusion fast path.
// ============================================================================

// Per-element smooth_l1/huber loss in the input dtype. Mirrors SmoothHuberOp
// but stays in T precision for the None forward (lambda-free for metal3.1).
template <typename T>
static inline T smooth_huber_loss_elem(T d, T t_beta, uint32_t is_huber) {
  T ad = select(-d, d, d >= T(0));
  T l_q = is_huber ? T(0.5) * d * d : T(0.5) * d * d / t_beta;
  T l_l = is_huber ? t_beta * (ad - T(0.5) * t_beta) : ad - T(0.5) * t_beta;
  return select(l_l, l_q, ad < t_beta);
}

template <typename T>
kernel void smooth_huber_fwd_none(
    device const T* input [[buffer(0)]],
    device const T* target [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant SmoothHuberParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  T t_beta = T(p.beta);
  uint base = gid * 4u;
  if (base + 4u <= p.N) {
    using T4 = vec<T, 4>;
    T4 i4 = reinterpret_cast<device const T4*>(input)[gid];
    T4 t4 = reinterpret_cast<device const T4*>(target)[gid];
    T4 res;
    res[0] = smooth_huber_loss_elem(i4[0] - t4[0], t_beta, p.is_huber);
    res[1] = smooth_huber_loss_elem(i4[1] - t4[1], t_beta, p.is_huber);
    res[2] = smooth_huber_loss_elem(i4[2] - t4[2], t_beta, p.is_huber);
    res[3] = smooth_huber_loss_elem(i4[3] - t4[3], t_beta, p.is_huber);
    reinterpret_cast<device T4*>(out)[gid] = res;
  } else {
    for (uint i = base; i < p.N; i++) {
      out[i] = smooth_huber_loss_elem(input[i] - target[i], t_beta, p.is_huber);
    }
  }
}

// Per-element loss gradient factor d(loss)/d(input) in float (lambda-free).
static inline float smooth_huber_grad_elem(
    float d,
    float beta,
    uint32_t is_huber) {
  float ad = abs(d);
  return is_huber ? (ad < beta ? d : beta * sign(d))
                  : (ad < beta ? d / beta : sign(d));
}

template <typename T>
kernel void smooth_huber_bwd(
    device const T* grad_out [[buffer(0)]],
    device const T* input [[buffer(1)]],
    device const T* target [[buffer(2)]],
    device T* grad_in [[buffer(3)]],
    constant SmoothHuberParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  using T4 = vec<T, 4>;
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
    float4 d0 = float4(i0) - float4(a0);
    float4 d1 = float4(i1) - float4(a1);
    float4 d2 = float4(i2) - float4(a2);
    float4 d3 = float4(i3) - float4(a3);
    float4 dg0 = float4(
        smooth_huber_grad_elem(d0[0], p.beta, p.is_huber),
        smooth_huber_grad_elem(d0[1], p.beta, p.is_huber),
        smooth_huber_grad_elem(d0[2], p.beta, p.is_huber),
        smooth_huber_grad_elem(d0[3], p.beta, p.is_huber));
    float4 dg1 = float4(
        smooth_huber_grad_elem(d1[0], p.beta, p.is_huber),
        smooth_huber_grad_elem(d1[1], p.beta, p.is_huber),
        smooth_huber_grad_elem(d1[2], p.beta, p.is_huber),
        smooth_huber_grad_elem(d1[3], p.beta, p.is_huber));
    float4 dg2 = float4(
        smooth_huber_grad_elem(d2[0], p.beta, p.is_huber),
        smooth_huber_grad_elem(d2[1], p.beta, p.is_huber),
        smooth_huber_grad_elem(d2[2], p.beta, p.is_huber),
        smooth_huber_grad_elem(d2[3], p.beta, p.is_huber));
    float4 dg3 = float4(
        smooth_huber_grad_elem(d3[0], p.beta, p.is_huber),
        smooth_huber_grad_elem(d3[1], p.beta, p.is_huber),
        smooth_huber_grad_elem(d3[2], p.beta, p.is_huber),
        smooth_huber_grad_elem(d3[3], p.beta, p.is_huber));
    float4 g0, g1, g2, g3;
    if (p.reduction == 0) {
      g0 = float4(reinterpret_cast<device const T4*>(grad_out)[t + 0u]) * dg0;
      g1 = float4(reinterpret_cast<device const T4*>(grad_out)[t + 1u]) * dg1;
      g2 = float4(reinterpret_cast<device const T4*>(grad_out)[t + 2u]) * dg2;
      g3 = float4(reinterpret_cast<device const T4*>(grad_out)[t + 3u]) * dg3;
    } else {
      g0 = g_scalar * dg0;
      g1 = g_scalar * dg1;
      g2 = g_scalar * dg2;
      g3 = g_scalar * dg3;
    }
    reinterpret_cast<device T4*>(grad_in)[t + 0u] = T4(g0);
    reinterpret_cast<device T4*>(grad_in)[t + 1u] = T4(g1);
    reinterpret_cast<device T4*>(grad_in)[t + 2u] = T4(g2);
    reinterpret_cast<device T4*>(grad_in)[t + 3u] = T4(g3);
  } else {
    for (uint i = base; i < p.N; i++) {
      float d = float(input[i]) - float(target[i]);
      float dg = smooth_huber_grad_elem(d, p.beta, p.is_huber);
      float g = (p.reduction == 0) ? float(grad_out[i]) * dg : g_scalar * dg;
      grad_in[i] = T(g);
    }
  }
}

#define INSTANTIATE_SMOOTH_HUBER(T)                   \
  template [[host_name("smooth_huber_fwd_none_" #T)]] \
  kernel void smooth_huber_fwd_none<T>(               \
      device const T*,                                \
      device const T*,                                \
      device T*,                                      \
      constant SmoothHuberParams&,                    \
      uint);                                          \
  template [[host_name("smooth_huber_bwd_" #T)]]      \
  kernel void smooth_huber_bwd<T>(                    \
      device const T*,                                \
      device const T*,                                \
      device const T*,                                \
      device T*,                                      \
      constant SmoothHuberParams&,                    \
      uint);

INSTANTIATE_SMOOTH_HUBER(float)
INSTANTIATE_SMOOTH_HUBER(half)
INSTANTIATE_SMOOTH_HUBER(bfloat)

// ============================================================================
// FUSED FWD + SAVED-GRAD KERNELS (kernel fusion for fwd+bwd autograd path)
// ============================================================================
// Forward writes loss AND a saved gradient factor; backward reads only
// grad_out + saved_dg, avoiding the second round-trip to load x, y.
// Wins only kick in at reduction=none + N >= 1M; the C++ dispatcher gates
// these via kFusionMinNumel and falls through to the standard custom kernel
// otherwise (which is already optimized for mean/sum via fused_loss_reduce).

template <typename T>
kernel void huber_fwd_sg(
    device const T* input [[buffer(0)]],
    device const T* target [[buffer(1)]],
    device T* out [[buffer(2)]],
    device T* saved_dg [[buffer(3)]],
    constant SmoothHuberParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  const float fbeta = p.beta;
  using T4 = vec<T, 4>;
  constexpr uint VEC = 8u;
  const uint base = gid * VEC;
  if (base + VEC <= p.N) {
    T4 i0 = reinterpret_cast<device const T4*>(input)[gid * 2u];
    T4 i1 = reinterpret_cast<device const T4*>(input)[gid * 2u + 1u];
    T4 t0 = reinterpret_cast<device const T4*>(target)[gid * 2u];
    T4 t1 = reinterpret_cast<device const T4*>(target)[gid * 2u + 1u];
    float4 d0 = float4(i0) - float4(t0);
    float4 d1 = float4(i1) - float4(t1);
    float4 dg0 = clamp(d0, float4(-fbeta), float4(fbeta));
    float4 dg1 = clamp(d1, float4(-fbeta), float4(fbeta));
    float4 ad0 = abs(d0), ad1 = abs(d1);
    float4 q0 = min(ad0, float4(fbeta)), q1 = min(ad1, float4(fbeta));
    float4 lin0 = ad0 - q0, lin1 = ad1 - q1;
    float4 l0 = 0.5f * q0 * q0 + float4(fbeta) * lin0;
    float4 l1 = 0.5f * q1 * q1 + float4(fbeta) * lin1;
    reinterpret_cast<device T4*>(out)[gid * 2u] = T4(l0);
    reinterpret_cast<device T4*>(out)[gid * 2u + 1u] = T4(l1);
    reinterpret_cast<device T4*>(saved_dg)[gid * 2u] = T4(dg0);
    reinterpret_cast<device T4*>(saved_dg)[gid * 2u + 1u] = T4(dg1);
  } else {
    for (uint i = base; i < p.N; i++) {
      float d = float(input[i]) - float(target[i]);
      float dg = clamp(d, -fbeta, fbeta);
      float ad = abs(d);
      float q = min(ad, fbeta);
      float lin = ad - q;
      out[i] = T(0.5f * q * q + fbeta * lin);
      saved_dg[i] = T(dg);
    }
  }
}

template <typename T>
kernel void smooth_l1_fwd_sg(
    device const T* input [[buffer(0)]],
    device const T* target [[buffer(1)]],
    device T* out [[buffer(2)]],
    device T* saved_dg [[buffer(3)]],
    constant SmoothHuberParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  const float fbeta = p.beta;
  const float inv_beta = 1.0f / fbeta;
  const float inv_2beta = 0.5f * inv_beta;
  using T4 = vec<T, 4>;
  constexpr uint VEC = 8u;
  const uint base = gid * VEC;
  if (base + VEC <= p.N) {
    T4 i0 = reinterpret_cast<device const T4*>(input)[gid * 2u];
    T4 i1 = reinterpret_cast<device const T4*>(input)[gid * 2u + 1u];
    T4 t0 = reinterpret_cast<device const T4*>(target)[gid * 2u];
    T4 t1 = reinterpret_cast<device const T4*>(target)[gid * 2u + 1u];
    float4 d0 = float4(i0) - float4(t0);
    float4 d1 = float4(i1) - float4(t1);
    float4 dg0 = clamp(d0, float4(-fbeta), float4(fbeta)) * float4(inv_beta);
    float4 dg1 = clamp(d1, float4(-fbeta), float4(fbeta)) * float4(inv_beta);
    float4 ad0 = abs(d0), ad1 = abs(d1);
    float4 q0 = min(ad0, float4(fbeta)), q1 = min(ad1, float4(fbeta));
    float4 l0 = q0 * q0 * float4(inv_2beta) + (ad0 - q0);
    float4 l1 = q1 * q1 * float4(inv_2beta) + (ad1 - q1);
    reinterpret_cast<device T4*>(out)[gid * 2u] = T4(l0);
    reinterpret_cast<device T4*>(out)[gid * 2u + 1u] = T4(l1);
    reinterpret_cast<device T4*>(saved_dg)[gid * 2u] = T4(dg0);
    reinterpret_cast<device T4*>(saved_dg)[gid * 2u + 1u] = T4(dg1);
  } else {
    for (uint i = base; i < p.N; i++) {
      float d = float(input[i]) - float(target[i]);
      float dg = clamp(d, -fbeta, fbeta) * inv_beta;
      float ad = abs(d);
      float q = min(ad, fbeta);
      out[i] = T(q * q * inv_2beta + (ad - q));
      saved_dg[i] = T(dg);
    }
  }
}

template <typename T>
kernel void huber_or_sl1_bwd_sg(
    device const T* grad_out [[buffer(0)]],
    device const T* saved_dg [[buffer(1)]],
    device T* grad_in [[buffer(2)]],
    constant SmoothHuberParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  using T4 = vec<T, 4>;
  constexpr uint VEC = 8u;
  const uint base = gid * VEC;
  float g_scalar = (p.reduction != 0) ? float(grad_out[0]) * p.scale : 0.f;
  if (base + VEC <= p.N) {
    T4 dg0 = reinterpret_cast<device const T4*>(saved_dg)[gid * 2u];
    T4 dg1 = reinterpret_cast<device const T4*>(saved_dg)[gid * 2u + 1u];
    float4 g0, g1;
    if (p.reduction == 0) {
      g0 = float4(reinterpret_cast<device const T4*>(grad_out)[gid * 2u]) *
          float4(dg0);
      g1 = float4(reinterpret_cast<device const T4*>(grad_out)[gid * 2u + 1u]) *
          float4(dg1);
    } else {
      g0 = g_scalar * float4(dg0);
      g1 = g_scalar * float4(dg1);
    }
    reinterpret_cast<device T4*>(grad_in)[gid * 2u] = T4(g0);
    reinterpret_cast<device T4*>(grad_in)[gid * 2u + 1u] = T4(g1);
  } else {
    for (uint i = base; i < p.N; i++) {
      float dg = float(saved_dg[i]);
      float gout = (p.reduction == 0) ? float(grad_out[i]) : g_scalar;
      grad_in[i] = T(gout * dg);
    }
  }
}

template [[host_name("huber_fwd_sg_half")]]
kernel void huber_fwd_sg<half>(
    device const half*,
    device const half*,
    device half*,
    device half*,
    constant SmoothHuberParams&,
    uint);
template [[host_name("huber_fwd_sg_bfloat")]]
kernel void huber_fwd_sg<bfloat>(
    device const bfloat*,
    device const bfloat*,
    device bfloat*,
    device bfloat*,
    constant SmoothHuberParams&,
    uint);
template [[host_name("huber_fwd_sg_float")]]
kernel void huber_fwd_sg<float>(
    device const float*,
    device const float*,
    device float*,
    device float*,
    constant SmoothHuberParams&,
    uint);

template [[host_name("smooth_l1_fwd_sg_half")]]
kernel void smooth_l1_fwd_sg<half>(
    device const half*,
    device const half*,
    device half*,
    device half*,
    constant SmoothHuberParams&,
    uint);
template [[host_name("smooth_l1_fwd_sg_bfloat")]]
kernel void smooth_l1_fwd_sg<bfloat>(
    device const bfloat*,
    device const bfloat*,
    device bfloat*,
    device bfloat*,
    constant SmoothHuberParams&,
    uint);
template [[host_name("smooth_l1_fwd_sg_float")]]
kernel void smooth_l1_fwd_sg<float>(
    device const float*,
    device const float*,
    device float*,
    device float*,
    constant SmoothHuberParams&,
    uint);

template [[host_name("huber_or_sl1_bwd_sg_half")]]
kernel void huber_or_sl1_bwd_sg<half>(
    device const half*,
    device const half*,
    device half*,
    constant SmoothHuberParams&,
    uint);
template [[host_name("huber_or_sl1_bwd_sg_bfloat")]]
kernel void huber_or_sl1_bwd_sg<bfloat>(
    device const bfloat*,
    device const bfloat*,
    device bfloat*,
    constant SmoothHuberParams&,
    uint);
template [[host_name("huber_or_sl1_bwd_sg_float")]]
kernel void huber_or_sl1_bwd_sg<float>(
    device const float*,
    device const float*,
    device float*,
    constant SmoothHuberParams&,
    uint);
