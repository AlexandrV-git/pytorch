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
