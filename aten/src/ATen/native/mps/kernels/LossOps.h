#pragma once
#include <c10/metal/common.h>

// Shared by LossOps.metal and LossOps.mm; layout must stay identical on both.
struct FusedLossParams {
  uint32_t numel; // filled by fused_loss_reduce
  uint32_t has_weight; // filled by fused_loss_reduce
  uint32_t aligned; // filled by fused_loss_reduce: all operands 4-elem aligned
  uint32_t reduction; // ATen: 1=Mean, 2=Sum (set by caller)
  float p0; // op scalar: beta/delta, clamp-lo
  float p1; // op scalar: clamp-hi
  uint32_t flag; // op flag: is_huber, ...
};

// Used by the standalone bce None-forward and backward kernels.
struct BCEParams {
  uint32_t N;
  float scale; // backward: 1/N for Mean, else 1
  uint32_t reduction; // ATen: 0=None, 1=Mean, 2=Sum
  uint32_t has_weight;
};

// Used by the standalone smooth_l1/huber None-forward, backward, and the
// saved-gradient autograd fast-path kernels.
struct SmoothHuberParams {
  uint32_t N;
  float scale; // backward: 1/N for Mean, else 1
  uint32_t reduction; // ATen: 0=None, 1=Mean, 2=Sum
  float beta;
  uint32_t is_huber; // 0=SmoothL1, 1=HuberLoss
};
