// Device activation storage type for AscendC kernels.
// 910B4: native bfloat16_t. 310P1: float16_t (no BF16 ISA).
#ifndef FLASHRT_NPU_BF16_COMPAT_H
#define FLASHRT_NPU_BF16_COMPAT_H

#include "soc_config.h"

#if FLASHRT_NPU_CUBE_CORES == 10
using flashrt_bf16 = float16_t;
#define FLASHRT_NPU_STORAGE_FP16 1
#else
using flashrt_bf16 = bfloat16_t;
#endif

#endif
