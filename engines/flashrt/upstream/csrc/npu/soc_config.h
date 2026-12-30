// Per-SoC launch geometry for Ascend Pi0.5 kernels.
//
// scripts/npu/build.sh defines FLASHRT_NPU_CUBE_CORES / FLASHRT_NPU_VEC_BLOCKS
// from the selected ASCEND_SOC_VERSION. Kernels must use these macros instead of
// hard-coding 910B4's twenty cube / forty vector blocks.
#ifndef FLASHRT_NPU_SOC_CONFIG_H
#define FLASHRT_NPU_SOC_CONFIG_H

#ifndef FLASHRT_NPU_SOC_VERSION
#error "build the Ascend kernels with scripts/npu/build.sh; FLASHRT_NPU_SOC_VERSION is unset"
#endif
#ifndef FLASHRT_NPU_CUBE_CORES
#error "build the Ascend kernels with scripts/npu/build.sh; FLASHRT_NPU_CUBE_CORES is unset"
#endif
#ifndef FLASHRT_NPU_VEC_BLOCKS
#error "build the Ascend kernels with scripts/npu/build.sh; FLASHRT_NPU_VEC_BLOCKS is unset"
#endif

#if FLASHRT_NPU_CUBE_CORES <= 0 || FLASHRT_NPU_VEC_BLOCKS <= 0
#error "FLASHRT_NPU_CUBE_CORES and FLASHRT_NPU_VEC_BLOCKS must be positive"
#endif

// PlatformAscendCManager name matches the SoC string compiled into the .so.
#ifndef FLASHRT_NPU_PLATFORM_NAME
#define FLASHRT_NPU_PLATFORM_NAME FLASHRT_NPU_SOC_VERSION
#endif

// Cross-core notify after cube/fixpipe work. 910B4 uses PIPE_FIX; dav-m200
// has no FIX pipe and signals completion on PIPE_MTE3 (see AscendC m200 sync).
#if FLASHRT_NPU_CUBE_CORES == 10
#define FLASHRT_NPU_AIC_NOTIFY_PIPE PIPE_MTE3
#else
#define FLASHRT_NPU_AIC_NOTIFY_PIPE PIPE_FIX
#endif

#endif
