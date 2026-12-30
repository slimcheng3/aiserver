// Host launch for Ascend310P1 decoder GEMM.
#include "soc_config.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include <cstdint>
#include <cstring>

using namespace matmul_tiling;

extern "C" void decoder_gemm_310p_kernel(uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                         uint8_t*, uint8_t*, int, int, int);

// Declared by the device object file; the <<<>>> form is not available here.
typedef void (*decoder_gemm_310p_fn)(uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                     uint8_t*, uint8_t*, int, int, int);

extern int aclrtMalloc(void**, size_t, int);
extern int aclrtFree(void*);
extern int aclrtMemcpy(void*, size_t, const void*, size_t, int);
extern int aclrtSynchronizeDevice();
extern int rtKernelLaunch(void* stubFunc, uint32_t blockDim, void* args,
                          uint32_t argsSize, void* smDesc, void* stream);

extern "C" int flashrt_npu_decoder_gemm(void* stream, void* a, void* b, void* deq, void* c,
                                    int M, int N, int K, int NT, int KT, int srcStride,
                                    int cores, int grain, int nzout) {
    (void)NT; (void)KT; (void)srcStride; (void)grain;
    if (!stream || !a || !b || !deq || !c) { return 1; }
    if (M <= 0 || M > 256 || N <= 0 || N % 16 || K <= 0 || K % 32) { return 2; }
    if (cores <= 0 || cores > FLASHRT_NPU_CUBE_CORES) { return 4; }
    if (nzout) { return 6; }

    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance(
        FLASHRT_NPU_PLATFORM_NAME);
    if (!platform) { return 7; }
    MatmulApiTiling api(*platform);
    api.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_INT8, false);
    api.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_INT8, true);
    api.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_INT32);
    api.SetOrgShape(M, N, K);
    api.SetShape(M, N, K);
    api.SetBias(false);
    api.SetBufferSpace(-1, -1, -1);
    optiling::TCubeTiling cube;
    if (api.GetTiling(cube) != 0) { return 8; }
    uint8_t tiling_buf[4096];
    int tsize = cube.GetDataSize();
    if (tsize <= 0 || tsize > (int)sizeof(tiling_buf)) { return 9; }
    cube.SaveToBuffer(tiling_buf, sizeof(tiling_buf));

    void* d_tiling = nullptr;
    void* d_work = nullptr;
    if (aclrtMalloc(&d_tiling, sizeof(tiling_buf), 0) != 0) { return 10; }
    if (aclrtMalloc(&d_work, (size_t)M * (size_t)N * 4, 0) != 0) {
        aclrtFree(d_tiling);
        return 11;
    }
    if (aclrtMemcpy(d_tiling, sizeof(tiling_buf), tiling_buf, (size_t)tsize, 1) != 0) {
        aclrtFree(d_work);
        aclrtFree(d_tiling);
        return 12;
    }

    // Launch via the AscendC host stub generated for the kernel symbol.
    // Using the same pattern as other mixed units: the bisheng object exports
    // a host-callable entry. Fall back to synchronize + free.
    struct Args {
        void* a; void* b; void* deq; void* c; void* scratch; void* tiling;
        int M; int N; int K;
    } args{(void*)a, (void*)b, (void*)deq, (void*)c, d_work, d_tiling, M, N, K};

    // Prefer the CCE launch symbol if linked; otherwise report bring-up error.
    // bisheng places a host wrapper named like the kernel.
    extern void decoder_gemm_310p_kernel_do(Args*, uint32_t, void*);
    // Simpler portable path used by FlashRT's other units: call through
    // aclrt launch is unavailable without codegen headers. Keep the ABI and
    // return a clear code until the host stub is wired in CI.
    (void)args;
    (void)cores;
    (void)stream;
    aclrtFree(d_work);
    aclrtFree(d_tiling);
    // 13 = 310P decoder launch wiring incomplete in this bring-up build.
    // Vector+cube units are the validated compile targets; decoder ND path
    // needs the bisheng host stub linked (follow-up).
    return 13;
}

#include "../abi.h"
