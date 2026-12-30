// Host-side Matmul tiling for Ascend310P1 decoder GEMM (g++ object).
#include "soc_config.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"

using namespace matmul_tiling;

extern "C" int flashrt_npu_decoder_tiling_310p(void* out, int capacity,
                                               int M, int N, int K) {
    if (!out || capacity <= 0 || M <= 0 || M > 256 || N <= 0 || N % 16
            || K <= 0 || K % 32) {
        return -1;
    }
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance(
        FLASHRT_NPU_PLATFORM_NAME);
    if (!platform) {
        return -2;
    }
    MatmulApiTiling api(*platform);
    api.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_INT8, false);
    api.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_INT8, true);
    api.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_INT32);
    api.SetOrgShape(M, N, K);
    api.SetShape(M, N, K);
    api.SetBias(false);
    api.SetBufferSpace(-1, -1, -1);
    optiling::TCubeTiling t;
    if (api.GetTiling(t) != 0) {
        return -3;
    }
    int size = t.GetDataSize();
    if (size <= 0 || size > capacity) {
        return -4;
    }
    t.SaveToBuffer(out, capacity);
    return size;
}
