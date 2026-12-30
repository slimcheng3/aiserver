// Ascend310P1 decoder INT8 GEMM: Matmul API + vector dequant (no Fixpipe).
//
// Host tiling lives in decoder_tiling_310p.cpp (g++). This translation unit is
// built with bisheng and owns the device kernel plus the C launch ABI.
#include "soc_config.h"
#include "kernel_operator.h"
#include "bf16_compat.h"
#include "lib/matmul_intf.h"
using namespace AscendC;
using A = MatmulType<TPosition::GM, CubeFormat::ND, int8_t, false>;
using B = MatmulType<TPosition::GM, CubeFormat::ND, int8_t, true>;
using O = MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;

extern "C" int flashrt_npu_decoder_tiling_310p(void* out, int capacity,
                                               int M, int N, int K);

__global__ __aicore__ void decoder_gemm_310p_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR deq, GM_ADDR c, GM_ADDR scratch, GM_ADDR tiling,
    int M, int N, int K) {
    TPipe pipe;
    TCubeTiling t;
    for (int i = 0; i < (int)(sizeof(TCubeTiling) / 4); ++i) {
        reinterpret_cast<uint32_t*>(&t)[i] =
            reinterpret_cast<__gm__ uint32_t*>(tiling)[i];
    }
    Matmul<A, B, O, O, CFG_MDL> mm;
    GlobalTensor<int8_t> ag, bg;
    GlobalTensor<int32_t> work;
    GlobalTensor<half> cg;
    GlobalTensor<float> dg;
    ag.SetGlobalBuffer((__gm__ int8_t*)a);
    bg.SetGlobalBuffer((__gm__ int8_t*)b);
    work.SetGlobalBuffer((__gm__ int32_t*)scratch);
    cg.SetGlobalBuffer((__gm__ half*)c);
    dg.SetGlobalBuffer((__gm__ float*)deq);

    if ASCEND_IS_AIC {
        mm.Init(&t, &pipe);
        mm.SetTensorA(ag);
        mm.SetTensorB(bg, true);
        mm.SetTail(M, N);
        mm.IterateAll(work, 0, true);
        mm.End();
        NotifyEvent<FLASHRT_NPU_AIC_NOTIFY_PIPE>(4);
    }
    if ASCEND_IS_AIV {
        WaitEvent(4);
        TQue<QuePosition::VECIN, 1> iq;
        TQue<QuePosition::VECOUT, 1> oq;
        TBuf<QuePosition::VECCALC> sb, fb;
        pipe.InitBuffer(iq, 1, N * 4);
        pipe.InitBuffer(oq, 1, N * 2);
        pipe.InitBuffer(sb, N * 4);
        pipe.InitBuffer(fb, N * 4);
        auto scales = sb.Get<float>();
        DataCopy(scales, dg, N);
        PipeBarrier<PIPE_ALL>();
        for (int row = GetBlockIdx(); row < M; row += GetBlockNum()) {
            auto in = iq.AllocTensor<int32_t>();
            DataCopy(in, work[row * N], N);
            iq.EnQue(in);
            in = iq.DeQue<int32_t>();
            auto f = fb.Get<float>();
            Cast(f, in, RoundMode::CAST_NONE, N);
            PipeBarrier<PIPE_V>();
            Mul(f, f, scales, N);
            PipeBarrier<PIPE_V>();
            auto out = oq.AllocTensor<half>();
            Cast(out, f, RoundMode::CAST_RINT, N);
            oq.EnQue(out);
            out = oq.DeQue<half>();
            DataCopy(cg[row * N], out, N);
            iq.FreeTensor(in);
            oq.FreeTensor(out);
        }
    }
}

extern "C" int aclrtMalloc(void** devPtr, size_t size, int policy);
extern "C" int aclrtFree(void* devPtr);
extern "C" int aclrtMemcpy(void* dst, size_t destMax, const void* src,
                           size_t count, int kind);
extern "C" int aclrtSynchronizeStream(void* stream);

extern "C" int flashrt_npu_decoder_gemm(void* stream, void* a, void* b, void* deq, void* c,
                                    int M, int N, int K, int NT, int KT, int srcStride,
                                    int cores, int grain, int nzout) {
    (void)NT; (void)KT; (void)srcStride; (void)grain;
    if (!stream || !a || !b || !deq || !c) { return 1; }
    if (M <= 0 || M > 256 || N <= 0 || N % 16 || K <= 0 || K % 32) { return 2; }
    if (cores <= 0 || cores > FLASHRT_NPU_CUBE_CORES) { return 4; }
    // Fractal NZ needs Fixpipe; not available on dav-m200.
    if (nzout) { return 6; }

    uint8_t tiling_buf[4096];
    int tsize = flashrt_npu_decoder_tiling_310p(tiling_buf, sizeof(tiling_buf), M, N, K);
    if (tsize <= 0) { return 8; }

    void* d_tiling = nullptr;
    void* d_work = nullptr;
    if (aclrtMalloc(&d_tiling, sizeof(tiling_buf), 0) != 0) { return 10; }
    if (aclrtMalloc(&d_work, (size_t)M * (size_t)N * sizeof(int32_t), 0) != 0) {
        aclrtFree(d_tiling);
        return 11;
    }
    // 1 == ACL_MEMCPY_HOST_TO_DEVICE
    if (aclrtMemcpy(d_tiling, sizeof(tiling_buf), tiling_buf, (size_t)tsize, 1) != 0) {
        aclrtFree(d_work);
        aclrtFree(d_tiling);
        return 12;
    }
    decoder_gemm_310p_kernel<<<cores, nullptr, stream>>>(
        (uint8_t*)a, (uint8_t*)b, (uint8_t*)deq, (uint8_t*)c,
        (uint8_t*)d_work, (uint8_t*)d_tiling, M, N, K);
    aclrtSynchronizeStream(stream);
    aclrtFree(d_work);
    aclrtFree(d_tiling);
    return 0;
}

#include "../abi.h"
