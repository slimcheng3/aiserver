// Device side of the Ascend310P1 decoder GEMM (Matmul + vector dequant).
#include "soc_config.h"
#include "kernel_operator.h"
#include "bf16_compat.h"
#include "lib/matmul_intf.h"
using namespace AscendC;
using A = MatmulType<TPosition::GM, CubeFormat::ND, int8_t, false>;
using B = MatmulType<TPosition::GM, CubeFormat::ND, int8_t, true>;
using O = MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;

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
