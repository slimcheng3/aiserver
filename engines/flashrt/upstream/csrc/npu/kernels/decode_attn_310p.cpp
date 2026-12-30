// Ascend310P1 decode-attention placeholder.
//
// The 910B4 mixed Mmad+Fixpipe attention kernel cannot compile on dav-m200
// (no Fixpipe). Pi0.5 on 310P should serve with the vendor path by setting
// FLASHRT_NPU_TRANSPOSED_ATTENTION=0 (PagedDecoderAttention /
// npu_incre_flash_attention). This unit still exports the ABI identity symbols
// and a launch entry that refuses, so a misconfigured deploy fails loudly.
#include "soc_config.h"
#include "abi.h"

extern "C" int flashrt_npu_decode_attn(
    void* stream, void* q, void* k, void* v, void* out,
    void* scores, void* probs, void* ctx,
    int mq, int chunk, int column, int end, int kvp, float scale) {
    (void)stream; (void)q; (void)k; (void)v; (void)out;
    (void)scores; (void)probs; (void)ctx;
    (void)mq; (void)chunk; (void)column; (void)end; (void)kvp; (void)scale;
    // 99 = Ascend310P1 has no native transposed decode-attention yet.
    return 99;
}
