// Exact uint8 normalization lookup followed by CHW patch gathering.
#include "soc_config.h"
#include "kernel_operator.h"
#include "bf16_compat.h"
using namespace AscendC;

#if FLASHRT_NPU_CUBE_CORES == 10
// dav-m200: DataCopyPad is unsupported. Copy a padded 14x64 HWC tile with
// ordinary DataCopy (64 = 42 valid RGB bytes + 22 pad), then gather as usual.
__global__ __aicore__ void image_patches_kernel(GM_ADDR raw,GM_ADDR indices,GM_ADDR lut,GM_ADDR output,int views) {
 TPipe pipe;TQue<QuePosition::VECIN,1> iq;TQue<QuePosition::VECOUT,1> oq;
 TBuf<QuePosition::VECCALC> hb,fb,bb,ib,lb,pb,rbuf;
 pipe.InitBuffer(iq,1,896);pipe.InitBuffer(oq,1,608*4);
 pipe.InitBuffer(hb,896*2);pipe.InitBuffer(fb,896*4);pipe.InitBuffer(bb,896*4);pipe.InitBuffer(lb,256*4);pipe.InitBuffer(ib,608*4);
 pipe.InitBuffer(pb,14*64);pipe.InitBuffer(rbuf,32);
 GlobalTensor<uint8_t> ig;GlobalTensor<uint32_t> ix;GlobalTensor<float> og,lg;
 ig.SetGlobalBuffer((__gm__ uint8_t*)raw);ix.SetGlobalBuffer((__gm__ uint32_t*)indices);og.SetGlobalBuffer((__gm__ float*)output);lg.SetGlobalBuffer((__gm__ float*)lut);
 auto values=lb.Get<float>();DataCopy(values,lg,256);auto index=ib.Get<uint32_t>();DataCopy(index,ix,608);PipeBarrier<PIPE_ALL>();
 auto rtmp = rbuf.Get<uint8_t>();
 for(int patch=GetBlockIdx();patch<views*256;patch+=GetBlockNum()) {
  int v=patch/256,ph=(patch%256)/16,pw=patch%16;
  auto tile=pb.Get<uint8_t>();
  // Duplicate has no uint8 on dav-m200; zero via uint16 view.
  Duplicate(tile.ReinterpretCast<uint16_t>(), (uint16_t)0, 14 * 32);
  PipeBarrier<PIPE_V>();
  // 42-byte RGB rows are not DataCopy-aligned; copy 32 + 10 into a zero-padded
  // 64-byte row so we never pull neighboring pixels the way a 64-byte read would.
  for (int r = 0; r < 14; ++r) {
   int src = v*224*224*3+(ph*14+r)*224*3+pw*14*3;
   DataCopy(tile[r*64], ig[src], 32);
   DataCopy(rtmp, ig[src + 32], 32);
   PipeBarrier<PIPE_ALL>();
   for (int i = 0; i < 10; ++i) {
    tile.SetValue(r * 64 + 32 + i, rtmp.GetValue(i));
   }
  }
  PipeBarrier<PIPE_ALL>();
  auto in=iq.AllocTensor<uint8_t>();
  DataCopy(in, tile, 896);
  iq.EnQue(in);
  in=iq.DeQue<uint8_t>();auto halfs=hb.Get<half>();auto floats=fb.Get<float>();auto offsets=bb.Get<int32_t>();
  Cast(halfs,in,RoundMode::CAST_NONE,896);PipeBarrier<PIPE_V>();Cast(offsets,halfs,RoundMode::CAST_RINT,896);PipeBarrier<PIPE_V>();
  auto byte_offsets=offsets.ReinterpretCast<uint32_t>();ShiftLeft(byte_offsets,byte_offsets,uint32_t(2),896);PipeBarrier<PIPE_V>();
  Gather(floats,values,byte_offsets,0,896);PipeBarrier<PIPE_V>();
  auto out=oq.AllocTensor<float>();Gather(out,floats,index,0,608);oq.EnQue(out);iq.FreeTensor(in);
  out=oq.DeQue<float>();
  // 588 floats are not a whole 32-byte DataCopy unit (588*4/32 = 73.5). Copy
  // the aligned prefix, then the 12-float tail with SetValue so we do not
  // spill into the next patch (DataCopyPad is unavailable on dav-m200).
  DataCopy(og[patch*588], out, 576);
  PipeBarrier<PIPE_ALL>();
  for (int i = 576; i < 588; ++i) {
   og.SetValue(patch * 588 + i, out.GetValue(i));
  }
  oq.FreeTensor(out);
 }
}
#else
__global__ __aicore__ void image_patches_kernel(GM_ADDR raw,GM_ADDR indices,GM_ADDR lut,GM_ADDR output,int views) {
 TPipe pipe;TQue<QuePosition::VECIN,1> iq;TQue<QuePosition::VECOUT,1> oq;
 TBuf<QuePosition::VECCALC> hb,fb,bb,ib,lb;
 pipe.InitBuffer(iq,1,896);pipe.InitBuffer(oq,1,608*4);
 pipe.InitBuffer(hb,896*2);pipe.InitBuffer(fb,896*4);pipe.InitBuffer(bb,896*4);pipe.InitBuffer(lb,256*4);pipe.InitBuffer(ib,608*4);
 GlobalTensor<uint8_t> ig;GlobalTensor<uint32_t> ix;GlobalTensor<float> og,lg;
 ig.SetGlobalBuffer((__gm__ uint8_t*)raw);ix.SetGlobalBuffer((__gm__ uint32_t*)indices);og.SetGlobalBuffer((__gm__ float*)output);lg.SetGlobalBuffer((__gm__ float*)lut);
 auto values=lb.Get<float>();DataCopy(values,lg,256);auto index=ib.Get<uint32_t>();DataCopy(index,ix,608);PipeBarrier<PIPE_ALL>();
 for(int patch=GetBlockIdx();patch<views*256;patch+=GetBlockNum()) {
  int v=patch/256,ph=(patch%256)/16,pw=patch%16;
  auto in=iq.AllocTensor<uint8_t>();
  DataCopyExtParams input_params{14,42,630,0,0};DataCopyPadExtParams<uint8_t> padding{true,0,22,0};
  DataCopyPad(in,ig[v*224*224*3+ph*14*224*3+pw*14*3],input_params,padding);iq.EnQue(in);
  in=iq.DeQue<uint8_t>();auto halfs=hb.Get<half>();auto floats=fb.Get<float>();auto offsets=bb.Get<int32_t>();
  Cast(halfs,in,RoundMode::CAST_NONE,896);PipeBarrier<PIPE_V>();Cast(offsets,halfs,RoundMode::CAST_RINT,896);PipeBarrier<PIPE_V>();
  auto byte_offsets=offsets.ReinterpretCast<uint32_t>();ShiftLeft(byte_offsets,byte_offsets,uint32_t(2),896);PipeBarrier<PIPE_V>();
  Gather(floats,values,byte_offsets,0,896);PipeBarrier<PIPE_V>();
  auto out=oq.AllocTensor<float>();Gather(out,floats,index,0,608);oq.EnQue(out);iq.FreeTensor(in);
  out=oq.DeQue<float>();DataCopyExtParams output_params{1,588*4,0,0,0};DataCopyPad(og[patch*588],out,output_params);oq.FreeTensor(out);
 }
}
#endif
extern "C" int flashrt_npu_image_patches(void* stream,void* raw,void* indices,void* lut,void* output,int views) {
 if(!raw||!indices||!lut||!output||views<=0||views>3)return 1;
 image_patches_kernel<<<FLASHRT_NPU_VEC_BLOCKS,nullptr,stream>>>((uint8_t*)raw,(uint8_t*)indices,(uint8_t*)lut,(uint8_t*)output,views);return 0;
}
