# PI05 native quantization consumer

The consumer loads published assets; it never fits, reads producer work state, invokes ModelSlim or calls `npu_trans_quant_param`. Generation and acceptance are documented in the [producer guide](../../../../model_utils/docs/pi05-torch-quant-cli.md).

## Metadata and boundaries

- `QuantizationSpec` validates/canonicalizes on construction; `parse` reuses an immutable validated instance. Metadata lives only at schema-v3 `deployment.extra_parameters.quantization`; native Torch `execution`/`bindings` remain empty.
- Legacy v1 uses `quant_ae`, `quant_vlm_l00`…`l16`, `quant_native` (19 roles). v2 uses `quant_params` with identical logical keys, dtypes, shapes and bytes. References contain role/key/dtype/shape/SHA, never a second file path.
- Original checkpoint bytes are retained. Installed metadata may be normalized; Session verifies actual artifact/semantic bytes before allocating weights. The model separately checks checkpoint headers, loaded FP16 weights, source owners/dtypes/directions and unchanged VLM gate.
- Supported geometry is AE18/VLM17, batch1, two 224×224/patch14 cameras (256 tokens each), language48/prefix560, AB2/NFE3 and chunk50. Prepared vision/Conv/Embedding and actual request shapes are checked independently; FP16 deployment policy is unchanged.
- Consumers enforce structural/mathematical interpretation and recipe digest, not complete SDK defaults or producer history. Actual SQ/m4/observer settings are enforced at generation. Provenance cannot add runtime tensor references.
- Legacy recipe canonical/digests remain unchanged. `GENERATED_V3` uses external targets and existing FP32 loss_compare acceptance, not a changed quantization algorithm. Reading old bundles never migrates old work or transfers historical PASS.

## Mathematical ABI

|Domain|Required interpretation|
|---|---|
|AE|Two separate FP16 products; shared QKV quantization; INT8 KN Const; UINT64 dequant high word0; zero INT32 bias/effective offset0; BatchMatMulV2→AscendDequant, not V3. q/k/v/o/up_gate/down order, up before gate. Source offset remains metadata.|
|VLM|Original gate, transformed up, half tanh GeGLU, r16/z16 quantization, `-z*sum(Wq)` bias exactly once; scale high word0x4000 and FP32 mantissa-RNE low word. All seven derived fields and accumulation bounds checked.|
|Rank|Hidden, gate/up outputs and product stay rank3 until Quant flattens to2D. Gate matmul restores rank before tanh GELU; early flattening changes GE fusion/format selection.|

Consumer ABI is `pi05-torch-npu-quant-v1`; compiler ABI `pi05-quant-target-config-v3-vlm-rank3` invalidates all three pre-rank3 target digests. Rebuild under the new identity; never relabel old graphs. Only denoise receives a copied local BalanceMode option; vision/prefix/global options remain unchanged.

## Ownership and cache

Assets build as pending instance-owned sidecars before atomic attachment. Original float parameters remain intact; active quantization rejects training, state mutation, device/dtype conversion and repeated preparation. FP16 fallback requires closing and loading a separate deployment.

Session owns preparation rollback and device drain. Release closes compiled callables before sidecars and Const leases; failed collector/provider cleanup retains ownership for retry. Instances are isolated, resolved `npu:N` indices are preserved, and no global Dynamo reset is used. Steady quantized forward performs no fit, file read, native conversion or NZ preparation.

FP16/quantization share canonical TorchAir loading/saving and the B238 weak-backend/callable ownership seam. Quantized layout `quant-b238-direct-v1` is separate from old transaction directories; old payloads remain untouched. Per-key locks cover first binding/save, not steady inference. Valid disk cache survives close; no complete.json, private HIT snapshot or hash manifest is maintained.

Keys bind deployment/actual parameters, graph/compiler ABI, options and actual software/device. Missing cache compiles normally; explicit format failure may rebuild only its managed key once. I/O, permission, model or GE execution errors do not trigger a second forward. Failed close retains owners. HIT/state labels do not prove zero internal GE building or performance.

Runtime qualification is independent of generation records: `runtime_torchair` identifies actual implementation; `platform_digest` describes generation. Current target is 310P1 / CANN8.1.RC1 B238 / Torch and Torch-NPU2.5.1 / Transformers5.3.0 / GE. The lean CPU suite no longer qualifies B238 serialization/rebase/cold-HIT or installed SDK compatibility; those require separate environment/device acceptance. Production cache support remains. CPU regressions establish neither NPU correctness nor arbitrary-checkpoint quality.
