"""Setup-time static W8A8 linear bindings for captured NPU pipelines.

The calibration observer is only used by the eager setup pass. Frozen
bindings contain real INT8 operands and constant device scales; graph replay
never measures an activation or changes a quantization parameter.
"""
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F

# acl.ACL_FORMAT_FRACTAL_NZ: the cube-friendly fractal weight layout.
_ACL_FORMAT_FRACTAL_NZ = 29


def _fractal_nz_supported() -> bool:
    """310P TransData has no bfloat16 kernel, so NZ cast cannot run there.

    ND BF16 matmul still works on 310P. NZ remains a setup optimization on
    chips whose TransData library accepts bfloat16.
    """
    import os

    soc = os.environ.get("ASCEND_SOC_VERSION", "")
    if "310P" in soc:
        return False
    try:
        name = str(torch.npu.get_device_name(0))
    except Exception:
        return True
    return "310P" not in name


def cann_attention_inputs(q, k, v):
    """310P fused-attention binaries are FP16. Cast BF16 serving tensors for the op.

    Returns the tensors to pass to CANN and the dtype the caller should restore.
    ``restore`` is None when the inputs can be used unchanged.
    """
    if _fractal_nz_supported() or q.dtype != torch.bfloat16:
        return q, k, v, None
    return q.to(torch.float16), k.to(torch.float16), v.to(torch.float16), q.dtype


def cann_geglu(gu):
    """310P GeGlu accepts FP16 and FP32. Cast BF16 activations for the op."""
    import torch_npu

    if _fractal_nz_supported() or gu.dtype != torch.bfloat16:
        return torch_npu.npu_geglu(gu, dim=-1, approximate=1, activate_left=True)[0]
    hidden = torch_npu.npu_geglu(
        gu.to(torch.float16), dim=-1, approximate=1, activate_left=True)[0]
    return hidden.to(gu.dtype)


def _soc_310p() -> bool:
    return not _fractal_nz_supported()


@contextmanager
def cann_binary_kernels():
    """Select 310P fused-norm binaries. JIT compile stays on for BF16 GEMMs."""
    if not _soc_310p():
        yield
        return
    torch.npu.set_compile_mode(jit_compile=False)
    try:
        yield
    finally:
        torch.npu.set_compile_mode(jit_compile=True)


def cann_add_layer_norm(x, zeros, gamma, beta, eps):
    """LayerNorm after an optional residual add.

    310P AddLayerNorm binaries launch, but the FP16/FP32 kernels return the
    unnormalized residual (ones stay near 1000 instead of 0). BF16
    ``F.layer_norm`` is unsupported on this chip, so 310P computes the norm
    in FP32 and restores the serving dtype.
    """
    import torch_npu

    if not _soc_310p():
        return torch_npu.npu_add_layer_norm(x, zeros, gamma, beta, eps)
    # Capture on 310P needs jit_compile=False so LayerNorm/Cast stay on aclnn.
    with cann_binary_kernels():
        summed = x.to(torch.float32) + zeros.to(torch.float32)
        y = F.layer_norm(
            summed, (summed.shape[-1],),
            gamma.to(torch.float32), beta.to(torch.float32), eps)
    return y.to(x.dtype), None, None, summed


def _rms_norm_fp32(x, gamma, eps):
    x32 = x.to(torch.float32)
    scale = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x32 * scale * gamma.to(torch.float32)


def cann_rms_norm(x, gamma, eps):
    """RMSNorm. 310P fused RmsNorm can match eager tensors, then fault in-frame.

    Isolated 310P launches of the FP32 binary were numerically correct, but the
    encoder frame raised AICore 507015 on ``RmsNorm_2_high_performance``. 310P
    therefore uses the FP32 elementwise RMS already used by the diagnostic
    pipeline.
    """
    import torch_npu

    if not _soc_310p():
        return torch_npu.npu_rms_norm(x, gamma, eps)
    with cann_binary_kernels():
        y = _rms_norm_fp32(x, gamma, eps)
    return y.to(x.dtype), None


def cann_add_rms_norm(x, residual, gamma, eps):
    """Residual add plus RMSNorm. 310P uses the same FP32 elementwise path."""
    import torch_npu

    if not _soc_310p():
        return torch_npu.npu_add_rms_norm(x, residual, gamma, eps)
    with cann_binary_kernels():
        summed = x.to(torch.float32) + residual.to(torch.float32)
        y = _rms_norm_fp32(summed, gamma, eps)
    return y.to(x.dtype), None, summed.to(x.dtype)


@dataclass
class CalibrationWeight:
    tensor: torch.Tensor
    name: str
    amax: torch.Tensor
    calls: int = 0

    @classmethod
    def create(cls, tensor, name):
        return cls(tensor, name, torch.zeros((), device=tensor.device))

    def reset(self):
        self.amax.zero_()
        self.calls = 0

    def __call__(self, x, bias=None):
        self.amax.copy_(torch.maximum(self.amax, x.float().abs().amax()))
        self.calls += 1
        return F.linear(x, self.tensor, bias)


@dataclass
class StepCalibrationWeight:
    """Observer for a projection the decoder runs once per denoise step.

    The activation magnitude moves along the ODE trajectory, so one scale for
    the whole trajectory spends most of its range on steps that do not need it.
    The step index is the call index: the decoder loop visits every layer once
    per step, in step order, so the k-th call to a given projection is step k.
    """

    tensor: torch.Tensor
    name: str
    amax: torch.Tensor
    calls: int = 0

    @classmethod
    def create(cls, tensor, name, steps):
        if steps <= 0:
            raise ValueError("a step observer needs a positive step count")
        return cls(tensor, name, torch.zeros(steps, device=tensor.device))

    def reset(self):
        self.amax.zero_()
        self.calls = 0

    def __call__(self, x, bias=None):
        step = self.calls % self.amax.numel()
        self.amax[step] = torch.maximum(self.amax[step], x.float().abs().amax())
        self.calls += 1
        return F.linear(x, self.tensor, bias)


@dataclass(frozen=True)
class StaticInt8Weight:
    tensor: torch.Tensor
    input_scales: torch.Tensor
    output_scales: torch.Tensor
    activation_scale: float
    weight_scale: float

    @classmethod
    def bind(cls, weight, activation_amax):
        import torch_npu
        act_scale = max(float(activation_amax) / 127.0, 1e-12)
        weight_scale = max(float(weight.float().abs().amax().cpu()) / 127.0, 1e-12)
        quantized = (weight.float() / weight_scale).round().clamp(-127, 127).to(torch.int8)
        # CANN consumes logical (K,N); packing is setup-only.
        quantized = quantized.contiguous().t()
        scales = torch.full((weight.shape[1],), 1.0 / act_scale,
                            dtype=torch.float32, device=weight.device)
        # Compute the descale product once in FP32, as the house contract requires.
        import numpy as np
        product = float(np.float32(act_scale) * np.float32(weight_scale))
        output_scales = torch.full((weight.shape[0],), product,
                                  dtype=torch.bfloat16, device=weight.device)
        return cls(quantized, scales, output_scales, act_scale, weight_scale)

    def __call__(self, x, bias=None):
        import torch_npu
        shape = x.shape[:-1] + (self.tensor.shape[-1],)
        q = torch_npu.npu_quantize(x.reshape(-1, x.shape[-1]).float(),
                                   self.input_scales, None, torch.qint8,
                                   axis=-1, div_mode=False)
        out = torch_npu.npu_quant_matmul(q, self.tensor, self.output_scales,
                                        output_dtype=torch.bfloat16)
        out = out.reshape(shape).to(x.dtype)
        return out if bias is None else out + bias


@dataclass(frozen=True)
class NzBf16Weight:
    """BF16 projection whose weight is held in Ascend fractal-NZ layout.

    CANN reads an NZ operand with contiguous fractal loads instead of the
    strided row gather an ND weight forces, which is the layout the cube
    pipeline wants. The cast is setup-only: ``tensor`` is the logical ``(K, N)``
    transpose of the stored ``(N, K)`` weight, converted once and then never
    touched again, so replay sees a plain ``addmm``.

    ``npu_linear`` cannot consume an NZ operand (it resolves to an aclop matmul,
    which graph capture rejects), so the biased form is ``addmm``.
    """

    tensor: torch.Tensor
    out_features: int

    @classmethod
    def bind(cls, weight, pad_in: int = 0, pad_out: int = 0):
        """Convert a stored ``(N, K)`` BF16 weight, optionally zero-padded.

        ``pad_in``/``pad_out`` extend K and N with zeros. A zero column adds
        exactly nothing to the dot product and a zero row produces exactly zero,
        so padding changes the GEMM tiling without changing the represented
        function. It does change fp32 accumulation grouping, so a padded weight
        is validated against the reference cosine gate rather than bit equality.
        """
        import torch_npu

        if weight.dtype != torch.bfloat16:
            raise ValueError("NZ binding expects a BF16 serving weight")
        if pad_in or pad_out:
            weight = F.pad(weight, (0, pad_in, 0, pad_out))
        transposed = weight.t().contiguous()
        if _fractal_nz_supported():
            transposed = torch_npu.npu_format_cast(transposed, _ACL_FORMAT_FRACTAL_NZ)
        return cls(transposed, weight.shape[0])

    def __call__(self, x, bias=None):
        flat = x.reshape(-1, x.shape[-1])
        if bias is None:
            out = torch.matmul(flat, self.tensor)
        else:
            # addmm promotes to the widest operand, so an FP32 bias would make
            # the whole activation chain FP32. The stored vision biases are
            # already BF16 values held in an FP32 container, so matching the
            # activation dtype is lossless; callers pre-cast to keep this a
            # no-op on the hot path.
            out = torch.addmm(bias.to(flat.dtype), flat, self.tensor)
        return out.reshape(x.shape[:-1] + (self.out_features,))


def linear(x, weight, bias=None):
    """Resolve a setup-time binding while constructing a captured graph."""
    if isinstance(weight, (CalibrationWeight, StaticInt8Weight, StaticRowInt8Weight,
                           NzBf16Weight, StepCalibrationWeight)):
        return weight(x, bias)
    if (bias is not None and bias.dtype == torch.float32
            and x.dtype == torch.bfloat16 and x.device.type == "npu"
            and weight.dtype == torch.bfloat16):
        import torch_npu
        shape = x.shape[:-1] + (weight.shape[0],)
        return torch_npu.npu_linear(x.reshape(-1, x.shape[-1]), weight, bias).reshape(shape)
    return F.linear(x, weight, bias)


@dataclass
class RowCalibrationWeight(CalibrationWeight):
    image_rows: int = 0

    @classmethod
    def create(cls, tensor, name, image_rows):
        return cls(tensor, name, torch.zeros(image_rows + 1, device=tensor.device),
                   image_rows=image_rows)

    def __call__(self, x, bias=None):
        rows = x.float().abs().reshape(-1, x.shape[-1]).amax(-1)
        if rows.numel() <= self.image_rows:
            raise ValueError("calibration requires image and language tokens")
        # Camera token positions have individual scales. Language tokens
        # share a conservative scale across positions and prompt lengths.
        values = torch.cat((rows[:self.image_rows], rows[self.image_rows:].amax().view(1)))
        self.amax.copy_(torch.maximum(self.amax, values))
        self.calls += 1
        return F.linear(x, self.tensor, bias)


@dataclass(frozen=True)
class StaticRowInt8Weight:
    """Static token-row activations and output-channel INT8 weights.

    Buckets are prepared during warmup before graph capture. No reduction or
    scale update occurs in captured execution. Language rows share the last
    calibration scale, so an unseen prompt length needs no invented samples.
    """
    tensor: torch.Tensor
    activation_scales: torch.Tensor
    weight_scales: torch.Tensor
    image_rows: int
    buckets: dict
    quantizer: object = None

    @classmethod
    def bind(cls, weight, activation_amax, image_rows, quantizer=None, nz=False):
        import numpy as np
        amax = np.asarray(activation_amax, dtype=np.float32)
        if amax.shape != (image_rows + 1,) or not np.isfinite(amax).all() or (amax < 0).any():
            raise ValueError("invalid real-data activation statistics")
        if weight.ndim != 2:
            raise ValueError("linear weight must be a matrix")
        acts = torch.as_tensor(amax.copy(), device=weight.device).clamp_min(1e-10) / 127.0
        scales = (weight.float().abs().amax(-1) / 127.0).clamp_min(1e-10)
        if not bool(torch.isfinite(scales).all().cpu()):
            raise ValueError("weight contains nonfinite values")
        quantized = (weight.float() / scales[:, None]).round().clamp(-127, 127).to(torch.int8)
        packed = quantized.contiguous().t()
        if nz:
            # Fractal-NZ pays on the wide-K reduction and loses on the narrow
            # ones, so callers opt in per site rather than globally.
            import torch_npu
            packed = torch_npu.npu_format_cast(packed.contiguous(), _ACL_FORMAT_FRACTAL_NZ)
        return cls(packed, acts, scales, image_rows, {}, quantizer)

    def scales_for_rows(self, rows, columns, device):
        if rows <= self.image_rows:
            raise ValueError("expected image and language token rows")
        if rows not in self.buckets:
            acts = torch.cat((self.activation_scales[:self.image_rows],
                              self.activation_scales[-1:].expand(rows - self.image_rows)))
            self.buckets[rows] = (acts, acts.reciprocal().contiguous(),
                                  torch.ones(columns, device=device))
        return self.buckets[rows]

    def quantize_input(self, x):
        import torch_npu
        flat = x.reshape(-1, x.shape[-1])
        acts, inverse, ones = self.scales_for_rows(flat.shape[0], flat.shape[1], x.device)
        if self.quantizer is None:
            q = torch_npu.npu_quantize(flat.float() * inverse[:, None], ones,
                                       None, torch.qint8, axis=-1, div_mode=False)
        else:
            q = self.quantizer(flat, inverse)
        return q, acts

    def project_quantized(self, q, acts, shape, dtype, bias=None):
        import torch_npu
        out = torch_npu.npu_quant_matmul(q, self.tensor, self.weight_scales,
                                        pertoken_scale=acts, output_dtype=torch.bfloat16)
        out = out.reshape(shape[:-1] + (self.tensor.shape[-1],)).to(dtype)
        return out if bias is None else out + bias

    def __call__(self, x, bias=None):
        q, acts = self.quantize_input(x)
        return self.project_quantized(q, acts, x.shape, x.dtype, bias)


@dataclass(frozen=True)
class StaticRowInt8Group:
    """Share one frozen input quantization across separate native GEMMs."""
    weights: tuple

    @classmethod
    def bind(cls, weights):
        weights = tuple(weights)
        if not weights or not all(isinstance(w, StaticRowInt8Weight) for w in weights):
            raise ValueError("group requires static row INT8 weights")
        first = weights[0]
        for weight in weights[1:]:
            if (weight.image_rows != first.image_rows
                    or weight.tensor.shape[0] != first.tensor.shape[0]
                    or weight.tensor.device != first.tensor.device
                    or not torch.equal(weight.activation_scales, first.activation_scales)):
                raise ValueError("shared quantization requires identical input scales and layout")
        return cls(weights)

    def __call__(self, x):
        q, acts = self.weights[0].quantize_input(x)
        return tuple(w.project_quantized(q, acts, x.shape, x.dtype) for w in self.weights)
