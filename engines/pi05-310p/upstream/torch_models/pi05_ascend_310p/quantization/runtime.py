# Copyright (c) 2026 RoboFrame SIG, OpenHarmony Community.
# SPDX-License-Identifier: MulanPSL-2.0
# Licensed under the Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#     http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A
# PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Fail-closed cold-load validation and transactional instance installation."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from safetensors.numpy import load_file

from .contracts import QuantizationSpec, VerifiedBundle, tensor_references, validate_artifact_bindings
from .math import exact_bits, tensor_digest, validate_ae, validate_vlm
from .recipes import CONSUMER_ABI


@dataclass(frozen=True)
class ValidatedAssets:
    spec: QuantizationSpec
    tensors: object

    def get(self, ref):
        return self.tensors[ref["key"]]


def validate_quantized_bundle(spec, bundle_root, artifacts):
    """Consume session-resolved DTO only; metadata never resolves file paths."""
    del bundle_root
    if not isinstance(artifacts, VerifiedBundle):
        raise TypeError("expected session-verified bundle DTO")
    spec = QuantizationSpec.parse(spec)
    data = spec.to_dict()
    validate_artifact_bindings(data, artifacts.artifacts)
    if artifacts.target_soc != "Ascend310P1" or artifacts.runtime_abi != CONSUMER_ABI:
        raise ValueError("manifest target ABI/SoC mismatch")
    expected_semantic = sorted(data["installed_semantic_files"], key=lambda f: f["path"])
    actual_semantic = [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in artifacts.semantic_files]
    if sorted(actual_semantic, key=lambda f: f["path"]) != expected_semantic:
        raise ValueError("checkpoint/installed semantic content mismatch")
    validate_source_header(data, artifacts.semantic_files)
    from .shapes import validate_vision_header

    validate_vision_header(artifacts.semantic_files, data["recipe"]["settings"]["vision_tokens_per_camera"])
    by_role = {a.role: {} for a in artifacts.artifacts}
    for ref in tensor_references(data):
        by_role[ref["artifact_role"]][ref["key"]] = ref
    tensors = {}
    for artifact in artifacts.artifacts:
        loaded = load_file(artifact.path)
        expected = by_role[artifact.role]
        if set(loaded) != set(expected):
            raise ValueError(f"unexpected/missing tensor keys: {artifact.role}")
        for key, array in loaded.items():
            ref = expected[key]
            if (
                array.dtype.name != ref["dtype"]
                or list(array.shape) != ref["shape"]
                or tensor_digest(array) != ref["sha256"]
            ):
                raise ValueError(f"tensor binding mismatch: {artifact.role}/{key}")
            if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
                raise ValueError(f"nonfinite quantization tensor: {key}")
            # bytes backing cannot be made writable again by a caller.
            tensors[key] = np.frombuffer(array.tobytes(), array.dtype).reshape(array.shape)
    assets = ValidatedAssets(spec, MappingProxyType(tensors))
    groups = {g["group_id"]: g for g in data["ae"]["groups"]}
    for node in data["ae"]["nodes"]:
        group = groups[node["group_id"]]
        validate_ae(
            assets.get(node["tensors"]["weight"]),
            assets.get(node["tensors"]["dequant"]),
            assets.get(group["inverse16"]),
            assets.get(group["multiplier32"]),
        )
    for node in data["vlm"]:
        validate_vlm(
            {k: assets.get(r) for k, r in node["tensors"].items()},
            {k: assets.get(r) for k, r in node["derived"].items()},
        )
    return assets


def validate_source_header(data, files):
    from safetensors import safe_open

    checkpoint = next(f.resolved_path for f in files if f.path == "model.safetensors")
    with safe_open(checkpoint, framework="numpy") as reader:
        keys = set(reader.keys())
        for name, record in data["source"]["selected_weight_digests"].items():
            candidates = [prefix + name for prefix in ("model.paligemma_with_expert.", "paligemma_with_expert.")]
            found = [key for key in candidates if key in keys]
            if len(found) != 1:
                raise ValueError(f"missing/ambiguous checkpoint source weight: {name}")
            view = reader.get_slice(found[0])
            dtype = {"F16": "float16", "F32": "float32", "BF16": "bfloat16"}.get(view.get_dtype())
            if dtype != record["dtype"] or view.get_shape() != record["shape"]:
                raise ValueError(f"original checkpoint dtype/shape mismatch: {name}")


def validate_source_weights(holder, assets):
    """Hash final FP16 logical weights, before attaching or compiling anything."""
    import torch

    data = assets.spec.to_dict()
    for name, record in data["source"]["selected_weight_digests"].items():
        module_name, parameter = name.rsplit(".", 1)
        module = holder.get_submodule(module_name)
        if getattr(module, "bias", None) is not None:
            raise ValueError(f"unexpected source projection bias: {name}")
        tensor = getattr(module, parameter)
        if tensor.dtype != torch.float16 or list(tensor.shape) != record["shape"]:
            raise ValueError(f"source logical weight dtype/shape mismatch: {name}")
        array = tensor.detach().cpu().contiguous().numpy()
        if tensor_digest(array) != record["fp16_sha256"]:
            raise ValueError(f"source logical weight digest mismatch: {name}")
    for node in data["vlm"]:
        gate = holder.get_submodule(node["owner"]).gate_proj.weight.detach().cpu().contiguous().numpy()
        exact_bits(assets.get(node["tensors"]["gate.weight"]), gate, "unmodified VLM gate")


class QuantizationHandle:
    def __init__(self, policy, sidecar, leases):
        self.policy, self.sidecar, self.leases = policy, sidecar, leases
        self.closed = False

    def close(self):
        if self.closed:
            return
        core = self.policy.model
        error = None
        # Destroy captured callables before releasing their Const backing.
        from ..compilation import release_compilation

        release_compilation(core)
        core.paligemma_with_expert._quantization = None
        self.sidecar = None
        for index in reversed(range(len(self.leases))):
            try:
                self.leases[index].close()
            except Exception as exc:
                error = error or exc
            else:
                self.leases.pop(index)
        if error is not None:
            raise error
        for owner in (self.policy, core, core.paligemma_with_expert):
            owner._quantization_locked = False
        self.policy._quantization_handle = None
        self.closed = True
        self.policy = None


def prepare_quantization(policy, validated_assets):
    import torch

    from .ge_legacy import register
    from .shapes import validate_prepared_shapes

    if not isinstance(validated_assets, ValidatedAssets):
        raise ValueError("quantization assets were not validated before weight loading")
    if getattr(policy, "_quantization_handle", None) is not None:
        raise RuntimeError("quantization already installed")
    core, assets = policy.model, validated_assets
    holder = core.paligemma_with_expert
    device = next(core.parameters()).device
    if device.type != "npu" or next(core.parameters()).dtype != torch.float16:
        raise ValueError("quantization requires NPU FP16")
    import torch_npu

    if len(holder.gemma_expert.model.layers) != 18 or len(holder.paligemma.model.language_model.layers) != 18:
        raise ValueError("quantization requires exactly 18 AE and 18 VLM layers")
    if holder._qkv_weights_fused:
        raise ValueError("quantization requires separate original QKV source weights")
    validate_prepared_shapes(policy)
    validate_source_weights(holder, assets)
    register()
    # Register rollback ownership before allocation; Session drains on failure.
    handle = QuantizationHandle(policy, None, [])
    policy._quantization_handle = handle
    sidecar = _build_pending(assets, device=device, ops=torch_npu, leases=handle.leases)
    handle.sidecar = holder._quantization = sidecar
    for owner in (policy, core, holder):
        owner._quantization_locked = True
    return handle


def _build_pending(assets, *, device, ops, leases):
    """Build without attaching to a model; the handle owns every acquired lease."""
    from torch import nn

    from .ae_legacy import AELayer, Projection, QuantGroup
    from .ge_legacy import REGISTRY, FrozenConst
    from .vlm_down import DownSidecar

    data = assets.spec.to_dict()
    quantization_digest = assets.spec.digest
    sidecar = nn.Module()
    sidecar.ae, sidecar.vlm = nn.ModuleList(), nn.ModuleList()
    for layer in range(18):
        groups, projections = {}, {}
        for group in data["ae"]["groups"][layer * 4 : layer * 4 + 4]:
            groups[group["group_id"].split(".")[-1]] = QuantGroup(
                assets.get(group["inverse16"]), assets.get(group["multiplier32"]), device=device, ops=ops
            )
        for node in data["ae"]["nodes"][layer * 6 : layer * 6 + 6]:
            weight, scale = assets.get(node["tensors"]["weight"]), assets.get(node["tensors"]["dequant"])
            key = f"{quantization_digest}:AE:{layer}:{node['projection']}"
            leases.append(REGISTRY.acquire(FrozenConst(key, tuple(weight.shape), weight.tobytes(), scale.tobytes())))
            projections[node["projection"]] = Projection(weight, scale, key, device=device)
        sidecar.ae.append(AELayer(groups, projections))
    for node in data["vlm"]:
        sidecar.vlm.append(
            DownSidecar(
                {k: assets.get(r) for k, r in node["tensors"].items()},
                {k: assets.get(r) for k, r in node["derived"].items()},
                device=device,
                ops=ops,
            )
        )
    sidecar.eval()
    return sidecar


def release_quantization(policy):
    handle = getattr(policy, "_quantization_handle", None)
    if handle is not None:
        handle.close()
    else:
        from ..compilation import release_compilation

        release_compilation(policy.model)
    if hasattr(policy.config, "ascend_validated_quantization"):
        del policy.config.ascend_validated_quantization
    if hasattr(policy, "_quantization_execution_settings"):
        del policy._quantization_execution_settings
