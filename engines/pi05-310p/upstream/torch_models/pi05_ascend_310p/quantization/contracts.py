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
"""Model-owned JSON contract and resolved asset DTOs (stdlib only).

Paths in this metadata are identities, never an independent file-open interface.
The session resolves and verifies files through inference_manifest first.
"""

import json
import re
from dataclasses import dataclass

from torch_models.policy_provider import ResolvedArtifact, VerifiedBundle  # noqa: F401

from .recipes import BRIDGE_ABI, CONSUMER_ABI, IMPORTED, canonical_json, digest, resolve_recipe

AE_SHAPES = {
    "q": (1024, 2048),
    "k": (1024, 256),
    "v": (1024, 256),
    "o": (2048, 1024),
    "up_gate": (1024, 8192),
    "down": (4096, 1024),
}
VLM_TENSORS = {
    "gate.weight": ("float16", [16384, 2048]),
    "up.weight": ("float16", [16384, 2048]),
    "down.weight": ("int8", [2048, 16384]),
    "weight_scale": ("float32", [2048, 1]),
    "weight_offset": ("float32", [2048, 1]),
    "input_scale": ("float32", [1]),
    "input_offset": ("float32", [1]),
    "quant_bias": ("int32", [2048]),
    "deq_scale": ("int64", [2048]),
}
VLM_DERIVED = {
    "raw": ("float32", [2048]),
    "request": ("float32", [2048]),
    "r32": ("float32", [1]),
    "r16": ("float16", [1]),
    "z16": ("float16", [1]),
    "native": ("int64", [2048]),
    "effective": ("float32", [2048]),
}
WORK_ROLES = ("quant_ae", *(f"quant_vlm_l{i:02d}" for i in range(17)), "quant_native")
LEGACY_ROLES = WORK_ROLES
PACKED_ROLES = ("quant_params",)
ROLES = WORK_ROLES  # Legacy/work callers only; deployment readers use artifact_roles.


def artifact_roles(spec):
    value = spec.to_dict() if isinstance(spec, QuantizationSpec) else spec
    version = value["format_version"]
    if type(version) is not int or version not in (1, 2):
        raise ValueError("unsupported quantization format version")
    return LEGACY_ROLES if version == 1 else PACKED_ROLES


def exact(value, keys, name):
    if not isinstance(value, dict) or set(value) != set(keys.split()):
        raise ValueError(f"{name}: expected exactly {keys}")
    return value


def sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("expected lowercase SHA256")
    return value


def relative_name(value):
    if not isinstance(value, str) or not value or "\\" in value or any(p in ("", ".", "..") for p in value.split("/")):
        raise ValueError("expected normalized relative POSIX name")
    return value


def _files(values):
    if not isinstance(values, list) or not values:
        raise ValueError("semantic file list must not be empty")
    names = []
    for value in values:
        exact(value, "path size sha256", "file identity")
        names.append(relative_name(value["path"]))
        if type(value["size"]) is not int or value["size"] < 0:
            raise ValueError("invalid semantic file size")
        sha(value["sha256"])
    if len(set(names)) != len(names):
        raise ValueError("duplicate semantic file")


def source_names(namespace, layer, projection=None):
    if namespace == "VLM":
        owner = f"paligemma.model.language_model.layers.{layer}.mlp"
        return [f"{owner}.{p}_proj.weight" for p in ("gate", "up", "down")]
    owner = f"gemma_expert.model.layers.{layer}"
    if projection == "up_gate":
        return [f"{owner}.mlp.{p}_proj.weight" for p in ("up", "gate")]
    section = "mlp" if projection == "down" else "self_attn"
    return [f"{owner}.{section}.{projection}_proj.weight"]


def source_shapes():
    """Unquantized checkpoint geometry for the selected AE/VLM parameters."""
    shapes = {}
    for layer in range(18):
        for projection, (k, n) in AE_SHAPES.items():
            for name in source_names("AE", layer, projection):
                shapes[name] = [n // 2 if projection == "up_gate" else n, k]
    for layer in range(17):
        for name, field in zip(source_names("VLM", layer), ("gate.weight", "up.weight", "down.weight"), strict=True):
            shapes[name] = list(VLM_TENSORS[field][1])
    return shapes


def _ref(value, role, key, dtype, shape):
    exact(value, "artifact_role key dtype shape sha256", "tensor reference")
    expected = {"artifact_role": role, "key": key, "dtype": dtype, "shape": list(shape)}
    if any(value[k] != v for k, v in expected.items()) or any(type(x) is not int for x in value["shape"]):
        raise ValueError(f"tensor owner/dtype/shape mismatch: expected {expected}")
    sha(value["sha256"])


def tensor_references(value):
    """Only core tensor slots are references; provenance is opaque JSON."""
    for node in value["ae"]["nodes"]:
        yield from node["tensors"].values()
    for group in value["ae"]["groups"]:
        yield group["inverse16"]
        yield group["multiplier32"]
    for node in value["vlm"]:
        yield from node["tensors"].values()
        yield from node["derived"].values()


def _no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


@dataclass(frozen=True)
class QuantizationSpec:
    canonical: str

    @property
    def digest(self):
        return digest(self.to_dict())

    def to_dict(self):
        return json.loads(self.canonical)

    @classmethod
    def parse(cls, value):
        return value if isinstance(value, cls) else cls(value)

    def __post_init__(self):
        value = self.canonical
        if isinstance(value, str):
            value = json.loads(value, object_pairs_hook=_no_duplicates)
        # JSON round-trip rejects non-JSON types and NaN/Inf at any depth.
        value = json.loads(canonical_json(value))
        exact(
            value,
            "format_version consumer_abi recipe origin source installed_semantic_files calibration producer platform scope ae vlm",
            "quantization",
        )
        if (
            type(value["format_version"]) is not int
            or value["format_version"] not in (1, 2)
            or value["consumer_abi"] != CONSUMER_ABI
        ):
            raise ValueError("unsupported quantization ABI/version")
        recipe = exact(value["recipe"], "id version digest settings", "recipe")
        supported = resolve_recipe(recipe["id"]).to_dict()
        if (
            type(recipe["version"]) is not int
            or recipe["version"] != supported["version"]
            or recipe["digest"] != digest({k: recipe[k] for k in ("id", "version", "settings")})
        ):
            raise ValueError("recipe snapshot/digest mismatch")
        settings, expected = recipe["settings"], supported["settings"]
        exact(settings, " ".join(expected), "recipe settings")
        # Compare the execution interpretation, not fitting or acceptance history.
        core = set(expected) - {"ae", "vlm", "capture", "modelslim", "acceptance"}
        if any(canonical_json(settings[k]) != canonical_json(expected[k]) for k in core):
            raise ValueError("unsupported recipe execution settings")
        for section, keys in (
            ("ae", "layers projections effective_offset bias_policy encoding up_gate_order"),
            ("vlm", "layers projection w_bit a_bit w_sym mm_tensor is_dynamic encoding bias_policy"),
        ):
            exact(settings[section], " ".join(expected[section]), f"recipe {section}")
            if any(canonical_json(settings[section][k]) != canonical_json(expected[section][k]) for k in keys.split()):
                raise ValueError(f"unsupported recipe {section} interpretation")
        for section in ("capture", "modelslim", "acceptance"):
            if section in settings and not isinstance(settings[section], dict):
                raise ValueError(f"recipe {section} must be an object")
        if value["origin"] != ("imported_legacy" if recipe["id"] == IMPORTED else "generated"):
            raise ValueError("recipe origin mismatch")
        source = exact(value["source"], "checkpoint_digest files architecture selected_weight_digests", "source")
        _files(source["files"])
        if source["checkpoint_digest"] != digest(sorted(source["files"], key=lambda f: f["path"])):
            raise ValueError("checkpoint digest mismatch")
        if source["architecture"] != "gemma_2b+gemma_300m":
            raise ValueError("unsupported architecture")
        _files(value["installed_semantic_files"])
        original = {f["path"]: f for f in source["files"]}
        installed = {f["path"]: f for f in value["installed_semantic_files"]}
        if "model.safetensors" not in original or installed.get("model.safetensors") != original["model.safetensors"]:
            raise ValueError("installed checkpoint differs from source")
        exact(value["scope"], "AE VLM", "scope")
        if canonical_json(value["scope"]) != canonical_json({"AE": list(range(18)), "VLM": list(range(17))}):
            raise ValueError("quantization requires ordered complete AE18/VLM17 scope")
        for section in ("calibration", "producer", "platform"):
            if not isinstance(value[section], dict):
                raise ValueError(f"{section} must be an object")
        sha(value["calibration"].get("capture_digest"))
        platform = value["platform"]
        if platform.get("soc") != "Ascend310P1" or platform.get("bridge_abi") != BRIDGE_ABI:
            raise ValueError("unsupported quantization SoC/bridge ABI")
        self._validate_nodes(value)
        object.__setattr__(self, "canonical", canonical_json(value))

    @staticmethod
    def _validate_nodes(value):
        ae = exact(value["ae"], "nodes groups", "ae")
        if (
            not isinstance(ae["nodes"], list)
            or not isinstance(ae["groups"], list)
            or not isinstance(value["vlm"], list)
            or len(ae["nodes"]) != 108
            or len(ae["groups"]) != 72
            or len(value["vlm"]) != 17
        ):
            raise ValueError("incomplete quantization coverage")
        packed = value["format_version"] == 2
        ae_role = "quant_params" if packed else "quant_ae"
        for index, node in enumerate(ae["nodes"]):
            layer, slot = divmod(index, 6)
            projection = tuple(AE_SHAPES)[slot]
            k, n = AE_SHAPES[projection]
            owner = f"gemma_expert.model.layers.{layer}"
            group = "qkv" if projection in ("q", "k", "v") else projection
            exact(node, "namespace layer owner projection group_id source_parameters shape tensors", "AE node")
            if (
                node["namespace"] != "AE"
                or type(node["layer"]) is not int
                or node["layer"] != layer
                or node["owner"] != owner
                or node["projection"] != projection
                or node["group_id"] != f"AE.{layer}.{group}"
                or node["shape"] != [k, n]
                or node["source_parameters"] != source_names("AE", layer, projection)
            ):
                raise ValueError("AE owner/source/group/KN mismatch")
            exact(node["tensors"], "weight dequant", "AE tensors")
            _ref(node["tensors"]["weight"], ae_role, f"AE.{layer}.{projection}.weight", "int8", (k, n))
            _ref(node["tensors"]["dequant"], ae_role, f"AE.{layer}.{projection}.dequant", "int64", (n,))
        for index, group in enumerate(ae["groups"]):
            layer, slot = divmod(index, 4)
            projection = ("qkv", "o", "up_gate", "down")[slot]
            k = AE_SHAPES["q" if projection == "qkv" else projection][0]
            identity = f"AE.{layer}.{projection}"
            exact(
                group, "group_id source_offset effective_offset bias_policy encoding inverse16 multiplier32", "AE group"
            )
            if (
                group["group_id"] != identity
                or type(group["effective_offset"]) is not int
                or group["effective_offset"] != 0
                or type(group["source_offset"]) not in (int, float)
                or group["bias_policy"] != "zero_i32"
                or group["encoding"] != "legacy_u64_high0"
            ):
                raise ValueError("AE group ABI mismatch")
            _ref(group["inverse16"], ae_role, f"{identity}.inverse16", "float16", (k,))
            _ref(group["multiplier32"], ae_role, f"{identity}.multiplier32", "float32", (1,))
        for layer, node in enumerate(value["vlm"]):
            exact(
                node,
                "namespace layer owner source_parameters observer encoding bias_policy tensors derived",
                "VLM node",
            )
            if (
                node["namespace"] != "VLM"
                or type(node["layer"]) is not int
                or node["layer"] != layer
                or node["owner"] != f"paligemma.model.language_model.layers.{layer}.mlp"
                or node["source_parameters"] != source_names("VLM", layer)
                or not isinstance(node["observer"], str)
                or node["encoding"] != "q16_g32_f32rne_high4000"
                or node["bias_policy"] != "original_i32_once"
            ):
                raise ValueError("VLM owner/ABI mismatch")
            for section, fields, role in (
                ("tensors", VLM_TENSORS, f"quant_vlm_l{layer:02d}"),
                ("derived", VLM_DERIVED, "quant_native"),
            ):
                exact(node[section], " ".join(fields), f"VLM {section} fields")
                for name, (dtype, shape) in fields.items():
                    _ref(node[section][name], "quant_params" if packed else role, f"VLM.{layer}.{name}", dtype, shape)
        expected_sources = source_shapes()
        sources = value["source"]["selected_weight_digests"]
        if not isinstance(sources, dict) or set(sources) != set(expected_sources):
            raise ValueError("selected weight coverage mismatch")
        for name, shape in expected_sources.items():
            record = exact(sources[name], "dtype shape fp16_sha256", "source weight")
            if record["dtype"] not in ("float16", "float32", "bfloat16") or record["shape"] != shape:
                raise ValueError(f"source dtype/shape mismatch: {name}")
            sha(record["fp16_sha256"])


def validate_artifact_bindings(spec, artifacts):
    roles = artifact_roles(spec)
    if len(artifacts) != len(roles) or {a.role for a in artifacts} != set(roles):
        raise ValueError(f"quantized deployment requires exactly these artifacts: {roles}")
    if len({a.path for a in artifacts}) != len(artifacts):
        raise ValueError("artifact path aliases are forbidden")
    for artifact in artifacts:
        if artifact.format != "safetensors":
            raise ValueError("quantization accepts safetensors only")
        sha(artifact.sha256)
