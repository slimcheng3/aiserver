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
"""Runtime provider for PI0.5 native Torch inference on Ascend310P."""

from __future__ import annotations

import logging
import re
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path

from packaging.version import Version

from torch_models.pi05_ascend_310p.inference_config import PI05AscendInferenceConfig, validate_deployment_name
from torch_models.pi05_ascend_310p.input_optimization import configure_input_processors, resize_host_images
from torch_models.pi05_ascend_310p.modeling_pi05_ascend_310p import (
    PI05Ascend310PPolicy,
    configure_pi05_ascend_310p_config,
)
from torch_models.policy_provider import PolicyProvider

PI05_ASCEND_310P_LOAD_OPTIONS = {"skip_weight_init": True}


def resolve_pi05_load_options(*, config, extra_parameters):
    if not extra_parameters:
        return {}
    inference_config = PI05AscendInferenceConfig.parse(extra_parameters)
    # The session owns this fresh config object. Pass the same immutable
    # settings to construction and processors instead of re-reading env vars.
    config.ascend_inference_config = inference_config
    config.ascend_explicit_deployment = True
    return {"inference_config": inference_config}


def validate_pi05_ascend_310p(*, config, bundle_root: Path, tokenizer_path: str | None, device_name: str) -> None:
    """Validate the platform-specific contract before allocating model weights."""

    if "Ascend310P" not in device_name:
        raise ValueError(f"PI05 Ascend310P provider requires Ascend310P, got {device_name!r}")
    if tokenizer_path is None:
        raise ValueError("PI05 Ascend310P provider requires a bundled tokenizer")
    if not (bundle_root / "model.safetensors").is_file():
        raise ValueError("PI05 Ascend310P provider requires bundled model.safetensors")
    try:
        transformers_version = Version(package_version("transformers"))
    except (PackageNotFoundError, ValueError) as exc:
        raise ValueError(f"unable to identify Transformers: {exc}") from exc
    if transformers_version.base_version != "5.3.0":
        raise ValueError(f"PI05 Ascend310P provider requires Transformers 5.3.0, got {transformers_version}")
    if getattr(config, "ascend_cpu_image_resize", False):
        from lerobot.configs import FeatureType, NormalizationMode

        if config.normalization_mapping.get(FeatureType.VISUAL) != NormalizationMode.IDENTITY:
            raise ValueError("PI05 CPU image resize requires IDENTITY visual normalization")


def prepare_pi05_ascend_310p(*, policy, deployment_fingerprint, torch_module, torch_npu_module, device_name):
    # The Session already owns rollback. It must prove device completion before
    # invoking release, including when preparation fails after installing assets.
    result = policy.prepare_for_inference(
        deployment_fingerprint=deployment_fingerprint,
        torch_module=torch_module,
        torch_npu_module=torch_npu_module,
        device_name=device_name,
    )
    settings = getattr(policy, "inference_config", None)
    if getattr(settings, "pi05_fast_plus", False):
        logging.getLogger(__name__).info(
            "Prepared PI05 fast-plus %s (deployment %s)", settings.to_dict(), deployment_fingerprint
        )
    if getattr(settings, "quantization", None) is not None:
        from .quantization.recipes import digest

        snapshot = settings.to_dict()
        spec = snapshot["quantization"]
        snapshot["quantization"] = {
            "digest": settings.quantization.digest,
            "consumer_abi": spec["consumer_abi"],
            "checkpoint_digest": spec["source"]["checkpoint_digest"],
            "recipe_digest": spec["recipe"]["digest"],
            "capture_digest": spec["calibration"]["capture_digest"],
            "platform_digest": digest(spec["platform"]),
            "runtime_torchair": policy.model._quantization_platform["torchair"],
            "scope": spec["scope"],
            "compiler_targets": policy.model._quantization_compile_configs,
        }
        policy._quantization_execution_settings = snapshot
    return result


def validate_pi05_artifacts(*, config, bundle_root, artifacts):
    """Validate quantization configuration once, before artifact IO/allocation."""
    settings = getattr(config, "ascend_inference_config", None)
    spec = getattr(settings, "quantization", None)
    if spec is None:
        if artifacts.artifacts:
            raise ValueError("PI05 auxiliary artifacts require an explicit quantization contract")
        return
    _validate_quantization_config(config, spec)
    from .quantization.runtime import validate_quantized_bundle

    config.ascend_validated_quantization = validate_quantized_bundle(spec, bundle_root, artifacts)


def _validate_quantization_config(config, spec):
    if config.dtype != "float16" or re.fullmatch(r"npu(?::[0-9]+)?", str(config.device)) is None:
        raise ValueError("quantization requires an NPU FP16 runtime, not just profile.dtype")
    expected = {
        "paligemma_variant": "gemma_2b",
        "action_expert_variant": "gemma_300m",
        "chunk_size": 50,
        "max_action_dim": 32,
    }
    if any(getattr(config, key, None) != value for key, value in expected.items()):
        raise ValueError("quantization requires the frozen PI05 architecture/chunk configuration")
    from transformers.models.auto import CONFIG_MAPPING

    from .quantization.shapes import validate_config_shapes

    config.ascend_quantization_shapes = validate_config_shapes(
        config,
        spec,
        patch_size=CONFIG_MAPPING["paligemma"]().vision_config.patch_size,
    )


def release_pi05(*, policy):
    if getattr(getattr(policy, "inference_config", None), "quantization", None) is not None:
        from .quantization.runtime import release_quantization

        release_quantization(policy)
    else:
        from .compilation import release_compilation

        release_compilation(policy.model)


def _execution_metadata(policy) -> dict[str, object]:
    records = policy.model.get_action_fused_stage_timing_records()
    metadata = {"pi05_stage_timing": records[-1]} if records else {}
    inference_config = getattr(policy, "inference_config", None)
    if inference_config is not None:
        snapshot = getattr(policy, "_quantization_execution_settings", None)
        if snapshot is not None:
            from copy import deepcopy

            metadata["pi05_inference_config"] = deepcopy(snapshot)
        else:
            metadata["pi05_inference_config"] = inference_config.to_dict()
    return metadata


def create_provider() -> PolicyProvider:
    return PolicyProvider(
        policy_class=PI05Ascend310PPolicy,
        configure_config=configure_pi05_ascend_310p_config,
        validate=validate_pi05_ascend_310p,
        prepare=prepare_pi05_ascend_310p,
        load_options=PI05_ASCEND_310P_LOAD_OPTIONS,
        execution_metadata=_execution_metadata,
        preprocess_inputs=resize_host_images,
        configure_processors=configure_input_processors,
        resolve_load_options=resolve_pi05_load_options,
        validate_artifacts=validate_pi05_artifacts,
        release=release_pi05,
        validate_deployment_name=validate_deployment_name,
    )


__all__ = [
    "PI05_ASCEND_310P_LOAD_OPTIONS",
    "PI05Ascend310PPolicy",
    "configure_pi05_ascend_310p_config",
    "create_provider",
    "prepare_pi05_ascend_310p",
    "validate_pi05_ascend_310p",
]
