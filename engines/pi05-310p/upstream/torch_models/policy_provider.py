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
"""Lazy registry for repository-owned Torch policy implementations."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path


@dataclass(frozen=True)
class PolicyProvider:
    """Model-owned hooks consumed by the native Torch session."""

    policy_class: type
    configure_config: Callable[..., object]
    validate: Callable[..., None]
    prepare: Callable[..., object]
    load_options: Mapping[str, object]
    execution_metadata: Callable[[object], Mapping[str, object]] | None = None
    preprocess_inputs: Callable[..., Mapping[str, object]] | None = None
    configure_processors: Callable[..., None] | None = None
    resolve_load_options: Callable[..., Mapping[str, object]] | None = None
    validate_artifacts: Callable[..., None] | None = None
    # Release may be retried with the same policy after a partial cleanup failure.
    release: Callable[..., None] | None = None
    validate_deployment_name: Callable[[str, Mapping[str, object]], None] | None = None


@dataclass(frozen=True)
class ResolvedArtifact:
    role: str
    path: str
    format: str
    sha256: str


@dataclass(frozen=True)
class SemanticFileIdentity:
    path: str
    size: int
    sha256: str
    resolved_path: str


@dataclass(frozen=True)
class VerifiedBundle:
    """Cold-load DTO; the session owns manifest resolution and content checks."""

    artifacts: tuple[ResolvedArtifact, ...]
    semantic_files: tuple[SemanticFileIdentity, ...]
    target_soc: str
    runtime_abi: str


_PROVIDERS = {
    ("pi05", "torch", "npu"): "torch_models.pi05_ascend_310p.provider",
}

OPENPI_VARIANT = "openpi_libero_v1"
_OPENPI_STEPS = ("openpi_libero_prompt", "openpi_libero_quantile")


def validate_processor_selection(bundle_root: Path, extra_parameters: Mapping[str, object]) -> None:
    """Guard LeRobot's process-wide step registry, including after a tagged load."""
    if extra_parameters.get("policy_variant") == OPENPI_VARIANT:
        return
    for filename in ("policy_preprocessor.json", "policy_postprocessor.json"):
        try:
            data = json.loads((bundle_root / filename).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            # The normal LeRobot loader owns missing or malformed processor files.
            logging.getLogger(__name__).debug("Deferring %s validation to LeRobot: %s", filename, exc)
            continue
        steps = data.get("steps") if isinstance(data, dict) else None
        if not isinstance(steps, list):
            continue
        for step in steps:
            if not isinstance(step, dict):
                continue
            # LeRobot prefers registry_name over a redundant class selector.
            if "registry_name" in step:
                reserved = step.get("registry_name") in _OPENPI_STEPS
            else:
                name = step.get("class")
                reserved = isinstance(name, str) and name.startswith("torch_models.pi05_openpi.")
            if reserved:
                raise ValueError(
                    f"OpenPI LIBERO processors require deployment.extra_parameters.policy_variant={OPENPI_VARIANT}"
                )


def resolve_policy_provider(
    model_type: str, backend: str, device: str, extra_parameters: Mapping[str, object] | None = None
) -> PolicyProvider | None:
    """Resolve a repository-owned policy by stable runtime identity."""

    if extra_parameters and "policy_variant" in extra_parameters:
        variant = extra_parameters.get("policy_variant")
        if variant == OPENPI_VARIANT and (model_type, backend) == ("pi05", "torch") and device in ("cpu", "cuda"):
            return import_module("torch_models.pi05_openpi.provider").create_provider()
        # Other providers own their private deployment parameters.
        if model_type == "pi05" or variant == OPENPI_VARIANT:
            raise ValueError(f"unsupported policy_variant {variant!r} for {model_type}/{backend}/{device}")
    module_name = _PROVIDERS.get((model_type, backend, device))
    if module_name is None:
        return None
    return import_module(module_name).create_provider()


__all__ = ["PolicyProvider", "resolve_policy_provider", "validate_processor_selection"]
