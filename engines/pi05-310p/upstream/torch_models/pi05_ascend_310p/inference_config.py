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
"""Model-owned deployment parameters; independent of Torch and ROS imports."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

FAST_PLUS_DEPLOYMENT = "torch-npu-fast-plus"


def fast_plus_parameters() -> dict[str, Any]:
    return {
        "visual_tokens_per_camera": 252,
        "prefix_attention": "shared_kv_position_major",
        "action_attention": "shared_kv_position_major",
        "rgb8_decoder": "neon_chw_exact_div255_v1",
    }


def _object(value: object, allowed: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a JSON object with string keys")
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"unknown {name} fields: {sorted(unknown)}")
    return dict(value)


@dataclass(frozen=True)
class DenoisingConfig:
    solver: str = "euler"
    schedule: str = "uniform"
    steps: int = 10

    def __post_init__(self) -> None:
        if self.solver not in ("euler", "ab2"):
            raise ValueError("PI05 denoising.solver must be euler or ab2")
        if self.schedule != "uniform":
            raise ValueError("PI05 Ascend310P currently supports only a uniform schedule")
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError("PI05 denoising.steps must be a positive integer")
        if self.solver == "ab2" and self.steps < 2:
            raise ValueError("PI05 AB2 requires at least two network evaluations")

    @property
    def timesteps(self) -> tuple[float, ...]:
        return tuple(1.0 - step / self.steps for step in range(self.steps)) + (0.0,)

    @classmethod
    def parse(cls, value: object) -> DenoisingConfig:
        return cls(**_object(value, {"solver", "schedule", "steps"}, "PI05 denoising"))


@dataclass(frozen=True)
class PI05AscendInferenceConfig:
    denoising: DenoisingConfig = field(default_factory=DenoisingConfig)
    language_capacity: int | None = None
    vision_ffn: bool = False
    image_preprocessing: str = "native"
    action_output_device: str = "npu"
    quantization: object | None = None
    pi05_fast_plus: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.denoising, DenoisingConfig):
            raise ValueError("PI05 denoising must be a DenoisingConfig")
        if self.language_capacity is not None and (
            type(self.language_capacity) is not int or self.language_capacity < 1
        ):
            raise ValueError("PI05 language_capacity must be null or a positive integer")
        if type(self.vision_ffn) is not bool:
            raise ValueError("PI05 vision_ffn must be a boolean")
        if self.image_preprocessing not in ("native", "layout_aware"):
            raise ValueError("PI05 image_preprocessing must be native or layout_aware")
        if self.action_output_device not in ("npu", "cpu"):
            raise ValueError("PI05 action_output_device must be npu or cpu")
        if type(self.pi05_fast_plus) is not bool:
            raise ValueError("pi05_fast_plus must be a boolean")
        if self.pi05_fast_plus and (
            self.denoising != DenoisingConfig("ab2", "uniform", 3)
            or self.language_capacity != 48
            or not self.vision_ffn
            or self.image_preprocessing != "layout_aware"
            or self.action_output_device != "cpu"
            or self.quantization is not None
        ):
            raise ValueError("fast-plus requires unquantized fast AB2/3, capacity 48 and CPU output")
        if self.quantization is not None:
            from .quantization.contracts import QuantizationSpec

            if not isinstance(self.quantization, QuantizationSpec):
                raise ValueError("quantization must be a validated QuantizationSpec")
            if (
                self.denoising != DenoisingConfig("ab2", "uniform", 3)
                or self.language_capacity != 48
                or not self.vision_ffn
                or self.image_preprocessing != "layout_aware"
                or self.action_output_device != "cpu"
            ):
                raise ValueError("quantization requires the frozen fast AB2/cap48 configuration")

    @classmethod
    def parse(cls, value: object) -> PI05AscendInferenceConfig:
        values = _object(
            value,
            {
                "denoising",
                "language_capacity",
                "vision_ffn",
                "image_preprocessing",
                "action_output_device",
                "quantization",
                "fast_plus",
            },
            "PI05 extra_parameters",
        )
        if "denoising" in values:
            values["denoising"] = DenoisingConfig.parse(values["denoising"])
        if "fast_plus" in values:
            options = values.pop("fast_plus")
            if options != fast_plus_parameters() or type(options["visual_tokens_per_camera"]) is not int:
                raise ValueError("unsupported fast_plus parameters")
            values["pi05_fast_plus"] = True
        if "quantization" in values:
            from .quantization.contracts import QuantizationSpec

            values["quantization"] = QuantizationSpec.parse(values["quantization"])
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        result = {
            "denoising": asdict(self.denoising),
            "language_capacity": self.language_capacity,
            "vision_ffn": self.vision_ffn,
            "image_preprocessing": self.image_preprocessing,
            "action_output_device": self.action_output_device,
        }
        if self.pi05_fast_plus:
            result["fast_plus"] = fast_plus_parameters()
        if self.quantization is not None:
            result["quantization"] = self.quantization.to_dict()
        return result

    @property
    def cache_key(self) -> str:
        # Derived entirely from effective settings. No user checksum or file
        # verification is required for inline deployment parameters.
        return (
            f"{self.denoising.solver}-{self.denoising.schedule}-{self.denoising.steps}"
            f"-capacity-{self.language_capacity}-vision-ffn-{int(self.vision_ffn)}"
            f"-images-{self.image_preprocessing}-output-{self.action_output_device}"
            + ("-fast252-shared-prefix-action-rgb8-v1" if self.pi05_fast_plus else "")
            + (f"-quant-{self.quantization.digest}" if self.quantization is not None else "")
        )


def deployment_parameters(mode: str) -> dict[str, Any]:
    """Return an independent settings snapshot for the model's named presets."""
    if mode not in ("fidelity", "fast", "fast-plus"):
        raise ValueError(f"unknown PI05 Ascend310P deployment mode: {mode!r}")
    return PI05AscendInferenceConfig(
        denoising=DenoisingConfig(
            solver="euler" if mode == "fidelity" else "ab2", steps=10 if mode == "fidelity" else 3
        ),
        language_capacity=200 if mode == "fidelity" else 48,
        pi05_fast_plus=mode == "fast-plus",
        vision_ffn=True,
        image_preprocessing="layout_aware",
        action_output_device="cpu",
    ).to_dict()


def validate_deployment_name(name: str, parameters: Mapping[str, object]) -> None:
    if (name == FAST_PLUS_DEPLOYMENT) != ("fast_plus" in parameters):
        raise ValueError("PI05 fast_plus parameters require the explicit torch-npu-fast-plus deployment")
