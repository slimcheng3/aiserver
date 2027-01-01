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
"""Immutable, versioned recipes shared by producers and the native consumer."""

import hashlib
import json
from dataclasses import dataclass

CONSUMER_ABI = "pi05-torch-npu-quant-v1"
BRIDGE_ABI = "pi05-legacy-const-v1"
GENERATED = "pi05-310p-ae108-vlm17-ab2-v1"
GENERATED_V2 = "pi05-310p-ae108-vlm17-ab2-v2"
GENERATED_V3 = "pi05-310p-ae108-vlm17-ab2-v3"
IMPORTED = "pi05-310p-ae108-vlm17-r85-import-v1"
ACCEPTANCE = "pi05-final-action-v1"
REFERENCE = "same-run-capture-fp16-physical-v1"
LOSS_COMPARE_ACCEPTANCE = "pi05-loss-compare-v1"
LOSS_COMPARE_REFERENCE = "external-loss-compare-fp32-v1"


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


@dataclass(frozen=True)
class Recipe:
    id: str
    version: int
    settings_json: str

    def to_dict(self):
        value = {"id": self.id, "version": self.version, "settings": json.loads(self.settings_json)}
        return {**value, "digest": digest(value)}


def resolve_recipe(recipe_id):
    if recipe_id == GENERATED_V3:
        settings = resolve_recipe(GENERATED_V2).to_dict()["settings"]
        settings["acceptance"].update(
            id=LOSS_COMPARE_ACCEPTANCE,
            reference=LOSS_COMPARE_REFERENCE,
            quality_gate="physical_mean_of_per_sample_cosines",
        )
        return Recipe(recipe_id, 3, canonical_json(settings))
    if recipe_id == GENERATED_V2:
        settings = resolve_recipe(GENERATED).to_dict()["settings"]
        settings["acceptance"] = dict(
            id=ACCEPTANCE,
            sq_equivalence="diagnostic",
            reference=REFERENCE,
            quality_gate="physical_mean_of_16_per_sample_cosines",
        )
        return Recipe(recipe_id, 2, canonical_json(settings))
    if recipe_id not in (GENERATED, IMPORTED):
        raise ValueError(f"unknown PI05 quantization recipe: {recipe_id!r}")
    return Recipe(
        recipe_id,
        1,
        canonical_json(
            {
                "consumer_abi": CONSUMER_ABI,
                "architecture": "gemma_2b+gemma_300m",
                "batch_size": 1,
                "camera_count": 2,
                "vision_tokens_per_camera": 256,
                "language_capacity": 48,
                "prefix_tokens": 560,
                "chunk_size": 50,
                "max_action_dim": 32,
                "dtype": "float16",
                "activation": "gelu_tanh",
                "solver": "ab2",
                "schedule": "uniform",
                "steps": 3,
                "vision_ffn": True,
                "image_preprocessing": "layout_aware",
                "action_output_device": "cpu",
                "ae": {
                    "layers": list(range(18)),
                    "projections": ["q", "k", "v", "o", "up_gate", "down"],
                    "sq_alpha": 0.5,
                    "sq_epsilon": 1e-5,
                    "sq_rtol": 0.005,
                    "sq_atol": 0.005,
                    "quant_mode": 1,
                    "is_signed_quant": True,
                    "is_per_channel": True,
                    "calib_method": 0,
                    "is_optimize_graph": False,
                    "amp_num": 0,
                    "effective_offset": 0,
                    "bias_policy": "zero_i32",
                    "encoding": "legacy_u64_high0",
                    "up_gate_order": ["up", "gate"],
                },
                "vlm": {
                    "layers": list(range(17)),
                    "projection": "down",
                    "anti_method": "m4",
                    "alpha": 0.5,
                    "scale_min": 1e-5,
                    "is_shift": False,
                    "ch_align": False,
                    "w_adjust": True,
                    "w_bit": 8,
                    "a_bit": 8,
                    "w_sym": True,
                    "mm_tensor": False,
                    "dev_type": "cpu",
                    "pr": 1.0,
                    "disable_names": ["mlp.gate_proj", "mlp.up_proj"],
                    "disable_last_linear": False,
                    "is_dynamic": False,
                    "do_smooth": False,
                    "use_kvcache_quant": False,
                    "observers": ["StatMinMaxObserver" if i in (0, 3) else "HistogramObserver" for i in range(17)],
                    "act_methods": [1 if i in (0, 3) else 2 for i in range(17)],
                    "encoding": "q16_g32_f32rne_high4000",
                    "bias_policy": "original_i32_once",
                },
                "capture": {
                    "mode": "graphsafe-eager-prefix-denoise/compiled-vision-v1",
                    "fit_samples": 16,
                    "steps": 3,
                    "ae_feeds": 48,
                    "target_in_fit": False,
                    "source_context": "current-ab2-cap48-tanh"
                    if recipe_id == GENERATED
                    else "preserved-legacy-context",
                },
                "modelslim": {"commit": "618633f1efbbcc41eaaeabbdfc624d2fe7264d8d", "metadata_version": "7.0.0rc912"},
                "denoise_memory_policy": "BalanceMode",
            }
        ),
    )
