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
"""Frozen VLA geometry: pre-allocation, prepared structure, request boundary."""

from dataclasses import dataclass

PATCH_SIZE = 14
IMAGE_SIZE = 224


@dataclass(frozen=True)
class ShapeContract:
    cameras: tuple[str, ...]
    language_capacity: int
    vision_tokens: int
    prefix_tokens: int


def validate_config_shapes(config, spec, *, patch_size):
    settings = spec.to_dict()["recipe"]["settings"]
    resolution = getattr(config, "image_resolution", None)
    if (
        not isinstance(resolution, tuple | list)
        or tuple(resolution) != (IMAGE_SIZE, IMAGE_SIZE)
        or any(type(v) is not int for v in resolution)
    ):
        raise ValueError("quantization requires image_resolution=(224,224)")
    if type(patch_size) is not int or patch_size != PATCH_SIZE:
        raise ValueError("quantization requires the qualified patch-14 vision configuration")
    empty = getattr(config, "empty_cameras", 0)
    if type(empty) is not int or empty != 0:
        raise ValueError("quantization forbids added empty cameras")
    features = config.image_features
    cameras = tuple(features)
    if len(cameras) != settings["camera_count"] or any(
        not isinstance(key, str) or "empty_camera_" in key for key in cameras
    ):
        raise ValueError("quantization requires exactly two real cameras")
    for feature in features.values():
        shape = getattr(feature, "shape", ())
        if len(shape) != 3 or shape[0] != 3 or any(type(v) is not int or v < 1 for v in shape):
            raise ValueError("quantized camera features must declare CHW with three channels")
    capacity = config.ascend_inference_config.language_capacity
    vision_tokens = (resolution[0] // patch_size) * (resolution[1] // patch_size)
    prefix = len(cameras) * vision_tokens + capacity
    if (
        vision_tokens != settings["vision_tokens_per_camera"]
        or prefix != settings["prefix_tokens"]
        or capacity != settings["language_capacity"]
    ):
        raise ValueError("quantization vision/language/prefix token contract mismatch")
    return ShapeContract(cameras, capacity, vision_tokens, prefix)


def validate_prepared_shapes(policy):
    config = policy.config
    declared = config.ascend_quantization_shapes
    if policy.model.inference_config != policy.inference_config:
        raise ValueError("prepared core prefix settings differ from the deployment")
    holder = policy.model.paligemma_with_expert
    tower = holder.paligemma.model.vision_tower
    actual = validate_config_shapes(config, policy.inference_config.quantization, patch_size=tower.config.patch_size)
    if actual != declared:
        raise ValueError("camera/prefix contract changed during model construction")
    embeddings = tower.vision_model.embeddings
    patch = embeddings.patch_embedding
    if (
        tower.config.image_size != IMAGE_SIZE
        or tower.config.num_channels != 3
        or embeddings.image_size != IMAGE_SIZE
        or embeddings.patch_size != PATCH_SIZE
        or embeddings.num_patches != declared.vision_tokens
        or embeddings.num_positions != declared.vision_tokens
        or tuple(patch.kernel_size) != (PATCH_SIZE, PATCH_SIZE)
        or tuple(patch.stride) != (PATCH_SIZE, PATCH_SIZE)
        or patch.in_channels != 3
        or tuple(patch.weight.shape[1:]) != (3, PATCH_SIZE, PATCH_SIZE)
        or embeddings.position_embedding.weight.shape[0] != declared.vision_tokens
    ):
        raise ValueError("prepared vision embeddings violate patch/token/prefix contract")
    policy.model._quantization_shapes = declared


def validate_vision_header(files, expected_tokens):
    """Inspect patch/position shapes without allocating the float model."""
    from safetensors import safe_open

    checkpoint = next(f.resolved_path for f in files if f.path == "model.safetensors")
    owner = "paligemma.model.vision_tower.vision_model.embeddings."
    with safe_open(checkpoint, framework="numpy") as reader:
        keys = set(reader.keys())
        shapes = []
        for suffix in ("patch_embedding.weight", "position_embedding.weight"):
            names = [prefix + owner + suffix for prefix in ("model.paligemma_with_expert.", "paligemma_with_expert.")]
            found = [name for name in names if name in keys]
            if len(found) != 1:
                raise ValueError("missing/ambiguous original vision tensor")
            shapes.append(reader.get_slice(found[0]).get_shape())
        patch, position = shapes
        if len(patch) != 4 or patch[1:] != [3, PATCH_SIZE, PATCH_SIZE] or position != [expected_tokens, patch[0]]:
            raise ValueError("checkpoint vision patch/token shape violates quantization contract")


def validate_policy_request(batch, contract):
    for key in contract.cameras:
        tensor = batch.get(key)
        if tensor is None or len(tensor.shape) != 4 or tensor.shape[0] != 1:
            raise ValueError("quantization requires both cameras with batch=1")


def validate_core_request(contract, images, image_masks, tokens, masks, noise):
    if len(images) != len(contract.cameras) or len(image_masks) != len(images):
        raise ValueError("quantization camera count mismatch")
    if any(tuple(image.shape) != (1, 3, IMAGE_SIZE, IMAGE_SIZE) for image in images):
        raise ValueError("quantization requires prepared images [1,3,224,224]")
    if any(tuple(mask.shape) != (1,) for mask in image_masks):
        raise ValueError("quantization requires batch=1 image masks")
    if tuple(tokens.shape) != (1, contract.language_capacity) or tuple(masks.shape) != tuple(tokens.shape):
        raise ValueError("quantization requires batch=1 and fixed language/prefix capacity")
    if noise is not None and tuple(noise.shape) != (1, 50, 32):
        raise ValueError("quantization requires noise [1,50,32]")
