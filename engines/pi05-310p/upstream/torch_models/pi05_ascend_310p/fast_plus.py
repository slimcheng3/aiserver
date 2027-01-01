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
"""Fixed two-camera FastVLA selection and single-KV Gemma contractions (see NOTICE)."""

import math

import torch
from torch.nn import functional as F

CAMERAS = 2
PATCHES_PER_CAMERA = 256
KEEP_PER_CAMERA = 252
VISUAL_TOKENS = CAMERAS * PATCHES_PER_CAMERA
LANGUAGE_SLOTS = 48


def _rms_normalize(features):
    features_fp32 = features.float()
    power = (features_fp32 * features_fp32).mean(dim=-1, keepdim=True)
    return (features_fp32 * torch.rsqrt(power + 1e-6)).to(features.dtype), power.squeeze(-1)


def compact_prefix(embeddings, valid, language_indices):
    """Gather 252 tokens per camera plus every language slot, preserving original RoPE positions."""
    if embeddings.shape[:2] != (1, VISUAL_TOKENS + LANGUAGE_SLOTS) or valid.shape != embeddings.shape[:2]:
        raise ValueError("PI05 fast-plus requires batch 1, two 256-patch camera views and 48 language slots")
    visual, _ = _rms_normalize(embeddings[:, :VISUAL_TOKENS])
    task, task_power = _rms_normalize(embeddings[:, VISUAL_TOKENS:])
    width = embeddings.shape[-1]
    weights = (task @ visual.transpose(1, 2)) * (1.0 / math.sqrt(width))
    weights = weights.masked_fill(~valid[:, None, :VISUAL_TOKENS], torch.finfo(weights.dtype).min).softmax(dim=-1)
    task_valid = valid[:, VISUAL_TOKENS:] & (task_power > 1e-12 / width)
    task_weight = task_valid.unsqueeze(-1).float()
    scores = ((weights.float() * task_weight).sum(dim=1) / task_weight.sum(dim=1).clamp_min(1)).to(embeddings.dtype)
    chosen = scores.reshape(CAMERAS, PATCHES_PER_CAMERA).topk(KEEP_PER_CAMERA, dim=-1, sorted=False).indices
    # The 310P sort supports FP16. All 256 within-view indices are exactly representable.
    spatial = chosen.to(torch.float16).sort(dim=-1).values.long()
    indices = torch.cat((spatial[0], spatial[1] + PATCHES_PER_CAMERA, language_indices))
    original_positions = torch.cumsum(valid, dim=1) - 1
    return (
        embeddings.index_select(1, indices),
        valid.index_select(1, indices),
        original_positions.index_select(1, indices),
    )


def removed_visible_tokens(compact_valid):
    """Camera masks are broadcast from one validity bit per physical view."""
    visible_views = compact_valid[:, :1].long() + compact_valid[:, KEEP_PER_CAMERA : KEEP_PER_CAMERA + 1].long()
    return (PATCHES_PER_CAMERA - KEEP_PER_CAMERA) * visible_views


def shared_kv_attention(query, key, value, mask, scaling):
    """Single-KV GQA: use (position, head) rows for both GEMMs, with the original additive mask."""
    batch, heads, query_len, width = query.shape
    key_len = key.shape[2]
    if batch != 1 or key.shape != (1, 1, key_len, width) or value.shape != key.shape:
        raise ValueError("PI05 fast-plus attention requires a single request and one shared KV head")
    if mask.shape != (1, 1, query_len, key_len):
        raise ValueError("PI05 fast-plus requires an explicit additive mask for every query/key position")
    rows = query.transpose(1, 2).reshape(query_len * heads, width)
    scores = torch.mm(rows, key.reshape(key_len, width).t()) * scaling
    scores = scores.reshape(query_len, heads, key_len) + mask.reshape(query_len, 1, key_len)
    weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    output = torch.mm(weights.reshape(query_len * heads, key_len), value.reshape(key_len, width))
    return output.reshape(batch, query_len, heads, width)
