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
"""CPU validation of the frozen native ABI, not a calibration algorithm."""

import hashlib

import numpy as np


def tensor_digest(array):
    array = np.ascontiguousarray(array)
    return hashlib.sha256(array.tobytes()).hexdigest()


def positive(array, name):
    if not np.all(np.isfinite(array)) or not np.all(array > 0):
        raise ValueError(f"{name} must be positive and finite")


def exact_bits(actual, expected, name):
    if actual.dtype != expected.dtype or actual.shape != expected.shape or actual.tobytes() != expected.tobytes():
        raise ValueError(f"{name} bit pattern mismatch")


def rne_request(raw):
    raw = np.asarray(raw, dtype=np.float32)
    positive(raw, "raw dequant")
    bits = raw.view(np.uint32).astype(np.uint64)
    rounded = ((bits + 0xFFF + ((bits >> 13) & 1)) & 0xFFFFE000).astype(np.uint32).view(np.float32)
    positive(rounded, "RNE dequant request")
    return rounded


def accumulation_bound(weight_kn, bias=None):
    if weight_kn.dtype != np.int8 or weight_kn.ndim != 2:
        raise ValueError("expected INT8 KN weight")
    bound = 128 * np.abs(weight_kn.astype(np.int64)).sum(axis=0)
    if bias is not None:
        bound += np.abs(bias.astype(np.int64))
    if np.any(bound > np.iinfo(np.int32).max):
        raise ValueError("INT32 accumulation bound exceeded")


def validate_ae(weight, dequant, inverse16, multiplier32):
    if weight.dtype != np.int8 or weight.ndim != 2 or dequant.dtype != np.int64 or dequant.shape != (weight.shape[1],):
        raise ValueError("invalid AE KN/scale ABI")
    bits = dequant.view(np.uint64)
    if np.any(bits >> 32):
        raise ValueError("AE legacy scale high word must be zero")
    positive((bits & 0xFFFFFFFF).astype(np.uint32).view(np.float32), "AE dequant")
    if (
        inverse16.dtype != np.float16
        or inverse16.shape != (weight.shape[0],)
        or multiplier32.dtype != np.float32
        or multiplier32.shape != (1,)
    ):
        raise ValueError("invalid AE shared activation group")
    positive(inverse16, "AE inverse")
    positive(multiplier32, "AE multiplier")
    with np.errstate(over="ignore", under="ignore"):
        positive(multiplier32.astype(np.float16), "AE half multiplier")
    accumulation_bound(weight)


def ae_two_half(x, inverse16, multiplier32):
    """Oracle: two distinct FP16 products; deliberately not reassociated."""
    return (np.asarray(x, dtype=np.float16) * inverse16).astype(np.float16) * multiplier32.astype(np.float16)


def q16_g32(product16, r16, z16):
    return np.clip(
        np.rint(product16.astype(np.float32) * r16.astype(np.float32) + z16.astype(np.float32)), -128, 127
    ).astype(np.int8)


def validate_vlm(source, derived):
    weight = source["down.weight"]
    if weight.dtype != np.int8 or weight.ndim != 2:
        raise ValueError("VLM down weight must be INT8 NK")
    n, k = weight.shape
    expected = {
        "gate.weight": (np.float16, (k, n)),
        "up.weight": (np.float16, (k, n)),
        "weight_scale": (np.float32, (n, 1)),
        "weight_offset": (np.float32, (n, 1)),
        "input_scale": (np.float32, (1,)),
        "input_offset": (np.float32, (1,)),
        "quant_bias": (np.int32, (n,)),
        "deq_scale": (np.int64, (n,)),
    }
    if set(source) != set(expected) | {"down.weight"}:
        raise ValueError("expected exactly nine VLM fields")
    for key, (dtype, shape) in expected.items():
        if source[key].dtype != dtype or source[key].shape != shape or not np.all(np.isfinite(source[key])):
            raise ValueError(f"invalid VLM {key}")
    positive(source["weight_scale"], "weight_scale")
    positive(source["input_scale"], "input_scale")
    if np.any(source["weight_offset"] != 0):
        raise ValueError("VLM weight offset must be zero")
    z = source["input_offset"]
    with np.errstate(over="ignore", under="ignore"):
        r32 = np.reciprocal(source["input_scale"])
        r16, z16 = r32.astype(np.float16), z.astype(np.float16)
    positive(r32, "r32")
    positive(r16, "r16")
    if (
        not np.all(np.isfinite(z16))
        or np.any(z != np.rint(z))
        or np.any(z16.astype(np.float32) != z)
        or np.any(np.abs(z) > 65504)
    ):
        raise ValueError("VLM offset must be an exactly representable FP16 integer")
    bias = -int(z[0]) * weight.astype(np.int64).sum(axis=1)
    if (
        np.any(bias < np.iinfo(np.int32).min)
        or np.any(bias > np.iinfo(np.int32).max)
        or not np.array_equal(source["quant_bias"].astype(np.int64), bias)
    ):
        raise ValueError("VLM bias must equal -z*sum(Wq), applied once")
    accumulation_bound(weight.T, bias)
    raw = (source["input_scale"] * source["weight_scale"].reshape(-1)).astype(np.float32)
    low = (source["deq_scale"].view(np.uint64) & 0xFFFFFFFF).astype(np.uint32).view(np.float32)
    exact_bits(low, raw, "source deq_scale low word")
    request = rne_request(raw)
    native = ((np.uint64(0x4000) << np.uint64(32)) | request.view(np.uint32).astype(np.uint64)).view(np.int64)
    expected_derived = {
        "raw": raw,
        "request": request,
        "r32": r32,
        "r16": r16,
        "z16": z16,
        "native": native,
        "effective": request.copy(),
    }
    if set(derived) != set(expected_derived):
        raise ValueError("incomplete VLM native derivation")
    for key, expected_array in expected_derived.items():
        exact_bits(derived[key], expected_array, f"VLM derived {key}")
