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
"""Per-target compiler configuration; no process-wide option mutation."""

from copy import deepcopy

from .recipes import digest

MEMORY_POLICY = "ge.exec.memoryOptimizationPolicy"
COMPILER_ABI = "pi05-quant-target-config-v3-vlm-rank3"
_CONFIG_TYPES = {}


def denoise_config_copy(base, config_class):
    if type(base) is not config_class:
        raise TypeError("unknown CompilerConfig subclass")
    before_local, before_global = deepcopy(base.as_dict())
    if MEMORY_POLICY in before_global:
        raise ValueError("global memory policy conflicts with denoise-only configuration")
    if MEMORY_POLICY in before_local and before_local[MEMORY_POLICY] != "BalanceMode":
        raise ValueError("conflicting local memory policy")
    if config_class not in _CONFIG_TYPES:

        class DenoiseBalanceConfig(config_class):
            def as_dict(self):
                local, global_options = super().as_dict()
                if MEMORY_POLICY in global_options:
                    raise ValueError("global memory policy is forbidden")
                return {**local, MEMORY_POLICY: "BalanceMode"}, dict(global_options)

        _CONFIG_TYPES[config_class] = DenoiseBalanceConfig
    result = _CONFIG_TYPES[config_class]()
    result.__dict__.update(deepcopy(base.__dict__))
    if base.as_dict() != (before_local, before_global):
        raise RuntimeError("CompilerConfig copy mutated base")
    return result


def select_config(core, target, base, config_class):
    original = type(core)._action_denoise_steps_for_compile
    selected = getattr(target, "__self__", None) is core and getattr(target, "__func__", None) is original
    return denoise_config_copy(base, config_class) if selected else deepcopy(base)


def config_identity(config, torchair_identity):
    local, global_options = config.as_dict()
    identity = {"abi": COMPILER_ABI, "torchair": torchair_identity, "local": local, "global": global_options}
    if local.get(MEMORY_POLICY) == "BalanceMode":
        from .ge_legacy import CONVERTER_ABI

        identity["legacy_const_converter"] = CONVERTER_ABI
    return digest(identity)
