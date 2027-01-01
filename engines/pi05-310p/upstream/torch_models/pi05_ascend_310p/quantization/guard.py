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
"""Mutation guard used by model classes, without importing quantization runtime."""


class QuantizedInferenceGuard:
    def _check_quantization_mutation(self):
        if getattr(self, "_quantization_locked", False):
            raise RuntimeError("active quantized model is immutable; close and load a new deployment")

    def train(self, mode=True):
        if mode:
            self._check_quantization_mutation()
        return super().train(mode)

    def _apply(self, fn, *args, **kwargs):
        self._check_quantization_mutation()
        return super()._apply(fn, *args, **kwargs)

    def load_state_dict(self, *args, **kwargs):
        self._check_quantization_mutation()
        return super().load_state_dict(*args, **kwargs)
