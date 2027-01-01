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
"""VLM transformed up and quantized down; zero-point bias is applied once."""

import torch
from torch import nn


class DownSidecar(nn.Module):
    def __init__(self, source, derived, *, device, ops):
        super().__init__()
        self.ops = ops
        for name, array in (
            ("up", source["up.weight"]),
            ("down", source["down.weight"]),
            ("bias", source["quant_bias"]),
            ("r16", derived["r16"]),
            ("z16", derived["z16"]),
            ("native", derived["native"]),
        ):
            tensor = torch.from_numpy(array.copy()).to(device)
            if name in ("up", "down"):
                tensor = ops.npu_format_cast(tensor, 29)
            self.register_buffer(name, tensor)

    def forward(self, mlp, hidden, residual):
        shape = residual.shape
        gate = torch.nn.functional.gelu(mlp.gate_proj(hidden), approximate="tanh")
        product = gate * torch.nn.functional.linear(hidden, self.up)
        q = self.ops.npu_quantize(
            product.reshape(-1, product.shape[-1]), self.r16, self.z16, torch.qint8, axis=-1, div_mode=False
        )
        y = self.ops.npu_quant_matmul(q, self.down.t(), self.native, bias=self.bias, output_dtype=torch.float16)
        return (y + residual.reshape(-1, shape[-1])).reshape(shape)
