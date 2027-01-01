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
"""Instance-owned AE legacy projections. Original float modules stay intact."""

import torch
from torch import nn


class QuantGroup(nn.Module):
    def __init__(self, inverse, multiplier, *, device, ops):
        super().__init__()
        self.ops = ops
        self.register_buffer("inverse", torch.from_numpy(inverse.copy()).to(device))
        self.register_buffer("multiplier", torch.from_numpy(multiplier.copy()).half().to(device))
        self.register_buffer("ones", torch.ones(1, dtype=torch.float16, device=device))
        self.register_buffer("zeros", torch.zeros(1, dtype=torch.float16, device=device))

    def forward(self, x):
        z1 = x * self.inverse
        z2 = z1 * self.multiplier
        return self.ops.npu_quantize(z2, self.ones, self.zeros, torch.qint8, axis=-1, div_mode=False)


class Projection(nn.Module):
    def __init__(self, weight, scale, key, *, device):
        super().__init__()
        self.key = key
        self.register_buffer("weight", torch.from_numpy(weight.copy()).to(device))
        self.register_buffer("scale", torch.from_numpy(scale.copy()).to(device))

    def forward(self, q):
        shape = q.shape[:-1]
        out = torch.ops.ibrobot_pi05_quant.legacy_qmm(q.reshape(-1, q.shape[-1]), self.weight, self.scale, self.key)
        return out.reshape(*shape, self.weight.shape[1])


class AELayer(nn.Module):
    def __init__(self, groups, projections):
        super().__init__()
        self.groups = nn.ModuleDict(groups)
        self.projections = nn.ModuleDict(projections)

    def qkv(self, x):
        q = self.groups["qkv"](x)
        return tuple(self.projections[p](q) for p in ("q", "k", "v"))

    def output(self, x):
        return self.projections["o"](self.groups["o"](x))

    def mlp(self, x):
        packed = self.projections["up_gate"](self.groups["up_gate"](x))
        up, gate = packed.chunk(2, dim=-1)
        activation = up * torch.nn.functional.gelu(gate, approximate="tanh")
        return self.projections["down"](self.groups["down"](activation))
