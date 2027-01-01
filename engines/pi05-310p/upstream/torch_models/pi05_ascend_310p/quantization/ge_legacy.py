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
"""GE-only legacy QMM and reference-counted immutable CPU Const backing.

Registration is lazy and once per process. GE tensors are cached on their graph,
never in the process registry. No model class or vendor dtype map is modified.
"""

from dataclasses import dataclass
from threading import RLock

import numpy as np

CONVERTER_ABI = "pi05-legacy-const-ge-unique-names-v2"


def unique_ge_name(next_unique_name, kind):
    # B238 returns an explicit `name` verbatim; only name=None allocates a
    # unique name. Const and dequant must not collide with each other either.
    return next_unique_name(None, "ibrobot_pi05_" + kind)


@dataclass(frozen=True)
class FrozenConst:
    key: str
    shape: tuple[int, int]
    weight: bytes
    scale: bytes

    def __post_init__(self):
        if (
            len(self.shape) != 2
            or len(self.weight) != self.shape[0] * self.shape[1]
            or len(self.scale) != 8 * self.shape[1]
        ):
            raise ValueError("invalid immutable Const payload")
        if np.any(np.frombuffer(self.scale, dtype="<u8") >> 32):
            raise ValueError("legacy Const requires zero high word")


class ConstLease:
    def __init__(self, registry, key):
        self._registry, self.key, self._closed = registry, key, False

    def close(self):
        with self._registry._lock:
            if not self._closed:
                asset, refs = self._registry._entries[self.key]
                if refs == 1:
                    del self._registry._entries[self.key]
                else:
                    self._registry._entries[self.key] = (asset, refs - 1)
                self._closed = True


class ConstRegistry:
    def __init__(self):
        self._lock, self._entries = RLock(), {}

    def acquire(self, asset):
        with self._lock:
            previous, refs = self._entries.get(asset.key, (asset, 0))
            if previous != asset:
                raise ValueError("Const identity collision: payloads differ")
            self._entries[asset.key] = (asset, refs + 1)
            return ConstLease(self, asset.key)

    def resolve(self, key):
        with self._lock:
            return self._entries[key][0]

    def __len__(self):
        with self._lock:
            return len(self._entries)


REGISTRY = ConstRegistry()
_LIBRARIES = []
_REGISTER_LOCK = RLock()


def register():
    with _REGISTER_LOCK:
        if _LIBRARIES:
            return
        import torch
        from torch.library import Library
        from torchair._ge_concrete_graph import ge_apis as ge
        from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
        from torchair._ge_concrete_graph.ge_ir_pb2 import DataType as ProtoDataType
        from torchair.ge._ge_graph import DataType, Tensor, get_default_ge_graph, next_unique_name

        library = Library("ibrobot_pi05_quant", "DEF")
        library.define("legacy_qmm(Tensor q, Tensor w_kn, Tensor scale_i64, str asset_key) -> Tensor")

        def validate(q, weight, scale):
            if (
                q.dtype != torch.int8
                or weight.dtype != torch.int8
                or scale.dtype != torch.int64
                or q.ndim != 2
                or weight.ndim != 2
                or scale.ndim != 1
            ):
                raise ValueError("legacy_qmm requires INT8 MK/KN and INT64 N")
            torch._check(q.shape[1] == weight.shape[0])
            torch._check(scale.shape[0] == weight.shape[1])

        def meta(q, w_kn, scale_i64, asset_key):
            validate(q, w_kn, scale_i64)
            return q.new_empty((q.shape[0], w_kn.shape[1]), dtype=torch.float16)

        def unavailable(q, w_kn, scale_i64, asset_key):
            validate(q, w_kn, scale_i64)
            raise RuntimeError("PI05 legacy_qmm is GE-only; eager fallback is forbidden")

        library.impl("legacy_qmm", meta, "Meta")
        library.impl("legacy_qmm", unavailable, "CompositeExplicitAutograd")

        def typed(tensor, dtype, shape):
            tensor.set_meta(torch.empty(tuple(shape), device="meta", dtype=dtype))
            del tensor.desc.shape.dim[:]
            tensor.desc.shape.dim.extend(shape)
            tensor.desc.layout = "ND"
            return tensor

        def u64_const(payload, n):
            op = get_default_ge_graph().op.add()
            op.type, op.name = "Const", unique_ge_name(next_unique_name, "u64_const")
            value = op.attr["value"].t
            value.data = payload
            value.desc.dtype, value.desc.layout = ProtoDataType.DT_UINT64, "ND"
            value.desc.shape.dim.extend([n])
            op.output_desc.extend([value.desc])
            op.output_desc[0].name = "y"
            result = Tensor(op)
            result._ge_dtype, result._symsize, result._torch_dtype = DataType.DT_UINT64, [n], None
            return result

        def direct_dequant(acc, scale):
            # Raw AscendDequant OpDef avoids the B238 pretty-printer's missing
            # UINT64 mapping without pretending the Const has another dtype.
            op = get_default_ge_graph().op.add()
            op.type, op.name = "AscendDequant", unique_ge_name(next_unique_name, "dequant")
            for tensor, port in ((acc, "x"), (scale, "deq_scale")):
                op.input.append(tensor.tensor)
                op.input_desc.add().CopyFrom(tensor.desc)
                op.input_desc[-1].name = port
            op.attr["sqrt_mode"].b = False
            op.attr["relu_flag"].b = False
            op.attr["dtype"].i = DataType.DT_FLOAT16
            op.output_desc.add().name = "y"
            return Tensor(op, 0)

        def convert(q, w_kn, scale_i64, asset_key, meta_outputs=None):
            if q.dtype != DataType.DT_INT8 or w_kn.dtype != DataType.DT_INT8 or scale_i64.dtype != DataType.DT_INT64:
                raise ValueError("invalid legacy GE input dtype")
            asset = REGISTRY.resolve(asset_key)
            m, k = q.symsize
            n = asset.shape[1]
            if list(w_kn.symsize) != list(asset.shape) or k != asset.shape[0] or list(scale_i64.symsize) != [n]:
                raise ValueError("legacy GE shape/Const binding mismatch")
            graph = get_default_ge_graph()
            if not hasattr(graph, "_ibrobot_pi05_constants"):
                graph._ibrobot_pi05_constants = {}
            if asset_key not in graph._ibrobot_pi05_constants:
                array = np.frombuffer(asset.weight, np.int8).reshape(asset.shape).copy()
                weight = typed(ge.Const(array, dtype=DataType.DT_INT8, readable=False), torch.int8, asset.shape)
                scale = u64_const(asset.scale, n)
                graph._ibrobot_pi05_constants[asset_key] = weight, scale
            weight, scale = graph._ibrobot_pi05_constants[asset_key]
            q3 = typed(ge.Unsqueeze(q, axes=[0]), torch.int8, [1, m, k])
            bias = typed(ge.Const(np.zeros(n, np.int32), dtype=DataType.DT_INT32), torch.int32, [n])
            acc = typed(
                ge.BatchMatMulV2(q3, weight, bias, None, adj_x1=False, adj_x2=False, offset_x=0), torch.int32, [1, m, n]
            )
            y3 = typed(direct_dequant(acc, scale), torch.float16, [1, m, n])
            return typed(ge.Reshape(y3, [m, n]), torch.float16, [m, n])

        register_fx_node_ge_converter(torch.ops.ibrobot_pi05_quant.legacy_qmm.default)(convert)
        _LIBRARIES.append(library)
