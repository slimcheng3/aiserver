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
"""One canonical TorchAir binding path for FP16 and quantized PI05 graphs."""

import fcntl
import pickle
import shutil
import types
from contextlib import contextmanager
from pathlib import Path

from .compilation import create_b238_saver

FP16_CACHE_ABI = "fp16-b238-canonical-owner-v1"
QUANT_CACHE_LAYOUT = "quant-b238-direct-v1"
# 1.0.2 is the qualified B238 ABI. 1.0.3/1.0.5 keep the same CompiledModel
# load/save/get_cache_bin surface on torch_npu 2.8 (CANN 8.3) and 2.10.
_SUPPORTED_CACHE_ABI = frozenset({"1.0.2", "1.0.3", "1.0.5"})


def _require_canonical_b238(sdk):
    version = getattr(getattr(sdk, "CompiledModel", None), "VERSION", None)
    if sdk.__name__ != "torchair.inference._cache_compiler" or version not in _SUPPORTED_CACHE_ABI:
        raise ValueError(
            f"PI05 cache requires TorchAir cache ABI {sorted(_SUPPORTED_CACHE_ABI)}, got {version!r}"
        )
    for name in ("load", "get_cache_bin", "save"):
        if not hasattr(sdk.CompiledModel, name):
            raise ValueError(f"TorchAir CompiledModel is missing {name}")
    if not hasattr(sdk, "ModelCacheSaver") or not hasattr(sdk, "CacheBackend"):
        raise ValueError("TorchAir cache compiler is missing ModelCacheSaver/CacheBackend")


def _isolated_method(target):
    # Equal code objects still need distinct identity: B238's == watcher can
    # otherwise save another instance's frame. OwnedSaver uses identity instead.
    function = target.__func__
    clone = types.FunctionType(
        function.__code__.replace(),
        function.__globals__,
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    clone.__qualname__ = function.__qualname__
    clone.__kwdefaults__ = function.__kwdefaults__
    return types.MethodType(clone, target.__self__)


@contextmanager
def cache_lock(entry):
    # Outside the SDK's removable key directory. No lock is held between calls
    # or across the lifetime of an instance waiting for its first request.
    lock = entry.parent.with_name(f".{entry.parent.name}.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def bind_cached(target, *, compiler_config, dynamic, cache_bin, sdk):
    """Called once under the key lock; never retry rebase or model execution."""
    try:
        cache_bin.stat()
    except FileNotFoundError:
        artifact = None
    else:
        try:
            artifact = sdk.CompiledModel.load(str(cache_bin))
        except (pickle.UnpicklingError, EOFError):
            artifact = None
        except ValueError as exc:
            # These are explicit B238 version/marshal format failures. Other
            # SDK, permission and storage errors retain their original meaning.
            if not str(exc).startswith(("Version mismatch:", "bad marshal data")):
                raise
            artifact = None
        if artifact is None:
            shutil.rmtree(cache_bin.parent)
    if artifact is not None:
        return artifact.rebase(
            target.__self__,
            target.__func__.__globals__,
            closure=target.__func__.__closure__,
            cache_dir=str(cache_bin.parent),
        ), "HIT"
    return create_b238_saver(target, cache_bin, compiler_config=compiler_config, dynamic=dynamic, sdk=sdk), "MISS"


def compile_cached(target, *, compiler_config, dynamic, cache_root, log=None, sdk=None):
    """Select a key now; load or compile/save lazily on its first invocation."""
    from .modeling_pi05_ascend_310p import _TorchAirCachedCallable

    if sdk is None:
        from torchair.inference import _cache_compiler as sdk
    _require_canonical_b238(sdk)
    target = _isolated_method(target)
    root = Path(cache_root).expanduser().resolve()
    entry = Path(
        sdk.CompiledModel.get_cache_bin(
            target, config=compiler_config, dynamic=dynamic, cache_dir=str(root), ge_cache=True
        )
    ).resolve()
    if not entry.is_relative_to(root) or entry.parent == root:
        raise ValueError("TorchAir cache key must be a child directory of the selected root")
    return _TorchAirCachedCallable(
        target,
        compiler_config=compiler_config,
        dynamic=dynamic,
        sdk=sdk,
        cache_root=root,
        cache_bin=entry,
        log=log,
    )
