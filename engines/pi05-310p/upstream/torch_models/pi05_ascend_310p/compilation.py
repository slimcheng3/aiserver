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
"""Shared PI05 compiler ownership, including Dynamo's retained callbacks.

Dynamo may retain backends and their returned callables beyond a model close.
Those references must be weak *at both boundaries*. Clearing only the model's
compiled-method attribute does not release a backend -> saver -> model chain.
"""

import weakref


def release_compilation(core):
    """Close every instance owner; retain failed owners for a later close retry."""
    error = None
    for name in (
        "_compiled_action_vision_embed",
        "_compiled_action_prefix_prefill",
        "_compiled_action_prefix_forward",
        "_compiled_action_denoise_steps",
    ):
        compiled = getattr(core, name, None)
        try:
            close = getattr(compiled, "close", None)
            if close is not None:
                close()
        except Exception as exc:
            error = error or exc
        else:
            setattr(core, name, None)
    core._sample_actions_graph_compile_enabled = False
    core._sample_actions_graph_compile_info = {}
    if error is not None:
        raise error


class _CallProxy:
    def __init__(self, owner, index):
        self.owner = weakref.ref(owner)
        self.index = index

    def __call__(self, *args, **kwargs):
        owner = self.owner()
        if owner is None or owner.closed:
            raise RuntimeError("compiled PI05 session is closed")
        return owner.calls[self.index](*args, **kwargs)


class _BackendProxy:
    def __init__(self, owner):
        self.owner = weakref.ref(owner)

    def __call__(self, gm, inputs, **kwargs):
        owner = self.owner()
        if owner is None or owner.closed:
            raise RuntimeError("PI05 compiler owner is closed")
        callback = owner.backend(gm, inputs, **kwargs)
        index = len(owner.calls)
        owner.calls.append(callback)
        return _CallProxy(owner, index)


class CompilationOwner:
    def __init__(self, backend):
        self.backend = backend
        self.calls = []
        self.closed = False

    def close(self):
        self.closed = True
        self.backend = None
        self.calls.clear()


class OwnedCompiled:
    def __init__(self, target, backend, **kwargs):
        import torch

        self.owner = CompilationOwner(backend)
        try:
            self.compiled = torch.compile(target, backend=_BackendProxy(self.owner), **kwargs)
        except BaseException:
            self.owner.close()
            raise

    def __call__(self, *args, **kwargs):
        if self.compiled is None:
            raise RuntimeError("compiled PI05 session is closed")
        return self.compiled(*args, **kwargs)

    def close(self):
        self.owner.close()
        self.compiled = None


def create_b238_saver(target, cache_bin, *, compiler_config, dynamic, sdk):
    """Use installed B238 saving/watcher APIs with a product-owned compile seam.

    The SDK constructor hardcodes torch.compile(CacheBackend(...)). This narrow
    adapter initializes its documented-in-source state and routes that one call
    through OwnedCompiled. No SDK class/function is patched and no global reset is
    used. Fail closed on an unqualified SDK; NPU execution still needs G2b testing.
    """
    from pathlib import Path

    import torch

    from .torchair_cache import _SUPPORTED_CACHE_ABI

    if sdk.CompiledModel.VERSION not in _SUPPORTED_CACHE_ABI:
        raise ValueError(
            f"unqualified TorchAir cache ABI; expected {sorted(_SUPPORTED_CACHE_ABI)}, got {sdk.CompiledModel.VERSION!r}"
        )

    class OwnedSaver(sdk.ModelCacheSaver):
        def __init__(self, func, path, config, is_dynamic):
            self.func = func
            self.model = func.__self__
            self.cache_bin = str(path)
            self.cache_dir = str(Path(path).parent)
            self.compiled_model = sdk.CompiledModel(func)
            self.name = self.compiled_model.name
            self._code_id = None
            self._owned_code_id = None
            self._trace_count = 0
            self._invalidated = False
            self.input_parameters = []
            self.errors = []
            backend = sdk.CacheBackend(
                config,
                self,
                extend_config={"ge.graph_compiler_cache_dir": self.cache_dir},
            )
            self.compiled_func = OwnedCompiled(func, backend, fullgraph=True, dynamic=is_dynamic)

        def __call__(self, *args, **kwargs):
            if self._invalidated:
                raise RuntimeError("PI05 cache owner was invalidated by recompilation")
            with torch.no_grad():
                result = self.compiled_func(*args, **kwargs)
            count = len(self.compiled_func.owner.calls)
            if self._trace_count and count == self._trace_count:
                return result  # no orig_code_map scan or file operations at steady state
            from torch._dynamo.utils import orig_code_map

            # The B238 watcher uses ==; code.replace() clones still compare
            # equal. Override ONLY this saver call path, not the SDK watcher.
            # Each private method has one owner; backend call count also proves
            # whether this instance compiled again during this invocation.
            matches = [key for key, code in list(orig_code_map.values.items()) if code is self.func.__code__]
            if (
                count != 1
                or len(matches) != 1
                or (self._owned_code_id is not None and matches[0] != self._owned_code_id)
            ):
                self._invalidated = True
                self.__class__.remove_cache(self.cache_dir)
                raise RuntimeError("PI05 cache trace ownership/recompile violation; reload the instance")
            self._owned_code_id = matches[0]
            # Preserve the installed SDK serializer and its missing-fx/error
            # semantics. Runtime identities never contain this process-local ID.
            self.save_compiled_fn(matches[0])
            self._trace_count = count
            return result

        def close(self):
            self.compiled_func.close()
            self.func = self.model = self.compiled_model = None
            self.input_parameters.clear()

    return OwnedSaver(target, cache_bin, compiler_config, dynamic)
