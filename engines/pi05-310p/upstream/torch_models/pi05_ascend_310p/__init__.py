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
"""PI0.5 Ascend310P configuration is importable without loading Torch/Transformers."""

from importlib import import_module

from .inference_config import DenoisingConfig, PI05AscendInferenceConfig, deployment_parameters


def __getattr__(name):
    if name in {"PI05Ascend310PPolicy", "configure_pi05_ascend_310p_config"}:
        module = import_module(".modeling_pi05_ascend_310p", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DenoisingConfig",
    "PI05AscendInferenceConfig",
    "PI05Ascend310PPolicy",
    "configure_pi05_ascend_310p_config",
    "deployment_parameters",
]
