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
"""Cold-load platform evidence. Unknown builds fail closed."""

import hashlib
import os
from pathlib import Path

from .recipes import BRIDGE_ABI


def torchair_identity(torchair):
    root = Path(torchair.__file__).resolve().parent
    checksum = hashlib.sha256()
    paths = sorted(root.rglob("*.py")) + sorted(root.rglob("*.so"))
    for path in paths:
        checksum.update(path.relative_to(root).as_posix().encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
    if not paths:
        raise ValueError("TorchAir implementation files unavailable")
    return checksum.hexdigest()


def runtime_platform(torch_module, torch_npu_module, device_name):
    import torchair
    import transformers

    root = os.environ.get("ASCEND_TOOLKIT_HOME") or os.environ.get("ASCEND_HOME_PATH")
    if not root:
        raise ValueError("CANN toolkit root is required for quantization platform verification")
    cfg = (Path(root) / "version.cfg").read_text()
    required = ("runtime", "compiler", "opp", "toolkit")
    if any(f"{component}_installed_version=[7.7.0.1.238:8.1.RC1]" not in cfg for component in required):
        raise ValueError("quantization requires qualified CANN 8.1.RC1 B238 components")
    actual = {
        "soc": device_name,
        "cann_build": "8.1.RC1.B238",
        "torch": torch_module.__version__.split("+")[0],
        "torch_npu": torch_npu_module.__version__.split("+")[0],
        "torchair": torchair_identity(torchair),
        "transformers": transformers.__version__,
        "bridge_abi": BRIDGE_ABI,
    }
    supported = dict(soc="Ascend310P1", torch="2.5.1", torch_npu="2.5.1", transformers="5.3.0")
    for key, expected in supported.items():
        if actual[key] != expected:
            raise ValueError(f"unqualified runtime {key}: expected {expected!r}, got {actual[key]!r}")
    return actual
