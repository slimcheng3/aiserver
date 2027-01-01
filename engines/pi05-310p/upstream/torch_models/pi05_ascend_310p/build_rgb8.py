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
"""Build the optional PI05 fast-plus host library in the installed package."""

import os
import platform
import subprocess
import tempfile
from pathlib import Path


def main():
    if platform.system() != "Linux" or platform.machine().lower() not in {"aarch64", "arm64"}:
        raise SystemExit("PI05 RGB8 NEON requires Linux on AArch64")
    directory = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(dir=directory) as build:
        target = Path(build) / "libpi05_rgb8_v1.so"
        subprocess.run(
            [
                os.environ.get("CC", "cc"),
                "-std=c11",
                "-O3",
                "-fPIC",
                "-shared",
                "-fno-fast-math",
                str(directory / "rgb8_neon.c"),
                "-o",
                str(target),
            ],
            check=True,
        )
        os.replace(target, directory / target.name)
    print(directory / target.name)


if __name__ == "__main__":
    main()
