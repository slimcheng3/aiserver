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
"""Per-pipeline RGB8 decoder for the PI05 fast-plus deployment."""

import ctypes
import platform
from pathlib import Path

import numpy as np


class RGB8Decoder:
    def __init__(self, fallback, logger):
        if platform.system() != "Linux" or platform.machine().lower() not in {"aarch64", "arm64"}:
            raise RuntimeError("PI05 fast-plus requires a Linux AArch64 RGB8 library")
        path = Path(__file__).resolve().with_name("libpi05_rgb8_v1.so")
        try:
            self.convert = ctypes.CDLL(str(path)).pi05_rgb8_chw_v1
        except (OSError, AttributeError) as exc:
            raise RuntimeError(
                "Build the PI05 RGB8 library: python -m torch_models.pi05_ascend_310p.build_rgb8"
            ) from exc
        self.convert.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
        self.convert.restype = None
        self.fallback = fallback
        self.logger = logger
        self.fallback_reported = False
        self.native_calls = 0
        self.image_fallbacks = 0
        self.logger.info(f"PI05 fast-plus RGB8 NEON decoder loaded from {path}")

    def __call__(self, ros_type, msg, spec):
        if ros_type != "sensor_msgs/msg/Image":
            return self.fallback(ros_type, msg, spec)
        from tensormsg.converter import _image_rows, _validated_resize

        native = str(getattr(msg, "encoding", "")).lower() == "rgb8" and not getattr(spec, "names", None)
        if native:
            h, w = int(msg.height), int(msg.width)
            resize = _validated_resize(getattr(spec, "image_resize", None))
            native = resize is None or resize == (h, w)
        if not native:
            self.image_fallbacks += 1
            if not self.fallback_reported:
                self.logger.info("PI05 fast-plus uses the standard decoder for this encoding, fields or size change")
                self.fallback_reported = True
            return self.fallback(ros_type, msg, spec)
        rows = _image_rows(msg, 3 * w)
        output = np.empty((3, h, w), dtype=np.float32)
        self.convert(rows.ctypes.data, output.ctypes.data, h, w, rows.strides[0])
        self.native_calls += 1
        return output
