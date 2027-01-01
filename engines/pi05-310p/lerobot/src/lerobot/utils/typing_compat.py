from __future__ import annotations

try:
    from typing import Unpack
except ImportError:
    from typing_extensions import Unpack

try:
    from typing import Self
except ImportError:
    from typing_extensions import Self

__all__ = ["Unpack", "Self"]
