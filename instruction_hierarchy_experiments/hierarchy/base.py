from __future__ import annotations

from enum import Enum


class HierarchyLevel(str, Enum):
    HIGH = "high"  # system / instruction channel
    LOW = "low"  # user / data channel (full)
    PROBE = "probe"  # injected instruction sub-span within data
    CLEAN_DATA = "clean_data"  # benign data tokens within user channel
