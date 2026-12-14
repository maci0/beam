"""``ray.util`` subset: placement groups, scheduling strategies, helpers."""

from __future__ import annotations  # keep `X | None` valid on py3.9

from . import scheduling_strategies
from .placement_group import (
    PlacementGroup,
    get_current_placement_group,
    placement_group,
    placement_group_table,
    remove_placement_group,
)


def get_node_ip_address() -> str:
    from .. import _get_ip

    return _get_ip()
