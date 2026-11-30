"""Shared strategy metadata for explicit local strategy modules."""

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass(frozen=True)
class StrategySpec:
    """Registry entry for a selectable strategy."""

    name: str
    description: str
    default_params: Dict[str, Any] = field(default_factory=dict)


def build_strategy_spec(
    name: str,
    description: str,
    default_params: Dict[str, Any],
) -> StrategySpec:
    """Create immutable strategy metadata."""

    return StrategySpec(
        name=name,
        description=description,
        default_params=dict(default_params),
    )
