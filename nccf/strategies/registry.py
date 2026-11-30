from copy import deepcopy
from typing import Any, Dict, Iterable
from .cumulative import STRATEGY_SPEC as CUMULATIVE_SPEC
from .cumulative import create as create_cumulative
from .ewc import STRATEGY_SPEC as EWC_SPEC
from .ewc import create as create_ewc
from .frozen_base import STRATEGY_SPEC as FROZEN_BASE_SPEC
from .frozen_base import create as create_frozen_base
from .moe_adapters import STRATEGY_SPEC as MOE_ADAPTERS_SPEC
from .moe_adapters import create as create_moe_adapters
from .naive import STRATEGY_SPEC as NAIVE_SPEC
from .naive import create as create_naive
from .pnn import STRATEGY_SPEC as PNN_SPEC
from .pnn import create as create_pnn
from .rpc import STRATEGY_SPEC as RPC_SPEC
from .rpc import create as create_rpc
from .replay_enhanced import STRATEGY_SPEC as REPLAY_ENHANCED_SPEC
from .replay_enhanced import create as create_replay_enhanced
from .replay_only import STRATEGY_SPEC as REPLAY_ONLY_SPEC
from .replay_only import create as create_replay_only
from .spec import StrategySpec
def list_strategy_specs() -> Iterable[StrategySpec]:
    """Return all registered strategies."""

    return (spec for spec, _factory in STRATEGY_REGISTRY.values())
def get_strategy_spec(strategy_name: str) -> StrategySpec:
    """Return the spec for a strategy."""

    key = strategy_name.lower()
    if key not in STRATEGY_REGISTRY:
        raise ValueError(
            f"Unknown strategy: {strategy_name}. Available: {sorted(STRATEGY_REGISTRY)}"
        )
    return STRATEGY_REGISTRY[key][0]
def normalize_strategy_config(strategy_config: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize legacy and new strategy config formats."""

    raw = deepcopy(strategy_config) if strategy_config else {}
    name = raw.get("name", "cumulative").lower()
    params = deepcopy(raw.get("params", {}))

    replay_buffer = raw.get("replay_buffer", {})
    for key, value in replay_buffer.items():
        params.setdefault(key, value)

    for key, value in raw.items():
        if key in {"name", "params", "replay_buffer"}:
            continue
        params.setdefault(key, value)

    spec = get_strategy_spec(name)
    resolved_params = deepcopy(spec.default_params)
    resolved_params.update(params)

    return {
        "name": name,
        "params": resolved_params,
    }
def create_strategy(strategy_config: Dict[str, Any], model):
    """Instantiate a strategy from the registry."""

    normalized = normalize_strategy_config(strategy_config)
    _spec, factory = STRATEGY_REGISTRY[normalized["name"]]
    return factory(model, normalized["params"])

STRATEGY_REGISTRY = {
    "naive": (NAIVE_SPEC, create_naive),
    "frozen_base": (FROZEN_BASE_SPEC, create_frozen_base),
    "cumulative": (CUMULATIVE_SPEC, create_cumulative),
    "replay_only": (REPLAY_ONLY_SPEC, create_replay_only),
    "replay_enhanced": (REPLAY_ENHANCED_SPEC, create_replay_enhanced),
    "moe_adapters": (MOE_ADAPTERS_SPEC, create_moe_adapters),
    "rpc": (RPC_SPEC, create_rpc),
    "pnn": (PNN_SPEC, create_pnn),
    "ewc": (EWC_SPEC, create_ewc),
}
