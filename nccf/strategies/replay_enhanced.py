"""Local wrapper for the pyCLAD replay-enhanced strategy."""

from nccf.continual import AdaptiveBalancedReplayBuffer
from nccf.continual import ReplayEnhancedStrategy
from nccf.continual import RandomSelection

from .spec import build_strategy_spec


STRATEGY_SPEC = build_strategy_spec(
    name="replay_enhanced",
    description="Enhanced replay with a balanced adaptive buffer.",
    default_params={
        "max_size": 500,
        "selection_method": "random",
    },
)


def _build_buffer(params):
    selection_method_name = params.get("selection_method", "random").lower()
    if selection_method_name != "random":
        raise ValueError(
            f"Unsupported selection_method: {selection_method_name}. Available: random"
        )
    return AdaptiveBalancedReplayBuffer(
        selection_method=RandomSelection(),
        max_size=params["max_size"],
    )


def create(model, params):
    """Create the strategy."""

    return ReplayEnhancedStrategy(model, _build_buffer(params))
