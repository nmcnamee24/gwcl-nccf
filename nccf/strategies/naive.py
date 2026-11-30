"""Local wrapper for the pyCLAD naive strategy."""

from nccf.continual import NaiveStrategy

from .spec import build_strategy_spec


STRATEGY_SPEC = build_strategy_spec(
    name="naive",
    description="Train only on the current window.",
    default_params={},
)


def create(model, params):
    """Create the strategy."""

    del params
    return NaiveStrategy(model)
