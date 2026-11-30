"""Local wrapper for the pyCLAD cumulative strategy."""

from nccf.continual import CumulativeStrategy

from .spec import build_strategy_spec


STRATEGY_SPEC = build_strategy_spec(
    name="cumulative",
    description="Train on all observed data.",
    default_params={},
)


def create(model, params):
    """Create the strategy."""

    del params
    return CumulativeStrategy(model)
