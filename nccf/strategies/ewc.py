"""Local wrapper module for the custom EWC strategy."""

from nccf.strategies.ewc_impl import EWCStrategy

from .spec import build_strategy_spec


STRATEGY_SPEC = build_strategy_spec(
    name="ewc",
    description="Elastic Weight Consolidation.",
    default_params={
        "ewc_lambda": 1000.0,
        "mode": "separate",
        "decay_factor": 0.9,
        "keep_importance_data": True,
    },
)


def create(model, params):
    """Create the strategy."""

    return EWCStrategy(
        model,
        ewc_lambda=params["ewc_lambda"],
        mode=params["mode"],
        decay_factor=params["decay_factor"],
        keep_importance_data=params["keep_importance_data"],
    )
