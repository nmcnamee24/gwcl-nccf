"""Frozen first-concept base-model lower-bound strategy."""

from __future__ import annotations

from typing import Dict

import numpy as np
from nccf.continual import ConceptAwareStrategy, ConceptIncrementalStrategy

from .spec import build_strategy_spec


STRATEGY_SPEC = build_strategy_spec(
    name="frozen_base",
    description="Train the base model on the first concept only, then freeze it.",
    default_params={
        "train_first_concept": True,
    },
)


class FrozenBaseStrategy(ConceptIncrementalStrategy, ConceptAwareStrategy):
    """Absolute lower bound: no replay, no adapter, no routing after warmup."""

    def __init__(self, model, train_first_concept: bool = True) -> None:
        self._model = model
        self._train_first_concept = bool(train_first_concept)
        self._task_count = 0

    def learn(self, data: np.ndarray, **kwargs) -> None:
        del kwargs
        if self._task_count == 0 and self._train_first_concept:
            self._model.fit(data)
        self._task_count += 1

    def predict(self, data: np.ndarray, **kwargs):
        del kwargs
        return self._model.predict(data)

    def name(self) -> str:
        return "FrozenBase"

    def additional_info(self) -> Dict:
        return {
            "train_first_concept": self._train_first_concept,
            "task_count": self._task_count,
            "threshold": getattr(self._model, "threshold", None),
        }


def create(model, params):
    """Create the strategy."""

    return FrozenBaseStrategy(
        model,
        train_first_concept=params["train_first_concept"],
    )
