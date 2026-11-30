"""Progressive-column strategy adapted for the local anomaly-detection models."""

from __future__ import annotations

import copy
from typing import Dict, Optional

import numpy as np
from nccf.continual import ConceptAwareStrategy, ConceptIncrementalStrategy

from .spec import build_strategy_spec


STRATEGY_SPEC = build_strategy_spec(
    name="pnn",
    description="Train a frozen model column per concept and route predictions by concept.",
    default_params={
        "task_free": True,
        "unknown_concept_policy": "task_free",
    },
)


class PNNStrategy(ConceptIncrementalStrategy, ConceptAwareStrategy):
    """Compact progressive-column strategy for reconstruction backbones.

    The uploaded implementation expects a model factory. The local strategy
    registry passes an initialized model instance, so this adapter deep-copies
    that untrained base model whenever a new concept column is added.
    """

    def __init__(
        self,
        base_model,
        task_free: bool = True,
        unknown_concept_policy: str = "task_free",
    ) -> None:
        if not hasattr(base_model, "fit") or not hasattr(base_model, "predict"):
            raise ValueError(
                f"PNN requires a model with fit/predict methods; got {type(base_model).__name__}"
            )

        normalized_policy = str(unknown_concept_policy).lower()
        valid_policies = {"task_free", "current_column", "zeros", "error"}
        if normalized_policy not in valid_policies:
            raise ValueError(
                f"unknown_concept_policy must be one of {sorted(valid_policies)}, "
                f"got {unknown_concept_policy!r}"
            )

        self._base_model = base_model
        self._task_free = bool(task_free)
        self._unknown_concept_policy = normalized_policy
        self._columns = []
        self._column_score_stats: list[tuple[float, float]] = []
        self._concept_to_column: Dict[str, int] = {}
        self._current_column = -1

    @property
    def current_column(self) -> int:
        return self._current_column

    @property
    def num_columns(self) -> int:
        return len(self._columns)

    def learn(self, data: np.ndarray, concept_id: Optional[str] = None, **kwargs) -> None:
        if concept_id is None and not self._task_free:
            raise ValueError("PNNStrategy requires concept_id for learning unless task_free=True.")
        if concept_id is not None and concept_id in self._concept_to_column:
            raise ValueError(f"PNNStrategy has already learned concept_id '{concept_id}'.")

        column_index = self._add_column(concept_id)
        current = np.asarray(data, dtype=np.float32)
        self._columns[column_index].fit(current)
        self._column_score_stats[column_index] = self._score_stats(
            self._columns[column_index],
            current,
        )
        self._freeze_column(column_index)
        self._current_column = column_index

    def predict(
        self,
        data: np.ndarray,
        concept_id: Optional[str] = None,
        **kwargs,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self._columns:
            raise ValueError("PNNStrategy cannot predict before learning at least one concept.")

        if concept_id is not None and concept_id in self._concept_to_column:
            return self._column(self._concept_to_column[concept_id]).predict(data)

        if concept_id is None and not self._task_free:
            raise ValueError("PNNStrategy requires concept_id for prediction unless task_free=True.")

        return self._predict_unknown_concept(data, concept_id=concept_id)

    def _add_column(self, concept_id: Optional[str]) -> int:
        model = copy.deepcopy(self._base_model)
        if hasattr(model, "device") and hasattr(model, "model"):
            model.model.to(model.device)
        if hasattr(model, "module") and hasattr(model, "device"):
            model.module.to(model.device)

        self._columns.append(model)
        self._column_score_stats.append((0.0, 1.0))
        column_index = len(self._columns) - 1
        if concept_id is not None:
            self._concept_to_column[concept_id] = column_index
        return column_index

    def _predict_unknown_concept(
        self,
        data: np.ndarray,
        concept_id: Optional[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        del concept_id
        if self._unknown_concept_policy == "error":
            raise ValueError("PNNStrategy received an unknown concept_id.")
        if self._unknown_concept_policy == "zeros":
            return np.zeros(shape=len(data), dtype=int), np.zeros(shape=len(data), dtype=np.float32)
        if self._unknown_concept_policy == "current_column":
            return self._column(self._current_column).predict(data)
        return self._task_free_predict(data)

    @staticmethod
    def _score_stats(model, data: np.ndarray) -> tuple[float, float]:
        _, scores = model.predict(data)
        scores = np.asarray(scores, dtype=np.float32)
        std = float(scores.std())
        if std == 0.0:
            std = 1.0
        return float(scores.mean()), std

    def _task_free_predict(self, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        labels, scores = zip(*(column.predict(data) for column in self._columns))
        labels = np.stack([np.asarray(label) for label in labels], axis=0)
        scores = np.stack([np.asarray(score) for score in scores], axis=0)
        stats = np.asarray(self._column_score_stats, dtype=np.float32)
        score_shape = (len(self._columns),) + (1,) * (scores.ndim - 1)
        normalized_scores = (scores - stats[:, 0].reshape(score_shape)) / stats[:, 1].reshape(score_shape)
        best = np.expand_dims(np.argmin(normalized_scores, axis=0), axis=0)
        return (
            np.take_along_axis(labels, best, axis=0).squeeze(axis=0),
            np.take_along_axis(normalized_scores, best, axis=0).squeeze(axis=0),
        )

    def _freeze_column(self, column_index: int) -> None:
        model = self._column(column_index)
        module = getattr(model, "model", None)
        if module is None:
            return
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad = False

    def _column(self, column_index: int):
        if column_index < 0 or column_index >= len(self._columns):
            raise ValueError(f"Invalid column index {column_index}.")
        return self._columns[column_index]

    def name(self) -> str:
        return "PNN"

    def additional_info(self) -> Dict:
        return {
            "task_free": self._task_free,
            "unknown_concept_policy": self._unknown_concept_policy,
            "current_column": self._current_column,
            "num_columns": len(self._columns),
            "known_concepts": len(self._concept_to_column),
            "base_model": self._base_model.name()
            if hasattr(self._base_model, "name")
            else type(self._base_model).__name__,
        }


def create(model, params):
    """Create the PNN strategy."""

    return PNNStrategy(
        model,
        task_free=params["task_free"],
        unknown_concept_policy=params["unknown_concept_policy"],
    )
