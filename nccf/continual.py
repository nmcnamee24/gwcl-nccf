"""Continual-learning primitives adapted from pyCLAD (MIT; see THIRD_PARTY_NOTICES)."""
from __future__ import annotations
import abc
from typing import Any, Dict, List
from abc import abstractmethod
from typing import Any, Dict
import numpy as np
import random
import math
from typing import Dict

class InfoProvider(abc.ABC):

    @abc.abstractmethod
    def info(self) -> Dict[str, Any]: ...

class Model(InfoProvider):
    @abstractmethod
    def fit(self, data: np.ndarray): ...

    @abstractmethod
    def predict(self, data: np.ndarray) -> (np.ndarray, np.ndarray):
        """
        :param data:
        :return: (predicted labels (0 for normal class, 1 for anomaly), anomaly scores (the higher the more anomalous))
        """
        ...

    @abc.abstractmethod
    def name(self) -> str: ...

    def info(self) -> Dict[str, Any]:
        return {"model": {"name": self.name(), **self.additional_info()}}

    def additional_info(self):
        return {}

class Strategy(InfoProvider):
    """Base class for all continual learning strategies."""

    @abc.abstractmethod
    def name(self) -> str: ...

    def additional_info(self) -> Dict:
        return {}

    def info(self) -> Dict[str, Any]:
        return {"strategy": {"name": self.name(), **self.additional_info()}}

class ConceptAwareStrategy(Strategy):

    @abc.abstractmethod
    def learn(self, data: np.ndarray, concept_id: str) -> None: ...

    @abc.abstractmethod
    def predict(self, data: np.ndarray, concept_id: str) -> (np.ndarray, np.ndarray):
        """
        :param concept_id:
        :param data:
        :return: (predicted labels (0 for normal class, 1 for anomaly), anomaly scores (the higher the more anomalous))
        """
        ...

class ConceptIncrementalStrategy(Strategy):
    @abc.abstractmethod
    def learn(self, data: np.ndarray) -> None: ...

    @abc.abstractmethod
    def predict(self, data: np.ndarray) -> (np.ndarray, np.ndarray):
        """
        :param data:
        :return: (predicted labels (0 for normal class, 1 for anomaly), anomaly scores (the higher the more anomalous))
        """
        ...

class ConceptAgnosticStrategy(Strategy):
    @abc.abstractmethod
    def learn(self, data: np.ndarray) -> None: ...

    @abc.abstractmethod
    def predict(self, data: np.ndarray) -> (np.ndarray, np.ndarray):
        """
        :param data:
        :return: (predicted labels (0 for normal class, 1 for anomaly), anomaly scores (the higher the more anomalous))
        """
        ...

class SelectionMethod(abc.ABC):

    @abc.abstractmethod
    def select(self, data: np.ndarray, size: int) -> np.ndarray: ...

    @abc.abstractmethod
    def name(self) -> str: ...

class RandomSelection(SelectionMethod):
    def select(self, data: np.ndarray, size: int) -> np.ndarray:
        selected_indices = random.sample(range(len(data)), min(size, len(data)))
        return data[selected_indices]

    def name(self) -> str:
        return "RandomSelection"

class ReplayBuffer(InfoProvider, abc.ABC):

    @abc.abstractmethod
    def update(self, data: np.ndarray) -> None: ...

    @abc.abstractmethod
    def data(self) -> np.ndarray: ...

    @abc.abstractmethod
    def name(self) -> str: ...

    def info(self) -> Dict[str, Any]:
        return {"name": self.name(), **self.additional_info(), "buffer_size": len(self.data())}

    def additional_info(self) -> Dict:
        return {}

class AdaptiveBalancedReplayBuffer(ReplayBuffer):
    def __init__(self, selection_method: SelectionMethod, max_size: int):
        self._selection_method = selection_method
        self._max_size = max_size
        self._buffers = []

    def update(self, data: np.ndarray) -> None:
        self._buffers.append(data)

        # resize buffers
        new_single_buffer_size = math.floor(self._max_size / len(self._buffers))
        self._buffers = [self._selection_method.select(buffer, new_single_buffer_size) for buffer in self._buffers]

    def data(self) -> np.ndarray:
        return np.concatenate(self._buffers) if len(self._buffers) > 0 else np.array([])

    def name(self) -> str:
        return "AdaptiveBalancedReplayBuffer"

    def additional_info(self) -> Dict[str, Any]:
        return {
            "max_size": self._max_size,
            "selection_method": self._selection_method.name(),
            "current_size": len(self.data()),
        }

class NaiveStrategy(ConceptIncrementalStrategy, ConceptAwareStrategy):

    def __init__(self, model: Model):
        self._model = model

    def learn(self, data: np.ndarray, **kwargs) -> None:
        self._model.fit(data)

    def predict(self, data: np.ndarray, **kwargs) -> (np.ndarray, np.ndarray):
        return self._model.predict(data)

    def name(self) -> str:
        return "Naive"

class CumulativeStrategy(ConceptIncrementalStrategy, ConceptAwareStrategy, ConceptAgnosticStrategy):
    def __init__(self, model: Model):
        self._replay = []
        self._model = model

    def learn(self, data: np.ndarray, *args, **kwargs) -> None:
        """Learn from the data and store it in the replay buffer."""
        self._replay.append(data)
        self._model.fit(np.concatenate(self._replay))

    def predict(self, data: np.ndarray, *args, **kwargs) -> (np.ndarray, np.ndarray):
        return self._model.predict(data)

    def name(self) -> str:
        return "Cumulative"

    def additional_info(self) -> Dict:
        return {"model": self._model.name(), "buffer_size": len(np.concatenate(self._replay))}

class ReplayOnlyStrategy(ConceptIncrementalStrategy, ConceptAwareStrategy):
    def __init__(self, model: Model, buffer: ReplayBuffer):
        self._model = model
        self._buffer = buffer

    def learn(self, data: np.ndarray, **kwargs) -> None:
        self._buffer.update(data)
        self._model.fit(self._buffer.data())

    def predict(self, data: np.ndarray, **kwargs) -> (np.ndarray, np.ndarray):
        return self._model.predict(data)

    def name(self) -> str:
        return "ReplayOnly"

    def additional_info(self) -> Dict:
        return {"replay_buffer": self._buffer.info()}

class ReplayEnhancedStrategy(ConceptAgnosticStrategy, ConceptIncrementalStrategy, ConceptAwareStrategy):
    def __init__(self, model: Model, buffer: ReplayBuffer):
        self._model = model
        self._buffer = buffer

    def learn(self, data: np.ndarray, **kwargs) -> None:
        self._model.fit(np.concatenate([self._buffer.data(), data]) if len(self._buffer.data()) > 0 else data)
        self._buffer.update(data)

    def predict(self, data: np.ndarray, **kwargs) -> (np.ndarray, np.ndarray):
        return self._model.predict(data)

    def name(self) -> str:
        return "ReplayEnhanced"

    def additional_info(self) -> Dict:
        return {"replay_buffer": self._buffer.info()}
