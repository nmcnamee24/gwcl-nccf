"""Shared helpers for repo-native adapted continual-learning strategies."""

from collections import Counter
from copy import deepcopy
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


class BalancedReplayBuffer:
    """Small balanced replay buffer keyed by concept index."""

    def __init__(self, max_size: int, seed: int = 0) -> None:
        if max_size < 0:
            raise ValueError(f"max_size must be non-negative, got {max_size}")
        self.max_size = int(max_size)
        self._rng = np.random.default_rng(seed)
        self._samples = []
        self._concept_indices = []
        self._sample_shape = None

    def __len__(self) -> int:
        return len(self._samples)

    def add(self, data: np.ndarray, concept_indices: np.ndarray) -> None:
        if len(data) != len(concept_indices):
            raise ValueError("data and concept_indices must have the same length")
        if len(data) == 0:
            return
        if self._sample_shape is None:
            self._sample_shape = tuple(data[0].shape)
        if self.max_size == 0:
            return

        for sample, concept_index in zip(data, concept_indices):
            self._samples.append(np.array(sample, dtype=np.float32, copy=True))
            self._concept_indices.append(int(concept_index))
        self._rebalance()

    def arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self._samples:
            if self._sample_shape is None:
                return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)
            return (
                np.empty((0, *self._sample_shape), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )
        return (
            np.stack(self._samples).astype(np.float32, copy=False),
            np.asarray(self._concept_indices, dtype=np.int64),
        )

    def _rebalance(self) -> None:
        while len(self._samples) > self.max_size:
            counts = Counter(self._concept_indices)
            largest_concept = max(counts.items(), key=lambda item: (item[1], item[0]))[0]
            candidates = [
                index for index, concept_index in enumerate(self._concept_indices)
                if concept_index == largest_concept
            ]
            drop_index = int(self._rng.choice(candidates))
            del self._samples[drop_index]
            del self._concept_indices[drop_index]


class BalancedReplayStore:
    """Balanced replay storage with optional per-sample auxiliary fields."""

    def __init__(self, max_size: int, seed: int = 0) -> None:
        if max_size <= 0:
            raise ValueError(f"max_size must be positive, got {max_size}")
        self.max_size = int(max_size)
        self._rng = np.random.default_rng(seed)
        self._fields: Dict[str, list] = {
            "examples": [],
            "concept_indices": [],
        }
        self._field_shapes: Dict[str, Tuple[int, ...]] = {}
        self._field_dtypes: Dict[str, np.dtype] = {
            "examples": np.dtype(np.float32),
            "concept_indices": np.dtype(np.int64),
        }

    def __len__(self) -> int:
        return len(self._fields["examples"])

    def is_empty(self) -> bool:
        return len(self) == 0

    def add(self, examples: np.ndarray, concept_indices: np.ndarray, **auxiliary_fields) -> None:
        examples_array = np.asarray(examples, dtype=np.float32)
        concept_array = np.asarray(concept_indices, dtype=np.int64)
        if len(examples_array) != len(concept_array):
            raise ValueError("examples and concept_indices must have the same length")
        for field_name, values in auxiliary_fields.items():
            if len(values) != len(examples_array):
                raise ValueError(f"{field_name} must have the same length as examples")

        if len(examples_array) == 0:
            return

        self._field_shapes.setdefault("examples", tuple(examples_array[0].shape))
        for field_name, values in auxiliary_fields.items():
            array = np.asarray(values)
            self._field_shapes.setdefault(field_name, tuple(array[0].shape))
            self._field_dtypes.setdefault(field_name, array.dtype)
            self._fields.setdefault(field_name, [])

        for index in range(len(examples_array)):
            self._fields["examples"].append(np.array(examples_array[index], dtype=np.float32, copy=True))
            self._fields["concept_indices"].append(int(concept_array[index]))
            for field_name, values in auxiliary_fields.items():
                array = np.array(values[index], copy=True)
                self._fields[field_name].append(array)

        self._rebalance()

    def arrays(self) -> Dict[str, np.ndarray]:
        result: Dict[str, np.ndarray] = {}
        for field_name, values in self._fields.items():
            result[field_name] = self._stack_field(field_name, values)
        return result

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        if self.is_empty():
            raise ValueError("Cannot sample from an empty replay store")
        size = min(int(batch_size), len(self))
        indices = self._rng.choice(len(self), size=size, replace=False)
        return {
            field_name: self._stack_selected(field_name, values, indices)
            for field_name, values in self._fields.items()
        }

    def _rebalance(self) -> None:
        while len(self) > self.max_size:
            counts = Counter(self._fields["concept_indices"])
            largest_concept = max(counts.items(), key=lambda item: (item[1], item[0]))[0]
            candidates = [
                index for index, concept_index in enumerate(self._fields["concept_indices"])
                if concept_index == largest_concept
            ]
            drop_index = int(self._rng.choice(candidates))
            for values in self._fields.values():
                del values[drop_index]

    def _stack_field(self, field_name: str, values: Sequence) -> np.ndarray:
        if not values:
            dtype = self._field_dtypes.get(field_name, np.dtype(np.float32))
            if field_name == "concept_indices":
                return np.empty((0,), dtype=np.int64)
            if field_name in self._field_shapes:
                return np.empty((0, *self._field_shapes[field_name]), dtype=dtype)
            return np.empty((0,), dtype=dtype)

        first_value = values[0]
        if np.isscalar(first_value) or np.asarray(first_value).ndim == 0:
            dtype = np.int64 if field_name == "concept_indices" else self._field_dtypes.get(field_name, None)
            return np.asarray(values, dtype=dtype)
        return np.stack(values)

    def _stack_selected(self, field_name: str, values: Sequence, indices: np.ndarray) -> np.ndarray:
        selected = [values[int(index)] for index in indices]
        return self._stack_field(field_name, selected)


class FrozenModule(torch.nn.Module):
    """Immutable copy used for lightweight distillation targets."""

    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = deepcopy(module)
        self.module.eval()
        for parameter in self.module.parameters():
            parameter.requires_grad = False

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


def prepare_tensor_data(model, data: np.ndarray) -> torch.Tensor:
    """Use the model's data preparation path when available."""

    array = np.asarray(data, dtype=np.float32)
    if hasattr(model, "_prepare_data"):
        return model._prepare_data(array)
    if array.ndim == 3:
        array = array[:, np.newaxis, :, :]
    return torch.from_numpy(array).float()


def auto_threshold_from_scores(model, scores: np.ndarray) -> float:
    """Resolve either a fixed model threshold or an auto-calibrated percentile."""

    if getattr(model, "_auto_threshold", False):
        percentile = float(getattr(model, "threshold_percentile", 95.0))
        threshold = float(np.percentile(scores, percentile))
    else:
        threshold = float(model.threshold)
    model.threshold = threshold
    return threshold


def clone_module(module: Optional[torch.nn.Module]) -> Optional[FrozenModule]:
    """Clone a trainable module into a frozen snapshot."""

    if module is None:
        return None
    return FrozenModule(module)


def validate_neural_model(model, required: Iterable[str], strategy_name: str) -> None:
    """Require a repo neural runtime API and give a clear failure for classical models."""

    missing = [name for name in required if not hasattr(model, name)]
    if missing:
        raise ValueError(
            f"{strategy_name} requires a neural reconstruction model with {missing}; got {type(model).__name__}"
        )


def capture_gradients(parameters: Sequence[torch.nn.Parameter]) -> torch.Tensor:
    """Flatten trainable gradients into a single vector."""

    flat_parts = []
    for parameter in parameters:
        if parameter.grad is None:
            flat_parts.append(torch.zeros(parameter.numel(), device=parameter.device, dtype=parameter.dtype))
        else:
            flat_parts.append(parameter.grad.detach().reshape(-1).clone())
    if not flat_parts:
        return torch.empty(0)
    return torch.cat(flat_parts)


def restore_gradients(parameters: Sequence[torch.nn.Parameter], flat_gradient: torch.Tensor) -> None:
    """Write a flattened gradient vector back onto model parameters."""

    offset = 0
    for parameter in parameters:
        numel = parameter.numel()
        grad_slice = flat_gradient[offset : offset + numel].view_as(parameter)
        parameter.grad = grad_slice.clone()
        offset += numel


def project_gradient(current: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Project the current gradient onto the half-space defined by the reference gradient."""

    reference_norm = torch.dot(reference, reference)
    if reference_norm.item() <= 0:
        return current
    correction = torch.dot(current, reference) / reference_norm
    return current - correction * reference


def select_representative_samples(
    latents: np.ndarray,
    max_samples: int,
    prototype: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Pick samples nearest to the latent prototype for anchor retention."""

    if len(latents) == 0:
        return np.empty((0,), dtype=np.int64)
    if max_samples <= 0:
        raise ValueError(f"max_samples must be positive, got {max_samples}")
    center = latents.mean(axis=0, keepdims=True) if prototype is None else np.asarray(prototype, dtype=np.float32)[None, :]
    distances = ((latents - center) ** 2).sum(axis=1)
    order = np.argsort(distances)
    return order[: min(max_samples, len(order))].astype(np.int64)


def compute_latent_prototype(latents: np.ndarray) -> np.ndarray:
    """Compute a concept prototype in latent space."""

    if len(latents) == 0:
        raise ValueError("Cannot compute a prototype from empty latents")
    return latents.mean(axis=0).astype(np.float32, copy=False)


def flatten_latents(latents: torch.Tensor) -> torch.Tensor:
    """Flatten latent tensors into (batch, features)."""

    if latents.ndim < 2:
        raise ValueError(f"Expected latent tensor with ndim >= 2, got shape {tuple(latents.shape)}")
    return latents.reshape(latents.shape[0], -1)


def cosine_latent_loss(
    current: torch.Tensor,
    target: torch.Tensor,
    normalize: bool = True,
) -> torch.Tensor:
    """Compute cosine distillation loss between latent batches."""

    current_flat = flatten_latents(current)
    target_flat = flatten_latents(target)
    if current_flat.shape != target_flat.shape:
        raise ValueError(
            f"Latent batches must have matching shape, got {tuple(current_flat.shape)} and {tuple(target_flat.shape)}"
        )
    if normalize:
        current_flat = F.normalize(current_flat, dim=1)
        target_flat = F.normalize(target_flat, dim=1)
    return (1.0 - F.cosine_similarity(current_flat, target_flat, dim=1)).mean()


def build_prototype_bank(latents: np.ndarray, concept_indices: np.ndarray) -> Dict[int, np.ndarray]:
    """Group latent arrays into one prototype vector per concept."""

    latent_array = np.asarray(latents, dtype=np.float32)
    concept_array = np.asarray(concept_indices, dtype=np.int64)
    if len(latent_array) != len(concept_array):
        raise ValueError("latents and concept_indices must have the same length")
    if len(latent_array) == 0:
        return {}

    bank: Dict[int, np.ndarray] = {}
    for concept_index in sorted(np.unique(concept_array).tolist()):
        concept_latents = latent_array[concept_array == concept_index]
        bank[int(concept_index)] = compute_latent_prototype(concept_latents)
    return bank


def prototype_margin_loss(
    latents: torch.Tensor,
    concept_indices: torch.Tensor,
    prototype_bank: Mapping[int, torch.Tensor],
    margin: float,
    top_k: int = 1,
    normalize: bool = True,
) -> torch.Tensor:
    """Penalize samples that are closer to competing prototypes than their own."""

    flat_latents = flatten_latents(latents)
    if flat_latents.numel() == 0 or len(prototype_bank) < 2:
        return torch.zeros((), device=flat_latents.device, dtype=flat_latents.dtype)
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")

    ordered = sorted(prototype_bank.items(), key=lambda item: item[0])
    prototype_ids = [concept_id for concept_id, _ in ordered]
    prototypes = torch.stack([prototype.to(flat_latents.device) for _, prototype in ordered], dim=0)
    if normalize:
        flat_latents = F.normalize(flat_latents, dim=1)
        prototypes = F.normalize(prototypes, dim=1)

    id_to_position = {concept_id: position for position, concept_id in enumerate(prototype_ids)}
    valid_mask = torch.tensor(
        [int(label.item()) in id_to_position for label in concept_indices],
        device=concept_indices.device,
        dtype=torch.bool,
    )
    if not valid_mask.any():
        return torch.zeros((), device=flat_latents.device, dtype=flat_latents.dtype)

    valid_latents = flat_latents[valid_mask]
    valid_labels = concept_indices[valid_mask]
    similarities = valid_latents @ prototypes.t()
    own_positions = torch.tensor(
        [id_to_position[int(label.item())] for label in valid_labels],
        device=valid_labels.device,
        dtype=torch.long,
    )
    own_scores = similarities[torch.arange(len(valid_labels), device=valid_labels.device), own_positions]

    competitor_scores = similarities.clone()
    competitor_scores[torch.arange(len(valid_labels), device=valid_labels.device), own_positions] = float("-inf")
    valid_competitors = torch.isfinite(competitor_scores).sum(dim=1)
    if not torch.any(valid_competitors > 0):
        return torch.zeros((), device=flat_latents.device, dtype=flat_latents.dtype)

    k = min(int(top_k), prototypes.shape[0] - 1)
    topk_scores = competitor_scores.topk(k=k, dim=1).values
    losses = F.relu(float(margin) + topk_scores - own_scores.unsqueeze(1))
    return losses.mean()
