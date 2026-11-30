"""Repo-native latent regular polytope replay strategy."""

import logging
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from nccf.continual import ConceptAwareStrategy
from torch.utils.data import DataLoader, TensorDataset

from .adapted_common import BalancedReplayBuffer, prepare_tensor_data
from .spec import build_strategy_spec

logger = logging.getLogger(__name__)


STRATEGY_SPEC = build_strategy_spec(
    name="rpc",
    description="Latent regular polytope replay adapted to reconstruction models.",
    default_params={
        "buffer_size": 500,
        "rpc_weight": 0.25,
        "max_concepts": 32,
        "normalize_latents": True,
        "seed": 7,
    },
)


class RPCStrategy(ConceptAwareStrategy):
    """Anchor each concept to a simplex-style latent target while replaying prior data."""

    def __init__(
        self,
        model,
        buffer_size: int = 500,
        rpc_weight: float = 0.25,
        max_concepts: int = 32,
        normalize_latents: bool = True,
        seed: int = 7,
    ) -> None:
        self._validate_model(model)
        self._model = model
        self._rpc_weight = float(rpc_weight)
        self._max_concepts = int(max_concepts)
        self._normalize_latents = bool(normalize_latents)
        self._seed = int(seed)
        self._buffer = BalancedReplayBuffer(max_size=buffer_size, seed=seed)
        self._concept_to_index: Dict[str, int] = {}
        self._anchors = self._build_anchor_bank(self._max_concepts, int(self._model.latent_dim), seed)
        self._task_count = 0

    def name(self) -> str:
        return "RPC"

    def additional_info(self) -> Dict:
        return {
            "model": self._model.name(),
            "buffer_size": len(self._buffer),
            "rpc_weight": self._rpc_weight,
            "concept_count": len(self._concept_to_index),
            "max_concepts": self._max_concepts,
            "normalize_latents": self._normalize_latents,
        }

    def learn(self, data: np.ndarray, concept_id: Optional[str] = None) -> None:
        concept_name = concept_id or f"concept_{self._task_count}"
        concept_index = self._concept_index(concept_name)
        current_labels = np.full(len(data), concept_index, dtype=np.int64)

        replay_data, replay_labels = self._buffer.arrays()
        if len(replay_data) > 0:
            train_data = np.concatenate([replay_data, data], axis=0)
            train_labels = np.concatenate([replay_labels, current_labels], axis=0)
        else:
            train_data = np.asarray(data, dtype=np.float32)
            train_labels = current_labels

        logger.info(
            "RPC learn on %s with %s current and %s replay samples",
            concept_name,
            len(data),
            len(replay_data),
        )
        self._fit(train_data, train_labels)
        self._buffer.add(np.asarray(data, dtype=np.float32), current_labels)

        if getattr(self._model, "_auto_threshold", False):
            self._model._calibrate_threshold(train_data)

        self._task_count += 1

    def predict(self, data: np.ndarray, concept_id: Optional[str] = None):
        del concept_id
        return self._model.predict(data)

    def _fit(self, train_data: np.ndarray, concept_indices: np.ndarray) -> None:
        tensor_data = prepare_tensor_data(self._model, train_data)
        tensor_labels = torch.from_numpy(np.asarray(concept_indices, dtype=np.int64))
        dataloader = DataLoader(
            TensorDataset(tensor_data, tensor_labels),
            batch_size=self._model.batch_size,
            shuffle=True,
            num_workers=0,
        )

        self._model.model.train()
        optimizer = torch.optim.Adam(self._model.model.parameters(), lr=self._model.lr)

        for epoch in range(self._model.epochs):
            epoch_loss = 0.0
            epoch_rec = 0.0
            epoch_rpc = 0.0

            for batch, labels in dataloader:
                batch = batch.to(self._model.device)
                labels = labels.to(self._model.device)

                rec_loss, _, latent, _ = self._model.training_batch_step(batch)
                latent = latent.reshape(latent.shape[0], -1)
                # Keep the anchor bank on CPU for stable indexing, then move the
                # selected anchor rows onto the model device for the loss.
                anchors = self._anchors[labels.detach().cpu()].to(self._model.device)

                if self._normalize_latents:
                    latent = F.normalize(latent, dim=1)
                    anchors = F.normalize(anchors, dim=1)

                rpc_loss = F.mse_loss(latent, anchors)
                total_loss = rec_loss + self._rpc_weight * rpc_loss

                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()

                epoch_loss += total_loss.item()
                epoch_rec += rec_loss.item()
                epoch_rpc += rpc_loss.item()

            num_batches = len(dataloader)
            if (epoch + 1) % max(1, self._model.epochs // 5) == 0:
                logger.info(
                    "RPC epoch %s/%s: loss=%.6f rec=%.6f rpc=%.6f",
                    epoch + 1,
                    self._model.epochs,
                    epoch_loss / num_batches,
                    epoch_rec / num_batches,
                    epoch_rpc / num_batches,
                )

        self._model.model.to(self._model.device)

    def _concept_index(self, concept_id: str) -> int:
        if concept_id not in self._concept_to_index:
            next_index = len(self._concept_to_index)
            if next_index >= self._max_concepts:
                raise ValueError(
                    f"RPC strategy max_concepts={self._max_concepts} exceeded by concept '{concept_id}'"
                )
            self._concept_to_index[concept_id] = next_index
        return self._concept_to_index[concept_id]

    @staticmethod
    def _validate_model(model) -> None:
        required = ("model", "encode_batch", "training_batch_step")
        missing = [name for name in required if not hasattr(model, name)]
        if missing:
            raise ValueError(
                f"RPC requires a neural reconstruction model with {missing}; got {type(model).__name__}"
            )

    @staticmethod
    def _build_anchor_bank(max_concepts: int, latent_dim: int, seed: int) -> torch.Tensor:
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")

        if max_concepts <= latent_dim:
            anchors = torch.zeros(max_concepts, latent_dim)
            anchors[:, :max_concepts] = torch.eye(max_concepts)
            anchors = anchors - anchors.mean(dim=0, keepdim=True)
        else:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(seed)
            anchors = torch.randn(max_concepts, latent_dim, generator=generator)
            anchors = anchors - anchors.mean(dim=0, keepdim=True)

        return F.normalize(anchors, dim=1)



def create(model, params):
    """Create the adapted RPC strategy."""

    return RPCStrategy(
        model,
        buffer_size=params["buffer_size"],
        rpc_weight=params["rpc_weight"],
        max_concepts=params["max_concepts"],
        normalize_latents=params["normalize_latents"],
        seed=params["seed"],
    )
