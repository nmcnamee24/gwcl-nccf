"""Repo-native latent mixture-of-experts adapter strategy."""

import logging
from typing import Dict, Iterable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from nccf.continual import ConceptAwareStrategy
from torch.utils.data import DataLoader, TensorDataset

from nccf.diagnostics import gradient_norms, parameter_delta, parameter_snapshot
from .adapted_common import (
    BalancedReplayBuffer,
    clone_module,
    prepare_tensor_data,
)
from .spec import build_strategy_spec

logger = logging.getLogger(__name__)


STRATEGY_SPEC = build_strategy_spec(
    name="moe_adapters",
    description="Latent mixture-of-experts adapters adapted to reconstruction models.",
    default_params={
        "buffer_size": 500,
        "experts_num": 4,
        "top_k": 2,
        "adapter_hidden_dim": 64,
        "adapter_epochs": 5,
        "adapter_lr": 0.001,
        "distill_alpha": 0.25,
        "load_balance_weight": 0.05,
        "routing_mode": "learned",
        "router_noise_std": 0.01,
        "warmup_full_model_first_task": True,
        "freeze_backbone_after_warmup": True,
        "freeze_backbone_mode": "all",
        "threshold_update_mode": "per_concept",
        "threshold_percentile": None,
        "seed": 11,
    },
)


class ResidualExpert(nn.Module):
    """Small residual MLP operating directly in latent space."""

    def __init__(self, latent_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.network(latent)


class LatentMoEAdapter(nn.Module):
    """Router plus residual experts over latent vectors."""

    def __init__(
        self,
        latent_dim: int,
        experts_num: int,
        top_k: int,
        hidden_dim: int,
        routing_mode: str = "learned",
    ) -> None:
        super().__init__()
        if experts_num <= 0:
            raise ValueError(f"experts_num must be positive, got {experts_num}")
        if top_k <= 0 or top_k > experts_num:
            raise ValueError(f"top_k must be in [1, experts_num], got {top_k} for experts_num={experts_num}")
        if routing_mode not in {"learned", "uniform"}:
            raise ValueError(
                f"routing_mode must be 'learned' or 'uniform', got {routing_mode!r}"
            )

        self.experts_num = experts_num
        self.top_k = top_k
        self.routing_mode = routing_mode
        self.router = (
            nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, experts_num),
            )
            if routing_mode == "learned"
            else None
        )
        self.experts = nn.ModuleList(
            ResidualExpert(latent_dim=latent_dim, hidden_dim=hidden_dim)
            for _ in range(experts_num)
        )

    def forward(self, latent: torch.Tensor, noise_std: float = 0.0):
        if self.routing_mode == "uniform":
            routing = torch.full(
                (latent.shape[0], self.experts_num),
                1.0 / self.experts_num,
                dtype=latent.dtype,
                device=latent.device,
            )
        else:
            logits = self.router(latent)
            if self.training and noise_std > 0:
                logits = logits + torch.randn_like(logits) * noise_std
            routing = torch.softmax(logits, dim=-1)
            if self.top_k < self.experts_num:
                top_values, top_indices = torch.topk(routing, k=self.top_k, dim=-1)
                sparse_routing = torch.zeros_like(routing)
                sparse_routing.scatter_(1, top_indices, top_values)
                routing = sparse_routing / sparse_routing.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        expert_outputs = torch.stack([expert(latent) for expert in self.experts], dim=1)
        residual = (routing.unsqueeze(-1) * expert_outputs).sum(dim=1)
        return latent + residual, routing


class MoEAdaptersStrategy(ConceptAwareStrategy):
    """Attach trainable latent experts to a reconstruction backbone without changing pyCLAD."""

    def __init__(
        self,
        model,
        buffer_size: int = 500,
        experts_num: int = 4,
        top_k: int = 2,
        adapter_hidden_dim: int = 64,
        adapter_epochs: int = 5,
        adapter_lr: float = 1e-3,
        distill_alpha: float = 0.25,
        load_balance_weight: float = 0.05,
        routing_mode: str = "learned",
        router_noise_std: float = 0.01,
        warmup_full_model_first_task: bool = True,
        freeze_backbone_after_warmup: bool = True,
        freeze_backbone_mode: str = "all",
        threshold_update_mode: str = "per_concept",
        threshold_percentile: Optional[float] = None,
        seed: int = 11,
    ) -> None:
        self._validate_model(model)
        self._model = model
        self._buffer = BalancedReplayBuffer(max_size=buffer_size, seed=seed)
        self._experts_num = int(experts_num)
        self._top_k = int(top_k)
        self._adapter_hidden_dim = int(adapter_hidden_dim)
        self._adapter_epochs = int(adapter_epochs)
        self._adapter_lr = float(adapter_lr)
        self._distill_alpha = float(distill_alpha)
        self._load_balance_weight = float(load_balance_weight)
        self._routing_mode = str(routing_mode)
        self._router_noise_std = float(router_noise_std)
        self._warmup_full_model_first_task = bool(warmup_full_model_first_task)
        self._freeze_backbone_after_warmup = bool(freeze_backbone_after_warmup)
        self._freeze_backbone_mode = str(freeze_backbone_mode)
        if self._freeze_backbone_mode not in {"all", "encoder_only"}:
            raise ValueError(
                "freeze_backbone_mode must be 'all' or 'encoder_only', "
                f"got {freeze_backbone_mode!r}"
            )
        self._threshold_update_mode = str(threshold_update_mode)
        if self._threshold_update_mode not in {"per_concept", "constant_after_first", "manual"}:
            raise ValueError(
                "threshold_update_mode must be 'per_concept', 'constant_after_first', "
                f"or 'manual', got {threshold_update_mode!r}"
            )
        self._threshold_percentile = (
            float(threshold_percentile)
            if threshold_percentile is not None
            else float(getattr(model, "threshold_percentile", 95.0))
        )
        self._seed = int(seed)
        self._adapter: Optional[LatentMoEAdapter] = None
        self._old_adapter = None
        self._threshold = getattr(model, "threshold", None)
        self._task_count = 0
        self._concept_to_index: Dict[str, int] = {}
        self._backbone_frozen = False
        self._encoder_frozen = False
        self._diagnostics = []
        self._moe_diagnostics = []

    def name(self) -> str:
        return "MoEAdapters"

    def additional_info(self) -> Dict:
        return {
            "model": self._model.name(),
            "buffer_size": len(self._buffer),
            "experts_num": self._experts_num,
            "top_k": self._top_k,
            "adapter_hidden_dim": self._adapter_hidden_dim,
            "adapter_epochs": self._adapter_epochs,
            "adapter_lr": self._adapter_lr,
            "distill_alpha": self._distill_alpha,
            "load_balance_weight": self._load_balance_weight,
            "routing_mode": self._routing_mode,
            "router_noise_std": self._router_noise_std,
            "warmup_full_model_first_task": self._warmup_full_model_first_task,
            "freeze_backbone_after_warmup": self._freeze_backbone_after_warmup,
            "freeze_backbone_mode": self._freeze_backbone_mode,
            "threshold_update_mode": self._threshold_update_mode,
            "threshold_percentile": self._threshold_percentile,
            "concept_count": len(self._concept_to_index),
            "backbone_frozen": self._backbone_frozen,
            "encoder_frozen": self._encoder_frozen,
            "threshold": self._threshold,
        }

    def diagnostics(self) -> Dict:
        return {
            "events": list(self._diagnostics),
            "moe_diagnostics": list(self._moe_diagnostics),
        }

    def learn(self, data: np.ndarray, concept_id: Optional[str] = None) -> None:
        concept_name = concept_id or f"concept_{self._task_count}"
        concept_index = self._concept_index(concept_name)
        current_labels = np.full(len(data), concept_index, dtype=np.int64)
        current_data = np.asarray(data, dtype=np.float32)

        self._ensure_adapter()

        if self._task_count == 0 and self._warmup_full_model_first_task:
            logger.info("MoE warmup: training backbone on the first concept before adapter tuning")
            self._model.fit(current_data)
            if self._freeze_backbone_after_warmup:
                self._freeze_after_warmup()

        replay_data, replay_labels = self._buffer.arrays()
        if len(replay_data) > 0:
            train_data = np.concatenate([replay_data, current_data], axis=0)
            train_labels = np.concatenate([replay_labels, current_labels], axis=0)
        else:
            train_data = current_data
            train_labels = current_labels

        self._fit_adapter(train_data, concept_name)
        self._buffer.add(current_data, current_labels)
        self._old_adapter = clone_module(self._adapter)
        if self._threshold_update_mode == "per_concept":
            self._threshold = self.calibrate_threshold(train_data)
        elif self._threshold_update_mode == "constant_after_first" and self._threshold is None:
            self._threshold = self.calibrate_threshold(train_data)
        self._task_count += 1

    def predict(self, data: np.ndarray, concept_id: Optional[str] = None):
        del concept_id
        if self._adapter is None:
            return self._model.predict(data)

        threshold = self._threshold
        if threshold is None:
            raise RuntimeError(
                "MoE adapter threshold has not been calibrated; call learn() before predict()."
            )
        scores = self._predict_scores(data)
        predictions = (scores > threshold).astype(int)
        return predictions, scores

    def _fit_adapter(self, train_data: np.ndarray, concept_name: str) -> None:
        tensor_data = prepare_tensor_data(self._model, train_data)
        dataloader = DataLoader(
            TensorDataset(tensor_data),
            batch_size=self._model.batch_size,
            shuffle=True,
            num_workers=0,
        )

        trainable_params = list(self._adapter.parameters())
        if not self._backbone_frozen:
            trainable_params.extend(
                parameter for parameter in self._model.model.parameters() if parameter.requires_grad
            )
            self._model.model.train()
        else:
            self._model.model.eval()
        if self._encoder_frozen:
            self._set_encoder_eval()
        self._adapter.train()

        optimizer = torch.optim.AdamW(trainable_params, lr=self._adapter_lr)
        before_adapter = parameter_snapshot(self._adapter)

        for epoch in range(self._adapter_epochs):
            epoch_loss = 0.0
            epoch_rec = 0.0
            epoch_balance = 0.0
            epoch_distill = 0.0
            last_grad_norm_sum = 0.0
            routing_batches = []
            expert_norm_batches = []

            for (batch,) in dataloader:
                batch = batch.to(self._model.device)
                latent = self._encode(batch)
                adapted_latent, routing = self._adapter(latent, noise_std=self._router_noise_std)
                expert_outputs = self._expert_outputs(latent)
                reconstructed = self._model.reconstruct_from_latent(adapted_latent)
                rec_loss = F.mse_loss(reconstructed, batch)
                balance_loss = ((routing.mean(dim=0) - (1.0 / self._experts_num)) ** 2).mean()
                total_loss = rec_loss + self._load_balance_weight * balance_loss

                distill_loss = torch.tensor(0.0, device=self._model.device)
                if self._old_adapter is not None:
                    with torch.no_grad():
                        old_adapted, _ = self._old_adapter(latent.detach())
                    distill_loss = F.mse_loss(adapted_latent, old_adapted)
                    total_loss = total_loss + self._distill_alpha * distill_loss

                optimizer.zero_grad()
                total_loss.backward()
                last_grad_norm_sum = float(sum(gradient_norms(self._adapter).values()))
                optimizer.step()

                epoch_loss += total_loss.item()
                epoch_rec += rec_loss.item()
                epoch_balance += balance_loss.item()
                epoch_distill += distill_loss.item()
                routing_batches.append(routing.detach().cpu())
                expert_norm_batches.append(expert_outputs.detach().flatten(start_dim=2).norm(dim=2).cpu())

            num_batches = len(dataloader)
            routing_epoch = torch.cat(routing_batches, dim=0) if routing_batches else torch.empty(0, self._experts_num)
            expert_norms = torch.cat(expert_norm_batches, dim=0) if expert_norm_batches else torch.empty(0, self._experts_num)
            route_summary = self._routing_summary(routing_epoch)
            row = {
                "concept": concept_name,
                "epoch": epoch + 1,
                "loss": epoch_loss / num_batches,
                "reconstruction_loss": epoch_rec / num_batches,
                "load_balance_loss": epoch_balance / num_batches,
                "distill_loss": epoch_distill / num_batches,
                "gradient_norm_sum": last_grad_norm_sum,
                "replay_buffer_size": len(self._buffer),
            }
            self._diagnostics.append(row)
            self._moe_diagnostics.append(
                {
                    "concept": concept_name,
                    "epoch": epoch + 1,
                    "routing_mode": self._routing_mode,
                    "experts_num": self._experts_num,
                    "top_k": self._top_k,
                    "router_entropy": route_summary["entropy"],
                    "load_balance_loss": epoch_balance / num_batches,
                    "expert_selection_frequency": route_summary["selection_frequency"],
                    "expert_weight_mean": route_summary["weight_mean"],
                    "expert_output_norm_mean": expert_norms.mean(dim=0).tolist() if expert_norms.numel() else [],
                    "expert_output_norm_max": expert_norms.max(dim=0).values.tolist() if expert_norms.numel() else [],
                }
            )
            if (epoch + 1) % max(1, self._adapter_epochs // 5) == 0:
                logger.info(
                    "MoE epoch %s/%s: loss=%.6f rec=%.6f balance=%.6f distill=%.6f",
                    epoch + 1,
                    self._adapter_epochs,
                    epoch_loss / num_batches,
                    epoch_rec / num_batches,
                    epoch_balance / num_batches,
                    epoch_distill / num_batches,
                )

        adapter_deltas = parameter_delta(before_adapter, self._adapter)
        if not any(delta > 0.0 for delta in adapter_deltas.values()):
            raise AssertionError("MoE adapter parameters did not update during training")
        self._adapter.to(self._model.device)
        self._model.model.to(self._model.device)

    def _predict_scores(self, data: np.ndarray) -> np.ndarray:
        tensor_data = prepare_tensor_data(self._model, data).to(self._model.device)
        self._model.model.eval()
        self._adapter.eval()

        with torch.no_grad():
            latent = self._model.encode_batch(tensor_data)
            adapted_latent, _ = self._adapter(latent, noise_std=0.0)
            reconstructed = self._model.reconstruct_from_latent(adapted_latent)

        rec_error = ((tensor_data - reconstructed) ** 2).mean(dim=(1, 2, 3))
        return rec_error.cpu().numpy()

    def calibrate_threshold(
        self,
        data: np.ndarray,
        percentile: Optional[float] = None,
    ) -> float:
        scores = self._predict_scores(data)
        resolved_percentile = (
            float(percentile)
            if percentile is not None
            else self._threshold_percentile
        )
        threshold = float(np.percentile(scores, resolved_percentile))
        self._threshold = threshold
        logger.info("MoE adapter threshold calibrated to %.6f", threshold)
        return threshold

    def _encode(self, batch: torch.Tensor) -> torch.Tensor:
        if self._backbone_frozen or self._encoder_frozen:
            with torch.no_grad():
                latent = self._model.encode_batch(batch)
            return latent.detach()
        return self._model.encode_batch(batch)

    def _ensure_adapter(self) -> None:
        if self._adapter is not None:
            return
        torch.manual_seed(self._seed)
        self._adapter = LatentMoEAdapter(
            latent_dim=int(self._model.latent_dim),
            experts_num=self._experts_num,
            top_k=self._top_k,
            hidden_dim=self._adapter_hidden_dim,
            routing_mode=self._routing_mode,
        ).to(self._model.device)

    def _expert_outputs(self, latent: torch.Tensor) -> torch.Tensor:
        return torch.stack([expert(latent) for expert in self._adapter.experts], dim=1)

    @staticmethod
    def _routing_summary(routing: torch.Tensor) -> Dict:
        if routing.numel() == 0:
            return {"entropy": 0.0, "selection_frequency": [], "weight_mean": []}
        selection = torch.argmax(routing, dim=1)
        counts = torch.bincount(selection, minlength=routing.shape[1]).float()
        frequency = counts / counts.sum().clamp_min(1.0)
        entropy = -(routing * routing.clamp_min(1e-8).log()).sum(dim=1).mean()
        return {
            "entropy": float(entropy.item()),
            "selection_frequency": frequency.tolist(),
            "weight_mean": routing.mean(dim=0).tolist(),
        }

    def _freeze_after_warmup(self) -> None:
        if self._freeze_backbone_mode == "encoder_only":
            self._freeze_encoder()
        else:
            self._freeze_backbone()

    def _freeze_backbone(self) -> None:
        for parameter in self._model.model.parameters():
            parameter.requires_grad = False
        self._backbone_frozen = True
        self._encoder_frozen = True
        self._model.model.eval()

    def _freeze_encoder(self) -> None:
        encoder_modules = list(self._encoder_modules())
        if not encoder_modules:
            raise ValueError(
                f"Cannot freeze encoder for {self._model.name()}: no encoder module found."
            )
        for module in encoder_modules:
            for parameter in module.parameters():
                parameter.requires_grad = False
            module.eval()
        self._encoder_frozen = True
        self._backbone_frozen = False

    def _set_encoder_eval(self) -> None:
        for module in self._encoder_modules():
            module.eval()

    def _encoder_modules(self) -> Iterable[nn.Module]:
        runtime_model = self._model.model
        if hasattr(runtime_model, "encoder"):
            yield runtime_model.encoder
        if hasattr(runtime_model, "autoencoder") and hasattr(runtime_model.autoencoder, "encoder"):
            yield runtime_model.autoencoder.encoder

    def _concept_index(self, concept_id: str) -> int:
        if concept_id not in self._concept_to_index:
            self._concept_to_index[concept_id] = len(self._concept_to_index)
        return self._concept_to_index[concept_id]

    @staticmethod
    def _validate_model(model) -> None:
        if not hasattr(model, "encode_batch"):
            raise ValueError(
                f"moe_adapters requires encode_batch(); got {type(model).__name__}"
            )
        if not hasattr(model, "supports_latent_decoding") or not model.supports_latent_decoding():
            raise ValueError(
                "moe_adapters requires a neural model with a decode(latent) path."
            )
        if not hasattr(model, "reconstruct_from_latent"):
            raise ValueError(
                f"moe_adapters requires reconstruct_from_latent(); got {type(model).__name__}"
            )
        if not hasattr(model, "model"):
            raise ValueError(
                f"moe_adapters requires a neural runtime with a trainable model; got {type(model).__name__}"
            )



def create(model, params):
    """Create the adapted MoE adapters strategy."""

    return MoEAdaptersStrategy(
        model,
        buffer_size=params["buffer_size"],
        experts_num=params["experts_num"],
        top_k=params["top_k"],
        adapter_hidden_dim=params["adapter_hidden_dim"],
        adapter_epochs=params["adapter_epochs"],
        adapter_lr=params["adapter_lr"],
        distill_alpha=params["distill_alpha"],
        load_balance_weight=params["load_balance_weight"],
        routing_mode=params["routing_mode"],
        router_noise_std=params["router_noise_std"],
        warmup_full_model_first_task=params["warmup_full_model_first_task"],
        freeze_backbone_after_warmup=params["freeze_backbone_after_warmup"],
        freeze_backbone_mode=params["freeze_backbone_mode"],
        threshold_update_mode=params["threshold_update_mode"],
        threshold_percentile=params["threshold_percentile"],
        seed=params["seed"],
    )
