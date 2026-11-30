"""Evaluated 64-band autoencoder and training runtime."""
from __future__ import annotations
import logging
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
from nccf.continual import Model
from torch.utils.data import DataLoader, TensorDataset
from torch import nn
import time
from torch.utils.data import DataLoader,TensorDataset

logger = logging.getLogger(__name__)

class AutoencoderTrainingModule(pl.LightningModule):
    """Generic Lightning wrapper for reconstruction-only training."""

    def __init__(self, model: nn.Module, lr: float = 1e-3):
        super().__init__()
        self.model = model
        self.lr = lr
        self.train_loss = nn.MSELoss()
        self.save_hyperparameters(ignore=["model"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reconstructed, _ = self.model(x)
        return reconstructed

    def training_step(self, batch: Tuple[torch.Tensor], batch_idx: int) -> torch.Tensor:
        x = batch[0]
        x_hat = self(x)
        loss = self.train_loss(x_hat, x)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

class NeuralModelRuntime(Model):
    """Common fit/predict runtime for neural models."""

    MODEL_NAME = "neural_model"

    def __init__(
        self,
        input_height: int = 8,
        input_width: int = 4096,
        latent_dim: int = 32,
        lstm_hidden: int = 64,
        dropout: float = 0.1,
        lr: float = 1e-3,
        epochs: int = 10,
        batch_size: int = 16,
        threshold: Any = "auto",
        threshold_percentile: float = 95.0,
        device: str = "cpu",
        adv_weight: float = 0.1,
        disc_lr: float = 1e-4,
        bidirectional: bool = True,
        seq2seq: bool = False,
        mask_ratio: float = 0.0,
    ):
        self.input_height = input_height
        self.input_width = input_width
        self.latent_dim = latent_dim
        self.lstm_hidden = lstm_hidden
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.threshold_percentile = threshold_percentile
        self.device = torch.device(device)
        self.adv_weight = adv_weight
        self.disc_lr = disc_lr
        self.bidirectional = bidirectional
        self.seq2seq = seq2seq
        if not 0.0 <= mask_ratio < 1.0:
            raise ValueError(f"mask_ratio must be in [0, 1), got {mask_ratio}")
        self.mask_ratio = mask_ratio

        logger.info("Creating %s model with latent_dim=%s", self.MODEL_NAME, latent_dim)
        self.model = self.build_network()
        self.model.to(self.device)
        self.module = self.build_training_module()

        if isinstance(threshold, str) and threshold.lower() == "auto":
            self.threshold = None
            self._auto_threshold = True
        else:
            self.threshold = float(threshold)
            self._auto_threshold = False
            logger.info("Using fixed threshold: %s", self.threshold)

    @classmethod
    def from_config(
        cls,
        model_config: Dict[str, Any],
        training_config: Dict[str, Any],
        threshold_config: Dict[str, Any],
    ):
        resolved = dict(model_config)
        resolved.pop("type", None)
        resolved.update(
            {
                "lr": training_config["learning_rate"],
                "epochs": training_config["epochs"],
                "batch_size": training_config["batch_size"],
                "threshold": resolve_threshold(threshold_config),
                "threshold_percentile": threshold_config.get("percentile", 95.0),
                "device": resolve_device(training_config),
            }
        )
        return cls(**resolved)

    def build_network(self) -> nn.Module:
        raise NotImplementedError

    def build_training_module(self) -> pl.LightningModule:
        return AutoencoderTrainingModule(self.model, lr=self.lr)

    def uses_masked_training(self) -> bool:
        """Return whether the model should train on masked inputs."""

        return False

    def _prepare_data(self, data: np.ndarray) -> torch.Tensor:
        if data.ndim != 3:
            raise ValueError(f"Expected 3D input (n_samples, height, width), got shape {data.shape}")
        data = data[:, np.newaxis, :, :]
        return torch.from_numpy(data).float()

    def forward_batch(
        self,
        batch: torch.Tensor,
        apply_masking: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        model_input = batch
        mask = None
        if apply_masking and self.uses_masked_training():
            model_input, mask = self._apply_random_mask(batch)
        reconstructed, latent = self.model(model_input)
        return reconstructed, latent, mask

    def compute_reconstruction_loss(
        self,
        batch: torch.Tensor,
        reconstructed: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del mask
        return torch.nn.functional.mse_loss(reconstructed, batch)

    def compute_anomaly_scores(
        self,
        batch: torch.Tensor,
        reconstructed: torch.Tensor,
    ) -> torch.Tensor:
        """Reduce reconstruction error into one anomaly score per sample."""

        reduction_dims = tuple(range(1, batch.ndim))
        return ((batch - reconstructed) ** 2).mean(dim=reduction_dims)

    def training_batch_step(
        self,
        batch: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        reconstructed, latent, mask = self.forward_batch(
            batch,
            apply_masking=self.uses_masked_training(),
        )
        loss = self.compute_reconstruction_loss(batch, reconstructed, mask)
        return loss, reconstructed, latent, mask

    def _apply_random_mask(
        self,
        batch: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Zero-mask random elements from the input batch for masked training."""

        if self.mask_ratio <= 0:
            return batch, None
        keep_mask = (
            torch.rand_like(batch) >= self.mask_ratio
        ).to(dtype=batch.dtype)
        return batch * keep_mask, keep_mask

    def encode_batch(self, batch: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "encode"):
            return self.model.encode(batch)
        return self.model.encoder(batch)

    def supports_latent_decoding(self) -> bool:
        """Return whether the runtime can reconstruct directly from latent vectors."""

        if hasattr(self.model, "decode"):
            return True
        if hasattr(self.model, "autoencoder") and hasattr(self.model.autoencoder, "decode"):
            return True
        return False

    def decode_batch(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode latent vectors back into reconstructions."""

        if hasattr(self.model, "decode"):
            return self.model.decode(latent)
        if hasattr(self.model, "autoencoder") and hasattr(self.model.autoencoder, "decode"):
            return self.model.autoencoder.decode(latent)
        raise NotImplementedError(
            f"{self.MODEL_NAME} does not expose a decode(latent) path for latent-adapter strategies."
        )

    def reconstruct_from_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Alias for decode_batch used by latent-adapter strategies."""

        return self.decode_batch(latent)

    def _calibrate_threshold(self, train_data: np.ndarray) -> None:
        logger.info("Calibrating threshold at %sth percentile...", self.threshold_percentile)
        train_errors = self._predict_scores(train_data)
        self.threshold = float(np.percentile(train_errors, self.threshold_percentile))
        logger.info(
            "Auto-calibrated threshold: %.6f (min: %.6f, max: %.6f, mean: %.6f)",
            self.threshold,
            train_errors.min(),
            train_errors.max(),
            train_errors.mean(),
        )

    def _predict_scores(self, data: np.ndarray) -> np.ndarray:
        """Run inference and return anomaly scores without thresholding."""

        tensor_data = self._prepare_data(data).to(self.device)
        self.model.eval()

        with torch.no_grad():
            reconstructed, _, _ = self.forward_batch(tensor_data, apply_masking=False)

        anomaly_scores = self.compute_anomaly_scores(tensor_data, reconstructed)
        return anomaly_scores.cpu().numpy()

    def fit(
        self,
        data: np.ndarray,
        ewc_params=None,
        ewc_importances=None,
        ewc_lambda: float = 1000.0,
        ewc_mode: str = "separate",
    ) -> None:
        if ewc_params is not None and ewc_importances is not None:
            logger.info("Training with EWC (lambda=%s, mode=%s)...", ewc_lambda, ewc_mode)
            self._fit_with_ewc(data, ewc_params, ewc_importances, ewc_lambda, ewc_mode)
        else:
            logger.info("Training on %s samples for %s epochs...", len(data), self.epochs)
            if self.uses_masked_training():
                self._fit_with_masked_reconstruction(data)
            else:
                self._fit_normal(data)

        if self._auto_threshold:
            self._calibrate_threshold(data)

        logger.info("Training complete")

    def _fit_normal(self, data: np.ndarray) -> None:
        tensor_data = self._prepare_data(data)
        dataset = TensorDataset(tensor_data)
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
        )

        trainer = pl.Trainer(
            max_epochs=self.epochs,
            accelerator=trainer_accelerator(self.device),
            devices=1,
            enable_progress_bar=True,
            enable_model_summary=False,
            logger=False,
            enable_checkpointing=False,
        )
        trainer.fit(self.module, dataloader)
        self.model.to(self.device)

    def _fit_with_masked_reconstruction(self, data: np.ndarray) -> None:
        tensor_data = self._prepare_data(data)
        dataset = TensorDataset(tensor_data)
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
        )

        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for batch, in dataloader:
                batch = batch.to(self.device)
                loss, _, _, _ = self.training_batch_step(batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(dataloader)
            if (epoch + 1) % max(1, self.epochs // 5) == 0:
                logger.info("Epoch %s/%s: Loss=%.6f", epoch + 1, self.epochs, avg_loss)

        self.model.to(self.device)

    def _fit_with_ewc(
        self,
        data: np.ndarray,
        saved_params: Dict[int, Dict[str, torch.Tensor]],
        importances: Dict[int, Dict[str, torch.Tensor]],
        ewc_lambda: float,
        mode: str,
    ) -> None:
        tensor_data = self._prepare_data(data)
        dataset = TensorDataset(tensor_data)
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
        )

        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        for epoch in range(self.epochs):
            epoch_loss = 0.0
            epoch_rec_loss = 0.0
            epoch_ewc_loss = 0.0

            for batch, in dataloader:
                batch = batch.to(self.device)
                x_hat, _, mask = self.forward_batch(batch)
                rec_loss = self.compute_reconstruction_loss(batch, x_hat, mask)
                ewc_penalty = torch.tensor(0.0, device=self.device)

                if mode == "separate":
                    task_ids = saved_params.keys()
                elif mode == "online" and saved_params:
                    task_ids = [max(saved_params.keys())]
                else:
                    task_ids = []

                for task_id in task_ids:
                    for name, param in self.model.named_parameters():
                        if name in saved_params[task_id] and name in importances[task_id]:
                            saved_param = saved_params[task_id][name].to(self.device)
                            importance = importances[task_id][name].to(self.device)
                            ewc_penalty += (importance * (param - saved_param).pow(2)).sum()

                total_loss = rec_loss + (ewc_lambda / 2.0) * ewc_penalty
                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()

                epoch_loss += total_loss.item()
                epoch_rec_loss += rec_loss.item()
                epoch_ewc_loss += ewc_penalty.item()

            n_batches = len(dataloader)
            avg_loss = epoch_loss / n_batches
            avg_rec = epoch_rec_loss / n_batches
            avg_ewc = epoch_ewc_loss / n_batches
            if (epoch + 1) % max(1, self.epochs // 5) == 0:
                logger.info(
                    "Epoch %s/%s: Loss=%.6f (Rec=%.6f, EWC=%.6f)",
                    epoch + 1,
                    self.epochs,
                    avg_loss,
                    avg_rec,
                    avg_ewc,
                )

        self.model.to(self.device)

    def compute_fisher_information(self, data: np.ndarray) -> Dict[str, torch.Tensor]:
        logger.info("Computing Fisher Information on %s samples...", len(data))
        tensor_data = self._prepare_data(data)
        dataset = TensorDataset(tensor_data)
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
        )

        importances = {
            name: torch.zeros_like(param)
            for name, param in self.model.named_parameters()
        }

        self.model.eval()
        for batch, in dataloader:
            batch = batch.to(self.device)
            x_hat, _, mask = self.forward_batch(batch)
            loss = self.compute_reconstruction_loss(batch, x_hat, mask)
            self.model.zero_grad()
            loss.backward()
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    importances[name] += param.grad.data.pow(2)

        n_batches = len(dataloader)
        for name in importances:
            importances[name] /= n_batches

        self.model.train()
        logger.info("Fisher Information computed for %s parameters", len(importances))
        return importances

    def predict(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.threshold is None:
            self._prepare_data(data)
            raise RuntimeError(
                "Model threshold has not been calibrated; call fit() or "
                "_calibrate_threshold() on training/calibration data before predict()."
            )
        anomaly_scores = self._predict_scores(data)
        threshold = self.threshold
        binary_predictions = (anomaly_scores > threshold).astype(int)
        return binary_predictions, anomaly_scores

    def name(self) -> str:
        return f"CWT_{self.MODEL_NAME.upper()}_Adapter"

    def additional_info(self) -> Dict[str, Any]:
        model_info = self.model.get_model_info()
        info = {
            "model_type": self.MODEL_NAME,
            "input_height": self.input_height,
            "input_width": self.input_width,
            "latent_dim": self.latent_dim,
            "lstm_hidden": self.lstm_hidden,
            "dropout": self.dropout,
            "lr": self.lr,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "threshold": self.threshold,
            "threshold_percentile": self.threshold_percentile if self._auto_threshold else None,
            "auto_threshold": self._auto_threshold,
            "device": str(self.device),
            "total_parameters": model_info["total_parameters"],
            "trainable_parameters": model_info["trainable_parameters"],
            "model_size_mb": model_info["model_size_mb"],
        }
        for key in (
            "architecture",
            "bidirectional",
            "seq2seq",
            "ae_parameters",
            "disc_parameters",
        ):
            if key in model_info:
                info[key] = model_info[key]
        if self.mask_ratio > 0:
            info["mask_ratio"] = self.mask_ratio
        if hasattr(self, "adv_weight"):
            info["adv_weight"] = self.adv_weight
        if hasattr(self, "disc_lr"):
            info["disc_lr"] = self.disc_lr
        return info

def resolve_device(training_config: Dict[str, Any], cpu_only: bool = False) -> str:
    """Resolve runtime device from config."""

    device_setting = training_config.get("device", "auto")
    if cpu_only:
        return "cpu"
    if device_setting == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device_setting

def resolve_threshold(threshold_config: Dict[str, Any]) -> Any:
    """Resolve threshold value from config."""

    if threshold_config.get("mode", "auto") == "auto":
        return "auto"
    return threshold_config["value"]

def trainer_accelerator(device: torch.device) -> str:
    """Map a torch device to a Lightning accelerator."""

    return device.type if device.type in {"cpu", "cuda", "mps"} else "cpu"

class TemporalBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, (1, 3), padding=(0, dilation), dilation=(1, dilation)),
            nn.GELU(), nn.Conv2d(8, 1, 1))

    def forward(self, x):
        return x + self.net(x)

class BandWindowAutoencoder(nn.Module):
    def __init__(self,frequency_rows):
        super().__init__()
        if frequency_rows not in (8,32,64):raise ValueError('comparison supports8,32 or64 physical bands')
        self.frequency_rows=frequency_rows
        strides=(2,2,2,1) if frequency_rows in (8,32) else (2,2,2,2)
        kernels=(4,4,4,1) if frequency_rows in (8,32) else (4,4,4,4)
        pads=(1,1,1,0) if frequency_rows in (8,32) else (1,1,1,1)
        dilations=(1,1,2,4);enc=[];previous=1
        for channels,s,k,p,d in zip((8,16,16,8),strides,kernels,pads,dilations):
            enc.extend((nn.Conv2d(previous,channels,(k,7),stride=(s,1),padding=(p,3*d),dilation=(1,d)),nn.GELU()))
            previous=channels
        self.encoder=nn.Sequential(*enc)
        projected=4 if frequency_rows==8 else 1
        self.project=nn.Conv2d(8,projected,1)
        self.temporal=nn.Sequential(*(TemporalBlock(d) for d in (8,32,128,256,512)))
        self.expand=nn.Sequential(nn.Conv2d(projected,8,1),nn.GELU())
        dec=[];previous=8
        for channels,s,k,p,d in zip((16,16,8,1),reversed(strides),reversed(kernels),reversed(pads),reversed(dilations)):
            dec.append(nn.ConvTranspose2d(previous,channels,(k,7),stride=(s,1),padding=(p,3*d),dilation=(1,d)))
            if channels!=1:dec.append(nn.GELU())
            previous=channels
        self.decoder=nn.Sequential(*dec)

    def forward(self,x):
        if x.ndim!=4 or x.shape[1:3]!=(1,self.frequency_rows) or x.shape[-1]<1:
            raise ValueError('B×1×configured-frequency×native-time required')
        code=self.project(self.encoder(x))
        if self.frequency_rows==8:code=code.transpose(1,2)
        latent=self.temporal(code)
        expanded=latent.transpose(1,2) if self.frequency_rows==8 else latent
        return self.decoder(self.expand(expanded)),latent

    def architecture_spec(self):
        return dict(name='BandWindowAutoencoder',version=1,frequency_rows=self.frequency_rows,
            encoder_channels=[8,16,16,8],encoder_time_dilations=[1,1,2,4],
            temporal_dilations=[8,32,128,256,512],temporal_stride=1,
            latent_channels=1,latent_frequency_rows=4,receptive_field_samples=1969,
            receptive_field_radius=984,input_samples=4096,core_samples=2048,margin_samples=1024,
            sample_rate_hz=4096,parameters=sum(p.numel() for p in self.parameters()),
            frequency_strides=[2,2,2,1] if self.frequency_rows in (8,32) else [2,2,2,2],
            output_activation='linear')

class EpochHistory(pl.Callback):
    def __init__(self):self.rows=[]
    def on_train_epoch_end(self,trainer,module):
        value=trainer.callback_metrics.get('train_loss')
        self.rows.append(dict(epoch=trainer.current_epoch+1,loss=float(value) if value is not None else None,
                              optimizer_steps=trainer.global_step))

class InterferenceRuntime(NeuralModelRuntime):
    MODEL_NAME='native64_interference_ae'
    def __init__(self,**kwargs):
        self.fit_history=[]
        super().__init__(input_height=64,input_width=4096,latent_dim=4*4096,dropout=0.,threshold=1.,**kwargs)
    def build_network(self):return BandWindowAutoencoder(64)
    def _fit_normal(self,data):
        # Same fresh Trainer/Adam/MSE as NeuralModelRuntime; only progress output
        # is disabled and epoch/resource receipts are retained.
        started=time.monotonic();history=EpochHistory()
        loader=DataLoader(TensorDataset(self._prepare_data(data)),batch_size=self.batch_size,shuffle=True,num_workers=0)
        trainer=pl.Trainer(max_epochs=self.epochs,accelerator=trainer_accelerator(self.device),devices=1,
            enable_progress_bar=False,enable_model_summary=False,logger=False,enable_checkpointing=False,callbacks=[history])
        trainer.fit(self.module,loader);self.model.to(self.device)
        self.fit_history.append(dict(n=len(data),epochs=self.epochs,optimizer_steps=trainer.global_step,
            sample_visits=len(data)*self.epochs,seconds=time.monotonic()-started,epochs_history=history.rows))
        self.module._trainer=None

class BandEncoder(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.convolution=net.encoder;self.project=net.project;self.temporal=net.temporal
    def forward(self,x):
        return self.temporal(self.project(self.convolution(x))).flatten(1)

class BandDecoder(nn.Module):
    def __init__(self,net):
        super().__init__();self.expand=net.expand;self.convolution=net.decoder
    def forward(self,z):
        if z.ndim!=2 or z.shape[1]!=4*4096:raise ValueError('native 4x4096 latent required')
        return self.convolution(self.expand(z.reshape(len(z),1,4,4096)))

class VectorBandWindow(nn.Module):
    def __init__(self):
        super().__init__();net=BandWindowAutoencoder(64)
        self.encoder=BandEncoder(net);self.decoder=BandDecoder(net)
    def encode(self,x):return self.encoder(x)
    def decode(self,z):return self.decoder(z)
    def forward(self,x):
        z=self.encode(x);return self.decode(z),z

class ExpandedInterferenceRuntime(InterferenceRuntime):
    MODEL_NAME='native64_fitted_sum_vector_access'
    def build_network(self):return VectorBandWindow()
