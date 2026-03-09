from __future__ import annotations

from dataclasses import dataclass

import lightning as L
import torch
import torch.nn.functional as F

from peakbert.losses import FocalLoss, to_hot_class
from peakbert.model import MLMHead, ModelConfig, PeakEncoder


@dataclass(frozen=True)
class HotConfig:
    max_mz: float = 2500.0
    mz_bin_size: float = 0.1
    mz_pred_min: float = 0.0
    mz_pred_max: float = 2500.0
    intensity_bin_size: float = 0.05
    intensity_loss_weight: float = 0.5
    predict_intensity: bool = True
    mz_loss: str = "focal"  # focal|mse
    focal_gamma: float = 2.0


class PeakBertMLM(L.LightningModule):
    def __init__(self, model: ModelConfig, hot: HotConfig, lr: float = 1e-4, weight_decay: float = 0.0) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.encoder = PeakEncoder(model)
        self.hot = hot
        self.mz_loss = str(hot.mz_loss).lower()
        self.predict_intensity = bool(hot.predict_intensity)
        if self.mz_loss not in {"focal", "mse"}:
            raise ValueError(f"Unsupported mz_loss: {hot.mz_loss}. Expected one of: focal, mse.")

        if hot.mz_pred_max <= hot.mz_pred_min:
            raise ValueError("mz_pred_max must be > mz_pred_min")

        self.num_mz_classes = int(round((hot.mz_pred_max - hot.mz_pred_min) / hot.mz_bin_size))
        self.num_intensity_classes = int(round(1.0 / hot.intensity_bin_size))
        self.head = MLMHead(
            model.d_model,
            mz_loss=self.mz_loss,
            num_mz_classes=self.num_mz_classes,
            num_intensity_classes=self.num_intensity_classes,
            predict_intensity=self.predict_intensity,
            n_layers=int(model.mlm_head_layers),
            hidden_dim=model.mlm_head_hidden_dim,
            activation=str(model.mlm_head_activation),
            activate_last=bool(model.mlm_head_activate_last),
        )
        self.focal_loss = FocalLoss(gamma=float(hot.focal_gamma), reduction="none")

        self.lr = lr
        self.weight_decay = weight_decay

    def forward(
        self,
        spec_mask: torch.Tensor,
        precursor_mz: torch.Tensor | None = None,
        precursor_charge: torch.Tensor | None = None,
        retention_time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.encoder(
            spec_mask,
            precursor_mz=precursor_mz,
            precursor_charge=precursor_charge,
            retention_time=retention_time,
        )

    def _log_metrics(self, stage: str, loss: torch.Tensor, mz_acc: torch.Tensor, mz_mae: torch.Tensor) -> None:
        if stage == "train":
            self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True)
            self.log("train/mz_acc", mz_acc, prog_bar=False, on_step=True, on_epoch=False)
            self.log("train/mz_mae", mz_mae, prog_bar=False, on_step=True, on_epoch=False)
            return

        # Validation/test metrics should be reduced per epoch for stable monitoring/checkpointing.
        self.log(f"{stage}/loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log(f"{stage}/mz_acc", mz_acc, prog_bar=True, on_step=False, on_epoch=True)
        self.log(f"{stage}/mz_mae", mz_mae, prog_bar=True, on_step=False, on_epoch=True)

    def _step(self, batch: dict, stage: str) -> torch.Tensor:
        spec_mask = batch["spec_mask"]
        spec_real = batch["spec_real"]
        mask = batch["mask"].bool()
        precursor_mz = batch.get("precursor_mz")
        precursor_charge = batch.get("precursor_charge")
        retention_time = batch.get("retention_time_norm")

        spec_real_copy = spec_real.clone()
        mz = spec_real_copy[..., 0]
        mz[mask] = mz[mask] + 5*torch.randn_like(mz[mask])
         
        embs = self.encoder(
            spec_mask, #spec_mask | spec_real_copy, # with spec_real I give the original values without msking
            precursor_mz=precursor_mz,
            precursor_charge=precursor_charge,
            retention_time=retention_time,
        )
        peak_embs = embs[:, self.encoder.num_global_tokens :, :]
        masked_embs = peak_embs[mask]
        real = spec_real[mask]
        if real.numel() == 0:
            loss = torch.tensor(0.0, device=self.device)
            zero = torch.tensor(0.0, device=self.device)
            self._log_metrics(stage, loss, zero, zero)
            return loss

        mz_pred, intens_logits = self.head(masked_embs)
        # m/z targets are discretized only within [mz_pred_min, mz_pred_max]
        mz_target = to_hot_class(
            real[..., 0],
            min_val=float(self.hot.mz_pred_min),
            max_val=float(self.hot.mz_pred_max),
            bin_size=float(self.hot.mz_bin_size),
        )

        mz_true = real[..., 0].clamp(min=float(self.hot.mz_pred_min), max=float(self.hot.mz_pred_max))

        mz_bin_centers = float(self.hot.mz_pred_min) + torch.arange(
            self.num_mz_classes, device=real.device, dtype=real.dtype
        ) * float(self.hot.mz_bin_size)

        if self.mz_loss == "focal":
            loss_mz = self.focal_loss(mz_pred, mz_target)
            mz_pred_idx = mz_pred.argmax(dim=-1)
            mz_pred_values = mz_bin_centers[mz_pred_idx]
            acc = (mz_pred_idx == mz_target).float().mean()
        else:
            mz_pred_values = mz_pred.squeeze(-1)
            loss_mz = F.mse_loss(mz_pred_values, mz_true, reduction="none")
            mz_pred_idx = to_hot_class(
                mz_pred_values,
                min_val=float(self.hot.mz_pred_min),
                max_val=float(self.hot.mz_pred_max),
                bin_size=float(self.hot.mz_bin_size),
            )
            acc = (mz_pred_idx == mz_target).float().mean()

        if self.predict_intensity:
            if intens_logits is None:
                raise RuntimeError("Intensity prediction is enabled, but MLMHead did not return intensity logits.")
            intens_target = to_hot_class(real[..., 1], min_val=0.0, max_val=1.0, bin_size=self.hot.intensity_bin_size)
            # DreaMS-style focal objective for intensity classification is used with focal m/z mode.
            if self.mz_loss == "focal":
                loss_int = self.focal_loss(intens_logits, intens_target)
            else:
                loss_int = F.cross_entropy(intens_logits, intens_target, reduction="none")
            loss = loss_mz + self.hot.intensity_loss_weight * loss_int
        else:
            loss = loss_mz
        loss = loss.mean()

        with torch.no_grad():
            mz_mae = (mz_pred_values - mz_true).abs().mean()
        self._log_metrics(stage, loss, acc, mz_mae)
        return loss

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        self._step(batch, "val")

    def test_step(self, batch: dict, batch_idx: int) -> None:
        self._step(batch, "test")

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
