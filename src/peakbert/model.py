from __future__ import annotations

from dataclasses import dataclass

import math
import torch
from torch import nn


# Model components: encoder and MLM head default values if not given from default.yaml config file.
#  See lightning_module.py for the full model definition.
@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 256
    d_meta: int = 32
    n_heads: int = 8
    n_layers: int = 6
    dropout: float = 0.1
    max_mz: float = 2500.0

    # DreaMS-style Fourier features on normalized m/z.
    use_fourier: bool = False
    fourier_num_freqs: int = 32

    # Global metadata conditioning controls.
    use_global_tokens: bool = True
    use_precursor_mz_token: bool = True
    use_precursor_charge_token: bool = True
    use_retention_time_token: bool = False
    max_precursor_charge: int = 10

    # MLM prediction head.
    mlm_head_layers: int = 3
    mlm_head_hidden_dim: int | None = None
    mlm_head_activation: str = "gelu"
    mlm_head_activate_last: bool = False



class FourierFeatures(nn.Module):
    """
    DreaMS-style "mass-tolerant Fourier features".

    Given m/z values m (in Da), returns:
        [sin(2π b_1 m), cos(2π b_1 m), ..., sin(2π b_K m), cos(2π b_K m)]

    Frequencies b cover:
      - coarse integer-scale structure up to mz_max via b = 1/n
      - fine tolerance-scale structure down to mz_min via b = 1/(t * mz_min),
        where t = 1..round(1/mz_min)

    See DreaMS description of mass-tolerant Fourier features. :contentReference[oaicite:0]{index=0}
    """

    def __init__(
        self,
        num_freqs: int,
        mz_max: float = 2500.0,
        mz_min: float = 0.025,
        high_to_low_ratio: float = 5.0,
    ) -> None:
        super().__init__()

        if num_freqs <= 0:
            raise ValueError("num_freqs must be positive.")
        if mz_max <= 1:
            raise ValueError("mz_max must be > 1 (Da).")
        if not (0.0 < mz_min < 1.0):
            raise ValueError("mz_min must be in (0, 1) Da for DreaMS-style construction.")

        self.num_freqs = int(num_freqs)
        self.mz_max = float(mz_max)
        self.mz_min = float(mz_min)
        self.high_to_low_ratio = float(high_to_low_ratio)

        # Split K into low/high frequency banks (DreaMS example ~5:1 high:low)
        k_low = max(1, int(round(self.num_freqs / (1.0 + self.high_to_low_ratio))))
        k_high = self.num_freqs - k_low

        # --- Low frequencies (coarse / integer-scale): b = 1/n, n=1..mz_max ---
        n_low_all = torch.arange(1, int(math.floor(self.mz_max)) + 1, dtype=torch.float32)
        if n_low_all.numel() >= k_low:
            n_low = n_low_all[:k_low]   # 1..k_low  -> 1, 1/2, ..., 1/k_low
        else:
            n_low = n_low_all
            k_low = int(n_low.numel())
            k_high = self.num_freqs - k_low

        freqs_low = 1.0 / n_low  # (k_low,)

        # --- High frequencies (fine / tolerance-scale): b = 1/(t*mz_min), t=1..k_span ---
        k_span = max(1, int(round(1.0 / self.mz_min)))  # ensures k_span*mz_min ≈ 1
        t_all = torch.arange(1, k_span + 1, dtype=torch.float32)

        if k_high > 0:
            if t_all.numel() >= k_high:
                t = t_all[:k_high]
            else:
                # pad by repeating last (only if you ask for huge num_freqs)
                pad = t_all[-1].repeat(k_high - t_all.numel())
                t = torch.cat([t_all, pad], dim=0)

            freqs_high = 1.0 / (t * self.mz_min)  # (k_high,)
        else:
            freqs_high = t_all.new_empty((0,))

        freqs = torch.cat([freqs_low, freqs_high], dim=0)

        # Ensure exactly K frequencies
        if freqs.numel() > self.num_freqs:
            freqs = freqs[: self.num_freqs]
        elif freqs.numel() < self.num_freqs:
            freqs = torch.cat([freqs, freqs[-1].repeat(self.num_freqs - freqs.numel())], dim=0)

        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N) tensor of m/z values in Da (NOT normalized)

        Returns:
            (B, N, 2K) sin/cos Fourier features.
        """
        # compute angles in float32 for stability; cast back to original dtype if you want
        x_f = x.to(torch.float32).unsqueeze(-1)  # (B,N,1)
        angles = 2.0 * math.pi * x_f * self.freqs  # (B,N,K)
        out = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (B,N,2K)
        return out


class PeakEncoder(nn.Module):
    """
    Encoder-only transformer producing per-peak embeddings.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Project normalized (m/z, intensity) to token embeddings.
        self.ff_peak = nn.Sequential(
            nn.Linear(2, cfg.d_model),
            nn.GELU(),
            nn.LayerNorm(cfg.d_model),
        )

        self.use_fourier = bool(cfg.use_fourier)
        if self.use_fourier:
            self.fourier = FourierFeatures(cfg.fourier_num_freqs)
            self.ff_fourier = nn.Sequential(
                nn.Linear(2 * cfg.fourier_num_freqs, cfg.d_model),
                nn.GELU(),
                nn.LayerNorm(cfg.d_model),
            )
            self.merge = nn.Sequential(
                nn.Linear(2 * cfg.d_model, cfg.d_model),
                nn.LayerNorm(cfg.d_model),
            )
        else:
            self.fourier = None
            self.ff_fourier = None
            self.merge = None

        # Keep config flags for backward compatibility; metadata is now fused per peak instead of prepended as tokens.
        self.use_global_tokens = bool(cfg.use_global_tokens)
        self.use_precursor_mz_token = bool(cfg.use_precursor_mz_token)
        self.use_precursor_charge_token = bool(cfg.use_precursor_charge_token)
        self.use_retention_time_token = bool(cfg.use_retention_time_token)

        self.meta_mlp = nn.Sequential(
            nn.Linear(3, cfg.d_meta),
            nn.GELU(),
            nn.LayerNorm(cfg.d_meta),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_meta, cfg.d_meta),
            nn.GELU(),
            nn.LayerNorm(cfg.d_meta),
            nn.Dropout(cfg.dropout),
        )
        self.mix_meta = nn.Sequential(
            nn.Linear(cfg.d_model + cfg.d_meta, cfg.d_model),
            nn.GELU(),
            nn.LayerNorm(cfg.d_model),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.LayerNorm(cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

        # Retained for compatibility with callers that slice away prepended global tokens.
        self.num_global_tokens = 0

        # Learnable mask token embedding (BERT-style).
        self.mask_token = nn.Parameter(torch.zeros(cfg.d_model))
        nn.init.normal_(self.mask_token, mean=0.0, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_model * 4,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg.n_layers)

    def _build_metadata_embedding(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        precursor_mz: torch.Tensor | None = None,
        precursor_charge: torch.Tensor | None = None,
        retention_time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if precursor_mz is None:
            mz = torch.zeros((batch_size,), device=device, dtype=dtype)
        else:
            mz = precursor_mz.to(device=device, dtype=dtype).reshape(batch_size)
        mz = torch.where(torch.isfinite(mz), mz, torch.zeros_like(mz))
        mz = mz.clamp(min=0.0, max=float(self.cfg.max_mz))
        mz = mz / max(float(self.cfg.max_mz), 1.0)
        if not self.use_global_tokens or not self.use_precursor_mz_token:
            mz = torch.zeros_like(mz)

        if precursor_charge is None:
            charge = torch.zeros((batch_size,), device=device, dtype=dtype)
        else:
            charge = precursor_charge.to(device=device, dtype=dtype).reshape(batch_size)
            
        charge = torch.where(torch.isfinite(charge), charge, torch.zeros_like(charge))
        charge = charge.clamp(min=0.0, max=float(self.cfg.max_precursor_charge))
        charge = charge / max(float(self.cfg.max_precursor_charge), 1.0)
        if not self.use_global_tokens or not self.use_precursor_charge_token:
            charge = torch.zeros_like(charge)

        if retention_time is None:
            rt = torch.zeros((batch_size,), device=device, dtype=dtype)
        else:
            rt = retention_time.to(device=device, dtype=dtype).reshape(batch_size)
        rt = torch.where(torch.isfinite(rt), rt, torch.zeros_like(rt))
        rt = rt.clamp(min=0.0, max=1.0)
        if not self.use_global_tokens or not self.use_retention_time_token:
            rt = torch.zeros_like(rt)

        meta_in = torch.stack([rt, mz, charge], dim=-1)
        return self.meta_mlp(meta_in)

    def forward(
        self,
        spec: torch.Tensor,
        precursor_mz: torch.Tensor | None = None,
        precursor_charge: torch.Tensor | None = None,
        retention_time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # spec: (B, N, 2)
        # padding where intensity==0
        pad_mask = spec[..., 1] == 0
        # masked tokens are encoded with negative sentinel values
        is_mask = (spec[..., 0] < 0) | (spec[..., 1] < 0)

        # Keep negative sentinel values so masked m/z values remain visible to Fourier features.
        mz = spec[..., 0].clamp(max=float(self.cfg.max_mz))
        mz_n = mz
        inten = spec[..., 1].clamp(max=1.0)
        peak_in = torch.stack([mz_n, inten], dim=-1)

        x = self.ff_peak(peak_in)
        if self.use_fourier:
            f = self.fourier(mz_n)
            f = self.ff_fourier(f)
            x = self.merge(torch.cat([x, f], dim=-1))

        # Legacy learned [MASK] token path (kept for reference, currently disabled):
        # x = torch.where(is_mask.unsqueeze(-1), self.mask_token.view(1, 1, -1), x)

        meta_emb = self._build_metadata_embedding(
            batch_size=spec.shape[0],
            device=spec.device,
            dtype=x.dtype,
            precursor_mz=precursor_mz,
            precursor_charge=precursor_charge,
            retention_time=retention_time,
        )
        meta_expanded = meta_emb.unsqueeze(1).expand(-1, x.shape[1], -1)
        x = self.mix_meta(torch.cat([x, meta_expanded], dim=-1))

        # Run contextual encoding while preventing attention to padded peak slots.
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        return x  # (B,N,d_model)


class MLMHead(nn.Module):
    def __init__(
        self,
        d_model: int,
        mz_loss: str,
        num_mz_classes: int,
        num_intensity_classes: int,
        predict_intensity: bool = True,
        n_layers: int = 3,
        hidden_dim: int | None = None,
        activation: str = "gelu",
        activate_last: bool = False,
    ) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")

        if hidden_dim is not None and hidden_dim < 1:
            raise ValueError("hidden_dim must be >= 1 when provided")

        self.n_layers = int(n_layers)
        self.hidden_dim = int(hidden_dim) if hidden_dim is not None else d_model
        self.activation_name = str(activation).lower()
        self.activate_last = bool(activate_last)
        self.mz_loss = str(mz_loss).lower()
        if self.mz_loss not in {"focal", "mse"}:
            raise ValueError(f"Unsupported mz_loss: {mz_loss}. Expected one of: focal, mse.")

        if num_mz_classes < 1:
            raise ValueError("num_mz_classes must be >= 1")
        self.predict_intensity = bool(predict_intensity)
        mz_out_dim = int(num_mz_classes) if self.mz_loss == "focal" else 1

        self.mz = self._build_branch(d_model, mz_out_dim)
        self.intensity = self._build_branch(d_model, num_intensity_classes) if self.predict_intensity else None

    def _activation(self) -> nn.Module:
        if self.activation_name == "gelu":
            return nn.GELU()
        if self.activation_name == "relu":
            return nn.ReLU()
        if self.activation_name == "silu":
            return nn.SiLU()
        if self.activation_name == "tanh":
            return nn.Tanh()
        raise ValueError(f"Unsupported MLMHead activation: {self.activation_name}")

    def _build_branch(self, in_dim: int, out_dim: int) -> nn.Sequential:
        layers: list[nn.Module] = []
        curr_dim = in_dim
        for _ in range(self.n_layers - 1):
            layers.append(nn.Linear(curr_dim, self.hidden_dim, bias=False))
            layers.append(self._activation())
            curr_dim = self.hidden_dim

        layers.append(nn.Linear(curr_dim, out_dim, bias=False))
        if self.activate_last:
            layers.append(self._activation())
        return nn.Sequential(*layers)

    def forward(self, embs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        mz_out = self.mz(embs)
        intensity_out = self.intensity(embs) if self.intensity is not None else None
        return mz_out, intensity_out
