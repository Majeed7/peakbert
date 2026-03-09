#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

import torch
import yaml

PROJECT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from peakbert.datamodule import DataConfig, MGFDataModule
from peakbert.lightning_module import HotConfig, PeakBertMLM
from peakbert.mgf_dataset import MaskConfig, PreprocessConfig
from peakbert.model import ModelConfig


INFER_CFG_KEYS = {
    "max_peaks",
    "min_mz",
    "max_mz",
    "min_intensity",
    "sort_by_mz",
    "mask_frac",
    "min_masks",
    "mask_val",
    "mask_mz",
    "mask_intensity",
    "bert_801010",
    "mask_sampling",
    "mz_mask_min",
    "mz_mask_max",
    "test_species",
    "batch_size",
    "num_workers",
    "d_model",
    "n_heads",
    "n_layers",
    "dropout",
    "use_fourier",
    "fourier_num_freqs",
    "use_global_tokens",
    "use_precursor_mz_token",
    "use_precursor_charge_token",
    "use_retention_time_token",
    "max_precursor_charge",
    "mlm_head_layers",
    "mlm_head_hidden_dim",
    "mlm_head_activation",
    "mlm_head_activate_last",
    "normalize_rt_by_scan_id",
    "mz_bin_size",
    "mz_pred_min",
    "mz_pred_max",
    "intensity_bin_size",
    "intensity_loss_weight",
    "predict_intensity",
    "mz_loss",
    "focal_gamma",
    "lr",
    "weight_decay",
}


def _load_yaml_map(path: Path) -> dict:
    data = yaml.safe_load(path.read_text())
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}, got {type(data).__name__}")
    return data


def _strip_python_object_tags(raw: str) -> str:
    # Lightning hparams.yaml may include !!python/object tags for dataclasses.
    return re.sub(r"!!python/object:[^\s]+", "", raw)


def _load_flat_hparams(hparams_path: Path) -> dict:
    raw = _strip_python_object_tags(hparams_path.read_text())
    loaded = yaml.safe_load(raw) or {}
    if not isinstance(loaded, dict):
        return {}

    flat: dict = {}
    for k, v in loaded.items():
        if isinstance(v, dict):
            if k in {"model", "hot"}:
                flat.update(v)
            continue
        flat[k] = v
    return flat


def _find_hparams_for_checkpoint(ckpt_path: Path) -> Path | None:
    run_dir = ckpt_path.parent.parent
    logs_dir = run_dir / "lightning_logs"
    if not logs_dir.exists():
        return None

    versions = []
    for version_dir in logs_dir.glob("version_*"):
        if not version_dir.is_dir():
            continue
        match = re.fullmatch(r"version_(\d+)", version_dir.name)
        if match is None:
            continue
        versions.append((int(match.group(1)), version_dir))

    for _, version_dir in sorted(versions, reverse=True):
        hp = version_dir / "hparams.yaml"
        if hp.exists():
            return hp
    return None


def _load_inference_config(ckpt_path: Path, hparams_override: Path | None) -> dict:
    default_cfg_path = PROJECT_DIR / "configs" / "default.yaml"
    cfg = _load_yaml_map(default_cfg_path)

    hparams_path = hparams_override if hparams_override is not None else _find_hparams_for_checkpoint(ckpt_path)
    if hparams_path is None:
        print(f"No run hparams.yaml found for checkpoint; using defaults from {default_cfg_path}.")
        return cfg
    if not hparams_path.exists():
        print(f"hparams.yaml not found at {hparams_path}; using defaults from {default_cfg_path}.")
        return cfg

    hparams_flat = _load_flat_hparams(hparams_path)
    missing_in_hparams = sorted(INFER_CFG_KEYS - set(hparams_flat.keys()))
    cfg.update(hparams_flat)

    print(f"Merged run hyperparameters from {hparams_path}.")
    if missing_in_hparams:
        print(
            "hparams.yaml is missing inference keys; using default.yaml for: "
            + ", ".join(missing_in_hparams)
        )
    return cfg


def load_checkpoint_to_module(module: PeakBertMLM, ckpt_path: Path) -> None:
    import pickle

    try:
        ckpt = torch.load(str(ckpt_path), map_location="cpu")
    except pickle.UnpicklingError as e:
        # PyTorch >=2.6 may restrict globals when loading weights-only; try allowlisting
        try:
            from peakbert.model import ModelConfig
            from peakbert.lightning_module import HotConfig, PeakBertMLM

            with torch.serialization.safe_globals([ModelConfig, HotConfig, PeakBertMLM]):
                ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        except Exception:
            # Last resort: try loading with weights_only=False (risky if checkpoint untrusted)
            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    new_sd = {}
    for k, v in sd.items():
        nk = re.sub(r'^(module\.|model\.)', "", k)
        new_sd[nk] = v
    module.load_state_dict(new_sd, strict=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=Path("/scratch/moham079/peakbert/artifacts/runs/train_mlm_1582/checkpoints/epoch=29-step=1193910.ckpt"))
    ap.add_argument("--hparams", type=Path, default=None, help="Optional explicit hparams.yaml path to merge over default config")
    ap.add_argument("--dataset-dir", type=Path, default=Path("/scratch/moham079/casanovo_data"))
    ap.add_argument("--index-dir", type=Path, default=Path("/scratch/moham079/peakbert/artifacts/index"))
    ap.add_argument("--n-samples", type=int, default=5)
    ap.add_argument("--use-test", action="store_true", help="Use test dataset instead of train pool")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = _load_inference_config(args.checkpoint, args.hparams)

    preproc = PreprocessConfig(
        max_peaks=int(cfg["max_peaks"]),
        min_mz=float(cfg["min_mz"]),
        max_mz=float(cfg["max_mz"]),
        min_intensity=float(cfg["min_intensity"]),
        sort_by_mz=bool(cfg.get("sort_by_mz", True)),
    )
    mask = MaskConfig(
        mask_frac=float(cfg["mask_frac"]),
        min_masks=int(cfg["min_masks"]),
        mask_val=float(cfg["mask_val"]),
        mask_mz=bool(cfg.get("mask_mz", True)),
        mask_intensity=bool(cfg.get("mask_intensity", False)),
        bert_801010=bool(cfg.get("bert_801010", False)),
        mask_sampling=str(cfg.get("mask_sampling", "intensity")),
        mz_mask_min=float(cfg["mz_mask_min"]) if cfg.get("mz_mask_min") is not None else None,
        mz_mask_max=float(cfg["mz_mask_max"]) if cfg.get("mz_mask_max") is not None else None,
    )

    data_cfg = DataConfig(
        dataset_dir=args.dataset_dir,
        index_dir=args.index_dir,
        test_species=str(cfg.get("test_species", "yeast")),
        batch_size=int(cfg["batch_size"]),
        num_workers=int(cfg.get("num_workers", 4)),
        seed=int(args.seed),
        max_train_spectra=None,
        val_fraction=None,
        max_val_spectra=None,
        max_test_spectra=None,
        normalize_rt_by_scan_id=bool(cfg.get("normalize_rt_by_scan_id", False)),
    )

    dm = MGFDataModule(data_cfg, preproc=preproc, mask=mask)
    dm.setup()

    ds = dm.test_ds if args.use_test else dm.train_ds
    if ds is None:
        print("Selected dataset is empty. Try --use-test or check indexes/dataset-dir.")
        return

    model_cfg = ModelConfig(
        d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]),
        dropout=float(cfg["dropout"]),
        max_mz=float(cfg["max_mz"]),
        use_fourier=bool(cfg.get("use_fourier", False)),
        fourier_num_freqs=int(cfg.get("fourier_num_freqs", 32)),
        use_global_tokens=bool(cfg.get("use_global_tokens", True)),
        use_precursor_mz_token=bool(cfg.get("use_precursor_mz_token", True)),
        use_precursor_charge_token=bool(cfg.get("use_precursor_charge_token", True)),
        use_retention_time_token=bool(cfg.get("use_retention_time_token", False)),
        max_precursor_charge=int(cfg.get("max_precursor_charge", 10)),
        mlm_head_layers=int(cfg.get("mlm_head_layers", 3)),
        mlm_head_hidden_dim=(
            int(cfg["mlm_head_hidden_dim"]) if cfg.get("mlm_head_hidden_dim") is not None else None
        ),
        mlm_head_activation=str(cfg.get("mlm_head_activation", "gelu")),
        mlm_head_activate_last=bool(cfg.get("mlm_head_activate_last", False)),
    )
    hot_cfg = HotConfig(
        max_mz=float(cfg["max_mz"]),
        mz_bin_size=float(cfg["mz_bin_size"]),
        mz_pred_min=float(cfg.get("mz_pred_min", 0.0)),
        mz_pred_max=float(cfg.get("mz_pred_max", float(cfg["max_mz"]))),
        intensity_bin_size=float(cfg["intensity_bin_size"]),
        intensity_loss_weight=float(cfg.get("intensity_loss_weight", 0.5)),
        predict_intensity=bool(cfg.get("predict_intensity", True)),
        mz_loss=str(cfg.get("mz_loss", "focal")),
        focal_gamma=float(cfg.get("focal_gamma", 2.0)),
    )

    module = PeakBertMLM(model=model_cfg, hot=hot_cfg, lr=float(cfg.get("lr", 1e-4)), weight_decay=float(cfg.get("weight_decay", 0.0)))

    if not args.checkpoint.exists():
        print("Checkpoint not found:", args.checkpoint)
        return

    load_checkpoint_to_module(module, args.checkpoint)
    module.eval()

    # pick samples
    import random

    rng = random.Random(args.seed)
    n = min(len(ds), int(args.n_samples))
    picks = rng.sample(range(len(ds)), k=n)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module.to(device)

    for i in picks:
        item = ds[i]
        spec_mask = item["spec_mask"].unsqueeze(0).to(device)
        mask = item["mask"].unsqueeze(0).to(device)
        precursor_mz = item.get("precursor_mz")
        precursor_charge = item.get("precursor_charge")
        retention_time = item.get("retention_time_norm")
        if precursor_mz is not None:
            precursor_mz = precursor_mz.unsqueeze(0).to(device)
        if precursor_charge is not None:
            precursor_charge = precursor_charge.unsqueeze(0).to(device)
        if retention_time is not None:
            retention_time = retention_time.unsqueeze(0).to(device)

        real_mz = item['spec_real'][item['mask']][:,0]
        real_intensity = item['spec_real'][item['mask']][:,1]
        print("real mz:", real_mz)
        print("real intensity:", real_intensity)

        with torch.no_grad():
            embs = module.encoder(
                spec_mask,
                precursor_mz=precursor_mz,
                precursor_charge=precursor_charge,
                retention_time=retention_time,
            )
            peak_embs = embs[:, module.encoder.num_global_tokens :, :]
            masked_positions = mask.bool()
            masked_embs = peak_embs[masked_positions]
            if masked_embs.numel() == 0:
                print(f"sample {i}: no masked tokens")
                continue
            mz_pred, int_logits = module.head(masked_embs)

            if str(hot_cfg.mz_loss).lower() == "focal":
                mz_pred_idx = mz_pred.argmax(dim=-1).cpu().numpy()
                # convert to physical values (bin center)
                mz_vals = (hot_cfg.mz_pred_min + mz_pred_idx * hot_cfg.mz_bin_size)
            else:
                mz_vals = mz_pred.squeeze(-1).cpu().numpy()
                mz_pred_idx = ((mz_vals - hot_cfg.mz_pred_min) / hot_cfg.mz_bin_size).astype(int)
                mz_pred_idx = mz_pred_idx.clip(min=0, max=module.num_mz_classes - 1)
            if bool(hot_cfg.predict_intensity):
                if int_logits is None:
                    raise RuntimeError("predict_intensity=True, but MLMHead returned no intensity logits.")
                int_pred_idx = int_logits.argmax(dim=-1).cpu().numpy()
                int_vals = (int_pred_idx * hot_cfg.intensity_bin_size)
            else:
                int_pred_idx = None
                int_vals = None

            

        print(f"Sample {i}: masked_count={masked_embs.shape[0]}")
        if int_vals is None:
            for j, mi in enumerate(mz_vals):
                print(f"  mask#{j}: mz_bin_idx={mz_pred_idx[j]} mz≈{mi:.3f}")
        else:
            for j, (mi, ii) in enumerate(zip(mz_vals, int_vals)):
                print(f"  mask#{j}: mz_bin_idx={mz_pred_idx[j]} mz≈{mi:.3f} intensity_bin_idx={int_pred_idx[j]} intensity≈{ii:.3f}")


if __name__ == "__main__":
    main()
