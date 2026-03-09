#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import lightning as L
import yaml
from lightning.pytorch.callbacks import ModelCheckpoint

PROJECT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from peakbert.datamodule import DataConfig, MGFDataModule
from peakbert.lightning_module import HotConfig, PeakBertMLM
from peakbert.mgf_dataset import MaskConfig, PreprocessConfig
from peakbert.model import ModelConfig


def main() -> None:
    test_flag = False
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, default=Path("/scratch/moham079/casanovo_data"))
    ap.add_argument("--index-dir", type=Path, default=Path("/scratch/moham079/peakbert/artifacts/index"))
    ap.add_argument("--test-species", type=str, default="yeast")
    ap.add_argument("--output-dir", type=Path, default=Path("/scratch/moham079/peakbert/artifacts/runs"))
    ap.add_argument("--run-name", type=str, default="train_mlm")
    # Save all epoch checkpoints by default (-1 in Lightning means "keep all").
    ap.add_argument("--save-top-k", type=int, default=3)
    ap.add_argument("--save-last", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--resume-from", type=Path, default=None)

    ### test
    if test_flag:
        ap.add_argument("--config", type=Path, default=PROJECT_DIR / "configs" / "default_test.yaml")
        ap.add_argument("--max-train-spectra", type=int, default=256)
        ap.add_argument("--val-fraction", type=float, default=0.1)
        ap.add_argument("--max-val-spectra", type=int, default=None)
        ap.add_argument("--max-test-spectra", type=int, default=64)
    
    ## Main training confinguration 
    else:
        ap.add_argument("--config", type=Path, default=PROJECT_DIR / "configs" / "default.yaml")
        ap.add_argument("--max-train-spectra", type=int, default=None)
        ap.add_argument("--val-fraction", type=float, default=None)
        ap.add_argument("--max-val-spectra", type=int, default=None)
        ap.add_argument("--max-test-spectra", type=int, default=None)


    ap.add_argument("--max-epochs", type=int, default=5)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())

    if args.max_epochs is not None:
        cfg["max_epochs"] = args.max_epochs

    def resolve_limit(cli_value: int | None, cfg_key: str) -> int | None:
        if cli_value is not None:
            return cli_value
        if cfg_key in cfg and cfg[cfg_key] is not None:
            return int(cfg[cfg_key])
        return None

    def resolve_fraction(cli_value: float | None, cfg_key: str) -> float | None:
        if cli_value is not None:
            return float(cli_value)
        if cfg_key in cfg and cfg[cfg_key] is not None:
            return float(cfg[cfg_key])
        return None

    L.seed_everything(int(cfg.get("seed", 42)), workers=True)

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
        test_species=args.test_species,
        batch_size=int(cfg["batch_size"]),
        num_workers=int(cfg.get("num_workers", 4)),
        seed=int(cfg.get("seed", 42)),
        max_train_spectra=resolve_limit(args.max_train_spectra, "max_train_spectra"),
        val_fraction=resolve_fraction(args.val_fraction, "val_fraction"),
        max_val_spectra=resolve_limit(args.max_val_spectra, "max_val_spectra"),
        max_test_spectra=resolve_limit(args.max_test_spectra, "max_test_spectra"),
        normalize_rt_by_scan_id=bool(cfg.get("normalize_rt_by_scan_id", False)),
    )

    dm = MGFDataModule(data_cfg, preproc=preproc, mask=mask)

    model_cfg = ModelConfig(
        d_model=int(cfg["d_model"]),
        d_meta=int(cfg.get("d_meta", 32)),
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

    module = PeakBertMLM(model=model_cfg, hot=hot_cfg, lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))

    run_dir = args.output_dir / args.run_name
    checkpoint_cb = ModelCheckpoint(
        dirpath=run_dir / "checkpoints",
        filename="epoch={epoch:02d}-step={step}",
        monitor="val/mz_acc",
        mode="max",
        save_top_k=args.save_top_k,
        save_last=args.save_last,
        auto_insert_metric_name=False,
    )

    trainer = L.Trainer(
        max_epochs=int(cfg["max_epochs"]),
        log_every_n_steps=int(cfg.get("log_every_n_steps", 1000)),
        accelerator="auto",
        devices=1,
        default_root_dir=run_dir,
        callbacks=[checkpoint_cb],
    )

    trainer.fit(module, datamodule=dm, ckpt_path=args.resume_from)
    trainer.test(module, datamodule=dm)


if __name__ == "__main__":
    main()
