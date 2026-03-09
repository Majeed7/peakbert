from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import lightning as L
from torch.utils.data import DataLoader, Subset

from peakbert.mgf_dataset import IndexedMGFDataset, MaskConfig, PreprocessConfig
from peakbert.split import leave_one_species_out


@dataclass(frozen=True)
class DataConfig:
    dataset_dir: Path
    index_dir: Path
    test_species: str
    batch_size: int = 32
    num_workers: int = 4
    seed: int = 42
    max_train_spectra: Optional[int] = None
    val_fraction: Optional[float] = None
    max_val_spectra: Optional[int] = None
    max_test_spectra: Optional[int] = None
    normalize_rt_by_scan_id: bool = False


class MGFDataModule(L.LightningDataModule):
    def __init__(self, data: DataConfig, preproc: PreprocessConfig, mask: MaskConfig) -> None:
        super().__init__()
        self.data_cfg = data
        self.preproc = preproc
        self.mask_cfg = mask

        self.train_ds = None
        self.val_ds = None
        self.test_ds = None

    def setup(self, stage: str | None = None) -> None:
        print("dataset_dir =", self.data_cfg.dataset_dir)
        print("dataset_dir exists =", Path(self.data_cfg.dataset_dir).exists())
        print("mgf count =", len(list(Path(self.data_cfg.dataset_dir).glob("*.mgf"))))

        mgf_files = sorted(self.data_cfg.dataset_dir.glob("*.mgf"))
        splits = leave_one_species_out(mgf_files, test_species=self.data_cfg.test_species)

        def idx_path(mgf: Path) -> Path:
            return self.data_cfg.index_dir / (mgf.name + ".index.json")

        train_indexes = [idx_path(p) for p in splits.train]
        test_indexes = [idx_path(p) for p in splits.test]

        base_train_ds = IndexedMGFDataset(
            train_indexes,
            preprocess=self.preproc,
            mask=self.mask_cfg,
            dataset_dir=self.data_cfg.dataset_dir,
            seed=self.data_cfg.seed,
            max_spectra=None,
            normalize_rt_by_scan_id=self.data_cfg.normalize_rt_by_scan_id,
        )
        ## To test get_item without training loop, use a subset of the data
        # a_training_sample = base_train_ds[100]

        all_train_idx = list(range(len(base_train_ds)))
        rng = random.Random(self.data_cfg.seed)
        rng.shuffle(all_train_idx)

        pool_n = len(all_train_idx)
        if self.data_cfg.max_train_spectra is not None:
            pool_n = min(pool_n, int(self.data_cfg.max_train_spectra))
        pool_idx = all_train_idx[:pool_n]

        if self.data_cfg.val_fraction is not None:
            val_fraction = float(self.data_cfg.val_fraction)
            if not (0.0 <= val_fraction < 1.0):
                raise ValueError(f"val_fraction must be in [0, 1). Got {val_fraction}")
            val_n = int(round(len(pool_idx) * val_fraction))
        elif self.data_cfg.max_val_spectra is not None:
            val_n = min(len(pool_idx), int(self.data_cfg.max_val_spectra))
        else:
            val_n = 0

        if val_n >= len(pool_idx) and len(pool_idx) > 0:
            val_n = len(pool_idx) - 1

        val_idx = pool_idx[:val_n]
        train_idx = pool_idx[val_n:]

        self.train_ds = Subset(base_train_ds, train_idx)
        self.val_ds = Subset(base_train_ds, val_idx) if val_idx else None

        self.test_ds = IndexedMGFDataset(
            test_indexes,
            preprocess=self.preproc,
            mask=self.mask_cfg,
            dataset_dir=self.data_cfg.dataset_dir,
            seed=self.data_cfg.seed + 2,
            max_spectra=self.data_cfg.max_test_spectra,
            normalize_rt_by_scan_id=self.data_cfg.normalize_rt_by_scan_id,
        )

    def train_dataloader(self) -> DataLoader:
        assert self.train_ds is not None
        return DataLoader(
            self.train_ds,
            batch_size=self.data_cfg.batch_size,
            shuffle=True,
            num_workers=self.data_cfg.num_workers,
            pin_memory=False,
        )

    def val_dataloader(self) -> DataLoader:
        if self.val_ds is None:
            return DataLoader([], batch_size=self.data_cfg.batch_size)
        return DataLoader(
            self.val_ds,
            batch_size=self.data_cfg.batch_size,
            shuffle=False,
            num_workers=self.data_cfg.num_workers,
            pin_memory=False,
        )

    def test_dataloader(self) -> DataLoader:
        assert self.test_ds is not None
        return DataLoader(
            self.test_ds,
            batch_size=self.data_cfg.batch_size,
            shuffle=False,
            num_workers=self.data_cfg.num_workers,
            pin_memory=False,
        )
