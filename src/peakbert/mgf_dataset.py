from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from peakbert.mgf_index import MGFIndex, load_index


CHARGE_RE = re.compile(r"(-?\d+)")


@dataclass(frozen=True)
class PreprocessConfig:
    max_peaks: int = 150
    min_mz: float = 50.0
    max_mz: float = 2500.0
    min_intensity: float = 0.01
    sort_by_mz: bool = True


@dataclass(frozen=True)
class MaskConfig:
    mask_frac: float = 0.20
    min_masks: int = 2
    mask_val: float = -1.0
    mask_mz: bool = True
    mask_intensity: bool = False
    bert_801010: bool = False
    mask_sampling: str = "intensity"  # intensity|uniform
    mz_mask_min: float | None = None
    mz_mask_max: float | None = None


def _parse_keyval(line: str) -> Optional[Tuple[str, str]]:
    if "=" not in line:
        return None
    k, v = line.split("=", 1)
    return k.strip().upper(), v.strip()


def _parse_peak(line: str) -> Optional[Tuple[float, float]]:
    if "=" in line:
        return None
    parts = line.split()
    if len(parts) < 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


## The following functions are the core of how we read and process spectra from MGF files.
def _read_spectrum_at(mgf_path: Path, offset: int) -> Tuple[np.ndarray, Dict[str, str]]:
    meta: Dict[str, str] = {}
    mzs: List[float] = []
    ints: List[float] = []

    with mgf_path.open("r", encoding="utf-8", errors="ignore") as fh:
        fh.seek(offset)
        line = fh.readline()
        if not line.startswith("BEGIN IONS"):
            raise ValueError("Bad offset: does not point to BEGIN IONS")

        for raw in fh:
            s = raw.strip()
            if not s:
                continue
            if s.startswith("END IONS"):
                break
            kv = _parse_keyval(s)
            if kv is not None:
                k, v = kv
                meta[k] = v
                continue
            peak = _parse_peak(s)
            if peak is None:
                continue
            mz, intensity = peak
            mzs.append(mz)
            ints.append(intensity)

    if not mzs:
        peak_list = np.zeros((0, 2), dtype=np.float32)
    else:
        peak_list = np.stack([np.asarray(mzs, dtype=np.float32), np.asarray(ints, dtype=np.float32)], axis=1)
    return peak_list, meta


def _read_meta_at(mgf_fh, offset: int) -> Dict[str, str]:
    """Read only metadata key-value pairs at a spectrum offset."""
    meta: Dict[str, str] = {}
    mgf_fh.seek(offset)
    line = mgf_fh.readline()
    if not line.startswith("BEGIN IONS"):
        raise ValueError("Bad offset: does not point to BEGIN IONS")

    for raw in mgf_fh:
        s = raw.strip()
        if not s:
            continue
        if s.startswith("END IONS"):
            break
        kv = _parse_keyval(s)
        if kv is not None:
            k, v = kv
            meta[k] = v
            continue
        # First non key=value line is peak data; remaining lines are not needed.
        break
    return meta


def _preprocess_peak_list(peak_list: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    # filter
    if peak_list.size == 0:
        return np.zeros((cfg.max_peaks, 2), dtype=np.float32)

    mz = peak_list[:, 0]
    intensity = peak_list[:, 1]

    keep = (mz >= cfg.min_mz) & (mz <= cfg.max_mz) & (intensity >= cfg.min_intensity)
    peak_list = peak_list[keep]
    if peak_list.size == 0:
        return np.zeros((cfg.max_peaks, 2), dtype=np.float32)

    # normalize intensity to relative [0,1]
    max_i = float(np.max(peak_list[:, 1]))
    if max_i > 0:
        peak_list[:, 1] = peak_list[:, 1] / max_i

    # top-k by intensity
    if peak_list.shape[0] > cfg.max_peaks:
        idx = np.argpartition(peak_list[:, 1], -cfg.max_peaks)[-cfg.max_peaks :]
        peak_list = peak_list[idx]

    # sort
    if cfg.sort_by_mz:
        peak_list = peak_list[np.argsort(peak_list[:, 0])]

    # pad
    out = np.zeros((cfg.max_peaks, 2), dtype=np.float32)
    out[: peak_list.shape[0]] = peak_list
    return out


def _parse_precursor_mz(meta: Dict[str, str]) -> float:
    raw = meta.get("PEPMASS")
    if raw is None:
        return float("nan")
    # MGF allows formats like "PEPMASS=500.2" or "PEPMASS=500.2 12345.0".
    first = raw.replace(",", " ").split()
    if not first:
        return float("nan")
    try:
        return float(first[0])
    except ValueError:
        return float("nan")


def _parse_precursor_charge(meta: Dict[str, str]) -> int:
    raw = meta.get("CHARGE")
    if raw is None:
        return 0
    match = CHARGE_RE.search(raw)
    if match is None:
        return 0
    try:
        charge = abs(int(match.group(1)))
    except ValueError:
        return 0
    return charge if charge > 0 else 0


def _parse_scan_id(meta: Dict[str, str]) -> str:
    """Extract scan group id from SCANS; defaults to TITLE or a sentinel."""
    raw = meta.get("SCANS")
    if raw is None or not raw.strip():
        raw = meta.get("TITLE", "")
    raw = raw.strip()
    if not raw:
        return "__unknown__"
    # Typical format is like "F7:350"; use prefix as the scan_id/group.
    if ":" in raw:
        raw = raw.split(":", 1)[0].strip()
    return raw if raw else "__unknown__"


def _parse_retention_time(meta: Dict[str, str]) -> float:
    raw = meta.get("RTINSECONDS")
    if raw is not None:
        try:
            return float(raw)
        except ValueError:
            pass

    raw = meta.get("RTINMINUTES")
    if raw is not None:
        try:
            return float(raw) * 60.0
        except ValueError:
            pass

    return float("nan")


def _sample_mask_indices(spec: np.ndarray, mask_cfg: MaskConfig, rng: random.Random) -> np.ndarray:
    # mask only non-padding tokens
    # 1. find non-pad tokens (intensity > 0) --> n 
    nonpad = spec[:, 1] > 0
    if mask_cfg.mz_mask_min is not None and mask_cfg.mz_mask_max is not None:
        nonpad &= (spec[:, 0] >= float(mask_cfg.mz_mask_min)) & (spec[:, 0] <= float(mask_cfg.mz_mask_max))
    n = int(nonpad.sum())
    if n == 0:
        return np.zeros((spec.shape[0],), dtype=bool)

    # 2. Masking
    n_masks = max(mask_cfg.min_masks, int(round(n * mask_cfg.mask_frac)))
    n_masks = min(n_masks, n)

    idx = np.where(nonpad)[0]
    # masking wrt intensity (DreaMS-style) 
    if mask_cfg.mask_sampling == "intensity":
        weights = spec[idx, 1].astype(np.float64)
        wsum = float(weights.sum())
        if wsum > 0:
            probs = weights / wsum
        else:
            probs = None
        chosen = rng.choices(list(idx), weights=list(probs) if probs is not None else None, k=n_masks)
        chosen = np.unique(chosen)
        # ensure exact count if duplicates happened
        if chosen.size < n_masks:
            remaining = np.setdiff1d(idx, chosen)
            extra = rng.sample(list(remaining), k=n_masks - chosen.size)
            chosen = np.concatenate([chosen, np.asarray(extra, dtype=int)])
    else:
        chosen = np.asarray(rng.sample(list(idx), k=n_masks), dtype=int)

    mask = np.zeros((spec.shape[0],), dtype=bool)
    mask[chosen] = True
    return mask


def apply_bert_masking(spec: np.ndarray, mask: np.ndarray, mask_cfg: MaskConfig, rng: random.Random, max_mz: float) -> np.ndarray:
    """Apply channel-selective masking on (max_peaks, 2) spectrum."""
    spec_mask = spec.copy()

    if mask_cfg.mask_mz:
        spec_mask[mask, 0] = mask_cfg.mask_val
    if mask_cfg.mask_intensity:
        spec_mask[mask, 1] = mask_cfg.mask_val

    # Legacy 80/10/10 masking path (kept for reference, currently disabled):
    # if mask_cfg.bert_801010:
    #     masked_idx = np.where(mask)[0]
    #     for i in masked_idx:
    #         p = rng.random()
    #         if p < 0.8:
    #             if mask_cfg.mask_mz:
    #                 spec_mask[i, 0] = mask_cfg.mask_val
    #             if mask_cfg.mask_intensity:
    #                 spec_mask[i, 1] = mask_cfg.mask_val
    #         elif p < 0.9:
    #             if mask_cfg.mask_mz:
    #                 spec_mask[i, 0] = rng.random() * max_mz
    #             if mask_cfg.mask_intensity:
    #                 spec_mask[i, 1] = rng.random()
    #         else:
    #             pass

    return spec_mask


class IndexedMGFDataset(Dataset):
    """Random-access dataset over one or more MGF files using byte-offset indexes."""

    def __init__(
        self,
        index_paths: List[Path],
        preprocess: PreprocessConfig,
        mask: MaskConfig,
        dataset_dir: Path | None = None,
        seed: int = 42,
        max_spectra: Optional[int] = None,
        normalize_rt_by_scan_id: bool = False,
    ) -> None:
        self.preprocess = preprocess
        self.mask_cfg = mask
        self.seed = seed
        self.rng = random.Random(seed)
        self.normalize_rt_by_scan_id = bool(normalize_rt_by_scan_id)

        self.indexes: List[MGFIndex] = []
        unresolved: List[Path] = []
        for p in index_paths:
            idx = load_index(p)
            if idx.mgf_path.exists():
                self.indexes.append(idx)
                continue

            remapped = dataset_dir / idx.mgf_path.name if dataset_dir is not None else None
            if remapped is not None and remapped.exists():
                self.indexes.append(MGFIndex(mgf_path=remapped, offsets=idx.offsets))
                continue

            unresolved.append(idx.mgf_path)
            self.indexes.append(idx)

        if unresolved:
            missing_preview = ", ".join(str(x) for x in unresolved[:3])
            suffix = "" if len(unresolved) <= 3 else f" (and {len(unresolved) - 3} more)"
            raise FileNotFoundError(
                "Some indexed MGF files do not exist. "
                f"Examples: {missing_preview}{suffix}. "
                "Rebuild indexes with scripts/build_index.py for this dataset location."
            )

        self.refs: List[Tuple[int, int]] = []  # (index_i, spectrum_i)
        for i, idx in enumerate(self.indexes):
            for j in range(len(idx.offsets)):
                self.refs.append((i, j))

        if max_spectra is not None and len(self.refs) > max_spectra:
            self.rng.shuffle(self.refs)
            self.refs = self.refs[:max_spectra]

        self.rt_minmax_by_scan_id: Dict[Tuple[int, str], Tuple[float, float]] = {}
        if self.normalize_rt_by_scan_id:
            self.rt_minmax_by_scan_id = self._build_rt_minmax_by_scan_id()

    def __len__(self) -> int:
        return len(self.refs)

    def _build_rt_minmax_by_scan_id(self) -> Dict[Tuple[int, str], Tuple[float, float]]:
        rt_minmax: Dict[Tuple[int, str], Tuple[float, float]] = {}

        for index_i, idx in enumerate(self.indexes):
            with idx.mgf_path.open("r", encoding="utf-8", errors="ignore") as fh:
                for offset in idx.offsets:
                    meta = _read_meta_at(fh, offset)
                    rt_seconds = _parse_retention_time(meta)
                    if not np.isfinite(rt_seconds):
                        continue

                    scan_id = _parse_scan_id(meta)
                    for key in ((index_i, scan_id), (index_i, "__all__")):
                        prev = rt_minmax.get(key)
                        if prev is None:
                            rt_minmax[key] = (rt_seconds, rt_seconds)
                            continue
                        rt_minmax[key] = (min(prev[0], rt_seconds), max(prev[1], rt_seconds))

        return rt_minmax

    def _normalize_retention_time(self, index_i: int, scan_id: str, rt_seconds: float) -> float:
        if not np.isfinite(rt_seconds):
            return float("nan")
        if not self.normalize_rt_by_scan_id:
            return rt_seconds

        stats = self.rt_minmax_by_scan_id.get((index_i, scan_id))
        if stats is None:
            stats = self.rt_minmax_by_scan_id.get((index_i, "__all__"))
        if stats is None:
            return float("nan")

        rt_min, rt_max = stats
        if rt_max <= rt_min:
            return 0.0
        rt_norm = (rt_seconds - rt_min) / (rt_max - rt_min)
        return float(np.clip(rt_norm, 0.0, 1.0))

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor | str]:
        index_i, spectrum_i = self.refs[item]
        idx = self.indexes[index_i]
        offset = idx.offsets[spectrum_i]
        peak_list, meta = _read_spectrum_at(idx.mgf_path, offset)
        spec_real = _preprocess_peak_list(peak_list, self.preprocess)
        precursor_mz = _parse_precursor_mz(meta)
        precursor_charge = _parse_precursor_charge(meta)
        scan_id = _parse_scan_id(meta)
        retention_time = _parse_retention_time(meta)
        retention_time_norm = self._normalize_retention_time(index_i, scan_id, retention_time)

        # deterministic-ish masking per spectrum using a stable seed derived from item
        rng = random.Random(self.seed * 1000003 + item)
        mask = _sample_mask_indices(spec_real, self.mask_cfg, rng)
        spec_mask = apply_bert_masking(spec_real, mask, self.mask_cfg, rng, max_mz=self.preprocess.max_mz)

        return {
            "spec_mask": torch.from_numpy(spec_mask).float(),
            "spec_real": torch.from_numpy(spec_real).float(),
            "mask": torch.from_numpy(mask),
            "precursor_mz": torch.tensor(precursor_mz, dtype=torch.float32),
            "precursor_charge": torch.tensor(precursor_charge, dtype=torch.long),
            "retention_time": torch.tensor(retention_time, dtype=torch.float32),
            "retention_time_norm": torch.tensor(retention_time_norm, dtype=torch.float32),
            "global_meta_json": json.dumps(meta, sort_keys=True),
        }
