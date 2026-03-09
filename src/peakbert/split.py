from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

SPECIES_RE = re.compile(r"preproc\.high\.(.*?)\.PXD\d+\.mgf$")


def infer_species(mgf_path: Path) -> str:
    m = SPECIES_RE.search(mgf_path.name)
    if m:
        return m.group(1)
    if "sample" in mgf_path.name:
        return "mouse_sample_subset"
    return "unknown"


@dataclass(frozen=True)
class SplitFiles:
    train: List[Path]
    val: List[Path]
    test: List[Path]


def leave_one_species_out(mgf_files: Iterable[Path], test_species: str) -> SplitFiles:
    """Leave-one-species-out split by MGF file.

    Species-specific evaluation is done by training on all species except one,
    and testing on the held-out species.

    We implement this by splitting with file name-derived species.
    """
    test_species = test_species.strip().lower()
    train: List[Path] = []
    test: List[Path] = []

    for f in mgf_files:
        sp = infer_species(f).lower()
        if sp == test_species:
            test.append(f)
        else:
            train.append(f)

    if not test:
        available = sorted({infer_species(f) for f in mgf_files})
        raise ValueError(f"No files matched test_species={test_species!r}. Available: {available}")

    # Validation is sampled from train at spectrum-level (not file-level) in the datamodule.
    return SplitFiles(train=train, val=[], test=test)
