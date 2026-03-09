#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from peakbert.mgf_index import build_mgf_index, save_index


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    mgfs = sorted(args.dataset_dir.glob("*.mgf"))
    if not mgfs:
        raise SystemExit(f"No .mgf files found in {args.dataset_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for mgf in mgfs:
        out_path = args.out_dir / (mgf.name + ".index.json")
        if out_path.exists():
            print(f"[skip] {mgf.name} -> {out_path}")
            continue
        print(f"[index] {mgf.name}")
        idx = build_mgf_index(mgf)
        save_index(idx, out_path)
        print(f"  spectra: {len(idx.offsets)}")


if __name__ == "__main__":
    main()
