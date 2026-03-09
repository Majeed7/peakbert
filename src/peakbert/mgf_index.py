from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

BEGIN = b"BEGIN IONS"


@dataclass(frozen=True)
class MGFIndex:
    mgf_path: Path
    offsets: List[int]

    def to_json(self) -> Dict:
        return {"mgf_path": str(self.mgf_path), "offsets": self.offsets}

    @staticmethod
    def from_json(obj: Dict) -> "MGFIndex":
        return MGFIndex(mgf_path=Path(obj["mgf_path"]), offsets=list(obj["offsets"]))


def build_mgf_index(mgf_path: Path) -> MGFIndex:
    offsets: List[int] = []
    with mgf_path.open("rb") as fh:
        while True:
            pos = fh.tell()
            line = fh.readline()
            if not line:
                break
            if line.startswith(BEGIN):
                offsets.append(pos)
    return MGFIndex(mgf_path=mgf_path, offsets=offsets)


def save_index(index: MGFIndex, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(index.to_json()))


def load_index(path: Path) -> MGFIndex:
    return MGFIndex.from_json(json.loads(path.read_text()))
