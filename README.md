# PeakBERT

Self-supervised encoder-only transformer pretraining on proteomics MGF peak lists.

Goal:
- learn an embedding for each peak token (m/z, intensity)
- train with a BERT-style masked modeling objective
- use a DreaMS-style loss: classify masked peak m/z into bins (cross-entropy) + classify intensity into bins (cross-entropy)
- use a leave-one-species-out split strategy by MGF file

## Quickstart

From the project directory:

1) Build byte-offset indexes (one-time):

```bash
../.venv/bin/python scripts/build_index.py \
  --dataset-dir dataset \
  --out-dir artifacts/index
```

2) Run a small sanity training (CPU):

```bash
../.venv/bin/python scripts/train_mlm.py \
  --dataset-dir dataset \
  --index-dir artifacts/index \
  --test-species yeast \
  --max-train-spectra 2000 \
  --max-val-spectra 200 \
  --max-test-spectra 200 \
  --max-epochs 1
```

## Notes

- This project reads `.mgf` directly and does not load the full dataset into RAM.
- Indexing stores offsets of `BEGIN IONS` blocks so random access is possible.
- The default split is leave-one-species-out using file naming like `preproc.high.<species>.PXD*.mgf`.
- By default, masking (and therefore the pretraining loss) is restricted to peaks with $m/z$ in [100, 300] (see `configs/default.yaml`).

## DreaMS reference

This implementation is inspired by the open-source DreaMS codebase:
- https://github.com/pluskal-lab/DreaMS

Specifically:
- BERT-style 80/10/10 masking
- “hot” binning of m/z values and intensity values
- cross-entropy for m/z classes and intensity classes
