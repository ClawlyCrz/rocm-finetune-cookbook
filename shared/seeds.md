# Recipe seed strategy

Every recipe pins a seed (default `42`) to make per-run results reproducible.

But seeds alone aren't enough. We also pin:

- Base model commit hash (in `config.yaml`)
- Dataset revision + SHA256 checksum (in `data/prep.py`)
- Python package versions (in `requirements.txt`)
- ROCm version (documented in recipe `README.md`)

For the same seed and the same pinned versions, runs should produce loss curves that match to within 0.5%.

## What we don't pin

- GPU thermal state — different ambient temps mean different throttle behavior, so wall-clock times can vary 5-10% between runs even with everything else fixed.
- HBM bandwidth on shared cloud instances — measured tok/sec can drift if you're sharing a host with other tenants.

These are noted in `BENCHMARKS.md` rather than fought against.
