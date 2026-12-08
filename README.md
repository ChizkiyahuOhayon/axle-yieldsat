# AXLE

Acquisition-anchored label noise for robust dense crop-yield regression, with a reference implementation on the [YieldSAT](https://yieldsat.github.io/) benchmark.

**Trust the Instrument: Acquisition-Anchored Label Noise for Robust Dense Yield Regression**<br>
Zhao Liu

[YieldSAT benchmark](https://yieldsat.github.io/) · [Method](docs/METHOD.md) · [Data layout](docs/DATA.md)

## Overview

High-resolution crop-yield maps come from combine-harvester yield monitors, which are moving physical instruments. Each per-pixel label is a noisy observation. Its reliability varies by an order of magnitude (a pixel backed by 27 harvester passes vs. one interpolated from a single point), and its error is striped along the harvester's travel direction. YieldSAT ships the metadata that records this reliability: per-pixel support count, within-pixel std and field quality grade. Its benchmark trains every model with an equal-weight loss, and is then reported to lose 22 pp R² under leave-one-year-out and to collapse cross-country.

AXLE makes that shipped reliability drive both the objective and the evaluation.

- **M1, anchored heteroscedastic loss** (implemented in this release). The instrument metadata supplies the aleatoric variance of the training loss instead of the model inferring it, so it transfers under distribution shift by construction.
- **M2, swath-correlated loss** (module and tests; wiring is on the roadmap). It models the along-track correlation of harvester noise, so the loss de-stripes the label field.
- **Reliability-stratified evaluation.** It reports the R² gap between the pooled set and trustworthy pixels, so a gain under shift is not confounded with label reliability.

[`docs/METHOD.md`](docs/METHOD.md) has the maths. [`docs/DATA.md`](docs/DATA.md) has the dataset layout and the exact, verified reliability join.

## Install

```bash
git clone https://github.com/ChizkiyahuOhayon/axle-yieldsat.git && cd axle-yieldsat
python -m venv .venv && source .venv/bin/activate     # Python 3.10–3.12
pip install -e .            # add ".[log]" for Weights & Biases, ".[dev]" for tests
```

Python 3.10–3.12 is required, because a `hydra-core` argparse issue affects 3.13+. On a GPU server, install the matching CUDA build of PyTorch first (see [pytorch.org](https://pytorch.org)). A conda env is provided in `environment.yml`.

## Quick start without the dataset (≈1 min)

Run the full pipeline (data, model, AXLE loss, evaluation) end to end on a tiny synthetic cache, with no 23 GB download:

```bash
make demo          # builds a synthetic cache, trains Transformer + AXLE
# or explicitly:
python scripts/make_synthetic_cache.py --out data/cache/Synthetic
python -m axle.train data=synthetic model=transformer loss=axle protocol=cv10 \
    protocol.n_splits=3 train.epochs=8
```

Pixel and field R² should climb, and PICP@90 should be calibrated (~0.9). The demo runs the same code path as the real data, and CI runs it too.

```bash
make test          # unit tests + the end-to-end smoke test
```

## Data

Build the training cache once, straight from `Both.zip`, with no manual unzipping. `prepare.py` extracts each country's NetCDF on the fly, joins the AXLE reliability signals (printing a target-exact integrity check), writes the cache, and deletes the large intermediate NetCDF:

```bash
# from Both.zip (reads inner zips without full extraction):
python scripts/prepare.py --both /path/Both.zip --country Germany --out data/cache

# OR from an already-extracted release dir holding Preprocessed/ and Raw/
# (e.g. where YieldSAT.tar.gz was unpacked) -- same data, different packaging:
python scripts/prepare.py --data-root /path/yieldsat --country Germany --out data/cache

# drop --country to build all four countries at once.
```

This writes `data/cache/<Country>/` with `sample.npy` (memmap), `meta.parquet` (targets + reliability), `norm.json` and `bands.json`. The default input is the 12 Sentinel-2 bands (change it with `--bands`). The intermediate NetCDF is large (Germany 7 GB … Argentina 63 GB). Pass `--nc-dir /fast/local/disk` to extract off the NAS, or `--keep-nc` to keep it. Point `--both` at the original `Both.zip` and nothing needs unzipping by hand.

## Usage

### Train

One command per (data, model, loss, protocol). Hydra composes the config:

```bash
# AXLE-M1 on Germany, LSTM backbone, leave-one-year-out, single crop:
python -m axle.train data=germany model=lstm loss=axle protocol=loyo crop=wheat

# the full ablation on one protocol:
python -m axle.train -m loss=mse,invvar,hetero,axle data=germany model=lstm protocol=loro
```

- Models: `lstm`, `tempcnn`, `transformer`. AXLE is backbone-agnostic.
- Losses: `mse` (equal-weight baseline), `invvar` (naive inverse-variance), `hetero` (learned, unanchored), `axle` (M1, anchored, ours), `axle_spatial` (M2, anchored + swath-correlated, ours).
- Protocols: `cv10` (in-distribution), `loyo` and `loro` (the shift settings).
- Deep ensemble: add `ensemble.members=5`. With `loss=mse` this is the benchmark's strongest baseline. With `loss=axle` it is a reliability-aware deep ensemble. Variance is decomposed into epistemic (member spread) and aleatoric (predicted).

```bash
# Deep Ensemble baseline vs reliability-aware DE, under shift:
python -m axle.train -m +experiment=deep_ensemble
```

### Train with M2

AXLE-M2 (`loss=axle_spatial`) also models the correlation of harvester error along the machine's travel direction, so it trains on field patches rather than a bag of pixels. Estimate the per-field direction once per cache, then train as usual:

```bash
python scripts/estimate_directions.py data/cache/Germany     # writes directions.parquet
python -m axle.train data=germany model=transformer loss=axle_spatial protocol=loyo crop=wheat
python -m axle.train -m +experiment=axle_spatial             # mse vs M1 vs M2, both protocols
```

Patch geometry is `patch.tile` (block side, default 16 px) and `patch.min_pixels`. Batches are counted in patches (`train.patch_batch_size`). Without `directions.parquet`, M2 still runs, isotropically. See `docs/METHOD.md`.

### Collect results

Each run writes `predictions.parquet` and `metrics.json` (pixel/field RMSE·R², calibration NLL·PICP@90, and the reliability-stratified gap), reported as mean ± std across folds. Add `wandb.enabled=true` to log.

Results go to `cfg.output_dir`, by default a self-describing `outputs/<data>-<model>-<loss>-<protocol>-<crop>-s<seed>-<timestamp>/`. That is not `hydra.sweep.dir`, which holds only Hydra's own logs, so collect results from `outputs/`:

```bash
python scripts/collect_results.py outputs/ --metric field_r2 --out results
```

### Reproduce the benchmark tables

```bash
bash scripts/run_all.sh /path/Both.zip /path/Preprocessed   # builds caches + full grid
```

### Tests

```bash
pytest -q          # objectives, AXLE grade-scale, and the M2 mechanism claim
```

## Repository layout

```
configs/            Hydra configs (data / model / loss / protocol / experiment)
src/axle/
  data/             prepare (NetCDF→cache), dataset, splits, reliability join,
                    patches + direction (M2)
  models/           backbones (lstm/tempcnn/transformer) + heads
  losses/           mse · invvar · hetero · axle (M1) · spatial/axle_spatial (M2)
  eval/             metrics (accuracy, calibration, reliability-stratified)
  trainer.py        one-fold training loop
  train.py          Hydra entry: run a protocol end-to-end
  data/synthetic.py synthetic cache generator (clone-and-run demo / CI)
scripts/            prepare.py, estimate_directions.py, make_synthetic_cache.py,
                    extract_reliability_table.py, collect_results.py, run_all.sh
tests/              unit + config-composition + end-to-end smoke tests
docs/               METHOD.md, DATA.md, ROADMAP.md
.github/workflows/  CI (tests + a real CLI run on Python 3.10–3.12)
```

## Troubleshooting

- `make test` fails with `pytest: No such file or directory`. Install the dev extras with `pip install -e ".[dev]"` (or `make install`).
- `CUDA initialization: driver is too old`, or training runs on CPU. Your NVIDIA driver's CUDA version is older than the default torch build. Install a matching build, for example for a CUDA 12.2 driver: `pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu121` (cu121 runs on 12.2 drivers; use `cu118` for older). Check with `python -c "import torch; print(torch.cuda.is_available())"`.
- `sample.npy not found` when training. Run `scripts/prepare.py --both ... --out data/cache` first. `data=germany` reads `data/cache/Germany`.
- `prepare.py --root` prints `merge_*.nc not found`. You pointed it at a tree of inner zips (`Preprocessed/<C>/<C>.zip`). Use the `--both /path/Both.zip` mode instead, which handles the zips for you.
- `hydra` argparse error on Python 3.13+. Use Python 3.10–3.12 (`environment.yml` pins 3.11).
- DataLoader worker crash on macOS. Pass `num_workers=0` (spawn quirk). Linux servers are fine with the default.
- `pin_memory` warning on Apple MPS. Harmless.
- The first run is slow to build the cache. `prepare.py` is a one-time step per country, and training then reads the memmap directly.

## Citation

```bibtex
@misc{liu2026axle,
  title  = {Trust the Instrument: Acquisition-Anchored Label Noise for Robust Dense Yield Regression},
  author = {Liu, Zhao},
  year   = {2026}
}
```

Built on the YieldSAT benchmark (Miranda et al., 2026).

## License

MIT licensed. See [`LICENSE`](LICENSE).
