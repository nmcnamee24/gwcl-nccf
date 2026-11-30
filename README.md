# NCCF

Code and supplementary material for **Noise-Calibrated Continual Fusion for Gravitational-Wave Anomaly Detection**.

Open [the HTML supplement](index.html) in a browser for a synchronized scoring-window scan of two saved O4a test clips. No internet connection is needed.

## Package

| Folder | Contents |
| --- | --- |
| `nccf/` | Preprocessing, autoencoder, calibration, training and continual-learning strategies |
| `data/` | Frozen O4a/O4b selections, archive URLs/checksums, catalogs, quality metadata and experiment configuration |
| `results/` | Reported scalar results and small figure inputs |
| `paper/` | Supplementary appendix PDF and supporting TeX/figure assets |
| `tools/` | Table generation, figure rendering and scalar checks |
| `tests/` | Small synthetic and data-integrity checks |

Required pyCLAD primitives are consolidated in `nccf/continual.py`; their MIT license and attribution are retained in `THIRD_PARTY_NOTICES`. No separate pyCLAD installation is needed.

## Setup

Use **Linux x86_64 with Python 3.11–3.13** for the pinned CUDA 11.8 PyTorch wheel (glibc 2.28 or newer). Training and inference require an NVIDIA GPU. Direct dependencies are pinned from the evaluated environment; a fresh installation has not been validated for this distribution.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nccf.reproduce check
python -m pytest tests -q
```

Run commands from the extracted repository root. No custom `PYTHONPATH` is needed.

## Download, preprocess and train

`data/config.json` records all scenarios, seeds, hyperparameters and zero-based task indices. The 20,250 frozen clips use 32-second quality-checked parents, independent PSD estimation, FIR whitening, fitted H1/L1 alignment and complex Morlet CWTs cropped to 64 × 4096 log-power maps. Downloads are checksum-verified and processed one archive group at a time. Allow at least 20 GiB for uncompressed features, plus scratch and checkpoints.

Preparation, training and inference require scheduled Linux compute allocations; training/inference require CUDA.

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MPLBACKEND=Agg
python -m nccf.reproduce init --root runs/experiment-001
python -m nccf.reproduce prepare --root runs/experiment-001
python -m nccf.reproduce train --root runs/experiment-001 --index 0
```

Run each task index separately. NCCF requires completed `replay_only` and `rpc` tasks for its scenario/seed; task 0 alone does not supply these. Then:

```sh
python -m nccf.reproduce fuse --root runs/experiment-001 --scenario within_O4a --seed 1
```

Scenarios: `within_O4a`, `within_O4b`, `O4a_to_O4b`. Seeds: 1, 2, 3. The first-concept scaler stays fixed. Aligned NCCF uses 205-sample windows, current/history noise-tail calibration and seen-only validation thresholds; the launcher also emits noise-quantile thresholds. Component and window controls are implemented in `nccf/ablations.py` and `nccf/window_ablation.py`.

The delivered results concern retrospective, catalog-centered development cohorts. The consolidated launcher passes small checks but has not undergone a fresh end-to-end strain-to-results parity run. Raw strain and checkpoint binaries are excluded. New run outputs are kept separate from `results/`.

## Paper and figures

Read the supplied appendix at `paper/appendix.pdf`. The main manuscript is submitted separately; this supplement does not include the joint TeX build. The frozen result tables and figures can be regenerated without inference:

```bash
python tools/author_main_tables.py
python tools/author_bwt.py
python tools/author_forgetting_forward.py
python tools/render_method_figure.py
python tools/render_results_figures.py
```

These tools regenerate tables/figures from supplied evidence, without model inference. PR rendering uses the included historical vector curves. Authoring tools overwrite derived tables/figures; work in a copy if keeping the originals.
