# Pose-Only Trajectory-Extent Calibration Across Ground Robots

Official implementation, split manifests, diagnostic scripts, and LaTeX report sources for:

> **Pose-Only Trajectory-Extent Calibration Across Ground Robots**  
> Tan Loc Nguyen, Ngoc Ton Nguyen, and Khanh Trinh Nguyen (HCMUT, VNU-HCM)  
> Repository: `https://github.com/Unlockne/pose-only-trajectory-calibration`

This codebase implements **Robot-Anchor Factorization (RAF)** and all baseline, counterfactual, and calibration-stability analyses across the five ground platforms in the **Language-Conditioned Visual Navigation (LCVN)** benchmark (`TartanDrive`, `SCAND`, `GoStanford`, `RECON`, `SACSoN`).

---

## 1. Repository Layout

```text
.
├── README.md
├── LICENSE                         # MIT License for project code
├── requirements.txt                # Python package dependencies
├── configs/
│   └── splits/
│       ├── protocol.json           # Deterministic 5-fold protocol specification
│       ├── manifest_sha256.txt     # SHA-256 checksums for split manifests
│       └── manifests/              # Exact trajectory-level source/support/test splits
├── src/rcmg/
│   ├── config.py                   # Protocol constants (arms, seeds, bins, metrics)
│   ├── anchors.py                  # Pose-only median anchor & step-size metadata anchor
│   ├── data/                       # LCVN loader, arc-length factorization, folds, support
│   ├── model/                      # Shared DINOv2-base + DistilBERT predictor (RCMGNet)
│   ├── evaluation/                 # Symmetric E_log, LCVN official scorer, cluster bootstrap
│   ├── training/                   # Multi-arm trainer, evaluator, counterfactual scorer
│   └── reproduction/               # End-to-end stage runner, manifest loader, doctor, smoke
├── scripts/
│   └── reproduce_all.py            # CLI entry point for all pipeline stages
├── tests/                          # Pure-NumPy unit and synthetic end-to-end tests
└── paper/
    ├── main.pdf                    # Compiled Springer LNCS report
    ├── main.tex                    # Root LaTeX source
    ├── sections/                   # Abstract, Sections 1-8, Credits, Appendices A-D
    ├── figures/                    # Paper figures and Python/TikZ generators
    ├── tables/                     # Table generator (make_tables.py) and .tex tables
    ├── results/                    # Archived primary & diagnostic JSON results + RGB frames
    └── scripts/
        └── run_diagnostics.py      # CPU diagnostic checks (mechanism, sensitivity, skewness)
```

---

## 2. Environment Setup

| Component | Tested Version | Notes |
|---|---|---|
| OS | Ubuntu 22.04 (WSL2) / Windows 11 | GPU runs executed on Ubuntu 22.04 WSL2 |
| Python | 3.10–3.13 | Pure-NumPy tests & figure scripts work without CUDA |
| PyTorch | `2.5.1+cu124` (CUDA 12.1) | Imported lazily only for feature caching & training/eval |
| `transformers` | `4.46.3` | Uses `facebook/dinov2-base` and `distilbert-base-uncased` |
| GPU (for full retraining) | 1× NVIDIA RTX 3090 (24 GB VRAM) | Median `18.14` min/run (`14.85` GPU-h across 45 runs) |
| LaTeX (for PDF build) | pdfLaTeX + BibTeX (TeX Live / MiKTeX) | Official Springer LNCS (`paper/llncs.cls`) |

Install the Python environment:

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## 3. Quick Verification Without GPU or Dataset

All core mathematical modules (pose factorization, anchor estimation, support sampling, locked decoding, symmetric $E_{\log}$, LCVN official score wrapper, and cluster bootstrap) and report artifacts can be verified immediately on CPU:

```bash
# 1. Run all unit & synthetic pipeline tests
PYTHONPATH=src python -m unittest discover -s tests -v

# 2. Run the synthetic end-to-end smoke pipeline
PYTHONPATH=src python scripts/reproduce_all.py --stage smoke --out runs_smoke

# 3. Regenerate all paper tables and data figures from archived JSON results
python paper/tables/make_tables.py
python paper/figures/make_fig1_scale.py
python paper/figures/make_fig3_metrics.py
python paper/figures/make_fig4_counterfactual.py
python paper/figures/make_fig5_qualitative.py
python paper/figures/make_fig6_support_stability.py

# 4. Recompile the Springer LNCS report PDF
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

---

## 4. Dataset Access and Checkpoints

### 4.1 Dataset Access (LCVN Benchmark)
This repository does **not** redistribute the LCVN dataset; users must obtain `train` (`86,439` episodes / `28,813` trajectories) and `val_unseen` (`4,500` episodes / `1,500` TartanDrive trajectories) from the official LCVN / RoboWorld 2026 Track 1 release under its academic licence and unpack them as:

```text
data/lcvn/
├── train/<episode_id>/traj_data.pkl
├── val_unseen/<episode_id>/traj_data.pkl
└── val_seen/<episode_id>/traj_data.pkl      # unused by this study
```

Verify environment and dataset prerequisites before running training:

```bash
PYTHONPATH=src python scripts/reproduce_all.py --stage doctor --data data/lcvn --out runs
```

### 4.2 Checkpoint Access and Deterministic Retraining
Each trained run produces a `261.0 MiB` (`273.7 MB`) checkpoint (`45` runs total = `3 arms × 5 targets × 3 seeds`, ~`11.7 GiB` overall), exceeding Git repository and course-archive limits. Therefore, binary model weights are omitted from the archive. All `45` runs can be deterministically reproduced from `configs/splits/` on a single `24 GB` GPU (`14.85` GPU-hours total across all `45` runs; `18.14` min median per run):

```bash
# Step 1: Build manifest, geometric targets, and frozen DINOv2-base token cache
PYTHONPATH=src python scripts/reproduce_all.py --stage manifest --data data/lcvn --out runs --workers 16
PYTHONPATH=src python scripts/reproduce_all.py --stage targets  --data data/lcvn --out runs --workers 16
PYTHONPATH=src python scripts/reproduce_all.py --stage cache    --data data/lcvn --out runs

# Step 2: Train and evaluate all 45 runs using the deterministic split manifests
PYTHONPATH=src python scripts/reproduce_all.py --stage train    --data data/lcvn --out runs --protocol-root configs/splits
PYTHONPATH=src python scripts/reproduce_all.py --stage evaluate --data data/lcvn --out runs --protocol-root configs/splits

# Step 3: Run offline counterfactual & diagnostic analyses on saved predictions
RCMG_RUNS_DIR=runs RCMG_PROTO_DIR=configs/splits RCMG_LCVN_DIR=data/lcvn \
    python paper/scripts/run_diagnostics.py > diagnostic_results.json
```

For academic grading or research evaluation, all `45` trained model checkpoints (`checkpoints/<target>/<arm>/seed_<seed>/final_epoch_12.pt` + `config.json`, `12.32 GB`), provenance manifests (`manifests/`), and per-episode prediction archives (`predictions/*.npz`, `203.5 MB`) are hosted on a **manually gated Hugging Face Hub repository**:

- **Hugging Face Weights & Predictions:** `https://huggingface.co/unlockishere/pose-only-trajectory-calibration` (requires submitting the access request form for manual approval, respecting the LCVN dataset licence)

Once your access request is approved and you authenticate with `huggingface-cli login` (or `hf auth login`):

```bash
# Download lightweight prediction archives only (203.5 MB) to run offline diagnostics:
huggingface-cli download unlockishere/pose-only-trajectory-calibration \
  --include "predictions/*" --local-dir runs/experiment

# Or download all 45 checkpoints, manifests, and predictions (~12.5 GB):
huggingface-cli download unlockishere/pose-only-trajectory-calibration --local-dir runs/experiment
```

---

## 5. Summary of Reported Results

Across all five target platforms (`61,731` evaluated episodes/seed, `L >= 0.10 m`):

| Method (target cal.) | Macro-5 $E_{\log}$ ($\downarrow$) | Pooled $E_{\log}$ ($\downarrow$) | Macro-5 Score ($\uparrow$) |
|---|---:|---:|---:|
| `none` (0%) | `1.030` | `0.957` | `26.3` |
| `Post-hoc` (5%) | `0.712` | `0.731` | `--` |
| `metadata@5%` (5%) | `0.674` | `0.706` | `--` |
| `metadata` (25%) | `0.670` | `0.701` | `37.0` |
| `RAF` (5%) | `0.627` | `0.670` | `36.0` |
| **`Anchor-only`** (5%, $\hat{\delta}:=0$) | **`0.546`** | **`0.587`** | `--` |

---

## 6. Attribution of Reused Resources

- **LCVN Benchmark & Official Scorer (`src/rcmg/evaluation/official.py`):** Adapted from the LCVN / RoboWorld 2026 Track 1 evaluation specification (Dong et al., 2026; `https://roboworld2026.github.io/track1`), retained unmodified in scoring logic for exact benchmark fidelity.
- **Pretrained Encoders:** Uses frozen `facebook/dinov2-base` (Oquab et al., 2024) and fine-tuned `distilbert-base-uncased` (Sanh et al., 2019) via HuggingFace `transformers`.
- **Document Template (`paper/llncs.cls`, `paper/splncs04.bst`):** Official Springer Lecture Notes in Computer Science (LNCS) LaTeX class and bibliography style.
- **Original Contribution Code:** Data factorization (`src/rcmg/data/`), pose-only & metadata anchor interfaces (`src/rcmg/anchors.py`), factorized model & training pipeline (`src/rcmg/model/`, `src/rcmg/training/`), cluster bootstrap & pipeline driver (`src/rcmg/evaluation/`, `src/rcmg/reproduction/`), CPU diagnostics (`paper/scripts/run_diagnostics.py`), and figure/table generators (`paper/figures/`, `paper/tables/`) are original project code licensed under the MIT License (`LICENSE`).
