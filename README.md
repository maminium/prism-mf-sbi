# prism-mf-sbi

**Low-fidelity simulator selection for multi-fidelity inference of epithelial vertex models**

The repository implements **PRISM** (Paired Ranking Index for Simulator Matching) to rank candidate low-fidelity (LF) Chaste vertex simulators before neural training, together with high-fidelity (HF) baselines and **multi-fidelity simulation-based inference (MF-SBI)**. Processed tables and posteriors under `data/` (see [`data/README.md`](data/README.md)) let **Figs 2–7** be regenerated without rerunning large-scale jobs; Figs 1 and 8 are static artwork.

| Model | Experiment id | Chaste project |
| --- | --- | --- |
| Proliferating vertex | `proliferating_vertex` | `chaste/proliferating_vertex` |
| Non-proliferating vertex | `nonproliferating_vertex` | `chaste/nonproliferating_vertex` |

**Code:** https://github.com/maminium/prism-mf-sbi

## Requirements

- Python **3.12+** (tested 3.12)
- Dependencies are declared in `pyproject.toml`; tested with [sbi](https://github.com/mackelab/sbi) **0.23.3**.
- **Optional:** a local [Chaste](https://chaste.github.io/) build for new forward simulations and inference runs (not needed to reproduce figures)

## Reproduce figures

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
./reproduce_figures.sh
```

Outputs: `figures/fig1.png`–`fig8.png` (+ PDF for Figs 2–7), plus TIFF and EPS under `figures/TIFF/` and `figures/EPS/`. The script uses `.venv/bin/python` if present, else `$PYTHON` / `python3`. A full run takes about 15 minutes on a laptop.

- **Figs 1 and 8** are static artwork copied from `figures/static/`. `--rebuild-fig8` re-plots Fig 8 panels (a)–(b) from data and composites them with the schematic `figures/e.png`.
- **Figs 2–7** are re-plotted from `data/`.

## Repository layout

```text
chaste/              Chaste user projects (not a full Chaste install)
configs/             Experiment and method YAML (paper simulation budgets)
data/                Processed inputs for Figs 2–7
figures/             Manuscript figures (PNG / TIFF / EPS)
prism_vertex/        Python package: simulators, PRISM, inference
scripts/
  figures/           plot_fig1 … plot_fig8, plot_all
  inference/         run_method, compute_metrics
  lf_selection/      PRISM runners
  verify_pipeline.py End-to-end checks (Chaste required for sim steps)
  verify_metrics_vs_posteriors.py  Recompute the metric tables from the posteriors
tests/               unittest suite (no Chaste needed)
```

## Inference (optional)

After building the Chaste test executables (see below), point the environment at your binaries and run a method:

```bash
export PRISM_VERTEX_CHASTE_EXE=~/chaste/build/projects/ProliferatingVertex/test/TestPaperCommandLineSpeedSimulation
export PRISM_VERTEX_CHASTE_CWD=~/chaste
export PRISM_VERTEX_TESTOUTPUT_ROOT=~/chaste/build/testoutput

python -m scripts.inference.run_method \
  --experiment proliferating_vertex \
  --method mf_sbi \
  --obs_id 0 --seed 0 \
  --budget_hf 500 --budget_lf 10000 \
  --num_posterior_samples 2000
```

**Methods:** `hf_snpe`, `hf_npe`, `hf_smc_abc`, `mf_sbi`

**Observations.** `--obs_id 0` is the primary observation: for the proliferating model this is `data/proliferating_vertex/observations/s_obs.npy` at θ* = (0.12, 0.04). The calibration observations `observations/obs_XX/` are selected with `--calibration_obs` together with `PRISM_VERTEX_RUN_GROUP` (e.g. `calibration`), which keeps their outputs in a separate directory.

**Method settings** are in `configs/methods/*.yaml`. Run `python -m scripts.inference.run_method --help` for all command-line options.

**Paper budgets:** HF baselines use `N_HF = 1000`; MF-SBI uses `N_HF = 500` with LF budgets `{500, 1000, 5000, 10000}`. HF training labels are means over `K = 10` independent runs; LF `K_2` / `K_5` configurations average 2 or 5 replicates.

For the non-proliferating model, set `PRISM_VERTEX_NONPROLIF_CHASTE_EXE` to your built `TestYanVertexCommandLine`.

## Chaste setup

This repo is **not** a Chaste installation. Install Chaste separately, then link these projects:

```bash
./setup_chaste_project.sh ~/chaste
cd ~/chaste/build && cmake -DCMAKE_BUILD_TYPE=Release ~/chaste
make -j project_ProliferatingVertex TestPaperCommandLineSpeedSimulation
make -j project_NonproliferatingVertex TestYanVertexCommandLine
```

Model-specific build notes and literature references: `chaste/proliferating_vertex/README.md`, `chaste/nonproliferating_vertex/README.md`.

## Data

Files under `data/` are **processed derivatives** (summary statistics, metrics, posterior samples, calibration SBC/TARP tables). [`data/README.md`](data/README.md) defines every metric column. Original segmented tissue images from Yan et al. (2024) are not redistributed here.

## Verify installation

```bash
python scripts/verify_pipeline.py
```

Runs import checks, optional Chaste forward simulations (when executables are configured), method smoke tests, and Figs 1–8.

Checks that need no Chaste:

```bash
python -m unittest discover -s tests -t .          # ~1 min
python -m scripts.verify_metrics_vs_posteriors     # every table row vs its posterior
PRISM_VERTEX_TEST_FIGURES=1 python -m unittest tests.test_data_and_figures   # + full figure rebuild
```

## Citation and license

If you use this software, please cite the accompanying manuscript (metadata in [`CITATION.cff`](CITATION.cff)).

Released under the **BSD 3-Clause License** — see [`LICENSE`](LICENSE).
