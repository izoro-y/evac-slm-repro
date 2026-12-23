# Evac-SLM: Household Evacuation and Social Signaling Simulation

Data and code accompanying the manuscript *"Small-language-model simulations show social signals alter hurricane evacuation rates without shifting departure peaks"*.

## Repository Structure

- `src/` — Core Python modules:
  - `preprocess_env.py`: Evacuation orders (HEvOD), six-hour NHC wind speed probability forecasts, and directional traffic net outflow (FDOT/TMAS).
  - `preprocess_surveys.py`: Regularized logistic departure rules for the Hurricane Ian panel survey and Hurricane Irma household survey.
  - `preprocess_game.py`: Five-second interval reconstruction, topology preservation, and empirical response rules for the iterated evacuation game.
  - `regional_hazard.py`: Six-hour regional departure models estimated on 542 training households across 18 non-study Florida counties, plus paired 10,000-household initialization.
  - `teacher_priors.py`: Offline `Llama-3.1-Minitaur-8B` scenario scoring and 0.95/0.05 empirical-teacher probability pooling.
  - `synthetic_data.py`: Observable 155-dimensional input encoding and synthetic sequence generation (`train`, `valid`, `test`).
  - `model.py`: `EvacSLM` causal Transformer architecture (6 layers, 6 heads, hidden dimension 384, 10.71M parameters) and blockwise KV-cached `Policy`.
  - `train.py`: Distillation training with `0.95 * KL + 0.05 * CE` loss and validation KL checkpoint selection.
  - `baselines.py`: Logistic regression and LightGBM benchmarks under hard and soft-plus-hard supervision with 5,000-draw cluster bootstrap intervals.
  - `simulate.py`: Matched 10,000-household regional simulations across four delivery scenarios (`S0`–`S3`), empirical rules (`ABM`), and stepwise information stages (`A0`–`A4`).
  - `evaluate.py`: Held-out Irma survey evaluation, 40-run game rollout comparisons, and pre/post-peak departure decomposition.
  - `figures.py`: Reproduces Figures 1–8 and Supplementary Figure S1.
- `checkpoints/` — Frozen primary `Evac-SLM` weights (`evac_slm_20261221.pt`) and validation learning curves.
- `data/raw/` — Public raw inputs (HEvOD database, Hurricane Irma survey, evacuation game topology, archived NHC wind bulletins `011`–`052`, TMAS directional traffic counts, and Florida GIS layers).
- `data/processed/` — Anonymized model-ready survey panels, five-second game intervals, six-hour county wind series, fitted empirical rule coefficients, and offline teacher priors.
- `data/synthetic/` — Synthetic training, validation, and held-out test `.npz` corpora with SHA-256 manifest (`hashes.json`).
- `results/tables/` — Archived simulation and evaluation summary tables (`--figures` renders PDF figures into `results/figures/`).

## Public Data Sources

1. **Hurricane Ian Longitudinal Panel Survey**: DesignSafe-CI, `https://doi.org/10.17603/ds2-fhf3-ga95`
2. **2017 Hurricane Irma Evacuation Survey**: Zenodo, `https://doi.org/10.5281/zenodo.4407148`
3. **Iterated Evacuation Game Dataset (v1)**: Mendeley Data, `https://doi.org/10.17632/xypt92vw4h.1`
4. **Hurricane Evacuation Order Database (HEvOD)**: Dataverse / Scientific Data, `https://doi.org/10.18130/V3/ZGS4T4`
5. **NHC Wind Speed Probability Archives (AL112017)**: NOAA National Hurricane Center, `https://www.nhc.noaa.gov/archive/2017/al11/`
6. **Traffic Monitoring Analysis System (TMAS 2017) & Tampa Counts**: FHWA / Zenodo, `https://doi.org/10.5281/zenodo.10794966`

## Usage

Install dependencies in Python 3.11+:

```bash
pip install -r requirements.txt
```

Verify dataset SHA-256 checksums, frozen checkpoint integrity, and primary manuscript metrics:

```bash
python run_pipeline.py --verify
```

Reproduce held-out evaluations and render all manuscript figures (`results/figures/`):

```bash
python run_pipeline.py --evaluate --figures
```

Retrain `Evac-SLM`, run synthetic baselines, or re-run the 20 paired 10,000-household regional simulations (CUDA GPU recommended):

```bash
python run_pipeline.py --train
python run_pipeline.py --baselines
python run_pipeline.py --simulate
```
