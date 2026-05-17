# SVP Rank Scaling: Raw/LLL Basis and Zero-State/Top-M kNN VQE

This project compares four cases while increasing rank:

1. Raw basis + Zero-state VQE
2. LLL-reduced basis + Zero-state VQE
3. Raw basis + Top-M kNN warm-start VQE
4. LLL-reduced basis + Top-M kNN warm-start VQE

## Directory structure

```text
svp_rank_scaling_raw_lll_zero_topm_project/
├── code/
│   ├── config.py
│   ├── basis.py
│   ├── encoding.py
│   ├── dataset.py
│   ├── vqe.py
│   └── experiment.py
├── data/
│   ├── basis/
│   └── dataset/
├── results/
│   └── figures/
├── run_rank_scaling_raw_lll_zero_topm.ipynb
├── run_experiment.py
└── requirements.txt
```

## What is saved?

- `data/basis/`
  - raw full basis
  - raw subbasis
  - LLL-reduced full basis
  - LLL-reduced subbasis

- `data/dataset/`
  - kNN training vector dataset
  - Top-M candidate pool
  - selected Top-M candidates

- `results/`
  - summary csv
  - Top-M candidate VQE details
  - optimization histories
  - basis file index
  - run info json

- `results/figures/`
  - rank scaling plots for overlap, iteration, runtime, approximation ratio, success rate
  - cost history plots

## Run

```bash
python run_experiment.py
```

Or open:

```text
run_rank_scaling_raw_lll_zero_topm.ipynb
```

## Important

This project requires `fpylll`. For Windows, WSL/Linux is strongly recommended.


## Configurable notebook settings

The notebook `run_rank_scaling_raw_lll_zero_topm.ipynb` now includes a configuration cell.
You can control:

- rank range: `RANK_START`, `RANK_END`
- number of trials per rank: `N_TRIALS`
- kNN dataset size: `N_KNN_DATASET`
- ambient dimension margin: `D_MARGIN`
- q-ary parameter: `Q`
- coefficient encoding bound: `COEFF_BOUND`
- Top-M size: `TOP_M`
- VQE reps and optimizer iterations: `REPS`, `MAXITER`
- CVaR setting: `USE_CVAR`, `CVAR_ALPHA`

Run the config cell first, then run:

```python
from experiment import run_rank_scaling_experiment
out = run_rank_scaling_experiment(overrides=overrides)
```
