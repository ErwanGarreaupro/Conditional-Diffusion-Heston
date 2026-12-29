# V2 — Conditional diffusion
Python 3.9+ (3.11/3.12 recommended with compatible PyTorch). From this directory use the same interpreter for pip and execution. The original scripts and results are retained for audit; use experiment.py for V2.

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests
python3 experiment.py --process bs --out results/check --train 64 --val 16 --test 8 --epochs 2 --steps 5 10 --scenarios 8
python3 robustness.py --train 50000 --val 5000 --test 1000 --epochs 200 --scenarios 512
```
On your existing Mac replace python3 with /usr/bin/python3 if needed. Full runs are expensive (CPU, quadratic ensemble metrics); start with defaults or one seed. Market data uses data/sp500.csv (Date,Close) or Yahoo download; freeze the CSV for reproducibility. V1 results in reference_v1. V2 smoke results are not scientific results. Validation selects architecture and reverse steps by raw CRPS; calibration factor is separately chosen on validation. Test is not used for selection. MMD is a proxy, not the official reference metric. GARCH uses only the same historical window; Heston oracle sees latent variance. Seeds on market share the same test observations, so their spread is not a sampling confidence interval.
