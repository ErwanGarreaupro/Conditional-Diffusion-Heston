# M2QF — Conditional diffusion for synthetic financial trajectories

## Run
Python 3.10+; CPU sufficient. From this directory:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run.py --out results/full
```
Reproduce the included pilot:
```bash
python run.py --train 6000 --val 800 --test 64 --epochs 30 --steps 200 --scenarios 48 --out results/pilot
```

## Design
Independent Monte Carlo paths for train, validation and test; no overlapping windows across splits. Black–Scholes uses exact Gaussian log increments. Heston uses full truncation Euler for variance (the auxiliary variance can be negative, but coefficients use its positive part), log-Euler for returns, correlated innovations, 252-day burn-in. Parameters and seeds are recorded in config.json. The historical context contains only returns; the latent variance is never fed to the neural network. Normalization uses training contexts only. The conditional and unconditional MLPs have identical architecture and training budgets. The VP forward law is exact; reverse Euler–Maruyama is approximate, stopping at 0.001. Best validation noise loss selects checkpoints. No test tuning.

Evaluation includes marginal CRPS, joint energy score, variogram score (power 0.5), 90% marginal coverage, and a multiscale path-kernel MMD squared. All scores except raw return moments use standardized returns. Lower scores/MMD are better; coverage should be near 0.9. The MMD averages biased V-statistics over paired contexts; independent oracle ensembles give a finite-sample floor. The kernel combines squared Euclidean distances of ordered returns and cumulative returns, scaled by horizon and horizon squared respectively. This is a proposed conditional path MMD, **not a verified implementation of the professor's Time-Space Conditional MMD**: the cited reference paper was not supplied. In Heston the oracle sees latent variance and is an informational upper benchmark, not the true return-history conditional distribution. Thus MMD against it measures distance to a privileged-state target, not pure conditional-law error. The empirical baseline resamples whole training future paths without conditioning. The price fan plot selects the test context with highest historical volatility, not the best-looking result.

## Files
- `src/data.py`: simulation and independent windows.
- `src/diffusion.py`: Python/PyTorch schedule, MLP, trainer and reverse sampler.
- `src/metrics.py`: probabilistic metrics.
- `run.py`: reproducible experiment, checkpoint and plot export.
- `results/pilot/`: actual CPU pilot outputs, not final results.
- `AUDIT.md`: decisions and limitations.

The full run defaults are a proposal, not a validated optimum. Heston eligibility must be checked against the missing scientific reference. Optional RL and robustness extensions are not implemented. The final 10–15 page report remains to be written after full experiments and reference verification.

## S&P 500 empirical extension

Run `python run_market.py --out results/sp500` after installing requirements. Downloads daily closing levels of Yahoo Finance ticker `^GSPC` (price index, not total return), 1990-01-01 through 2026-11-30 inclusive by default. Cached CSV is reused; alternatively supply `--csv path.csv` with Date,Close columns. No synthetic fallback is used. Delete the cache or choose another path to refresh it. The model sees only historical log returns, not constituent prices or exogenous variables. Chronological 70/15/15 splits, training-only scaling, nonoverlapping validation/test targets; contexts may use earlier observed history. Benchmarks: empirical paths, Gaussian iid, Gaussian GARCH(1,1) fitted on training returns and filtered over each observed context, unconditional diffusion. The joint context/path MMD is a diagnostic proxy, not the professor's verified time-space conditional MMD. No oracle exists for real market data. Metrics are in standardized return units except std_return. The finite-ensemble coverage need not equal exactly 90%. The single test period is not proof of robustness.

## Reproduction

Run synthetic experiments with `python run.py --out results/full`, then the empirical command above. Repeat with seeds 42, 43, 44 and separate output folders to assess optimization variability. The included pilot is the earlier synthetic experiment, not a full campaign. The empirical pipeline was smoke-tested on a temporary simulated price series only; no real S&P 500 results are included because the execution environment cannot download Yahoo data. The official reference paper is still needed to verify the exact metric and admissible additional SDEs. A final report requires actual empirical results.

All project source code is Python; no C++ build or LibTorch installation is required.
