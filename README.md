# Conditional diffusion — focused financial analysis

## Run the completed experiment analysis (no training)
```bash
/usr/bin/python3 -m pip install -r requirements.txt
/usr/bin/python3 run_analysis.py
```
The archive includes the original nine completed runs (BS, Heston, S&P 500; seeds 42–44), checkpoints, cached prices, and generated outputs. No download or neural training is needed for analysis. `experiment.py` and `robustness.py` remain unchanged for reproducibility; older V1 scripts are retained only for compatibility, not used in the analysis.

## Research question
Does historical conditioning reproduce volatility persistence and the conditional joint return law? BS is a negative control; Heston is a controlled stochastic-volatility experiment; S&P 500 is an empirical application, not proof of superiority over GARCH.

## Outputs
`results/financial/`: regime-level tables, context-level volatility, within-path lag correlations, Heston daily second-moment profiles, PDF figures. Regime thresholds are training-context volatility tertiles, reconstructed using original configuration and RNG; test contexts and targets are checked against saved arrays. All returns are raw log returns. Volatility uses population standard deviation and annualization sqrt(252), in percent. Future volatility is the mean of scenario volatilities. Heston profiles are annualized raw return second moments, not latent variance; no claim of identifying kappa. ACF uses pooled pairs within paths, never concatenated across boundaries. Figure bands are seed min/max, not confidence intervals. Scatter uses seed 42, fixed for display. Market seeds reuse the same dates; no pooling as independent observations. VaR breach and adjusted model retained in CSV, not highlighted in primary figures. Regime tail quantiles are pooled, not conditional VaR.

## Findings (post-hoc, descriptive)
Mean future annualized volatility by low/medium/high historical regime:
- BS conditional: 19.19 / 19.14 / 19.20%; oracle 19.22 / 19.24 / 19.24%.
- Heston conditional: 14.37 / 18.25 / 23.00%; actual 13.87 / 18.06 / 22.94%; unconditional 18.44 / 18.41 / 18.44%.
- S&P 500 conditional: 11.27 / 13.25 / 23.03%; actual 12.32 / 12.78 / 20.93%; GARCH 11.52 / 13.71 / 21.90%.
The market groups contain only 19/32/18 contexts. These analyses were motivated by already observed test results and are exploratory. Do not claim independent confirmation or tune on these results. The Heston oracle has privileged latent variance. Joint MMD remains a proxy, not formal Time-Space Conditional MMD. Original metrics and unfavorable calibration results remain available. No new model selection or training performed.
