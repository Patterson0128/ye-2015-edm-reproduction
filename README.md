# Ye et al. (2015) PNAS reproduction — Anaconda/Jupyter edition

This package reproduces the principal analyses in **Equation-free mechanistic ecosystem forecasting using empirical dynamic modeling** using the publication's Datasets S1–S3.

## Why this edition should run in Anaconda

This version uses only NumPy, pandas, SciPy, Matplotlib, and Jupyter. It does **not** require JAGS or PyJAGS, so it avoids the `basemod` and dynamic-library errors that occurred in the earlier setup.

The Bayesian Ricker models retain the publication's likelihood and priors. Instead of using JAGS MCMC, the code draws directly from the same posterior distribution by numerically sampling the one-dimensional precision posterior and then sampling the regression coefficients from their exact conditional multivariate Normal distribution. Posterior medians are therefore expected to be very close to the published JAGS results, but random draws will not be bit-for-bit identical.

## Setup in Anaconda Navigator

1. Open **Anaconda Prompt** or a terminal where `conda` works.
2. Change to this folder.
3. Create the environment:

   ```bash
   conda env create -f environment.yml
   ```

4. Activate it:

   ```bash
   conda activate pnas-edm-reproduction
   ```

5. Register the kernel:

   ```bash
   python -m ipykernel install --user --name pnas-edm-reproduction --display-name "Python (PNAS EDM reproduction)"
   ```

6. Start JupyterLab:

   ```bash
   jupyter lab
   ```

7. Open `PNAS_Anaconda_Complete_Reproduction.ipynb` and select the kernel **Python (PNAS EDM reproduction)**.
8. Use **Run → Run All Cells**.

## Important notebook settings

The configuration cell contains:

```python
POSTERIOR_DRAWS = 30_000
NONLINEARITY_SHUFFLES = 500
RUN_AGGREGATE_NONLINEARITY = True
RUN_STOCK_NONLINEARITY = False
FORCE_RECOMPUTE = False
```

- `POSTERIOR_DRAWS = 30_000` gives stable direct posterior medians and runs much faster than JAGS.
- The aggregate 500-shuffle S-map test can take approximately 15–30 minutes depending on the computer.
- Stock-specific 500-shuffle tests are optional and can take several hours, so they are disabled by default.
- Set `FORCE_RECOMPUTE = True` only when you want to delete and replace cached model results.

## Main outputs

- `outputs/tables/Table_1.csv`
- `outputs/validation_against_published_Table_1.csv`
- `outputs/tables/Table_S2_comparisons_legacy.csv`
- `outputs/tables/Table_S2_comparisons_zscore.csv`
- `outputs/figures/Figure_2_total_returns.png`
- `outputs/figures/Figure_4_forecast_accuracy.png`
- `outputs/figures/Figure_S3_MAE.png`

The notebook itself stores all visible outputs when you save it after execution.

## Reproducibility caveat

The original analysis used R 3.0.2, historical `rEDM`, `rjags`, and JAGS 3.2.0. The EDM implementation here is a direct Python translation of Dataset S4. The Ricker sampler targets the same posterior model without JAGS. Most values reproduce to the reported rounding; very small differences can remain because of historical software behavior, random sampling, and floating-point details. The notebook validates every main Table 1 row against the publication.
