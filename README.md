# Bayesian Stochastic Volatility Modeling & Forecasting on S&P 500

[![R](https://img.shields.io/badge/R-4.3+-blue.svg)](https://www.r-project.org/)
[![JAGS](https://img.shields.io/badge/MCMC-JAGS-red.svg)](https://mcmc-jags.sourceforge.io/)

## Overview
This repository implements a **Bayesian Stochastic Volatility (SV)** framework to model, estimate, and forecast daily return volatility on the **S&P 500 index** across major macroeconomic stress regimes (January 2020 – January 2024, covering the COVID-19 market crash, inflation spikes, and interest rate hikes).

Unlike deterministic frequentist benchmarks such as **GARCH(1,1)**, Stochastic Volatility models introduce an independent latent shock process for log-variance, enabling full posterior uncertainty quantification around market risk.

---

## Repository Structure
* [`Bayesian_Volatility_Analysis.pdf`](Bayesian_Volatility_Analysis.pdf) — Full analytical report with mathematical derivations, MCMC convergence diagnostics, and empirical discussion.
* [`src/main_analysis.R`](src/main_analysis.R) — Complete R and JAGS pipeline covering data preparation, synthetic parameter recovery, MCMC estimation, GARCH(1,1)-t benchmarking, and out-of-sample forecasting.

---

## Model Specifications
We compare four nested Bayesian models estimated via Markov Chain Monte Carlo (MCMC) in **JAGS** against a frequentist **GARCH(1,1)-t** baseline:

1. **Model A — Constant Volatility (Homoskedastic):** $y_t \sim \mathcal{N}(0, \sigma^2)$
2. **Model B — SV with Normal Errors:** $y_t \mid h_t \sim \mathcal{N}(0, e^{h_t})$, with $h_t = \mu + \phi(h_{t-1} - \mu) + \eta_t$
3. **Model C — SV with Student-$t$ Errors:** $y_t \mid h_t, \nu \sim t_\nu(0, e^{h_t})$ to capture conditional heavy tails
4. **Model D — SV Random Walk ($\phi = 1$):** Non-stationary unit-root log-volatility process $h_t \sim \mathcal{N}(h_{t-1}, \sigma_\eta^2)$

---

## Key Empirical Findings
* **Volatility Persistence & Fat Tails:** Stationary SV models estimate high persistence ($\hat{\phi} \approx 0.97$) and high degrees of freedom ($\hat{\nu} > 60$), indicating that unconditional leptokurtosis in S&P 500 returns is primarily driven by time-varying volatility clustering rather than conditional shock outliers.
* **Dynamic Uncertainty Quantification:** Unlike point-estimate GARCH models, Bayesian 95% credible intervals dynamically widen during market crashes (March 2020) and narrow during calm regimes.
* **In-Sample Overfitting vs. Out-of-Sample Stability:** While the non-stationary *SV Random Walk* minimizes in-sample DIC (`-6168.23`), its lack of mean-reversion causes predictive variance ($\text{Var}(h_{t+k}) = k \sigma_\eta^2$) to diverge out-of-sample. The stationary **SV Student-$t$** model achieves the optimal balance between in-sample fit and out-of-sample forecast stability (using posterior medians to account for log-normal skewness).

### Results Summary (In-Sample & Out-of-Sample: June 2023 – Jan 2024)
| Model | In-Sample DIC | OOS RMSE (Posterior Mean) | OOS RMSE (Posterior Median) | Predictive Variance |
| :--- | :---: | :---: | :---: | :---: |
| **Constant Volatility** | -5647.90 | — | — | Constant |
| **SV Normal** | -6158.39 | — | — | Stationary |
| **SV Student-$t$** | -6165.50 | **0.0077** | 0.0064 | **Bounded / Stationary** |
| **SV Random Walk** | **-6168.23** | 0.0100 | **0.0050** | Divergent ($O(k)$) |

---

## Methodology & Diagnostics
* **Parameter Recovery:** Validated model identifiability on synthetic datasets ($N = 1000$) ensuring true parameters fall within 95% posterior credible intervals.
* **MCMC Convergence:** 120,000+ iterations with long burn-in and thinning (`n.thin = 50`), verified via traceplots, ACF decay, Effective Sample Size ($n_{\text{eff}}$), and Gelman-Rubin diagnostics ($\hat{R} \le 1.05$).

## How to Run
```r
install.packages(c("quantmod", "R2jags", "ggplot2", "gridExtra", "coda", "rugarch"))
source("src/main_analysis.R")
