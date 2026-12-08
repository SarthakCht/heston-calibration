# Heston Model: Reproduction and Volatility-Surface Calibration (NIFTY)

Semester minor project (B.Tech, Mathematics & Computing, NIT Kurukshetra).

The project has two parts:

1. **Reproduction.** Rebuild the results of
   - Heston (1993), *A Closed-Form Solution for Options with Stochastic Volatility*, and
   - Albrecher, Mayer, Schoutens & Tistaert (2007), *The Little Heston Trap*:
     the branch-cut problem of the original characteristic function at long maturities
     (Tables 1 and 2), checked against our own Monte Carlo.
2. **Extension.** Calibrate the Heston model to a real NIFTY implied-volatility surface
   from the NSE F&O bhavcopy, and study why some parameters (especially kappa) are
   hard to pin down from one day of prices.

## The model

```
dS = (r - q) S dt + sqrt(v) S dW1
dv = kappa (theta - v) dt + xi sqrt(v) dW2,      corr(dW1, dW2) = rho
```

kappa = mean-reversion speed, theta = long-run variance, xi = vol-of-vol,
rho = spot/vol correlation, v0 = initial variance.

## What's in the repo

| File | What it does |
|---|---|
| `heston.py` | Heston pricer (P1/P2 Fourier form and Carr-Madan), in both the original and the "little trap" characteristic-function forms |
| `checks.py` | Known-answer tests: Black-Scholes limit as xi -> 0, put-call parity, forward check, integration cut-off test, Riccati ODE check |
| `mc.py` | Monte Carlo: full-truncation Euler, Milstein with floor, Andersen QE; common random numbers and shared Brownian paths across time grids |
| `trap.py` | Reproduces Trap Tables 1 & 2 and the critical maturity t* (Prop. 2) |
| `calibrate.py` | Calibration: fast vectorised pricer, vega-weighted IV objective, differential evolution then least squares, optional Feller penalty, synthetic recovery test, full NIFTY pipeline (discount factors, forwards from put-call parity, OTM quotes, IVs) |
| `timeseries.py` | Estimates kappa, theta, xi, rho from the history of 30-day ATM implied variance (training window) |
| `plots.py` | All figures, written to `results/` |
| `config.py`, `targets.py` | Every setting in one place; the papers' printed numbers to compare against |
| `run.py` | Single entry point |
| `script.py`, `verify_and_unzip.py` | Download and check NSE F&O bhavcopy files |
| `data/` | One real NSE F&O bhavcopy (trade date 2026-12-04) |
| `data_synthetic/` | A bhavcopy-format file built from known parameters, to test the NIFTY pipeline end to end |
| `results/` | Output CSVs, logs and figures |
| `equations/` | Equation crops from the papers, used in the write-up |

Labels such as "Decision D14" or "Ambiguity A4" in the code comments refer to the project's
working log, which is not part of this repo.

## How to run

Python 3.11 (tested with the exact versions in `requirements.txt`).

```
python -m pip install -r requirements.txt
python run.py              # every stage
python run.py checks       # known-answer tests only
python run.py trap         # Trap Tables 1 & 2
python run.py calibrate    # synthetic recovery + NIFTY calibration
python run.py plots        # figures -> results/
```

`python run.py --help` (or the docstring at the top of `run.py`) lists every stage.
The Monte Carlo stage (`mc`, 1,000,000 paths) is slow; its results are cached in `results/`.

### Data

`data/` holds one trading day, so `calibrate` runs straight away. The `robust` and `ts` stages
need the full 2020-2026 daily history in `nse_by_year/` (about 8.5 GB, not included).
Rebuild it with `script.py` (downloads from the NSE archives) and `verify_and_unzip.py`.

## Results (see `results/`)

- `trap_tables.png`: the original characteristic function drifts away from the correct price
  past the critical maturity t*; the "little trap" form does not; Monte Carlo agrees with the
  stable form.
- `calib_params.png`, `calib_smiles.png`: recovery of known parameters, with and without noise
  in the implied vols.
- `calib_smiles_nifty_2026-12-04.png`: Heston fit to the NIFTY surface.
- `calib_kappa_profile.png`: fit quality is almost flat in kappa, so one day of prices cannot
  identify it.
- `ts_iv30.png`, `calib_smiles_nifty_fixedkappa.png`: kappa estimated from history, then held
  fixed in the calibration.

## References

- S. L. Heston (1993). A Closed-Form Solution for Options with Stochastic Volatility with
  Applications to Bond and Currency Options. *Review of Financial Studies* 6(2), 327-343.
- H. Albrecher, P. Mayer, W. Schoutens, J. Tistaert (2007). The Little Heston Trap.
  *Wilmott Magazine*, January 2007, 83-92.
- Y. Cui, S. del Baño Rollin, G. Germano (2017). Full and fast calibration of the Heston
  stochastic volatility model. *European Journal of Operational Research* 263(2), 625-638.
  [arXiv:1511.08718](https://arxiv.org/abs/1511.08718)
- L. Andersen (2008). Simple and efficient simulation of the Heston stochastic volatility model.
  *Journal of Computational Finance* 11(3).
- J. Gatheral (2006). *The Volatility Surface*. Wiley.
