"""
Every parameter used in this reproduction, in one place.

Notation: kappa = mean reversion, theta = long-run variance, xi = vol-of-vol,
rho = correlation, v0 = initial variance.
(Heston 1993 writes sigma for xi; Albrecher et al. 2007 write lambda for xi and eta for theta.)
The papers' printed target numbers live in targets.py, not here.
"""

# --- Numerical settings -------------------------------------------------------
UMAX = 200.0        # upper limit of the Fourier inversion integral (Decision D5)
QUAD_LIMIT = 200    # max number of subintervals for scipy.integrate.quad
SEED = 20261026     # random seed for every Monte Carlo run

# --- Monte Carlo (mc.py; Decisions D14-D16) -------------------------------------
MC_PATHS = 1_000_000         # as the authors (Trap p. 7); their time step is not given (A3)
MC_BATCH = 100_000           # paths per batch; each batch gets its own spawned seed
MC_MAIN_GRID = 250           # steps per year for the reported MC prices (daily, D16)
MC_GRIDS = (125, 250, 500)   # run on one shared Brownian path: halving / doubling test of the step
RESULTS_DIR = "results"      # every saved output (MC cache, so the 30-minute run is not repeated; CSVs; PNGs)

# --- Heston (1993), Table 1 defaults (checked against the page image) ----------
HESTON_1993_BASE = dict(
    S0=100.0,       # not stated in Table 1; assumed (Ambiguity A4)
    K=100.0, T=0.5, r=0.0, q=0.0,
    kappa=2.0, theta=0.01, v0=0.01, rho=0.0, xi=0.1,
)
HESTON_1993_FIG2_RHO = (-0.5, 0.5)   # Fig. 2 caption
HESTON_1993_FIG4_XI = (0.1, 0.2)     # Fig. 4 legend (checked against the page image), rho = 0
CHECK_C1 = dict(tol_vol_pp=0.02,     # C1a: total vol within 0.02 percentage points (ledger)
                tol_bs=0.01)         # C1b: BS price at that vol within $0.01 (ledger)

# --- Albrecher, Mayer, Schoutens, Tistaert (2007) ------------------------------
# S0 = 100 so that prices come out directly as "% of spot", as the tables report them.
# The "ATM" strike rule is TRAP_STRIKE below (Ambiguity A1 -> Decision D18).
TRAP_MATURITIES = tuple(range(1, 16))   # T = 1..15 years (Tables 1 and 2)
TRAP_ALPHA = 0.75                       # Carr-Madan damping for t* (Prop. 2); stated only for Table 2 (A9)
TRAP_TABLE1 = dict(S0=100.0, r=0.025, q=0.0,   # Eurostoxx 50 calibration, sec. 4
                   v0=0.0175, kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711)
TRAP_TABLE2 = dict(S0=100.0, r=0.025, q=0.0,   # second example, sec. 4
                   v0=0.04, kappa=1.5, theta=0.04, xi=0.3, rho=-0.9)

# --- Known-answer tests and the cut-off test (checks.py) -----------------------
CHECK_C5 = dict(params=HESTON_1993_BASE,             # needs v0 = theta
                strikes=(90.0, 100.0, 110.0),
                xis=(1e-1, 1e-2, 1e-3, 1e-4))
CHECK_C6 = dict(params=dict(S0=100.0, T=0.5, r=0.03, q=0.01,
                            kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.04),
                strikes=(80.0, 100.0, 120.0))
CHECK_UMAX = dict(umaxes=(5, 10, 25, 50, 100, 200, 400, 800))   # assumption I1

# --- Card 3: the closed form solves the Riccati ODEs (A7) (checks.check_riccati) --
# Tolerances fixed on 2026-11-25, before the first run.
CHECK_RICCATI = dict(
    u_max=100.0, n_u=400,           # real u grid (0, u_max]; also used at u - i (the P1 integrand)
    taus=(0.5, 1.0, 5.0, 15.0),     # maturities for the residual test (check 2)
    ode_taus=(1.0, 2.0, 5.0, 10.0, 15.0),   # maturities for the step-by-step ODE solve (check 3)
    fd_step=1e-5,                   # central-difference step in tau (check 2)
    ode_rtol=1e-11, ode_atol=1e-13, # DOP853 tolerances (check 3)
    tol_terminal=1e-14,             # |C(0)|, |D(0)|: exact algebra
    tol_residual=1e-6,              # ODE residual / sum of |terms|
    tol_ode=1e-7,                   # |C - C_ode| + |D - D_ode|
    tol_integer=1e-6,               # phi1: distance of the jump count from a whole number
)

# --- Trap Tables 1 & 2: Build 4 skeleton + C2-C4 (trap.py) ---------------------
TRAP_STRIKE = "spot"        # A1 -> D18: "ATM" = K = S0 (paper's wording); forward-ATM shown as robustness
CHECK_TRAP = dict(
    tol_h2=0.02,            # C2: our H2 vs printed H2 (ledger)
    tol_stable=0.02,        # C3: H1 vs H2 / printed H1 for T < t* (ledger)
    divergence=0.01,        # C3: relative H1-H2 gap that counts as "diverged" by T = 15 (ledger)
    tol_tstar=0.05,         # C4: t* vs printed (ledger)
    onset_umax=(50.0, 200.0, 1000.0),   # C4 numerical onset: u range searched on the Carr-Madan contour
    onset_nu=4000,                      # u points per range
    onset_dt=0.005,                     # T step of the onset search
    onset_T=dict(Table1=(2.0, 7.0), Table2=(0.2, 2.0)),
)

# --- Extension: calibration to an implied-vol surface (calibrate.py) ------------
# Fast pricer: Gauss-Legendre on [0, u_max(T)], u_max(T) = clip(sqrt(70 / (v_floor*T)), 100, 2000)
# so that exp(-1/2 * v * T * u^2) < 1e-15 at the cut even for a low variance v_floor.
CAL_PRICER = dict(n_nodes=400, v_floor=0.005, u_lo=100.0, u_hi=2000.0)
CAL_BOUNDS = dict(kappa=(0.05, 10.0), theta=(0.002, 0.5), xi=(0.05, 3.0),
                  rho=(-0.99, 0.99), v0=(0.002, 0.5))
CAL_DE = dict(popsize=20, maxiter=400, tol=1e-10, strategy="best1bin")   # global stage
CAL_LS = dict(x_scale="jac", ftol=1e-14, xtol=1e-14, gtol=1e-14)         # local polish (least_squares)
CAL_FELLER_WEIGHT = 1.0     # penalty residual weight * max(0, xi^2 - 2 kappa theta) (assumption U1)

# Synthetic recovery test (Build step 3 for the extension). Tolerances fixed 2026-11-25 before running.
CAL_SYNTH = dict(
    true=dict(kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711, v0=0.0175),   # Trap Table 1 set
    S0=100.0, r=0.025, q=0.0,
    maturities=(1 / 12, 0.25, 0.5, 1.0, 2.0),
    moneyness=tuple(round(0.80 + 0.025 * i, 3) for i in range(17)),             # K/F = 0.80 .. 1.20
    noise_iv=0.0025,          # 0.25 vol points, i.i.d. normal, for the noisy runs
    noise_seeds=5,
    tol_param_rel=0.01,       # noise-free: every parameter within 1% (relative)
    tol_iv_rmse=1e-5,         # noise-free: IV RMSE
)

# NIFTY data (manual download into data/). D20 defaults; confirm when the real file arrives.
NIFTY = dict(
    data_glob="data/*.csv",
    symbol="NIFTY",
    price_col="ClsPric",          # NSE F&O bhavcopy (UDiFF) close price of the option
    min_volume=10,                # at least 10 contracts traded that day (2026-12-07, was 1: stale one-off trades)
    min_price=1.0,                # index points
    min_days=7, max_days=400,     # maturity window (calendar days, ACT/365)
    moneyness=(0.85, 1.15),       # K/F band
    parity_band=0.05,             # |K/S - 1| <= 5%: strikes used for the put-call-parity forward
    # Discount factors (2026-12-07): "tbill" = DF from the RBI T-bill curve of the trade date, parity
    # gives only F; "parity" = old method (regress C - P on K for both DF and F; DF came out noisy:
    # implied rates 2-12% on one day). T-bill YTM y for d days: price = 100 / (1 + y * d / 365).
    df_method="tbill",
    tbill={
        "2026-12-04": dict(days=(91, 182, 364), ytm=(0.061081, 0.066413, 0.067450),
                           source="RBI T-bill auction cut-off yields, 2 Dec 2026 (last auction before "
                                  "the trade date; RBI raised the repo rate 5.50% -> 6.00% on 4 Dec)"),
        # robustness days (latest auction found before the trade date)
        "2026-09-30": dict(days=(91, 182, 364), ytm=(0.053900, 0.058196, 0.060895),
                           source="RBI T-bill auction cut-off yields, 23 Sep 2026"),
        "2026-01-01": dict(days=(91, 182, 364), ytm=(0.052579, 0.054755, 0.055387),
                           source="RBI T-bill auction cut-off yields, 24 Dec 2025 (the 31 Dec 2025 "
                                  "result was not found)"),
    },
    # Robustness runs (calibrate.run_robustness): other trade dates, and a stricter volume filter
    robust_files=("nse_by_year/2026/Jan/fo_2026-01-01.csv", "nse_by_year/2026/Sep/fo_2026-09-30.csv"),
    robust_min_volume=100,
    # kappa diagnostics (calibrate.run_kappa_diagnostics): kappa hit its upper bound 10 on every NIFTY fit
    kappa_grid=(0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 25.0, 50.0),
    kappa_wide_hi=50.0,
    long_min_days=21,
    # kappa fixed from HISTORY (timeseries.py, 2020-2024 only; 2026-12-07): the 10- and 21-day-sampled
    # CIR fits give 3.3-4.3 (half-life ~2 months); daily sampling is biased up by closing-price noise.
    # Real-world kappa, used as the option (risk-neutral) kappa: assumes lambda = 0 for kappa.
    kappa_fixed=4.0,
    synth=dict(spot=24000.0, r=0.065, q=0.012, trade_date="2026-11-20",
               expiry_days=(7, 14, 28, 56, 91, 182, 364), strike_step=50.0, tick=0.05,
               true=dict(kappa=2.0, theta=0.025, xi=0.45, rho=-0.6, v0=0.015)),
)


# --- Extension: kappa from the HISTORY of implied variance (timeseries.py; 2026-12-07) ----------
# Training window only; days after train_end are held out for the trading-strategy test.
TS = dict(
    raw_dir="nse_by_year",
    train_start="2020-01-01", train_end="2024-12-31",   # test window for the strategy: 2025-01-01 on
    robust_start="2021-01-01",    # robustness: drop the 2020 COVID spike
    r_fixed=0.055,                # DF = exp(-r T) for the parity forward (India short rates 2020-24: ~3.3-6.9%)
    min_days=7, max_days=120,     # expiries used for the 30-day ATM variance
    min_parity=3,                 # strikes with both a call and a put near the money
    max_atm_gap=0.02,             # strikes either side of F at most 2% of F apart
    horizon_days=30,              # v30 = 30-day ATM implied variance
    trading_days=252,             # trading days per year: dt = 1/252 per daily observation
    block=20, n_boot=2000,        # moving-block bootstrap (20 trading days per block)
    sample_steps=(1, 5, 10, 21),  # sampling every 1/5/10/21 trading days (measurement-noise check)
)
