"""
Extension (2026-12-07): estimate kappa (and theta, xi, rho) from the HISTORY of NIFTY implied
variance, on a TRAINING window only. Later days are held out (not read here) for a test of a
trading strategy (short options Heston calls overpriced, buy those it calls underpriced).

Why history: one day of option prices is a snapshot and cannot pin down kappa (results/
calib_kappa_profile.png). kappa is the speed at which variance returns to its mean, which shows up
in how variance MOVES from day to day.

1. Daily series (one number per trading day): 30-day at-the-money implied variance v30.
   Per expiry (7-120 days): forward F from put-call parity, C - P = DF (F - K), with
   DF = exp(-r T) for a fixed r (config.TS['r_fixed']; at 30 days a 3% rate error moves DF by 0.25%,
   about 0.03 vol pts on the ATM vol); ATM implied vol = linear interpolation in K, at K = F, of the
   out-of-the-money options' IVs at the nearest strikes below and above F; total variance
   w(T) = iv^2 * T, interpolated linearly in T to 30 days (flat vol outside the expiries); v30 = w / T30.
   Index level proxy for returns: S = F_nearest * exp(-r T_nearest).

2. Why v30 can stand in for Heston's v: in Heston the expected average variance over the next tau
   years is  theta + (v - theta) * (1 - exp(-kappa tau)) / (kappa tau),  a straight-line function
   a + b*v of v. A straight-line function of v pulls back to its mean at the same speed as v, so the
   speed estimated from v30 is v's speed. (Its long-run mean is a + b*theta, close to but not exactly
   theta; and ATM IV^2 sits slightly below expected variance because of the skew.)

3. Estimate (Euler step of dv = kappa (theta - v) dt + xi sqrt(v) dW, dt = 1/252 per trading day):
     plain OLS:      dv = alpha + beta v + e                    kappa = -beta/dt, theta = -alpha/beta
     CIR-weighted:   dv/sqrt(v) = alpha/sqrt(v) + beta sqrt(v) + e   (same mapping; e has constant
                     variance under CIR, so this is the efficient version)   xi = sd(e)/sqrt(dt)
     rho = correlation of the weighted residual e with the daily log return of S.
   Error range: moving-block bootstrap (blocks keep the day-to-day dependence).
   IMPORTANT: this is the REAL-WORLD kappa. Options price with the risk-neutral kappa* = kappa + lambda
   (Heston 1993, lambda = price of volatility risk); xi, rho, v0 are the same in both worlds.
"""

import glob
import os

import numpy as np
import pandas as pd

import config
from calibrate import implied_vol, load_nse

OUT = config.RESULTS_DIR
SERIES_CSV = os.path.join(OUT, "ts_v30_daily.csv")


# ---------------------------------------------------------------------------
# 1. Reading both NSE layouts
# ---------------------------------------------------------------------------
def load_any(path):
    """NIFTY options from an NSE F&O bhavcopy in either layout (old: 2020-2023, UDiFF: 2024 on)."""
    with open(path) as f:
        head = f.readline()
    if head.startswith("TradDt"):
        return load_nse(path)[["date", "expiry", "K", "type", "price", "volume"]]
    raw = pd.read_csv(path, usecols=["INSTRUMENT", "SYMBOL", "EXPIRY_DT", "STRIKE_PR", "OPTION_TYP",
                                     "CLOSE", "CONTRACTS", "TIMESTAMP"])
    d = raw[(raw["INSTRUMENT"].str.strip() == "OPTIDX") & (raw["SYMBOL"].str.strip() == "NIFTY")]
    return pd.DataFrame(dict(date=pd.to_datetime(d["TIMESTAMP"], format="%d-%b-%Y"),
                             expiry=pd.to_datetime(d["EXPIRY_DT"], format="%d-%b-%Y"),
                             K=d["STRIKE_PR"].astype(float), type=d["OPTION_TYP"].str.strip(),
                             price=d["CLOSE"].astype(float), volume=d["CONTRACTS"].astype(float)))


def file_date(path):
    return pd.Timestamp(os.path.basename(path)[3:13])


# ---------------------------------------------------------------------------
# 2. One day -> v30
# ---------------------------------------------------------------------------
def day_v30(path):
    cfg = config.TS
    d = load_any(path)
    if d.empty:                      # no NIFTY options in the file (holiday / special session / bad file)
        return None
    date = d["date"].iloc[0]
    d = d.assign(days=(d["expiry"] - date).dt.days)
    d = d[(d["volume"] >= config.NIFTY["min_volume"]) & (d["price"] >= config.NIFTY["min_price"])
          & d["days"].between(cfg["min_days"], cfg["max_days"])]
    rows = []
    for expiry, g in d.groupby("expiry"):
        T = g["days"].iloc[0] / 365.0
        DF = np.exp(-cfg["r_fixed"] * T)
        c = g[g["type"] == "CE"].groupby("K")["price"].last()
        p = g[g["type"] == "PE"].groupby("K")["price"].last()
        both = c.index.intersection(p.index)
        if len(both) == 0:
            continue
        mid = np.median(both)
        both = both[np.abs(both / mid - 1) <= config.NIFTY["parity_band"]]
        if len(both) < cfg["min_parity"]:
            continue
        F = np.mean(both.to_numpy() + (c[both] - p[both]).to_numpy() / DF)
        below = [k for k in sorted(p.index) if k < F][-2:]           # OTM puts nearest F
        above = [k for k in sorted(c.index) if k >= F][:2]           # OTM calls nearest F
        if not below or not above:
            continue
        kb, ka = below[-1], above[0]
        iv_b = implied_vol(p[kb] + DF * (F - kb), F, DF, kb, T)      # put -> call by parity
        iv_a = implied_vol(c[ka], F, DF, ka, T)
        if not (np.isfinite(iv_b) and np.isfinite(iv_a)) or ka - kb > cfg["max_atm_gap"] * F:
            continue
        iv = iv_b + (iv_a - iv_b) * (F - kb) / (ka - kb)
        rows.append(dict(T=T, F=F, iv=iv))
    if not rows:
        return None
    e = pd.DataFrame(rows).sort_values("T")
    T30 = cfg["horizon_days"] / 365.0
    if len(e) == 1 or T30 <= e["T"].iloc[0]:
        v30 = e["iv"].iloc[0] ** 2
    elif T30 >= e["T"].iloc[-1]:
        v30 = e["iv"].iloc[-1] ** 2
    else:
        w = np.interp(T30, e["T"], e["iv"] ** 2 * e["T"])
        v30 = w / T30
    near = e.iloc[0]
    return dict(date=date.date(), v30=v30, iv30=np.sqrt(v30), n_expiries=len(e),
                S_proxy=near["F"] * np.exp(-cfg["r_fixed"] * near["T"]),
                T_first=near["T"] * 365, T_last=e["T"].iloc[-1] * 365)


def build_series():
    """Append v30 for every TRAINING-window file not yet in ts_v30_daily.csv (the cache)."""
    cfg = config.TS
    files = sorted(glob.glob(os.path.join(cfg["raw_dir"], "*", "*", "*.csv")), key=file_date)
    files = [f for f in files if pd.Timestamp(cfg["train_start"]) <= file_date(f) <= pd.Timestamp(cfg["train_end"])]
    done = set()
    if os.path.exists(SERIES_CSV):
        done = set(pd.read_csv(SERIES_CSV)["file"])
    todo = [f for f in files if os.path.basename(f) not in done]
    new = []
    for f in todo:
        r = day_v30(f)
        new.append(dict(file=os.path.basename(f), **(r or dict(date=file_date(f).date(), v30=np.nan))))
    if new:
        os.makedirs(OUT, exist_ok=True)
        pd.DataFrame(new).to_csv(SERIES_CSV, mode="a", header=not os.path.exists(SERIES_CSV), index=False)
    print(f"v30 series: {len(done) + len(new)} of {len(files)} training days done ({len(new)} new, 0 left)")


# ---------------------------------------------------------------------------
# 3. Estimation
# ---------------------------------------------------------------------------
def _cir_wls(v0, v1):
    """CIR-weighted regression  dv/sqrt(v) = alpha/sqrt(v) + beta*sqrt(v) + e  on the pairs (v_t, v_t+1).
    Returns (alpha, beta) and the residuals e; kappa = -beta/dt, theta = -alpha/beta."""
    s = np.sqrt(v0)
    Xw = np.c_[1 / s, s]
    y = (v1 - v0) / s
    aw, bw = np.linalg.lstsq(Xw, y, rcond=None)[0]
    return aw, bw, y - Xw @ np.r_[aw, bw]


def _fit(v, r, dt):
    """CIR fit on one series (arrays of v_t, and the index log return from t to t+1)."""
    v0, v1 = v[:-1], v[1:]
    dv = v1 - v0
    # plain OLS
    X = np.c_[np.ones_like(v0), v0]
    a, b = np.linalg.lstsq(X, dv, rcond=None)[0]
    # CIR-weighted
    aw, bw, e = _cir_wls(v0, v1)
    return dict(kappa_ols=-b / dt, theta_ols=-a / b, kappa=-bw / dt, theta=-aw / bw,
                xi=e.std(ddof=2) / np.sqrt(dt), rho=np.corrcoef(e, r)[0, 1],
                half_life_days=np.log(2) / (-bw / dt) * 365)


def estimate(series, label, seed=config.SEED):
    cfg = config.TS
    dt = 1.0 / cfg["trading_days"]
    s = series.dropna(subset=["v30"]).reset_index(drop=True)
    v = s["v30"].to_numpy()
    r = np.diff(np.log(s["S_proxy"].to_numpy()))
    est = _fit(v, r, dt)
    # moving-block bootstrap on the transition pairs (v_t, v_t+1, r_t)
    rng = np.random.default_rng(seed)
    n, B = len(v) - 1, cfg["block"]
    boots = []
    for _ in range(cfg["n_boot"]):
        starts = rng.integers(0, n - B + 1, size=int(np.ceil(n / B)))
        idx = np.concatenate([np.arange(st, st + B) for st in starts])[:n]
        aw, bw, _ = _cir_wls(v[:-1][idx], v[1:][idx])
        boots.append((-bw / dt, -aw / bw))
    boots = np.array(boots)
    lo, hi = np.percentile(boots[:, 0], [5, 95])
    tlo, thi = np.percentile(boots[:, 1], [5, 95])
    est.update(case=label, n_days=len(v), start=s["date"].iloc[0], end=s["date"].iloc[-1],
               kappa_p05=lo, kappa_p95=hi, theta_p05=tlo, theta_p95=thi,
               mean_v30=v.mean(), feller_ratio=2 * est["kappa"] * est["theta"] / est["xi"] ** 2)
    print(f"  {label:<26} {len(v)} days {est['start']}..{est['end']} | kappa {est['kappa']:.2f} "
          f"(90% bootstrap {lo:.2f}-{hi:.2f}; plain OLS {est['kappa_ols']:.2f}) | half-life "
          f"{est['half_life_days']:.0f} calendar days | theta {est['theta']:.4f} (sqrt {np.sqrt(est['theta']):.3f}; "
          f"90% {tlo:.4f}-{thi:.4f}) | xi {est['xi']:.3f} | rho {est['rho']:.3f} | Feller {est['feller_ratio']:.2f}")
    return est


def run_estimation():
    cfg = config.TS
    days = cfg["trading_days"]
    build_series()
    s = pd.read_csv(SERIES_CSV, parse_dates=["date"]).sort_values("date").drop_duplicates("date")
    s = s[(s["date"] >= cfg["train_start"]) & (s["date"] <= cfg["train_end"])]
    bad = s["v30"].isna().sum()
    print(f"Training window {cfg['train_start']} .. {cfg['train_end']}: {len(s)} days, {bad} without a v30 "
          f"(dropped); iv30 range {s['iv30'].min():.3f} - {s['iv30'].max():.3f}, mean {s['iv30'].mean():.3f}")
    print("Real-world (P) CIR estimates from the daily 30-day ATM implied variance:")
    rows = [estimate(s, "all training days")]
    rows.append(estimate(s[s["date"] >= cfg["robust_start"]], f"from {cfg['robust_start']} (no 2020)"))
    # Sampling frequency: closing prices carry day-to-day measurement noise (stale quotes). Noise in v
    # makes v look like it snaps back faster (negative autocorrelation of daily changes), which biases
    # kappa UP at daily sampling; sampling every 5 or 21 trading days dilutes the noise.
    for name, sub in (("all", s), ("no 2020", s[s["date"] >= cfg["robust_start"]])):
        x = sub.dropna(subset=["v30"])
        dv = np.diff(x["v30"].to_numpy())
        ac1 = np.corrcoef(dv[:-1], dv[1:])[0, 1]
        print(f"  [{name}] lag-1 autocorrelation of daily changes in v30: {ac1:.3f} "
              f"(0 if no measurement noise; negative = noise)")
        for step in cfg["sample_steps"]:
            w = x.iloc[::step]
            est = _fit(w["v30"].to_numpy(), np.diff(np.log(w["S_proxy"].to_numpy())), step / days)
            n = len(w) - 1
            phi = 1 - est["kappa"] * step / days
            k_corr = (1 - (phi + (1 + 3 * phi) / n)) * days / step   # Kendall small-sample bias correction
            est.update(case=f"{name}, every {step} days", n_days=len(w), kappa_kendall=k_corr)
            rows.append(est)
            print(f"  {name + ', every ' + str(step) + ' d':<26} {len(w)} obs | kappa {est['kappa']:.2f} "
                  f"(bias-corrected {k_corr:.2f}) | half-life {est['half_life_days']:.0f} d | theta "
                  f"{est['theta']:.4f} (sqrt {np.sqrt(est['theta']):.3f}) | xi {est['xi']:.3f} | rho {est['rho']:.3f}")
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "ts_kappa_estimates.csv"), index=False)
    return out
