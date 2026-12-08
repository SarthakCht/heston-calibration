"""
Extension: calibrate Heston to an implied-volatility surface.

Pipeline (each step is a function below):
  1. fast pricer       call_prices: all strikes of one maturity at once (Gauss-Legendre, phi2),
                       written in forward terms (F, discount factor DF) so r and q are not needed
  2. objective         residual_i = (model price - market price) / Black vega_i  ~  IV error
                       (the Trap paper calibrates on implied vols, p.7); optional Feller penalty (U1)
  3. optimizer         differential_evolution (global) -> least_squares (local polish)
  4. synthetic test    recover known parameters (noise-free, then with IV noise over 5 seeds)
  5. NIFTY             NSE F&O bhavcopy CSV in data/ -> DF per expiry from the RBI T-bill curve (D21),
                       forward from put-call parity -> OTM options -> IVs -> calibrate. Tested end to
                       end on a synthetic file in the same format (data_synthetic/), built from known
                       parameters.
"""

import functools
import glob
import os
import time

import numpy as np
import pandas as pd
from scipy.optimize import brentq, differential_evolution, least_squares
from scipy.special import ndtr          # standard normal CDF (what scipy.stats.norm.cdf calls, minus overhead)
from scipy.stats import norm

import config
from heston import heston_CD, heston_price

PARAMS = ("kappa", "theta", "xi", "rho", "v0")


# ---------------------------------------------------------------------------
# 1. Fast pricer (forward terms) and Black-76
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _legendre(n):
    return np.polynomial.legendre.leggauss(n)


def _nodes(T):
    cfg = config.CAL_PRICER
    u_max = np.clip(np.sqrt(70.0 / (cfg["v_floor"] * T)), cfg["u_lo"], cfg["u_hi"])
    x, w = _legendre(cfg["n_nodes"])
    return (x + 1) * u_max / 2, w * u_max / 2


def call_prices(theta_vec, F, DF, K, T, pre=None):
    """Heston calls for all strikes K (array) of one maturity T, forward F, discount factor DF.
    With S0 = 1 and r = q = 0, cf0(u) = E[S_T^{iu}] (phi2 form) and cf0(-i) = 1, so
        P2 = 1/2 + 1/pi * Int Re[ e^{-iu ln(K/F)} cf0(u)     / (iu) ] du
        P1 = 1/2 + 1/pi * Int Re[ e^{-iu ln(K/F)} cf0(u - i) / (iu) ] du
        C  = DF * (F * P1 - K * P2)                    (Heston Eq.10 and 18, in forward terms)
    """
    kappa, theta, xi, rho, v0 = theta_vec
    u, w, E = pre if pre is not None else precompute(F, K, T)
    cf = {}
    for shift in (0.0, 1.0):
        C, D = heston_CD(u - 1j * shift, T, 0.0, 0.0, kappa, theta, xi, rho)
        cf[shift] = np.exp(C + D * v0) / (1j * u)
    P2 = 0.5 + (E * cf[0.0]).real @ w / np.pi
    P1 = 0.5 + (E * cf[1.0]).real @ w / np.pi
    return DF * (F * P1 - np.asarray(K) * P2)


def precompute(F, K, T):
    """Parameter-free parts of call_prices: quadrature nodes and the strike phases e^{-iu ln(K/F)}."""
    u, w = _nodes(T)
    return u, w, np.exp(-1j * np.outer(np.log(np.asarray(K) / F), u))


def black_call(F, DF, K, T, sigma):
    s = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * s ** 2) / s
    return DF * (F * ndtr(d1) - K * ndtr(d1 - s))


def black_vega(F, DF, K, T, sigma):
    s = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * s ** 2) / s
    return DF * F * norm.pdf(d1) * np.sqrt(T)


def implied_vol(price, F, DF, K, T):
    """Black-76 implied vol; nan if the price is outside the no-arbitrage bounds."""
    lo, hi = DF * max(F - K, 0.0), DF * F
    if not (lo < price < hi):
        return np.nan
    return brentq(lambda s: black_call(F, DF, K, T, s) - price, 1e-4, 5.0, xtol=1e-12)


def check_pricer():
    """Fast pricer vs the quad pricer (heston_price) on the Trap Table 1 set."""
    p = config.TRAP_TABLE1
    worst = 0.0
    for T in (7 / 365, 1 / 12, 0.5, 2.0, 10.0):
        F, DF = p["S0"] * np.exp((p["r"] - p["q"]) * T), np.exp(-p["r"] * T)
        K = F * np.array([0.8, 0.9, 1.0, 1.1, 1.2])
        fast = call_prices([p[k] for k in PARAMS], F, DF, K, T)
        slow = [heston_price(p["S0"], k, T, p["r"], p["q"], p["kappa"], p["theta"], p["xi"],
                             p["rho"], p["v0"], umax=2000.0) for k in K]
        worst = max(worst, np.max(np.abs(fast - slow)))
    print(f"fast pricer vs quad pricer (Trap Table 1, T = 1 week .. 10 y, K/F = 0.8 .. 1.2): "
          f"max |diff| {worst:.1e} (prices in % of spot)")
    return worst


# ---------------------------------------------------------------------------
# 2-3. Objective and optimizer
# ---------------------------------------------------------------------------
def make_residuals(quotes, feller):
    """quotes: DataFrame with T, F, DF, K, price, iv. Residuals ~ model IV - market IV."""
    groups = []
    for T, g in quotes.groupby("T"):
        F, DF, K = g["F"].iloc[0], g["DF"].iloc[0], g["K"].to_numpy()
        groups.append((T, F, DF, K, g["price"].to_numpy(), black_vega(F, DF, K, T, g["iv"].to_numpy()),
                       precompute(F, K, T)))

    def resid(x):
        out = []
        for T, F, DF, K, price, vega, pre in groups:
            out.append((call_prices(x, F, DF, K, T, pre) - price) / vega)
        r = np.concatenate(out)
        if feller:
            r = np.append(r, config.CAL_FELLER_WEIGHT * max(0.0, x[2] ** 2 - 2 * x[0] * x[1]))
        return r

    return resid


def calibrate(quotes, feller=False, seed=config.SEED, kappa=None, bounds=None):
    """Global differential evolution on the sum of squares, then least_squares polish.
    kappa:  hold kappa at this value and fit the other four (kappa profile, kappa from history).
    bounds: overrides of config.CAL_BOUNDS, e.g. dict(kappa=(0.05, 50.0))."""
    box = {**config.CAL_BOUNDS, **(bounds or {})}
    resid = make_residuals(quotes, feller)
    names, out = PARAMS, {}
    if kappa is not None:
        full = resid
        names, out = tuple(p for p in PARAMS if p != "kappa"), {"kappa": kappa}
        resid = lambda y: full(np.r_[kappa, y])  # noqa: E731
    box = [box[k] for k in names]
    t0 = time.time()
    de = differential_evolution(lambda x: np.sum(resid(x) ** 2), box, seed=seed, polish=False,
                                **config.CAL_DE)
    lo, hi = np.array(box).T
    ls = least_squares(resid, de.x, bounds=(lo, hi), **config.CAL_LS)
    out.update(zip(names, ls.x))
    out["iv_rmse_approx"] = np.sqrt(np.mean(ls.fun[:len(quotes)] ** 2))   # without the Feller residual
    out["seconds"] = time.time() - t0
    out["de_nfev"] = de.nfev
    out["feller_ratio"] = 2 * out["kappa"] * out["theta"] / out["xi"] ** 2
    return out


def iv_rmse(err):
    """Root mean square of (model IV - market IV), skipping quotes whose model price has no IV."""
    return np.sqrt(np.nanmean(err ** 2))


def model_ivs(params, quotes):
    x = [params[k] for k in PARAMS]
    ivs = pd.Series(np.nan, index=quotes.index)
    for T, g in quotes.groupby("T"):
        F, DF = g["F"].iloc[0], g["DF"].iloc[0]
        prices = call_prices(x, F, DF, g["K"].to_numpy(), T)
        ivs[g.index] = [implied_vol(c, F, DF, k, T) for c, k in zip(prices, g["K"])]
    return ivs.to_numpy()


# ---------------------------------------------------------------------------
# 4. Synthetic recovery test
# ---------------------------------------------------------------------------
def synthetic_quotes(noise_seed=None):
    s = config.CAL_SYNTH
    x = [s["true"][k] for k in PARAMS]
    rows = []
    rng = np.random.default_rng(noise_seed) if noise_seed is not None else None
    for T in s["maturities"]:
        F, DF = s["S0"] * np.exp((s["r"] - s["q"]) * T), np.exp(-s["r"] * T)
        K = F * np.array(s["moneyness"])
        prices = call_prices(x, F, DF, K, T)
        ivs = np.array([implied_vol(c, F, DF, k, T) for c, k in zip(prices, K)])
        if rng is not None:
            ivs = ivs + rng.normal(0.0, s["noise_iv"], ivs.size)
            prices = black_call(F, DF, K, T, ivs)
        rows += [dict(T=T, F=F, DF=DF, K=k, price=c, iv=v) for k, c, v in zip(K, prices, ivs)]
    return pd.DataFrame(rows)


def _fmt_params(est, fmt=".4f", keys=PARAMS):
    return " ".join(f"{k}={est[k]:{fmt}}" for k in keys)


def _param_line(label, est, true=None):
    cells = _fmt_params(est, "8.4f")
    extra = f" | IV RMSE {est['iv_rmse_approx'] * 100:.4f} vol pts | Feller ratio {est['feller_ratio']:.3f}"
    if true is not None:
        rel = max(abs(est[k] / true[k] - 1) for k in PARAMS)
        extra += f" | max rel. param error {rel:.1e}"
    print(f"  {label:<26} {cells}{extra}")


def run_synthetic():
    s = config.CAL_SYNTH
    true = s["true"]
    print("Extension, synthetic recovery test (true = Trap Table 1 parameters; Feller ratio "
          f"{2 * true['kappa'] * true['theta'] / true['xi'] ** 2:.3f})")
    print(f"  {'true':<26} " + _fmt_params(true, "8.4f"))

    q = synthetic_quotes()
    est = calibrate(q)
    _param_line("noise-free", est, true)
    rel = max(abs(est[k] / true[k] - 1) for k in PARAMS)
    print(f"  -> noise-free recovery: max rel. error {rel:.1e} (tol {s['tol_param_rel']}), IV RMSE "
          f"{est['iv_rmse_approx']:.1e} (tol {s['tol_iv_rmse']})  "
          f"{'PASS' if rel <= s['tol_param_rel'] and est['iv_rmse_approx'] <= s['tol_iv_rmse'] else 'FAIL'}")

    rows = []
    for feller in (False, True):
        for seed in range(s["noise_seeds"]):
            est = calibrate(synthetic_quotes(noise_seed=config.SEED + seed), feller=feller,
                            seed=config.SEED + seed)
            est.update(feller=feller, seed=seed)
            rows.append(est)
            _param_line(f"noise {s['noise_iv'] * 100:.2f}vp seed {seed}{' +Feller' if feller else ''}",
                        est, true)
    df = pd.DataFrame(rows)
    for feller, g in df.groupby("feller"):
        print(f"  {'with' if feller else 'without'} Feller penalty, mean +/- sd over "
              f"{len(g)} seeds: " + "  ".join(f"{k} {g[k].mean():.3f}+/-{g[k].std():.3f}" for k in PARAMS)
              + f"  | IV RMSE {g['iv_rmse_approx'].mean() * 100:.3f} vp")
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    df.to_csv(os.path.join(config.RESULTS_DIR, "calib_synthetic.csv"), index=False)
    return df


# ---------------------------------------------------------------------------
# 5. NIFTY: NSE F&O bhavcopy (UDiFF) -> quotes
# ---------------------------------------------------------------------------
BHAV_COLS = ("TradDt", "TckrSymb", "XpryDt", "StrkPric", "OptnTp", "UndrlygPric", "TtlTradgVol")


def load_nse(path):
    """Read an NSE F&O bhavcopy (UDiFF columns) and keep the index's options."""
    cfg = config.NIFTY
    wanted = BHAV_COLS + (cfg["price_col"],)
    raw = pd.read_csv(path, usecols=lambda c: c.strip() in wanted)   # only the columns used below
    raw.columns = [c.strip() for c in raw.columns]
    missing = [c for c in wanted if c not in raw.columns]
    if missing:
        raise ValueError(f"{path}: not an NSE F&O bhavcopy (missing columns {missing}). "
                         "Expected the UDiFF format 'BhavCopy_NSE_FO_..._F_0000.csv'.")
    d = raw[(raw["TckrSymb"].str.strip() == cfg["symbol"]) & raw["OptnTp"].isin(["CE", "PE"])].copy()
    d = pd.DataFrame(dict(date=pd.to_datetime(d["TradDt"]), expiry=pd.to_datetime(d["XpryDt"]),
                          K=d["StrkPric"].astype(float), type=d["OptnTp"],
                          price=d[cfg["price_col"]].astype(float), volume=d["TtlTradgVol"].astype(float),
                          spot=d["UndrlygPric"].astype(float)))
    return d


def tbill_zero_rate(curve, T):
    """Continuously compounded zero rate at T (years) from a T-bill curve.
    curve = dict(flat=r) or dict(days=(...), ytm=(...)). A d-day bill with yield y costs
    100 / (1 + y*d/365), so its zero rate is ln(1 + y*d/365) / (d/365). Linear in T between the
    bills, flat outside them."""
    if "flat" in curve:
        return curve["flat"]
    t = np.array(curve["days"]) / 365.0
    z = np.log(1 + np.array(curve["ytm"]) * t) / t
    return float(np.interp(T, t, z))


def rate_curve(trade_date):
    """The T-bill curve configured for this trade date (config.NIFTY['tbill'])."""
    key = pd.Timestamp(trade_date).strftime("%Y-%m-%d")
    if key not in config.NIFTY["tbill"]:
        raise KeyError(f"no T-bill curve for {key} in config.NIFTY['tbill']; add the RBI auction yields "
                       "for that date, or set df_method='parity'")
    return config.NIFTY["tbill"][key]


def discount_curve(d, synth=None):
    """The curve build_quotes takes for this file: flat at the synthetic file's own r, the T-bill
    curve of the trade date (df_method 'tbill'), or None (df_method 'parity')."""
    if synth is not None:
        return dict(flat=synth["r"])
    if config.NIFTY["df_method"] == "tbill":
        return rate_curve(d["date"].iloc[0])
    return None


def build_quotes(d, curve=None, **filters):
    """Filters (D20), forward + DF per expiry, OTM options as calls, IVs.
    curve given (df_method 'tbill'): DF = exp(-z(T) T) from the T-bill curve and, from put-call parity
    C - P = DF (F - K), F = average over the parity strikes of K + (C - P) / DF.
    curve None (df_method 'parity'): regress C - P on K, slope = -DF, intercept = DF F.
    filters: overrides of config.NIFTY for this call, e.g. min_volume=100 (robustness runs)."""
    cfg = {**config.NIFTY, **filters}
    spot = d["spot"].median()
    d = d.assign(days=(d["expiry"] - d["date"]).dt.days)
    d = d[(d["volume"] >= cfg["min_volume"]) & (d["price"] >= cfg["min_price"])
          & d["days"].between(cfg["min_days"], cfg["max_days"])]
    rows, fwd = [], []
    for expiry, g in d.groupby("expiry"):
        T = g["days"].iloc[0] / 365.0
        c = g[g["type"] == "CE"].set_index("K")["price"]
        p = g[g["type"] == "PE"].set_index("K")["price"]
        both = c.index.intersection(p.index)
        both = both[np.abs(both / spot - 1) <= cfg["parity_band"]]
        if len(both) < 3:
            continue
        # C - P = DF*F - DF*K  ->  regress (C - P) on K: slope = -DF, intercept = DF*F
        cp = (c[both] - p[both]).to_numpy()
        slope, intercept = np.polyfit(both.to_numpy(), cp, 1)
        DF_parity = -slope
        if curve is None:
            DF = DF_parity
            F = intercept / DF
            if not (0.8 < DF <= 1.0 + 1e-6):
                continue
            F_sd = np.nan
        else:
            DF = np.exp(-tbill_zero_rate(curve, T) * T)
            F_k = both.to_numpy() + cp / DF          # one forward estimate per parity strike
            F, F_sd = F_k.mean(), F_k.std(ddof=1)
        fwd.append(dict(expiry=expiry, T=T, F=F, DF=DF, n_parity=len(both), F_sd=F_sd,
                        DF_parity=DF_parity))
        for K in sorted(set(c.index) | set(p.index)):
            if not (cfg["moneyness"][0] <= K / F <= cfg["moneyness"][1]):
                continue
            if K >= F and K in c.index:
                price = c[K]
            elif K < F and K in p.index:
                price = p[K] + DF * (F - K)        # OTM put -> call by parity
            else:
                continue
            iv = implied_vol(price, F, DF, K, T)
            if np.isfinite(iv):
                rows.append(dict(expiry=expiry, T=T, F=F, DF=DF, K=K, price=price, iv=iv))
    return pd.DataFrame(rows), pd.DataFrame(fwd), spot


def write_synthetic_bhavcopy(path):
    """A fake bhavcopy in the NSE UDiFF layout, priced by Heston with known parameters, prices
    rounded to the tick. Exercises load_nse -> build_quotes -> calibrate end to end."""
    s = config.NIFTY["synth"]
    x = [s["true"][k] for k in PARAMS]
    date = pd.Timestamp(s["trade_date"])
    rows = []
    for days in s["expiry_days"]:
        T = days / 365.0
        F, DF = s["spot"] * np.exp((s["r"] - s["q"]) * T), np.exp(-s["r"] * T)
        step = s["strike_step"] * (2 if days > 100 else 1)
        K = np.arange(np.floor(0.8 * s["spot"] / step) * step, 1.2 * s["spot"] + step, step)
        calls = call_prices(x, F, DF, K, T)
        puts = calls - DF * (F - K)
        for k, cv, pv in zip(K, calls, puts):
            for typ, v in (("CE", cv), ("PE", pv)):
                rows.append(dict(TradDt=date.date(), TckrSymb="NIFTY", XpryDt=(date + pd.Timedelta(days=days)).date(),
                                 StrkPric=k, OptnTp=typ, ClsPric=np.round(max(v, 0.0) / s["tick"]) * s["tick"],
                                 UndrlygPric=s["spot"], TtlTradgVol=100))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def calibrate_file(path, label, true=None, synth=None):
    d = load_nse(path)
    curve = discount_curve(d, synth)
    quotes, fwd, spot = build_quotes(d, curve)
    if curve is not None and "source" in curve:
        print(f"{label}: discount factors from {curve['source']}")
    print(f"{label}: {os.path.basename(path)} | trade date {d['date'].iloc[0].date()} | spot {spot:.2f} | "
          f"{len(quotes)} quotes on {len(fwd)} expiries")
    for _, f in fwd.iterrows():
        line = (f"    expiry {f['expiry'].date()} T={f['T']:.4f}: F={f['F']:.2f} (sd over strikes {f['F_sd']:.2f}) "
                f"DF={f['DF']:.6f} [parity-regression DF {f['DF_parity']:.6f}] ({f['n_parity']} parity strikes)")
        if synth is not None:
            line += (f" | true F={synth['spot'] * np.exp((synth['r'] - synth['q']) * f['T']):.2f} "
                     f"DF={np.exp(-synth['r'] * f['T']):.6f}")
        print(line)
    results = []
    for feller in (False, True):
        est = calibrate(quotes, feller=feller)
        est["feller"] = feller
        _param_line("calibrated" + (" +Feller" if feller else ""), est, true)
        results.append(est)
    # exact IV RMSE (inverted model prices) and per-expiry fit, saved for the plots / write-up
    quotes = quotes.assign(iv_model=model_ivs(results[0], quotes))
    err = quotes["iv_model"] - quotes["iv"]
    print(f"    exact IV RMSE (no Feller fit): {iv_rmse(err) * 100:.4f} vol pts; per expiry: "
          + ", ".join(f"{d * 365:.0f}d {iv_rmse(e) * 100:.3f}"
                      for d, e in err.groupby(quotes["T"])))
    slug = "nifty_synthetic" if synth is not None else os.path.splitext(os.path.basename(path))[0]
    quotes.to_csv(os.path.join(config.RESULTS_DIR, f"calib_{slug}_quotes.csv"), index=False)
    pd.DataFrame(results).to_csv(os.path.join(config.RESULTS_DIR, f"calib_{slug}_params.csv"),
                                 index=False)
    return quotes, fwd, results


def run_nifty():
    s = config.NIFTY["synth"]
    synth_path = os.path.join("data_synthetic", "BhavCopy_SYNTHETIC_NIFTY.csv")
    write_synthetic_bhavcopy(synth_path)
    print("NIFTY pipeline, end-to-end test on a synthetic bhavcopy (true parameters known):")
    print(f"  {'true':<26} " + _fmt_params(s["true"], "8.4f"))
    out = {"synthetic": calibrate_file(synth_path, "  synthetic", true=s["true"], synth=s)}

    files = sorted(glob.glob(config.NIFTY["data_glob"]))
    if not files:
        print("\nNo real NSE file in data/ yet: download the F&O bhavcopy (UDiFF CSV) for one trading "
              "day from nseindia.com (All Reports -> Derivatives -> F&O - UDiFF Common Bhavcopy Final), "
              "unzip it into data/, and rerun `python run.py calibrate plots`.")
    for f in files:
        print()
        out[f] = calibrate_file(f, "  NIFTY")
    return out


def _main_file():
    """The NIFTY file the extension stages work on: the first CSV in data/."""
    return sorted(glob.glob(config.NIFTY["data_glob"]))[0]


def run_robustness():
    """Stability of the NIFTY fit (2026-12-07): the main file with a stricter volume filter (drops the
    thinly traded long expiry), and two other trade dates. No Feller penalty. -> calib_robustness.csv"""
    cfg = config.NIFTY
    main = _main_file()
    cases = [("main", main, cfg["min_volume"]),
             (f"volume>={cfg['robust_min_volume']}", main, cfg["robust_min_volume"])]
    cases += [("other day", f, cfg["min_volume"]) for f in cfg["robust_files"]]
    rows = []
    print("NIFTY robustness (no Feller penalty):")
    for label, path, vol in cases:
        d = load_nse(path)
        quotes, fwd, spot = build_quotes(d, discount_curve(d), min_volume=vol)
        est = calibrate(quotes)
        short = quotes[quotes["T"] == quotes["T"].min()]
        atm = short.loc[(short["K"] / short["F"] - 1).abs().idxmin(), "iv"]
        row = dict(case=label, date=d["date"].iloc[0].date(), min_volume=vol, spot=spot,
                   n_quotes=len(quotes), n_expiries=fwd.shape[0],
                   days_min=round(quotes["T"].min() * 365), days_max=round(quotes["T"].max() * 365),
                   **{k: est[k] for k in PARAMS}, sqrt_v0=np.sqrt(est["v0"]), sqrt_theta=np.sqrt(est["theta"]),
                   atm_iv_shortest=atm, iv_rmse=iv_rmse(model_ivs(est, quotes) - quotes["iv"].to_numpy()),
                   feller_ratio=est["feller_ratio"], seconds=est["seconds"])
        rows.append(row)
        print(f"  {label:<14} {row['date']} vol>={vol:<4} {len(quotes)} quotes, {fwd.shape[0]} expiries "
              f"({row['days_min']}-{row['days_max']} d) | " + _fmt_params(est)
              + f" | sqrt(v0)={row['sqrt_v0']:.4f} sqrt(theta)={row['sqrt_theta']:.4f} | ATM IV {atm:.4f}"
              f" | IV RMSE {row['iv_rmse'] * 100:.3f} vp | Feller {row['feller_ratio']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(config.RESULTS_DIR, "calib_robustness.csv"), index=False)
    return df


def run_kappa_diagnostics():
    """Why does kappa sit at its upper bound on NIFTY? (2026-12-07)
    (1) kappa profile: fix kappa on a grid, fit the other four; a flat curve = kappa not identified.
    (2) free fit with the kappa bound raised to 50. (3) free fit without expiries under 21 days.
    -> calib_kappa_profile.csv, calib_kappa_checks.csv"""
    cfg = config.NIFTY
    main = _main_file()
    d = load_nse(main)
    curve = discount_curve(d)
    quotes, _, _ = build_quotes(d, curve)
    rows = []
    print(f"kappa profile on {os.path.basename(main)} ({len(quotes)} quotes): fix kappa, fit theta, xi, rho, v0")
    for kap in cfg["kappa_grid"]:
        est = calibrate(quotes, kappa=kap)
        rows.append(est)
        print(f"  kappa={kap:6.2f}: " + _fmt_params(est, keys=PARAMS[1:])
              + f" | IV RMSE ~{est['iv_rmse_approx'] * 100:.3f} vp")
    pd.DataFrame(rows).to_csv(os.path.join(config.RESULTS_DIR, "calib_kappa_profile.csv"), index=False)

    checks = []
    kappa_lo = config.CAL_BOUNDS["kappa"][0]
    for label, bounds, filters in (
            (f"kappa bound {cfg['kappa_wide_hi']:g}", dict(kappa=(kappa_lo, cfg["kappa_wide_hi"])), {}),
            (f"expiries >= {cfg['long_min_days']} d", {}, dict(min_days=cfg["long_min_days"]))):
        q, fwd, _ = build_quotes(d, curve, **filters)
        est = calibrate(q, bounds=bounds)
        est.update(case=label, n_quotes=len(q), n_expiries=len(fwd),
                   iv_rmse=iv_rmse(model_ivs(est, q) - q["iv"].to_numpy()))
        checks.append(est)
        print(f"  {label:<18} {len(q)} quotes, {len(fwd)} expiries | " + _fmt_params(est)
              + f" | IV RMSE {est['iv_rmse'] * 100:.3f} vp | Feller {est['feller_ratio']:.3f}")
    pd.DataFrame(checks).to_csv(os.path.join(config.RESULTS_DIR, "calib_kappa_checks.csv"), index=False)


def run_fixed_kappa():
    """Calibrate the main NIFTY file with kappa fixed at the value estimated from 2020-2024 history
    (config.NIFTY['kappa_fixed']), fitting theta, xi, rho, v0. -> calib_fixedkappa_quotes/params.csv"""
    cfg = config.NIFTY
    main = _main_file()
    d = load_nse(main)
    quotes, _, _ = build_quotes(d, discount_curve(d))
    est = calibrate(quotes, kappa=cfg["kappa_fixed"])
    quotes = quotes.assign(iv_model=model_ivs(est, quotes))
    err = quotes["iv_model"] - quotes["iv"]
    est["iv_rmse"] = iv_rmse(err)
    print(f"NIFTY {os.path.basename(main)} with kappa FIXED at {cfg['kappa_fixed']} (from 2020-2024 history):")
    print("  " + _fmt_params(est) + f" | sqrt(v0)={np.sqrt(est['v0']):.4f} "
          f"sqrt(theta)={np.sqrt(est['theta']):.4f} | Feller ratio {est['feller_ratio']:.3f}")
    print(f"  exact IV RMSE {est['iv_rmse'] * 100:.3f} vol pts; per expiry: "
          + ", ".join(f"{t * 365:.0f}d {iv_rmse(e) * 100:.2f}" for t, e in err.groupby(quotes["T"])))
    quotes.to_csv(os.path.join(config.RESULTS_DIR, "calib_fixedkappa_quotes.csv"), index=False)
    pd.DataFrame([est]).to_csv(os.path.join(config.RESULTS_DIR, "calib_fixedkappa_params.csv"), index=False)
    return est


def run_calibration():
    check_pricer()
    print()
    run_synthetic()
    print()
    run_nifty()
