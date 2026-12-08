"""
Figures for the write-up (static PNGs in results/). `python run.py plots`

  trap_tables.png   Trap Tables 1 & 2: prices vs maturity (top) and gaps to H2 (bottom)
  calib_smiles.png  NIFTY-format calibration (synthetic file): market vs fitted implied vols per expiry
  calib_smiles_nifty_<date>.png  same for each real NSE file in data/
  calib_kappa_profile.png  NIFTY: fit quality and parameters with kappa held fixed (identifiability)
  calib_smiles_nifty_fixedkappa.png  NIFTY fit with kappa fixed from history
  ts_iv30.png  training-window history of the 30-day ATM implied vol (timeseries.py)
  calib_params.png  synthetic recovery with IV noise: parameter scatter over seeds (identifiability)

Colors: the dataviz reference palette's first categorical slots, in fixed order; every series
also has its own line style / marker, so identity never rests on color alone.
"""

import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e6e5e1", "#fcfcfb"
OUT = config.RESULTS_DIR


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _end_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=9, color=INK2)
    ax.plot([x], [y], "o", ms=4, color=color)


def _save(fig, name):
    """Lay out, write results/<name> as PNG, close."""
    fig.tight_layout()
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"saved {path}")


def plot_trap():
    df = pd.read_csv(os.path.join(OUT, "trap_tables.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, facecolor=SURFACE,
                             gridspec_kw=dict(height_ratios=[3, 2]))
    for col, (name, g) in enumerate(df.groupby("table")):
        T = g["T"].to_numpy()
        ax = axes[0, col]
        _style(ax)
        ax.plot(T, g["H2_ours"], "-", lw=2, color=BLUE, label="H2 (phi2), ours")
        ax.plot(T, g["H1_cm"], "--", lw=2, color=ORANGE, label="H1 (phi1), ours, Carr-Madan")
        ax.plot(T, g["H2_paper"], "s", ms=8, mfc="none", mec=BLUE, mew=1.5, label="H2, printed")
        ax.plot(T, g["H1_paper"], "^", ms=8, mfc="none", mec=ORANGE, mew=1.5, label="H1, printed")
        _end_label(ax, T[-1], g["H2_ours"].iloc[-1], "H2", BLUE)
        _end_label(ax, T[-1], g["H1_cm"].iloc[-1], "H1", ORANGE)
        ax.set_title(f"Trap {name.replace('Table', 'Table ')}: ATM call, % of spot",
                     loc="left", fontsize=11, color=INK)
        ax.set_xlim(0.5, 16.2)

        ax = axes[1, col]
        _style(ax)
        ax.axhline(0, color=MUTED, lw=1)
        se2 = 2 * g["MC_qe_se"]
        ax.fill_between(T, -se2, se2, color=AQUA, alpha=0.15, lw=0, label="our MC (QE) +/- 2 SE band")
        ax.plot(T, g["MC_qe"] - g["H2_ours"], "o-", ms=5, lw=1.5, color=AQUA, label="our MC (QE) - H2")
        ax.plot(T, g["MC_paper"] - g["H2_ours"], "D:", ms=5, lw=1.5, color=BLUE, label="printed MC - H2")
        ax.plot(T, g["MC_milstein"] - g["H2_ours"], "v--", ms=5, lw=1.5, color=ORANGE,
                label="our MC (Milstein + floor) - H2")
        ax.set_xlabel("maturity T (years)", color=INK2, fontsize=9)
        ax.set_title("Monte Carlo minus H2", loc="left", fontsize=10, color=INK)
    axes[0, 0].set_ylabel("price (% of spot)", color=INK2, fontsize=9)
    axes[1, 0].set_ylabel("difference (% of spot)", color=INK2, fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[1, 0].legend(frameon=False, fontsize=8, loc="lower left")
    _save(fig, "trap_tables.png")


def _plot_smiles(quotes_csv, name, market_label, title=None):
    """Market vs fitted implied vols, one panel per expiry."""
    q = pd.read_csv(quotes_csv, parse_dates=["expiry"])
    exps = sorted(q["expiry"].unique())
    ncol = 4
    nrow = int(np.ceil(len(exps) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 3.0 * nrow), facecolor=SURFACE, squeeze=False)
    for ax, e in zip(axes.flat, exps):
        g = q[q["expiry"] == e].sort_values("K")
        _style(ax)
        x = np.log(g["K"] / g["F"])
        ax.plot(x, 100 * g["iv"], "o", ms=4, mfc="none", mec=BLUE, label=market_label)
        ax.plot(x, 100 * g["iv_model"], "-", lw=2, color=ORANGE, label="Heston fit")
        rmse = 100 * np.sqrt(np.nanmean((g["iv_model"] - g["iv"]) ** 2))
        ax.set_title(f"T = {g['T'].iloc[0] * 365:.0f} days  (RMSE {rmse:.2f} vol pts)", loc="left",
                     fontsize=9, color=INK)
        ax.set_xlabel("log-moneyness ln(K/F)", color=INK2, fontsize=8)
    for ax in list(axes.flat)[len(exps):]:
        ax.axis("off")
    axes[0, 0].set_ylabel("implied vol (%)", color=INK2, fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=8)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    _save(fig, name)


def plot_calibration():
    smiles = os.path.join(OUT, "calib_nifty_synthetic_quotes.csv")
    if os.path.exists(smiles):
        _plot_smiles(smiles, "calib_smiles.png", "market (synthetic)")
    for f in sorted(glob.glob(os.path.join(OUT, "calib_fo_*_quotes.csv"))):
        day = os.path.basename(f)[len("calib_fo_"):-len("_quotes.csv")]
        _plot_smiles(f, f"calib_smiles_nifty_{day}.png", "NIFTY market (NSE close)",
                     f"NIFTY options {day}: market implied vols vs Heston fit (no Feller penalty)")

    synth = os.path.join(OUT, "calib_synthetic.csv")
    if os.path.exists(synth):
        df = pd.read_csv(synth)
        true = config.CAL_SYNTH["true"]
        pairs = (("kappa", "theta"), ("xi", "rho"), ("kappa", "xi"))
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), facecolor=SURFACE)
        for ax, (a, b) in zip(axes, pairs):
            _style(ax)
            for feller, color, mk, lab in ((False, BLUE, "o", "no Feller penalty"),
                                           (True, ORANGE, "^", "with Feller penalty")):
                g = df[df["feller"] == feller]
                ax.plot(g[a], g[b], mk, ms=8, mfc="none", mec=color, mew=1.5, label=lab)
            ax.plot([true[a]], [true[b]], "*", ms=14, color=INK, label="true")
            ax.set_xlabel(a, color=INK2)
            ax.set_ylabel(b, color=INK2)
        axes[0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"Recovered parameters, {config.CAL_SYNTH['noise_seeds']} seeds of "
                     f"{config.CAL_SYNTH['noise_iv'] * 100:.2f} vol-pt IV noise", x=0.01, ha="left",
                     fontsize=11, color=INK)
        _save(fig, "calib_params.png")


def plot_fixed_kappa():
    f = os.path.join(OUT, "calib_fixedkappa_quotes.csv")
    if os.path.exists(f):
        _plot_smiles(f, "calib_smiles_nifty_fixedkappa.png", "NIFTY market (NSE close)",
                     f"NIFTY options, kappa fixed at {config.NIFTY['kappa_fixed']:g} from 2020-2024 history: "
                     "market vs Heston fit")


def plot_ts():
    """Training-window history of the 30-day ATM implied vol, with the fitted long-run levels."""
    f = os.path.join(OUT, "ts_v30_daily.csv")
    if not os.path.exists(f):
        return
    s = pd.read_csv(f, parse_dates=["date"]).sort_values("date")
    fig, ax = plt.subplots(figsize=(12, 3.8), facecolor=SURFACE)
    _style(ax)
    ax.plot(s["date"], 100 * s["iv30"], "-", color=BLUE, lw=1.2, label="30-day ATM implied vol (NSE close)")
    est = os.path.join(OUT, "ts_kappa_estimates.csv")
    if os.path.exists(est):
        e = pd.read_csv(est).set_index("case")
        for case, color, ls, lab in (("all, every 21 days", ORANGE, "--", "long-run level, 2020-24"),
                                     ("no 2020, every 21 days", AQUA, ":", "long-run level, 2021-24")):
            if case in e.index:
                ax.axhline(100 * np.sqrt(e.loc[case, "theta"]), color=color, ls=ls, lw=2,
                           label=f"{lab}: sqrt(theta) = {100 * np.sqrt(e.loc[case, 'theta']):.1f}%")
    ax.set_yscale("log")
    ax.set_yticks([8, 10, 15, 20, 30, 50, 90])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylabel("implied vol (%, log scale)", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("NIFTY 30-day ATM implied vol, training window (2025 on held out for the strategy test)",
                 loc="left", fontsize=11, color=INK)
    _save(fig, "ts_iv30.png")


def plot_kappa_profile():
    """kappa profile on the NIFTY file: fit quality and the other parameters as kappa is held fixed."""
    path_csv = os.path.join(OUT, "calib_kappa_profile.csv")
    if not os.path.exists(path_csv):
        return
    df = pd.read_csv(path_csv).sort_values("kappa")
    panels = (("iv_rmse_approx", "IV RMSE (vol pts)", 100), ("theta", "theta (long-run variance)", 1),
              ("xi", "xi (vol of vol)", 1), ("rho", "rho", 1), ("v0", "v0 (current variance)", 1))
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4), facecolor=SURFACE)
    for ax, (col, lab, scale) in zip(axes, panels):
        _style(ax)
        ax.plot(df["kappa"], scale * df[col], "o-", color=BLUE, ms=5, lw=1.8)
        ax.axvline(config.CAL_BOUNDS["kappa"][1], color=MUTED, lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("kappa (held fixed)", color=INK2, fontsize=9)
        ax.set_title(lab, loc="left", fontsize=10, color=INK)
    axes[0].text(config.CAL_BOUNDS["kappa"][1] * 1.08, axes[0].get_ylim()[1], "bound", color=MUTED,
                 fontsize=8, va="top")
    fig.suptitle("NIFTY 2026-12-04, kappa profile: kappa x100 changes the fit by about 0.2 vol pts; "
                 "theta and xi move to compensate, rho and v0 hardly move", x=0.01, ha="left", fontsize=11, color=INK)
    _save(fig, "calib_kappa_profile.png")


def run_plots():
    plot_trap()
    plot_calibration()
    plot_kappa_profile()
    plot_fixed_kappa()
    plot_ts()
