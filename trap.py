"""
Albrecher, Mayer, Schoutens, Tistaert (2007), Tables 1 & 2: Build 4 skeleton + claims C2-C4.

Rows per maturity T = 1..15 (ATM call as % of spot, K = S0 by Decision D18):
  H1  phi1 (original form), priced like the paper: Carr-Madan, alpha = 0.75, overflow-safe phi1
      so the branch cut is the ONLY error; also by P1/P2 (a different contour) as a robustness row
  H2  phi2 ("little trap" form), P1/P2 (= Carr-Madan to ~2e-9)
  MC  our Monte Carlo (QE, full truncation, the authors' Milstein + floor), from results/
C2  H2 vs printed H2;  C3  H1 = H2 before t*, H1 diverges after;  C4  t* (Prop. 2) vs printed,
plus a numerical check of Prop. 2: the first maturity at which phi1's log jumps on the contour.
"""

import csv
import os

import numpy as np

import config
import targets
from checks import _cd, _riccati_ode, _verdict
from heston import heston_price, heston_price_cm, trap_tstar
from mc import load_or_simulate

TABLES = (
    ("Table1", config.TRAP_TABLE1, targets.TRAP_TABLE1_H1, targets.TRAP_TABLE1_H2,
     targets.TRAP_TABLE1_MC, targets.TRAP_TSTAR_TABLE1),
    ("Table2", config.TRAP_TABLE2, targets.TRAP_TABLE2_H1, targets.TRAP_TABLE2_H2,
     targets.TRAP_TABLE2_MC, targets.TRAP_TSTAR_TABLE2),
)


def _args(p, T, K):
    return (p["S0"], K, T, p["r"], p["q"], p["kappa"], p["theta"], p["xi"], p["rho"], p["v0"])


def strike(p, T, rule=config.TRAP_STRIKE):
    """ATM strike: K = S0 ("spot", Decision D18 for A1) or the forward S0*e^{(r-q)T} ("forward")."""
    if rule == "spot":
        return p["S0"]
    return p["S0"] * np.exp((p["r"] - p["q"]) * T)


def compute_table(p):
    """Our rows for one parameter set, as arrays over config.TRAP_MATURITIES."""
    out = {k: [] for k in ("h1_cm", "h1_p12", "h2", "h2_fwd")}
    for T in config.TRAP_MATURITIES:
        K = strike(p, T)
        out["h1_cm"].append(heston_price_cm(*_args(p, T, K), alpha=config.TRAP_ALPHA,
                                            trap=False, safe=True))
        out["h1_p12"].append(heston_price(*_args(p, T, K), trap=False, safe=True))
        out["h2"].append(heston_price(*_args(p, T, K)))
        out["h2_fwd"].append(heston_price(*_args(p, T, strike(p, T, "forward"))))
    return {k: np.array(v) for k, v in out.items()}


def mc_rows(name, p):
    """Our MC prices and SEs at the D18 strike on the main grid, per scheme."""
    res = load_or_simulate(name, p)
    gm = list(res["grids"]).index(config.MC_MAIN_GRID)
    ki = 0 if config.TRAP_STRIKE == "spot" else 1
    return {s: (res["price"][gm, si, :, ki], res["se"][gm, si, :, ki])
            for si, s in enumerate(res["schemes"])}


def onset(p, T_lo, T_hi, umax):
    """First maturity on a grid at which phi1's log has jumped (n != 0) somewhere on the
    Carr-Madan contour u - (alpha+1)i, u in (0, umax].
    n = (C1 - C2) / (-2 pi i * 2 kappa theta / xi^2), with C2 from the stable form
    (checked against the step-by-step ODE on this contour in check_contour)."""
    cfg = config.CHECK_TRAP
    u = np.linspace(umax / cfg["onset_nu"], umax, cfg["onset_nu"]) - (config.TRAP_ALPHA + 1) * 1j
    jump = -2j * np.pi * 2 * p["kappa"] * p["theta"] / p["xi"] ** 2
    for T in np.arange(T_lo, T_hi + 1e-12, cfg["onset_dt"]):
        C1, _ = _cd(p, u, T, trap=False, safe=True)
        C2, _ = _cd(p, u, T, trap=True)
        n = np.round(((C1 - C2) / jump).real)
        if np.any(n != 0):
            return T, u[np.argmax(n != 0)].real
    return np.nan, np.nan


def check_contour(p):
    """phi2 on the Carr-Madan contour vs the step-by-step ODE (Card 3, check 3, on this contour)."""
    u = np.linspace(0.05, 100.0, 400) - (config.TRAP_ALPHA + 1) * 1j
    taus = config.CHECK_RICCATI["ode_taus"]
    Co, Do = _riccati_ode(p, u, taus)
    err = 0.0
    for k, T in enumerate(taus):
        C2, D2 = _cd(p, u, T)
        err = max(err, np.max(np.abs(C2 - Co[k]) + np.abs(D2 - Do[k])))
    return err


def report(name, p, ph1, ph2, pmc, ptstar):
    cfg = config.CHECK_TRAP
    Ts = np.array(config.TRAP_MATURITIES)
    ph1, ph2, pmc = map(np.array, (ph1, ph2, pmc))
    ours = compute_table(p)
    mc = mc_rows(name, p)
    tstar, cond = trap_tstar(p["kappa"], p["xi"], p["rho"], config.TRAP_ALPHA)

    print(f"Trap {name} | K = {'S0' if config.TRAP_STRIKE == 'spot' else 'forward'} (D18) | "
          f"alpha = {config.TRAP_ALPHA} | Feller ratio {2 * p['kappa'] * p['theta'] / p['xi'] ** 2:.3f}")
    print(f"  {'T':>3} | {'H1 paper':>8} {'H1 CM':>8} {'H1 P1P2':>8} | {'H2 paper':>8} {'H2 ours':>8} | "
          f"{'MC paper':>8} {'MC QE':>8} {'+/-SE':>6} {'MC Milst':>8} | {'H2 fwd-K':>8}")
    qe, qse = mc["qe"]
    mil = mc["milstein"][0]
    for j, T in enumerate(Ts):
        print(f"  {T:3d} | {ph1[j]:8.4f} {ours['h1_cm'][j]:8.4f} {ours['h1_p12'][j]:8.4f} | "
              f"{ph2[j]:8.4f} {ours['h2'][j]:8.4f} | {pmc[j]:8.4f} {qe[j]:8.4f} {qse[j]:6.4f} "
              f"{mil[j]:8.4f} | {ours['h2_fwd'][j]:8.4f}")

    # C2: H2 vs the printed H2, and vs our MC
    d2 = ours["h2"] - ph2
    c2a = np.max(np.abs(d2)) <= cfg["tol_h2"]
    print(f"\n  C2a  H2 ours - printed: max |diff| {np.max(np.abs(d2)):.4f} (tol {cfg['tol_h2']})  {_verdict(c2a)}")
    for s, (m, se) in mc.items():
        within = np.sum(np.abs(m - ours["h2"]) <= 2 * se)
        print(f"  C2b  our MC ({s:>8}) vs H2: {within}/{len(Ts)} within 2 SE, "
              f"mean diff {np.mean(m - ours['h2']):+.4f}")
    print(f"       paper's MC vs our H2: mean diff {np.mean(pmc - ours['h2']):+.4f}")

    # C3: H1 equals H2 before t*, diverges after
    stable = Ts < tstar
    gap = (ours["h1_cm"] - ours["h2"]) / ours["h2"]
    if stable.any():
        s1 = np.max(np.abs(ours["h1_cm"][stable] - ours["h2"][stable]))
        s2 = np.max(np.abs(ours["h1_cm"][stable] - ph1[stable]))
        print(f"  C3   stable region T < t* ({stable.sum()} maturities): max |H1 - H2| {s1:.4f}, "
              f"max |H1 ours - H1 printed| {s2:.4f} (tol {cfg['tol_stable']})  "
              f"{_verdict(max(s1, s2) <= cfg['tol_stable'])}")
    else:
        print(f"  C3   stable region: none of T = 1..15 is below t* = {tstar:.2f}")
    moved = np.abs(gap) > 1e-4
    print(f"  C3   divergence at T=15: (H1 - H2)/H2 = {gap[-1]:+.1%} (needs > {cfg['divergence']:.0%} "
          f"in size)  {_verdict(abs(gap[-1]) > cfg['divergence'])};  first T with |gap| > 0.01%: "
          f"{Ts[np.argmax(moved)] if moved.any() else '-'}")
    un = ~stable
    print(f"       (informational) unstable region, our H1 (CM) vs printed H1: max |diff| "
          f"{np.max(np.abs(ours['h1_cm'][un] - ph1[un])):.4f}; P1/P2-contour H1 vs printed: "
          f"{np.max(np.abs(ours['h1_p12'][un] - ph1[un])):.4f}")

    # C4: threshold maturity
    print(f"  C4   t* (Prop. 2, alpha {config.TRAP_ALPHA}) = {tstar:.4f} vs printed {ptstar} "
          f"(conditions hold: {cond})  {_verdict(cond and abs(tstar - ptstar) <= cfg['tol_tstar'])}")
    T_lo, T_hi = cfg["onset_T"][name]
    for umax in cfg["onset_umax"]:
        T_on, u_on = onset(p, T_lo, T_hi, umax)
        print(f"       numerical onset of phi1's log jump on the contour, u <= {umax:6.0f}: "
              f"T = {T_on:.3f} (first at u = {u_on:.1f})")
    print(f"       phi2 on the contour vs step-by-step ODE: max err {check_contour(p):.1e}")
    return ours, mc


def save_csv(rows):
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    path = os.path.join(config.RESULTS_DIR, "trap_tables.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["table", "T", "H1_paper", "H1_cm", "H1_p1p2", "H2_paper", "H2_ours", "MC_paper",
                    "MC_qe", "MC_qe_se", "MC_ft", "MC_milstein", "H2_fwdK"])
        for name, ph1, ph2, pmc, ours, mc in rows:
            for j, T in enumerate(config.TRAP_MATURITIES):
                w.writerow([name, T, ph1[j], ours["h1_cm"][j], ours["h1_p12"][j], ph2[j],
                            ours["h2"][j], pmc[j], mc["qe"][0][j], mc["qe"][1][j], mc["ft"][0][j],
                            mc["milstein"][0][j], ours["h2_fwd"][j]])
    print(f"\nsaved {path}")


def run_trap():
    rows = []
    for name, p, ph1, ph2, pmc, ptstar in TABLES:
        print("\n" + "=" * 100)
        ours, mc = report(name, p, ph1, ph2, pmc, ptstar)
        rows.append((name, ph1, ph2, pmc, ours, mc))
    save_csv(rows)
