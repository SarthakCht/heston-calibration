"""
Known-answer tests for the pricer, plus the cut-off test for assumption I1.

  C5  xi -> 0 and v0 = theta  =>  Black-Scholes with sigma = sqrt(theta), at rate O(xi^2)
  C6  put-call parity:  C - P = S0*e^{-qT} - K*e^{-rT}
  plus: phi(-i) equals the forward; phi1 == phi2 at short T;
        the price stops changing once umax is large enough (I1).
All settings come from config.py.
"""

import numpy as np

import config
import targets
from scipy.integrate import solve_ivp

from heston import heston_cf, heston_CD, heston_price, black_scholes, heston_logspot_var
from mc import load_or_simulate


def _price(p, K, trap=True, option="call", umax=config.UMAX, **override):
    """heston_price from a parameter dict, with optional overrides (e.g. xi=1e-3)."""
    q = {**p, **override}
    return heston_price(q["S0"], K, q["T"], q["r"], q["q"], q["kappa"], q["theta"],
                        q["xi"], q["rho"], q["v0"], trap=trap, option=option, umax=umax)


def check_forward():
    p = config.CHECK_C6["params"]
    F = p["S0"] * np.exp((p["r"] - p["q"]) * p["T"])
    print("phi(-i) should equal the forward F = S0*exp((r-q)T)")
    for trap in (True, False):
        phi = heston_cf(-1j, p["S0"], p["T"], p["r"], p["q"], p["kappa"], p["theta"],
                        p["xi"], p["rho"], p["v0"], trap=trap)
        print(f"  trap={trap!s:5}  phi(-i)={phi.real:.10f}  (imag {phi.imag:+.2e})   F={F:.10f}")
    print("  (phi1 is 0/0 at exactly u=-i whenever kappa > rho*xi, e.g. any rho <= 0;"
          " pricing never evaluates it there)")


def check_c5():
    p = config.CHECK_C5["params"]
    sigma = np.sqrt(p["theta"])
    print(f"C5: xi -> 0 with v0 = theta  =>  Black-Scholes with sigma = sqrt(theta) = {sigma:.2f}")
    for K in config.CHECK_C5["strikes"]:
        bs = black_scholes(p["S0"], K, p["T"], p["r"], p["q"], sigma)
        print(f"\n  K={K:.0f}   Black-Scholes call = {bs:.10f}")
        print(f"  {'xi':>8} | {'Heston call':>14} | {'abs diff':>12} | {'diff/xi^2':>10}")
        for xi in config.CHECK_C5["xis"]:
            hp = _price(p, K, xi=xi)
            diff = hp - bs
            print(f"  {xi:8.0e} | {hp:14.10f} | {diff:12.2e} | {diff / xi**2:10.4f}")


def check_c6():
    p = config.CHECK_C6["params"]
    print("C6: put-call parity  C - P - (S0*e^{-qT} - K*e^{-rT})  should be ~0")
    print(f"  {'K':>6} | {'trap':>5} | {'call':>12} | {'put':>12} | {'parity resid':>14}")
    for K in config.CHECK_C6["strikes"]:
        for trap in (True, False):
            c = _price(p, K, trap=trap, option="call")
            put = _price(p, K, trap=trap, option="put")
            resid = (c - put) - (p["S0"] * np.exp(-p["q"] * p["T"]) - K * np.exp(-p["r"] * p["T"]))
            print(f"  {K:6.0f} | {trap!s:>5} | {c:12.8f} | {put:12.8f} | {resid:14.2e}")


def check_phi1_phi2():
    p = config.CHECK_C6["params"]
    print(f"phi1 and phi2 must give the same price at short T (T={p['T']})")
    for K in config.CHECK_C6["strikes"]:
        c2 = _price(p, K, trap=True)
        c1 = _price(p, K, trap=False)
        print(f"  K={K:.0f}   phi2={c2:.10f}   phi1={c1:.10f}   diff={c2 - c1:+.2e}")


def check_umax():
    # K = S0 for the Trap cases only to test the cut-off; this is not a decision on Ambiguity A1.
    base, t1 = config.HESTON_1993_BASE, config.TRAP_TABLE1
    cases = {
        "Heston base, T=0.5": (base, base["K"]),
        "Trap Tbl1, T=1": ({**t1, "T": 1.0}, t1["S0"]),
        "Trap Tbl1, T=15": ({**t1, "T": 15.0}, t1["S0"]),
    }
    print("I1: the price should stop changing once umax is large enough")
    print(f"  {'umax':>6} | " + " | ".join(f"{name:>20}" for name in cases))
    for umax in config.CHECK_UMAX["umaxes"]:
        row = [_price(p, K, umax=umax) for p, K in cases.values()]
        print(f"  {umax:6d} | " + " | ".join(f"{x:20.10f}" for x in row))


def run_all():
    for check in (check_forward, check_c5, check_c6, check_phi1_phi2, check_umax):
        print("\n" + "=" * 72)
        check()


# ---------------------------------------------------------------------------
# C1 (Heston Figs 2 & 4): Heston base case vs the variance-matched Black-Scholes
# ---------------------------------------------------------------------------
def check_c1():
    """C1 -- Decisions D12 (A7: BS vol = total std-dev of ln S_T over the life, variance-
    matched, computed from the CF) and D13 (A8: the caption prices are the BS values at
    that vol; Heston's own ATM price is the plotted Heston-BS difference).

      C1a  total vol sqrt(Var(ln S_T)) from the CF   target 7.10/7.04/7.07 %   (+/-0.02 pp)
      C1b  BS price at that vol                       target 2.83/2.81/2.82     (+/-$0.01)
      C1c  Heston ATM price and gap Heston - BS       gap ~ -0.03/-0.11/~0      (plot read-off; corroborating)
    """
    p = config.HESTON_1993_BASE
    S0, K, T, r, q = p["S0"], p["K"], p["T"], p["r"], p["q"]
    kappa, theta, v0 = p["kappa"], p["theta"], p["v0"]

    tol = config.CHECK_C1

    # (label, rho, xi, printed vol, printed BS $, (plot gap at S=100, read-off error))
    # Fig 2 varies rho at the base xi; Fig 4 varies xi at the base rho (= 0).
    cases = [(f"Fig2 rho={rho:+.1f}", rho, p["xi"], *targets.HESTON_FIG2_CAPTION[rho],
              targets.HESTON_FIG2_PLOT_AT_100[rho]) for rho in config.HESTON_1993_FIG2_RHO]
    cases += [(f"Fig4 xi={xi:g}", p["rho"], xi, *targets.HESTON_FIG4_CAPTION,
               targets.HESTON_FIG4_PLOT_AT_100[xi]) for xi in config.HESTON_1993_FIG4_XI]

    print("C1: Heston base case vs variance-matched Black-Scholes (Heston Figs 2 & 4)")
    print("  D12: BS vol = sqrt(Var(ln S_T)) over the life, from the CF (fn6);"
          " D13: caption $ = BS value at that vol")
    print(f"  {'case':>13} | {'C1a vol% (comp vs printed)':>27} |"
          f" {'C1b BS$ (comp vs printed)':>26} | {'C1c Heston$':>11} | {'C1c gap H-BS vs plot':>26}")
    allok = True
    for label, rho, xi, vol_p, bs_p, (gap_p, gap_err) in cases:
        w = np.sqrt(heston_logspot_var(S0, T, r, q, kappa, theta, xi, rho, v0))  # total std-dev
        bs = black_scholes(S0, K, T, r, q, w / np.sqrt(T))                       # sigma_ann = w/sqrt(T)
        hp = heston_price(S0, K, T, r, q, kappa, theta, xi, rho, v0, trap=True)
        gap = hp - bs
        a_ok = abs(w * 100 - vol_p * 100) <= tol["tol_vol_pp"]
        b_ok = abs(bs - bs_p) <= tol["tol_bs"]
        c_ok = abs(gap - gap_p) <= gap_err
        allok = allok and a_ok and b_ok
        print(f"  {label:>13} |   {w*100:7.4f} vs {vol_p*100:5.2f}  [{'OK' if a_ok else 'X'}]  |"
              f"  {bs:8.4f} vs {bs_p:5.2f} [{'OK' if b_ok else 'X'}] |"
              f" {hp:11.4f} | {gap:+8.4f} vs {gap_p:+5.2f}+/-{gap_err:.3f} [{'OK' if c_ok else 'X'}]")
    print(f"\n  C1a+C1b (quantitative core): {'PASS' if allok else 'FAIL'}"
          "   |   C1c is corroborating (by-eye plot read-offs)")


# ---------------------------------------------------------------------------
# Data audit (Build 2): are the papers' target numbers consistent with each other?
# ---------------------------------------------------------------------------
def audit_heston_captions():
    p = config.HESTON_1993_BASE
    print("Audit: each Heston caption value should equal the Black-Scholes ATM price at the caption's vol")
    print("  (vol read as total over the option's life, so annual sigma = vol / sqrt(T); Ambiguity A7)")
    rows = [(f"Fig 2, rho={rho:+.1f}", vol, value)
            for rho, (vol, value) in targets.HESTON_FIG2_CAPTION.items()]
    rows.append(("Fig 4", *targets.HESTON_FIG4_CAPTION))
    print(f"  {'caption':>14} | {'vol':>6} | {'BS ATM price':>12} | {'printed':>7} | same to 2 dp")
    for name, vol, printed in rows:
        bs = black_scholes(p["S0"], p["K"], p["T"], p["r"], p["q"], vol / np.sqrt(p["T"]))
        print(f"  {name:>14} | {vol:6.2%} | {bs:12.4f} | {printed:7.2f} | {abs(round(bs, 2) - printed) < 1e-9}")


def audit_trap_table(name, h1, h2, mc, tstar):
    T = config.TRAP_MATURITIES
    print(f"Audit: Trap {name} (printed t* = {tstar})")
    print(f"  {'T':>3} | {'H1':>7} | {'H2':>7} | {'MC':>7} | {'H1-H2':>7} | {'MC-H2':>7}")
    for t, a, b, c in zip(T, h1, h2, mc):
        print(f"  {t:3d} | {a:7.4f} | {b:7.4f} | {c:7.4f} | {a - b:+7.4f} | {c - b:+7.4f}")

    def rises(xs):
        return all(y > x for x, y in zip(xs, xs[1:]))

    diffs = [c - b for b, c in zip(h2, mc)]
    above = sum(d > 1e-9 for d in diffs)
    below = sum(d < -1e-9 for d in diffs)
    first = next((t for t, a, b in zip(T, h1, h2) if abs(a - b) > 0.005), None)
    print(f"  H2 rises with T: {rises(h2)} | MC rises with T: {rises(mc)}")
    print(f"  MC - H2: {above} above, {below} below, {len(diffs) - above - below} equal;"
          f" mean {np.mean(diffs):+.4f}")
    print(f"  first maturity where H1 and H2 differ by more than 0.005: T = {first}")


def run_audit():
    audits = (
        audit_heston_captions,
        lambda: audit_trap_table("Table 1", targets.TRAP_TABLE1_H1, targets.TRAP_TABLE1_H2,
                                 targets.TRAP_TABLE1_MC, targets.TRAP_TSTAR_TABLE1),
        lambda: audit_trap_table("Table 2", targets.TRAP_TABLE2_H1, targets.TRAP_TABLE2_H2,
                                 targets.TRAP_TABLE2_MC, targets.TRAP_TSTAR_TABLE2),
    )
    for audit in audits:
        print("\n" + "=" * 72)
        audit()


# ---------------------------------------------------------------------------
# Monte Carlo (Build 5): three schemes vs our own H2, at both candidate strikes (A1 still open)
# ---------------------------------------------------------------------------
def report_mc(name, p):
    res = load_or_simulate(name, p)
    grids, schemes = list(res["grids"]), list(res["schemes"])
    gm = grids.index(config.MC_MAIN_GRID)
    T = config.TRAP_MATURITIES
    feller = 2 * p["kappa"] * p["theta"] / p["xi"] ** 2
    print(f"MC: Trap {name} | {int(res['n']):,} paths | main grid {config.MC_MAIN_GRID}/yr | "
          f"Feller ratio 2*kappa*theta/xi^2 = {feller:.3f}")
    print("  share of time steps with v <= 0 (main grid): "
          + ", ".join(f"{s} {res['zero'][gm, i]:.2%}" for i, s in enumerate(schemes)))
    worst = np.max(np.abs(res["fwd"][gm] - p["S0"]) / res["fwd_se"][gm], axis=1)
    print("  martingale check, max over T of |e^{-rT} E[S_T] - S0| / SE: "
          + ", ".join(f"{s} {w:.1f}" for s, w in zip(schemes, worst)))

    for ki, kname in enumerate(("K = S0 (spot-ATM)", "K = S0*e^{rT} (forward-ATM)")):
        h2 = np.array([_price(dict(p, T=t), res["strikes"][ki, j]) for j, t in enumerate(T)])
        print(f"\n  {kname}: price, and z = (MC - H2) / SE")
        print(f"  {'T':>3} | {'our H2':>8} | " + " | ".join(f"{s:>16}" for s in schemes))
        for j, t in enumerate(T):
            cells = []
            for si in range(len(schemes)):
                m, se = res["price"][gm, si, j, ki], res["se"][gm, si, j, ki]
                cells.append(f"{m:8.4f} {(m - h2[j]) / se:+6.1f}z")
            print(f"  {t:3d} | {h2[j]:8.4f} | " + " | ".join(f"{c:>16}" for c in cells))
        diffs = res["price"][gm, :, :, ki] - h2
        print("  mean MC - H2: " + ", ".join(f"{s} {d:+.4f}" for s, d in zip(schemes, diffs.mean(axis=1))))
        print("  within 2 SE:  " + ", ".join(
            f"{s} {np.sum(np.abs(d) <= 2 * res['se'][gm, si, :, ki])}/{len(T)}"
            for si, (s, d) in enumerate(zip(schemes, diffs))))

    print(f"\n  Time-step test (K = S0): price(grid) - price({grids[-1]}/yr), same Brownian path; "
          "shown as bias (z)")
    for gi, g in enumerate(grids[:-1]):
        for si, s in enumerate(schemes):
            b, se = res["bias_vs_finest"][gi, si, :, 0], res["bias_se"][gi, si, :, 0]
            pick = [0, 4, 9, 14]
            print(f"  {g:4d}/yr {s:>8}: " + "  ".join(f"T={T[j]:2d} {b[j]:+.4f} ({b[j] / se[j]:+.1f}z)"
                                                      for j in pick))


def check_mc():
    report_mc("Table1", config.TRAP_TABLE1)
    print("\n" + "=" * 72)
    report_mc("Table2", config.TRAP_TABLE2)


# ---------------------------------------------------------------------------
# Card 3: the closed-form C, D (Heston Eq.17) really solve the Riccati ODEs (A7)
# ---------------------------------------------------------------------------
RICCATI_CASES = (("Table1", config.TRAP_TABLE1), ("Table2", config.TRAP_TABLE2))


def _riccati_u():
    """Real u grid (the P2 integrand) followed by the same grid shifted to u - i (the P1 integrand)."""
    cfg = config.CHECK_RICCATI
    u = np.linspace(cfg["u_max"] / cfg["n_u"], cfg["u_max"], cfg["n_u"])
    return np.concatenate([u, u - 1j])


def _riccati_terms(u, D, p, printed=False):
    """The terms on the right-hand side of (A7) for our single CF, in tau = T - t:
        dC/dtau = (r - q)*i*u + kappa*theta*D
        dD/dtau = 1/2*xi^2*D^2 + (rho*xi*i*u - kappa)*D - 1/2*(u^2 + i*u)
    printed=True puts sigma^2 where Heston's printed (A7) has it: on the phi^2 (here u^2)
    term instead of the D^2 term (Derivation findings, Card 3)."""
    iu = 1j * u
    k, xi, rho = p["kappa"], p["xi"], p["rho"]
    termsC = ((p["r"] - p["q"]) * iu, k * p["theta"] * D)
    if printed:
        termsD = (0.5 * D**2, (rho * xi * iu - k) * D, -0.5 * (xi**2 * u**2 + iu))
    else:
        termsD = (0.5 * xi**2 * D**2, (rho * xi * iu - k) * D, -0.5 * (u**2 + iu))
    return termsC, termsD


def _cd(p, u, tau, trap=True, safe=False):
    """heston_CD from a parameter dict."""
    return heston_CD(u, tau, p["r"], p["q"], p["kappa"], p["theta"], p["xi"], p["rho"], trap=trap, safe=safe)


def _verdict(ok):
    return "PASS" if ok else "FAIL"


def check_riccati_terminal():
    """Check 1: at tau = 0 the CF must be exp(i*u*ln S0) for EVERY v0, so D(0) = 0 and C(0) = 0."""
    tol = config.CHECK_RICCATI["tol_terminal"]
    u = _riccati_u()
    print("Card 3, check 1: terminal condition C(0) = D(0) = 0 (max over the u grid)")
    for name, p in RICCATI_CASES:
        for trap in (True, False):
            C, D = _cd(p, u, 0.0, trap)
            c, d = np.max(np.abs(C)), np.max(np.abs(D))
            print(f"  {name}  {'phi2' if trap else 'phi1'}:  max|C(0)| = {c:.1e}   max|D(0)| = {d:.1e}"
                  f"   {_verdict(max(c, d) <= tol)}")


def check_riccati_residual():
    """Check 2: plug the closed-form C, D (phi2 form) into (A7). The residual is the gap between
    dX/dtau (central difference) and the right-hand side, divided by the sum of |terms| on the
    right-hand side, so it is a relative error even where dX/dtau itself is close to 0."""
    cfg = config.CHECK_RICCATI
    h, tol = cfg["fd_step"], cfg["tol_residual"]
    u = _riccati_u()
    print("Card 3, check 2: residual of (A7) at the closed-form C, D (phi2), max over the u grid")
    print(f"  {'case':>6} | {'tau':>5} | {'C eqn':>9} | {'D eqn (derived)':>15} | {'D eqn (as printed)':>18}")
    for name, p in RICCATI_CASES:
        for tau in cfg["taus"]:
            C, D = _cd(p, u, tau)
            Cp, Dp = _cd(p, u, tau + h)
            Cm, Dm = _cd(p, u, tau - h)
            dC_fd, dD_fd = (Cp - Cm) / (2 * h), (Dp - Dm) / (2 * h)
            resid = {}
            for printed in (False, True):
                termsC, termsD = _riccati_terms(u, D, p, printed)
                resid["C"] = np.max(np.abs(dC_fd - sum(termsC)) / sum(map(np.abs, termsC)))
                resid[printed] = np.max(np.abs(dD_fd - sum(termsD)) / sum(map(np.abs, termsD)))
            ok = max(resid["C"], resid[False]) <= tol
            print(f"  {name:>6} | {tau:5.1f} | {resid['C']:9.1e} | {resid[False]:15.1e} | {resid[True]:18.1e}"
                  f"   {_verdict(ok)}")
    print("  The printed version should FAIL: it differs from the derived one unless xi = 1.")


def _riccati_ode(p, u, taus):
    """Solve (A7) step by step from C(0) = D(0) = 0. No square root and no logarithm is taken,
    so the solution follows the continuous branch by construction: a reference for phi1/phi2.

    Integrated segment by segment (0 -> tau_1 -> tau_2 ...) so every maturity is a step END,
    where the solver's error control applies. Reading maturities off one pass with t_eval
    uses the dense-output interpolant, which is not error-controlled: on the first run that
    gave errors up to 1.8e-5 at u ~ 100 (fast dynamics), against 8e-9 at step ends."""
    cfg = config.CHECK_RICCATI
    n = u.size

    def rhs(tau, y):
        termsC, termsD = _riccati_terms(u, y[n:], p)
        return np.concatenate([sum(termsC), sum(termsD)])

    y, t0, out = np.zeros(2 * n, dtype=complex), 0.0, []
    for tau in taus:
        sol = solve_ivp(rhs, (t0, tau), y, method="DOP853",
                        rtol=cfg["ode_rtol"], atol=cfg["ode_atol"])
        if not sol.success:
            raise RuntimeError(sol.message)
        y, t0 = sol.y[:, -1], tau
        out.append(y)
    out = np.array(out)
    return out[:, :n], out[:, n:]            # rows = maturities


def check_riccati_ode():
    """Check 3: compare phi2 and phi1 with the step-by-step ODE solution.
    phi2 should match. For phi1, a 2*pi*i jump of the principal log shifts C by
    jump = -2*pi*i*(2*kappa*theta/xi^2), so (C1 - C_ode)/jump should be a whole number n
    (n = 0 where phi1 is right) and D1 should match: a phase error, magnitude unchanged."""
    cfg = config.CHECK_RICCATI
    taus = cfg["ode_taus"]
    u = _riccati_u()
    real = np.arange(u.size) < u.size // 2
    print("Card 3, check 3: closed form vs step-by-step ODE solution (u in (0, "
          f"{cfg['u_max']:.0f}] and u - i)")
    for name, p in RICCATI_CASES:
        ratio = 2 * p["kappa"] * p["theta"] / p["xi"]**2
        jump = -2j * np.pi * ratio
        Co, Do = _riccati_ode(p, u, taus)
        print(f"\n  {name}: 2*kappa*theta/xi^2 = {ratio:.4f}, so one log jump multiplies phi1 by "
              f"exp({jump.imag:+.4f}i)")
        print(f"  {'T':>4} | {'phi2 err':>9} | {'phi1 D err':>10} | {'phi1 non-finite':>15} | "
              f"{'jump counts n':>14} | {'max |n - round(n)|':>18} | {'first u with n != 0':>19}")
        for k, T in enumerate(taus):
            C2, D2 = _cd(p, u, T, True)
            err2 = np.max(np.abs(C2 - Co[k]) + np.abs(D2 - Do[k]))
            with np.errstate(all="ignore"):
                C1, D1 = _cd(p, u, T, False)
            fin = np.isfinite(C1) & np.isfinite(D1)
            errD1 = np.max(np.abs(D1[fin] - Do[k][fin]))
            nhat = (C1[fin] - Co[k][fin]) / jump
            n = np.round(nhat.real)
            off = np.max(np.abs(nhat - n))
            bad = np.zeros(u.size, bool)
            bad[fin] = n != 0
            first = f"{u[bad & real].real.min():.2f}" if (bad & real).any() else "-"
            counts = ",".join(str(int(x)) for x in np.unique(n))
            print(f"  {T:4.0f} | {err2:9.1e} | {errD1:10.1e} | {np.sum(~fin):7d} of {u.size:<5d}| "
                  f"{counts:>14} | {off:18.1e} | {first:>19}   phi2 {_verdict(err2 <= cfg['tol_ode'])}")


def check_riccati():
    for check in (check_riccati_terminal, check_riccati_residual, check_riccati_ode):
        print("\n" + "=" * 72)
        check()
