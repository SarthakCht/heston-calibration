"""
Monte Carlo pricer for the Heston model: the "MC" row of the Trap Tables 1 and 2.

Model (risk-neutral), with x = ln S:

    dx = (r - q - v/2) dt + sqrt(v) dW_S
    dv = kappa*(theta - v) dt + xi*sqrt(v) dW_v,      corr(dW_S, dW_v) = rho

Three discretizations of v (Decision D14; Concept Card 4). All three are driven by the SAME
normal draws (common random numbers), so differences between schemes are not seed noise.
z1 drives v, z2 is independent of it; the stock shock is rho*z1 + sqrt(1-rho^2)*z2.

  "ft"       full-truncation Euler (Lord, Koekkoek, van Dijk 2010). v may go negative;
             only v+ = max(v, 0) enters the drift and the diffusion.
  "milstein" Milstein + floor at 0: the authors' scheme (Trap p. 7-8, "absorbing barrier",
             read as floor-and-continue, Decision D15).
  "qe"       Andersen (2008) quadratic-exponential: draws v_next from a distribution with the
             exact conditional mean and variance of the CIR process; the stock step uses
             Andersen's central rule (gamma1 = gamma2 = 1/2) WITHOUT his martingale correction,
             so the martingale check (checks.report_mc) shows how much drift that leaves.

Every maturity is read off the same paths (as the authors most likely did), so the errors at
different maturities are correlated: "above H2 at all 15 maturities" is not 15 independent facts.

Several time grids can run at once (`grids`, steps per year). The finest grid draws the normals;
a coarser grid with k times fewer steps uses the sum of k consecutive draws / sqrt(k), which is
exactly the Brownian increment over its longer step. So the grids share one Brownian path, and the
difference between grids (the discretization bias) is measured with a much smaller standard error.
"""

import os

import numpy as np
from scipy.special import ndtr

import config

SCHEMES = ("ft", "milstein", "qe")
QE_PSI_C = 1.5   # Andersen's switching threshold between the quadratic and exponential branches


# ---------------------------------------------------------------------------
# One time step of each scheme. Arrays are updated and returned; p is a parameter dict.
# ---------------------------------------------------------------------------
def _stock_shock(p, z1, z2):
    return p["rho"] * z1 + np.sqrt(1.0 - p["rho"] ** 2) * z2


def step_ft(x, v, z1, z2, dt, p):
    vp = np.maximum(v, 0.0)
    x = x + (p["r"] - p["q"] - 0.5 * vp) * dt + np.sqrt(vp * dt) * _stock_shock(p, z1, z2)
    v = v + p["kappa"] * (p["theta"] - vp) * dt + p["xi"] * np.sqrt(vp * dt) * z1
    return x, v


def step_milstein(x, v, z1, z2, dt, p):
    # v >= 0 always here (floored at the end of every step)
    x = x + (p["r"] - p["q"] - 0.5 * v) * dt + np.sqrt(v * dt) * _stock_shock(p, z1, z2)
    v = (v + p["kappa"] * (p["theta"] - v) * dt + p["xi"] * np.sqrt(v * dt) * z1
         + 0.25 * p["xi"] ** 2 * dt * (z1 ** 2 - 1.0))     # Milstein correction term
    return x, np.maximum(v, 0.0)                          # floor, then continue (D15)


def step_qe(x, v, z1, z2, dt, p):
    kappa, theta, xi, rho = p["kappa"], p["theta"], p["xi"], p["rho"]
    e = np.exp(-kappa * dt)
    m = theta + (v - theta) * e                                   # exact E[v_next | v]
    s2 = (v * xi ** 2 * e * (1 - e) / kappa
          + theta * xi ** 2 * (1 - e) ** 2 / (2 * kappa))         # exact Var[v_next | v]
    psi = s2 / m ** 2

    v_new = np.empty_like(v)
    quad = psi <= QE_PSI_C                    # v_next = a*(b + Z)^2, a scaled noncentral chi^2(1)
    inv = 2.0 / psi[quad]
    b2 = inv - 1 + np.sqrt(inv) * np.sqrt(inv - 1)
    a = m[quad] / (1 + b2)
    v_new[quad] = a * (np.sqrt(b2) + z1[quad]) ** 2
    ex = ~quad                                # point mass at 0 plus an exponential tail
    pz = (psi[ex] - 1) / (psi[ex] + 1)
    beta = (1 - pz) / m[ex]
    u = ndtr(z1[ex])                          # uniform from the same z1 (common random numbers)
    v_new[ex] = np.where(u <= pz, 0.0, np.log((1 - pz) / np.maximum(1 - u, 1e-300)) / beta)

    # Andersen's stock step: the v-shock enters through (v_new - v); z2 is the independent part.
    g1 = g2 = 0.5
    K0 = -rho * kappa * theta * dt / xi
    K1 = g1 * dt * (kappa * rho / xi - 0.5) - rho / xi
    K2 = g2 * dt * (kappa * rho / xi - 0.5) + rho / xi
    K3 = g1 * dt * (1 - rho ** 2)
    K4 = g2 * dt * (1 - rho ** 2)
    x = (x + (p["r"] - p["q"]) * dt + K0 + K1 * v + K2 * v_new
         + np.sqrt(K3 * v + K4 * v_new) * z2)
    return x, v_new


STEP = {"ft": step_ft, "milstein": step_milstein, "qe": step_qe}


# ---------------------------------------------------------------------------
# Simulation driver
# ---------------------------------------------------------------------------
def simulate(p, maturities, grids, n_paths, seed, batch=100_000, schemes=SCHEMES):
    """Discounted ATM call payoffs for every (grid, scheme, maturity, strike).

    maturities: whole years (read off one set of paths). grids: steps per year; each must divide
    the largest. Strikes: K = S0 (spot-ATM) and K = S0*exp((r-q)T) (forward-ATM); both are priced
    (D18 reports K = S0, forward-ATM is the robustness row). Batches get independent seeds (SeedSequence.spawn).

    Returns a dict of running sums over all paths, turned into means / standard errors by summarize().
    """
    grids = tuple(sorted(grids))
    fine = grids[-1]
    assert all(fine % g == 0 for g in grids), "every grid must divide the finest"
    dt_f = 1.0 / fine
    T = np.asarray(maturities)
    strikes = np.stack([np.full(len(T), p["S0"]), p["S0"] * np.exp((p["r"] - p["q"]) * T)])  # (2, nT)
    disc = np.exp(-p["r"] * T)
    nG, nS, nT = len(grids), len(schemes), len(T)
    shape = (nG, nS, nT, 2)
    acc = dict(pay=np.zeros(shape), pay2=np.zeros(shape),          # payoff sums
               dif=np.zeros(shape), dif2=np.zeros(shape),          # payoff minus finest grid's
               fwd=np.zeros(shape[:3]), fwd2=np.zeros(shape[:3]),  # discounted S_T (martingale check)
               zero=np.zeros((nG, nS)), batch_means=[], n=0)
    n_batches = int(np.ceil(n_paths / batch))
    step_at_T = {int(round(t * fine)): j for j, t in enumerate(T)}
    n_steps = max(step_at_T)

    for ss in np.random.SeedSequence(seed).spawn(n_batches):
        rng = np.random.default_rng(ss)
        N = batch
        x = {(g, s): np.full(N, np.log(p["S0"])) for g in grids for s in schemes}
        v = {(g, s): np.full(N, p["v0"]) for g in grids for s in schemes}
        z1sum = {g: np.zeros(N) for g in grids}
        z2sum = {g: np.zeros(N) for g in grids}
        zero_count = np.zeros((nG, nS))
        bsum = np.zeros(shape)
        for n in range(1, n_steps + 1):
            z1 = rng.standard_normal(N)
            z2 = rng.standard_normal(N)
            for gi, g in enumerate(grids):
                k = fine // g
                z1sum[g] += z1
                z2sum[g] += z2
                if n % k:
                    continue
                Z1, Z2 = z1sum[g] / np.sqrt(k), z2sum[g] / np.sqrt(k)
                z1sum[g][:] = 0.0
                z2sum[g][:] = 0.0
                for si, s in enumerate(schemes):
                    x[g, s], v[g, s] = STEP[s](x[g, s], v[g, s], Z1, Z2, k * dt_f, p)
                    zero_count[gi, si] += np.count_nonzero(v[g, s] <= 0.0) / (N * n_steps / k)
            if n in step_at_T:
                j = step_at_T[n]
                pays = {}
                for gi, g in enumerate(grids):
                    for si, s in enumerate(schemes):
                        ST = np.exp(x[g, s])
                        for ki in range(2):
                            pays[gi, si, ki] = disc[j] * np.maximum(ST - strikes[ki, j], 0.0)
                        f = disc[j] * ST
                        acc["fwd"][gi, si, j] += f.sum()
                        acc["fwd2"][gi, si, j] += (f ** 2).sum()
                for (gi, si, ki), pay in pays.items():
                    d = pay - pays[nG - 1, si, ki]
                    acc["pay"][gi, si, j, ki] += pay.sum()
                    acc["pay2"][gi, si, j, ki] += (pay ** 2).sum()
                    acc["dif"][gi, si, j, ki] += d.sum()
                    acc["dif2"][gi, si, j, ki] += (d ** 2).sum()
                    bsum[gi, si, j, ki] = pay.mean()
        acc["zero"] += zero_count / n_batches
        acc["batch_means"].append(bsum)
        acc["n"] += N

    acc.update(grids=grids, schemes=tuple(schemes), maturities=tuple(T), strikes=strikes,
               batch_means=np.array(acc["batch_means"]))
    return acc


def summarize(acc):
    """Means and standard errors (SE = sample std / sqrt(n), from the per-path payoffs)."""
    n = acc["n"]

    def mean_se(s, s2):
        mean = s / n
        var = np.maximum(s2 / n - mean ** 2, 0.0) * n / (n - 1)
        return mean, np.sqrt(var / n)

    out = {k: v for k, v in acc.items() if k not in ("pay", "pay2", "dif", "dif2", "fwd", "fwd2")}
    out["price"], out["se"] = mean_se(acc["pay"], acc["pay2"])
    out["bias_vs_finest"], out["bias_se"] = mean_se(acc["dif"], acc["dif2"])
    out["fwd"], out["fwd_se"] = mean_se(acc["fwd"], acc["fwd2"])
    return out


def load_or_simulate(name, p):
    """MC summary for one Trap table: read from results/ if saved, else simulate once and save
    (the run takes about 30 minutes)."""
    path = os.path.join(config.RESULTS_DIR, f"mc_{name}_{config.SEED}_{config.MC_PATHS}.npz")
    if os.path.exists(path):
        return dict(np.load(path, allow_pickle=True))
    acc = simulate(p, config.TRAP_MATURITIES, config.MC_GRIDS, config.MC_PATHS,
                   config.SEED, batch=config.MC_BATCH)
    out = summarize(acc)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    np.savez(path, **out)
    return out
