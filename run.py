"""
Single entry point for the reproduction.

    python run.py            # run every stage, in the order below
    python run.py audit      # data audit: are the papers' target numbers consistent?
    python run.py checks     # known-answer tests (C5, C6) and the cut-off test (I1)
    python run.py c1         # C1: Heston base case vs variance-matched Black-Scholes (Figs 2 & 4)
    python run.py riccati    # Card 3: closed-form C, D solve the Riccati ODEs (A7)
    python run.py mc         # Monte Carlo for Trap Tables 1 & 2 (3 schemes; slow: reuses results/ if present)
    python run.py trap       # Trap Tables 1 & 2: Build 4 skeleton + C2, C3, C4 (uses results/ from mc)
    python run.py calibrate  # Extension: fast pricer check, synthetic recovery, NIFTY pipeline (data/)
    python run.py robust     # Extension: NIFTY fit stability (stricter volume filter, other trade dates)
    python run.py kappa      # Extension: why kappa hits its bound (kappa profile, wider bound, no short expiries)
    python run.py ts         # Extension: kappa from the 2020-2024 history of 30-day ATM implied variance
    python run.py fixk       # Extension: NIFTY calibration with kappa fixed at the historical value
    python run.py plots      # figures for the write-up -> results/*.png
"""

import argparse
import platform
from importlib.metadata import version

import config
import checks
import trap
import calibrate
import timeseries
import plots

STAGES = {
    "audit": checks.run_audit,
    "checks": checks.run_all,
    "c1": checks.check_c1,
    "riccati": checks.check_riccati,
    "mc": checks.check_mc,
    "trap": trap.run_trap,
    "calibrate": calibrate.run_calibration,
    "robust": calibrate.run_robustness,
    "kappa": calibrate.run_kappa_diagnostics,
    "ts": timeseries.run_estimation,
    "fixk": calibrate.run_fixed_kappa,
    "plots": plots.run_plots,
}


def print_environment():
    pkgs = ("numpy", "scipy", "matplotlib", "pandas", "pdfplumber")
    print(f"Python {platform.python_version()} | " + " | ".join(f"{p} {version(p)}" for p in pkgs))
    print(f"Seed {config.SEED} | umax {config.UMAX}")


def main():
    parser = argparse.ArgumentParser(description="Heston (1993) + Little Heston Trap reproduction")
    parser.add_argument("stages", nargs="*", help=f"stages to run (default: all): {', '.join(STAGES)}")
    args = parser.parse_args()
    unknown = [s for s in args.stages if s not in STAGES]
    if unknown:
        parser.error(f"unknown stage(s): {', '.join(unknown)}; choose from {', '.join(STAGES)}")

    print_environment()
    for name in args.stages or STAGES:
        print(f"\n########## stage: {name} ##########")
        STAGES[name]()


if __name__ == "__main__":
    main()
