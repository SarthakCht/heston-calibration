"""
The papers' printed target numbers. Each one was checked against a high-resolution crop
of the page image on 2026-10-26 (Build 2); all agreed with the text extraction.

Prices in the Trap tables are ATM call prices as % of spot, for T = config.TRAP_MATURITIES.
Rows: H1 = original characteristic function (phi1), H2 = "little trap" form (phi2),
MC = the authors' Monte Carlo (1M paths, Milstein, absorbing barrier at v = 0).
"""

# --- Heston (1993), figure captions -------------------------------------------
# Black-Scholes comparison vol (total over the option's life, see Ambiguity A7) and the
# printed "at-the-money option value" (each equals the BS price at that vol, see A8).
HESTON_FIG2_CAPTION = {          # p. 337, Fig. 2: rho -> (BS vol, ATM value)
    -0.5: (0.0710, 2.83),
    +0.5: (0.0704, 2.81),
}
HESTON_FIG4_CAPTION = (0.0707, 2.82)   # p. 339, Fig. 4; printed as "12.82", a typo (Decision D4)

# Heston minus Black-Scholes price at spot S = 100 (strike 100), read BY EYE from the scanned
# plots. Approximate only; candidates for C1 depending on how A8 is decided.
# Caveat: read after our own value for xi = 0.1 (-0.029) was already known.
HESTON_FIG2_PLOT_AT_100 = {-0.5: (0.00, 0.02), +0.5: (0.00, 0.02)}   # rho -> (value, +/- reading error)
HESTON_FIG4_PLOT_AT_100 = {0.1: (-0.03, 0.005), 0.2: (-0.11, 0.005)}  # xi  -> (value, +/- reading error)

# --- Albrecher et al. (2007), Table 1 (p. 7): parameters config.TRAP_TABLE1 ------
TRAP_TABLE1_H1 = (7.27, 11.73, 15.48, 18.77, 21.70, 23.90, 25.76, 27.49,
                  28.83, 29.83, 30.68, 31.36, 31.57, 31.85, 32.57)
TRAP_TABLE1_H2 = (7.27, 11.73, 15.48, 18.77, 21.75, 24.50, 27.05, 29.44,
                  31.70, 33.84, 35.88, 37.82, 39.68, 41.46, 43.17)
TRAP_TABLE1_MC = (7.30, 11.79, 15.54, 18.84, 21.83, 24.58, 27.13, 29.52,
                  31.79, 33.93, 35.98, 37.91, 39.77, 41.56, 43.28)

# --- Albrecher et al. (2007), Table 2 (p. 11): parameters config.TRAP_TABLE2 -----
TRAP_TABLE2_H1 = (8.8950, 12.94, 16.37, 19.47, 22.17, 24.24, 25.93, 27.18,
                  28.01, 28.42, 28.92, 28.79, 28.93, 27.91, 27.54)
TRAP_TABLE2_H2 = (8.8948, 13.20, 16.79, 19.96, 22.84, 25.50, 27.99, 30.32,
                  32.52, 34.61, 36.60, 38.51, 40.33, 42.08, 43.75)
TRAP_TABLE2_MC = (8.8929, 13.20, 16.79, 19.96, 22.84, 25.50, 27.98, 30.32,
                  32.52, 34.62, 36.61, 38.51, 40.33, 42.08, 43.75)

# --- Threshold maturity t* (Prop. 2) --------------------------------------------
TRAP_TSTAR_TABLE1 = 4.32   # p. 10; alpha NOT stated for this one (Ambiguity A9)
TRAP_TSTAR_TABLE2 = 0.79   # p. 11; "with alpha = 0.75"
