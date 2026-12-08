"""
Heston (1993) stochastic-volatility European option pricer.

Model (risk-neutral, continuous dividend yield q):

    dS = (r - q)*S dt + sqrt(v)*S dW1
    dv = kappa*(theta - v) dt + xi*sqrt(v) dW2,     corr(dW1, dW2) = rho

  kappa = mean-reversion speed      theta = long-run variance
  xi    = vol-of-vol                rho   = correlation
  v0    = initial variance
  (Paper symbols: Heston 1993 uses sigma = xi ; Albrecher et al. use lambda = xi, eta = theta, sigma^2 = v0.)

Pricing in Heston's P1/P2 form (Heston Eq.10):

    Call = S0*exp(-q*T)*P1 - K*exp(-r*T)*P2

with, for phi(u) = E[ exp(i*u*ln S_T) ] the characteristic function of the log spot,

    P2 = 1/2 + (1/pi)*Integral_0^inf Re[ e^{-i u lnK} phi(u)      / (i u)          ] du
    P1 = 1/2 + (1/pi)*Integral_0^inf Re[ e^{-i u lnK} phi(u - i)  / (i u phi(-i))  ] du   (Heston Eq.18)

    phi(-i) = E[S_T] = S0*exp((r-q)*T)  is the forward (reweights P1 to the stock measure).

Two algebraically-IDENTICAL characteristic-function forms (Albrecher, Mayer, Schoutens,
Tistaert 2007, "The Little Heston Trap", Eq.1 & 2). They differ only by the sign chosen for
the complex square root d:

  trap=False -> phi1 : original Heston form (+d, e^{+d t}). Crosses the complex-log branch
                       cut and becomes NUMERICALLY UNSTABLE for large maturities T.
  trap=True  -> phi2 : "little trap" form (-d, e^{-d t}). Keeps Re(d) > 0 on the principal
                       branch; STABLE over the whole parameter space.
"""

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

from config import UMAX, QUAD_LIMIT


# ---------------------------------------------------------------------------
# Characteristic function
# ---------------------------------------------------------------------------
def heston_CD(u, T, r, q, kappa, theta, xi, rho, trap=True, safe=False):
    """C(T; u) and D(T; u) in the affine form phi(u) = exp(C + D*v0 + i*u*ln S0)
    (Heston Eq.17 / A6), i.e. the closed-form solution of the ODEs (A7), in tau = T - t:

        dD/dtau = 1/2*xi^2*D^2 + (rho*xi*i*u - kappa)*D - 1/2*(u^2 + i*u),   D(0) = 0
        dC/dtau = (r - q)*i*u + kappa*theta*D,                              C(0) = 0

    Our single CF is Heston's j = 2 problem (u_2 = -1/2, b_2 = kappa, a = kappa*theta).
    The D equation is the Riccati one; d is the square root of its discriminant.

    safe=True (phi1 only): the same function, rewritten so e^{+dT} never overflows, and with
    the log's imaginary part wrapped to (-pi, pi] exactly as numpy's principal log does on the
    naive formula. So the branch-cut error is KEPT and the overflow is removed: the only
    remaining error in phi1 is the branch cut (Step-1 findings).
    """
    u = u + 0j
    # Complex square root 'd' -- same quantity in both forms (the two roots are +/- d).
    d = np.sqrt((rho * xi * 1j * u - kappa) ** 2 + xi ** 2 * (1j * u + u ** 2))

    if trap:                                   # phi2: use (kappa - rho*xi*i*u - d), e^{-d t}
        m = kappa - rho * xi * 1j * u - d
        g = m / (kappa - rho * xi * 1j * u + d)      # g2 = 1/g1
    else:                                      # phi1: use (kappa - rho*xi*i*u + d), e^{+d t}
        m = kappa - rho * xi * 1j * u + d
        g = m / (kappa - rho * xi * 1j * u - d)      # g1

    if safe and not trap:
        emdt = np.exp(-d * T)                  # |e^{-dT}| <= 1 since Re(d) >= 0
        D = (m / xi ** 2) * (emdt - 1) / (emdt - g)
        # R = (1 - g e^{dT}) / (1 - g) = e^{dT} (e^{-dT} - g) / (1 - g); principal log of R:
        log_abs = (d * T).real + np.log(np.abs(emdt - g)) - np.log(np.abs(1 - g))
        arg = (d * T).imag + np.angle(emdt - g) - np.angle(1 - g)
        log_R = log_abs + 1j * np.angle(np.exp(1j * arg))      # wrap to (-pi, pi]
        C = (r - q) * 1j * u * T + (kappa * theta / xi ** 2) * (m * T - 2 * log_R)
        return C, D

    edt = np.exp(-d * T) if trap else np.exp(d * T)   # e^{-dT} (phi2) or e^{+dT} (phi1)
    D = (m / xi ** 2) * (1 - edt) / (1 - g * edt)
    C = ((r - q) * 1j * u * T
         + (kappa * theta / xi ** 2) * (m * T - 2 * np.log((1 - g * edt) / (1 - g))))
    return C, D


def heston_cf(u, S0, T, r, q, kappa, theta, xi, rho, v0, trap=True, safe=False):
    """phi(u) = E[exp(i*u*ln S_T)].  u may be complex (we evaluate at u and u - i).

    trap=True  -> phi2 (stable "little trap" form)
    trap=False -> phi1 (original Heston form; unstable at long T)
    Reference: Albrecher et al. (2007), Eq.(1) [phi1] and Eq.(2) [phi2].
    """
    u = u + 0j
    C, D = heston_CD(u, T, r, q, kappa, theta, xi, rho, trap=trap, safe=safe)
    return np.exp(C + D * v0 + 1j * u * np.log(S0))


# ---------------------------------------------------------------------------
# European option price by Fourier inversion (P1/P2 form)
# ---------------------------------------------------------------------------
def heston_price(S0, K, T, r, q, kappa, theta, xi, rho, v0,
                 trap=True, option="call", umax=UMAX, safe=False):
    """European option price under Heston via P1/P2 Fourier inversion (Heston Eq.10,18).

    Put is priced from its OWN inversion (1-P1, 1-P2), not from parity, so put-call
    parity is a genuine consistency check.

    umax: finite upper limit of the inversion integral (default from config.py). The
    integrand decays, so a finite cap is both accurate and necessary: the original form
    (trap=False) has an e^{+dT} factor that OVERFLOWS if integrated to infinity.
    Short maturities need the largest umax (checks.check_umax); long-maturity
    trap=False is handled separately when the Trap tables are reproduced.
    """
    lnK = np.log(K)
    args = (S0, T, r, q, kappa, theta, xi, rho, v0, trap, safe)
    fwd = S0 * np.exp((r - q) * T)             # = phi(-i) if the CF is correct

    def integ_P2(u):
        cf = heston_cf(u, *args)
        return (np.exp(-1j * u * lnK) * cf / (1j * u)).real

    def integ_P1(u):
        cf = heston_cf(u - 1j, *args)
        return (np.exp(-1j * u * lnK) * cf / (1j * u * fwd)).real

    # a tiny lower bound avoids the removable 1/u singularity at u=0
    P2 = 0.5 + (1 / np.pi) * quad(integ_P2, 1e-10, umax, limit=QUAD_LIMIT)[0]
    P1 = 0.5 + (1 / np.pi) * quad(integ_P1, 1e-10, umax, limit=QUAD_LIMIT)[0]

    disc_S = S0 * np.exp(-q * T)
    disc_K = K * np.exp(-r * T)
    if option == "call":
        return disc_S * P1 - disc_K * P2
    elif option == "put":
        return disc_K * (1 - P2) - disc_S * (1 - P1)
    raise ValueError("option must be 'call' or 'put'")


# ---------------------------------------------------------------------------
# Variance of the terminal log-spot, from the characteristic function
# ---------------------------------------------------------------------------
def heston_logspot_var(S0, T, r, q, kappa, theta, xi, rho, v0, trap=True, h=1e-4):
    """Var(ln S_T), computed from the CF -- Heston's own prescription (1993, footnote 6:
    "This variance can be determined by using the characteristic function").

    log phi(u) is the cumulant generating function (in i*u); the 2nd cumulant is the
    variance, Var(ln S_T) = -d^2/du^2 [ log phi(u) ] at u = 0.  For real h,
    phi(-h) = conj(phi(h)), so log phi(h) + log phi(-h) = 2*log|phi(h)|, and the central
    second difference (with log phi(0) = 0) collapses to

        Var(ln S_T)  ~=  -2 * log|phi(h)| / h^2.

    The drift (r, q, S0) only adds a u-linear imaginary term (the mean), so it does not
    enter the variance; phi1 and phi2 agree here (same function).

    This is Heston's BS-comparison volatility (Ambiguity A7 / Decision D12): the Black-
    Scholes benchmark is variance-matched, sigma_BS^2 * T = Var(ln S_T), and the figure
    captions quote sqrt(Var(ln S_T)) = sigma_BS*sqrt(T), the total std-dev over the life.
    """
    phi_h = heston_cf(h, S0, T, r, q, kappa, theta, xi, rho, v0, trap=trap)
    return -2.0 * np.log(np.abs(phi_h)) / h ** 2


# ---------------------------------------------------------------------------
# Carr-Madan pricer (Albrecher et al. 2007, Eq.3-5) -- the method behind the Trap tables
# ---------------------------------------------------------------------------
def heston_price_cm(S0, K, T, r, q, kappa, theta, xi, rho, v0,
                    alpha=0.75, trap=True, safe=False, umax=UMAX):
    """European call by Carr-Madan with damping alpha (Trap Eq.3-5), evaluated by adaptive
    quadrature rather than FFT (same integral; FFT only adds a grid):

        C(K,T) = exp(-alpha*lnK)/pi * Integral_0^inf Re[ exp(-i v lnK) rho(v) ] dv
        rho(v) = exp(-rT) phi(v - (alpha+1) i, T) / (alpha^2 + alpha - v^2 + i (2 alpha + 1) v)

    phi is evaluated on the contour v - (alpha+1) i, which is where Prop. 2's threshold t*
    applies. With phi1 the integrand jumps where the principal log jumps, so quad gets a
    high subdivision limit.
    """
    lnK = np.log(K)
    args = (S0, T, r, q, kappa, theta, xi, rho, v0, trap, safe)

    def integrand(v):
        cf = heston_cf(v - (alpha + 1) * 1j, *args)
        den = alpha ** 2 + alpha - v ** 2 + 1j * (2 * alpha + 1) * v
        return (np.exp(-1j * v * lnK) * np.exp(-r * T) * cf / den).real

    integral = quad(integrand, 0.0, umax, limit=10 * QUAD_LIMIT)[0]
    return np.exp(-alpha * lnK) / np.pi * integral


def trap_tstar(kappa, xi, rho, alpha):
    """Threshold maturity of Albrecher et al. (2007), Prop. 2 (p.10), with lambda = xi:

        t* = 2 sqrt(1-rho^2) (pi - arctan(-rho / sqrt(1+rho^2)))
             / ( -2 rho (kappa - rho xi (alpha+1)) - xi (2 alpha + 1) )

    valid if rho < 0 and xi^2 (2 alpha + 1) + 2 rho xi (kappa - rho xi (alpha+1)) < 0.
    Returns (t*, conditions_hold). Formula transcribed from the page image (crop in
    equations/trap_prop2.png), including the sqrt(1+rho^2) as printed.
    """
    a = kappa - rho * xi * (alpha + 1)
    ok = (rho < 0) and (xi ** 2 * (2 * alpha + 1) + 2 * rho * xi * a < 0)
    num = 2 * np.sqrt(1 - rho ** 2) * (np.pi - np.arctan(-rho / np.sqrt(1 + rho ** 2)))
    den = -2 * rho * a - xi * (2 * alpha + 1)
    return num / den, ok


# ---------------------------------------------------------------------------
# Black-Scholes (closed form) -- for the xi->0 limiting check
# ---------------------------------------------------------------------------
def black_scholes(S0, K, T, r, q, sigma, option="call"):
    """Black-Scholes-Merton price with continuous dividend yield q."""
    if T <= 0 or sigma <= 0:
        disc_S, disc_K = S0 * np.exp(-q * T), K * np.exp(-r * T)
        payoff = (disc_S - disc_K) if option == "call" else (disc_K - disc_S)
        return max(payoff, 0.0)
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option == "call":
        return S0 * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * np.exp(-q * T) * norm.cdf(-d1)
