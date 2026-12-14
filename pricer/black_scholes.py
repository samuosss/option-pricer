"""Black-Scholes pricing of European options, with analytic Greeks and implied volatility.

Conventions: continuous rates, continuous dividend yield q, time T in years.
Vega and rho are per 1.00 change (divide by 100 for a 1 point move); theta is per year.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import erf, exp, log, pi, sqrt


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def norm_pdf(x: float) -> float:
    return exp(-0.5 * x * x) / sqrt(2.0 * pi)


@dataclass(frozen=True)
class Greeks:
    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def _d1_d2(S: float, K: float, T: float, r: float, sigma: float, q: float) -> tuple[float, float]:
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        raise ValueError("S, K, T and sigma must be positive")
    d1 = (log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
    return d1, d1 - sigma * sqrt(T)


def bs_price(S: float, K: float, T: float, r: float, sigma: float, kind: str = "call", q: float = 0.0) -> float:
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    if kind == "call":
        return S * exp(-q * T) * norm_cdf(d1) - K * exp(-r * T) * norm_cdf(d2)
    if kind == "put":
        return K * exp(-r * T) * norm_cdf(-d2) - S * exp(-q * T) * norm_cdf(-d1)
    raise ValueError("kind must be 'call' or 'put'")


def bs_greeks(S: float, K: float, T: float, r: float, sigma: float, kind: str = "call", q: float = 0.0) -> Greeks:
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    dq, dr = exp(-q * T), exp(-r * T)
    gamma = dq * norm_pdf(d1) / (S * sigma * sqrt(T))
    vega = S * dq * norm_pdf(d1) * sqrt(T)
    common_theta = -S * dq * norm_pdf(d1) * sigma / (2 * sqrt(T))
    if kind == "call":
        delta = dq * norm_cdf(d1)
        theta = common_theta - r * K * dr * norm_cdf(d2) + q * S * dq * norm_cdf(d1)
        rho = K * T * dr * norm_cdf(d2)
    elif kind == "put":
        delta = -dq * norm_cdf(-d1)
        theta = common_theta + r * K * dr * norm_cdf(-d2) - q * S * dq * norm_cdf(-d1)
        rho = -K * T * dr * norm_cdf(-d2)
    else:
        raise ValueError("kind must be 'call' or 'put'")
    return Greeks(bs_price(S, K, T, r, sigma, kind, q), delta, gamma, vega, theta, rho)


def implied_vol(price: float, S: float, K: float, T: float, r: float, kind: str = "call", q: float = 0.0,
                tol: float = 1e-10, max_iter: int = 200) -> float:
    """Implied volatility by Newton-Raphson, falling back to bisection when vega is too small."""
    lo, hi = 1e-6, 5.0
    if not bs_price(S, K, T, r, lo, kind, q) <= price <= bs_price(S, K, T, r, hi, kind, q):
        raise ValueError("price is outside the no-arbitrage range for sigma in (0, 5]")
    sigma = 0.2
    for _ in range(max_iter):
        diff = bs_price(S, K, T, r, sigma, kind, q) - price
        if abs(diff) < tol:
            return sigma
        if diff > 0:
            hi = sigma
        else:
            lo = sigma
        vega = bs_greeks(S, K, T, r, sigma, kind, q).vega
        step = sigma - diff / vega if vega > 1e-12 else None
        sigma = step if step is not None and lo < step < hi else 0.5 * (lo + hi)
    return sigma
