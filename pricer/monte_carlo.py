"""Monte Carlo pricing under geometric Brownian motion, with antithetic variates.

Each pricer returns (price, standard error) so the 95% confidence interval is price +/- 1.96 * stderr.
"""
from __future__ import annotations

from math import exp, log, sqrt

import numpy as np


def _payoff(ST: np.ndarray, K: float, kind: str) -> np.ndarray:
    if kind == "call":
        return np.maximum(ST - K, 0.0)
    if kind == "put":
        return np.maximum(K - ST, 0.0)
    raise ValueError("kind must be 'call' or 'put'")


def _mean_and_stderr(pairs: np.ndarray, discount: float) -> tuple[float, float]:
    # pairs holds the average of each antithetic pair, which are independent of one another
    disc = discount * pairs
    return float(disc.mean()), float(disc.std(ddof=1) / sqrt(len(disc)))


def mc_european(S: float, K: float, T: float, r: float, sigma: float, kind: str = "call", q: float = 0.0,
                n_paths: int = 200_000, seed: int | None = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths // 2)
    drift = (r - q - 0.5 * sigma**2) * T
    vol = sigma * sqrt(T)
    up = _payoff(S * np.exp(drift + vol * z), K, kind)
    down = _payoff(S * np.exp(drift - vol * z), K, kind)
    return _mean_and_stderr(0.5 * (up + down), exp(-r * T))


def mc_down_and_out(S: float, K: float, B: float, T: float, r: float, sigma: float, kind: str = "call",
                    q: float = 0.0, n_steps: int = 252, n_paths: int = 100_000,
                    seed: int | None = 42) -> tuple[float, float]:
    """Down-and-out barrier option, monitored continuously.

    The discrete grid alone misses crossings between dates, so each step applies the Brownian bridge
    probability that the path stayed above B: exp(-2 * ln(S_i/B) * ln(S_{i+1}/B) / (sigma^2 * dt)).
    """
    if B >= S:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    drift = (r - q - 0.5 * sigma**2) * dt
    vol = sigma * sqrt(dt)
    log_b = log(B)

    def run(sign: float, z: np.ndarray) -> np.ndarray:
        log_s = np.full(z.shape[0], log(S))
        survive = np.ones(z.shape[0])
        for i in range(n_steps):
            nxt = log_s + drift + sign * vol * z[:, i]
            a, b = log_s - log_b, nxt - log_b
            hit_between = np.exp(-2.0 * np.clip(a, 0, None) * np.clip(b, 0, None) / (sigma**2 * dt))
            survive *= np.where((a > 0) & (b > 0), 1.0 - hit_between, 0.0)
            log_s = nxt
        return survive * _payoff(np.exp(log_s), K, kind)

    z = rng.standard_normal((n_paths // 2, n_steps))
    return _mean_and_stderr(0.5 * (run(1.0, z) + run(-1.0, z)), exp(-r * T))


def down_and_out_call_closed_form(S: float, K: float, B: float, T: float, r: float, sigma: float,
                                  q: float = 0.0) -> float:
    """Reiner-Rubinstein closed form for a down-and-out call with B <= K and no rebate, used to check the MC."""
    from .black_scholes import bs_price

    if B >= S:
        return 0.0
    if B > K:
        raise NotImplementedError("closed form here covers B <= K only")
    lam = (r - q + 0.5 * sigma**2) / sigma**2
    vanilla_mirror = bs_price(B * B / S, K, T, r, sigma, "call", q)
    return bs_price(S, K, T, r, sigma, "call", q) - (B / S) ** (2 * lam - 2) * vanilla_mirror
