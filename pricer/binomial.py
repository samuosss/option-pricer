"""Cox-Ross-Rubinstein binomial tree for European and American options."""
from __future__ import annotations

from math import exp, sqrt

import numpy as np


def crr_price(S: float, K: float, T: float, r: float, sigma: float, kind: str = "put", american: bool = True,
              q: float = 0.0, n_steps: int = 1000) -> float:
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    dt = T / n_steps
    u = exp(sigma * sqrt(dt))
    d = 1.0 / u
    p = (exp((r - q) * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError("too few steps for these inputs: risk-neutral probability outside (0, 1)")
    disc = exp(-r * dt)
    sign = 1.0 if kind == "call" else -1.0

    prices = S * u ** np.arange(n_steps, -1, -1) * d ** np.arange(0, n_steps + 1)
    values = np.maximum(sign * (prices - K), 0.0)
    for step in range(n_steps - 1, -1, -1):
        prices = prices[:-1] * d  # spot one level earlier: S * u^(step-j) * d^j
        values = disc * (p * values[:-1] + (1 - p) * values[1:])
        if american:
            values = np.maximum(values, sign * (prices - K))
    return float(values[0])
