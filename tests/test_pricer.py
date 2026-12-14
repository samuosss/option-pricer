from math import exp

import pytest

from pricer import (bs_greeks, bs_price, crr_price, down_and_out_call_closed_form, implied_vol,
                    mc_down_and_out, mc_european)

S, K, T, r, SIGMA = 100.0, 100.0, 1.0, 0.05, 0.2


def test_bs_matches_textbook_value():
    # Hull's classic at-the-money example: call = 10.4506, put = 5.5735
    assert bs_price(S, K, T, r, SIGMA, "call") == pytest.approx(10.4506, abs=1e-4)
    assert bs_price(S, K, T, r, SIGMA, "put") == pytest.approx(5.5735, abs=1e-4)


@pytest.mark.parametrize("q", [0.0, 0.03])
def test_put_call_parity(q):
    call = bs_price(S, 110, T, r, SIGMA, "call", q)
    put = bs_price(S, 110, T, r, SIGMA, "put", q)
    assert call - put == pytest.approx(S * exp(-q * T) - 110 * exp(-r * T), abs=1e-10)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    g = bs_greeks(S, K, T, r, SIGMA, kind, q=0.01)
    h = 1e-4
    f = lambda **kw: bs_price(**{"S": S, "K": K, "T": T, "r": r, "sigma": SIGMA, "kind": kind, "q": 0.01, **kw})
    assert g.delta == pytest.approx((f(S=S + h) - f(S=S - h)) / (2 * h), rel=1e-6)
    assert g.gamma == pytest.approx((f(S=S + h) - 2 * f() + f(S=S - h)) / h**2, rel=1e-3)
    assert g.vega == pytest.approx((f(sigma=SIGMA + h) - f(sigma=SIGMA - h)) / (2 * h), rel=1e-6)
    assert g.rho == pytest.approx((f(r=r + h) - f(r=r - h)) / (2 * h), rel=1e-6)
    assert g.theta == pytest.approx(-(f(T=T + h) - f(T=T - h)) / (2 * h), rel=1e-6)


@pytest.mark.parametrize("vol", [0.05, 0.2, 0.8])
def test_implied_vol_round_trip(vol):
    price = bs_price(S, 120, 0.5, r, vol, "call")
    assert implied_vol(price, S, 120, 0.5, r, "call") == pytest.approx(vol, abs=1e-8)


def test_mc_european_within_confidence_interval():
    price, se = mc_european(S, K, T, r, SIGMA, "call", n_paths=400_000)
    assert abs(price - bs_price(S, K, T, r, SIGMA, "call")) < 3 * se


def test_binomial_european_converges_to_bs():
    assert crr_price(S, K, T, r, SIGMA, "put", american=False, n_steps=2000) == pytest.approx(
        bs_price(S, K, T, r, SIGMA, "put"), abs=5e-3)


def test_american_put_worth_more_than_european():
    american = crr_price(S, K, T, r, SIGMA, "put", american=True)
    assert american > bs_price(S, K, T, r, SIGMA, "put") + 0.1
    # American call without dividends is never exercised early
    assert crr_price(S, K, T, r, SIGMA, "call", american=True) == pytest.approx(
        crr_price(S, K, T, r, SIGMA, "call", american=False), abs=1e-10)


def test_down_and_out_mc_matches_closed_form():
    exact = down_and_out_call_closed_form(S, K, 90.0, T, r, SIGMA)
    price, se = mc_down_and_out(S, K, 90.0, T, r, SIGMA, "call", n_steps=100, n_paths=100_000)
    assert abs(price - exact) < 4 * se + 0.02
    assert exact < bs_price(S, K, T, r, SIGMA, "call")
