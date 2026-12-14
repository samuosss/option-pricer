"""Prints a small pricing report: python example.py"""
from pricer import bs_greeks, crr_price, down_and_out_call_closed_form, implied_vol, mc_down_and_out, mc_european

S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2

g = bs_greeks(S, K, T, r, sigma, "call")
print(f"European call, Black-Scholes : {g.price:.4f}")
print(f"  delta {g.delta:.4f}  gamma {g.gamma:.4f}  vega {g.vega / 100:.4f} per vol point  "
      f"theta {g.theta / 365:.4f} per day  rho {g.rho / 100:.4f} per rate point")

mc, se = mc_european(S, K, T, r, sigma, "call")
print(f"European call, Monte Carlo   : {mc:.4f}  (95% CI +/- {1.96 * se:.4f})")
print(f"Implied vol from BS price    : {implied_vol(g.price, S, K, T, r, 'call'):.4%}")

print(f"American put, CRR tree       : {crr_price(S, K, T, r, sigma, 'put', american=True):.4f}")
print(f"European put, CRR tree       : {crr_price(S, K, T, r, sigma, 'put', american=False):.4f}")

B = 90.0
dao, se = mc_down_and_out(S, K, B, T, r, sigma, "call")
print(f"Down-and-out call (B={B:.0f}), MC : {dao:.4f}  (95% CI +/- {1.96 * se:.4f})")
print(f"Down-and-out call, closed form  : {down_and_out_call_closed_form(S, K, B, T, r, sigma):.4f}")
