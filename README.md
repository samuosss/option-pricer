# Option pricer

A small Python library that prices equity options three ways and checks each method against the others.

| Module | What it does |
|---|---|
| `pricer/black_scholes.py` | Black-Scholes prices for European calls and puts, analytic Greeks (delta, gamma, vega, theta, rho), implied volatility by Newton-Raphson with a bisection fallback |
| `pricer/monte_carlo.py` | Monte Carlo under geometric Brownian motion with antithetic variates and standard errors; down-and-out barrier options with a Brownian bridge correction for continuous monitoring; Reiner-Rubinstein closed form to check it |
| `pricer/binomial.py` | Cox-Ross-Rubinstein tree for European and American options |

All functions take continuous rates and an optional continuous dividend yield `q`.

## Run it

```bash
pip install -r requirements.txt
python example.py
python -m pytest -q
```

Sample output for S = K = 100, T = 1 year, r = 5%, sigma = 20%:

```
European call, Black-Scholes : 10.4506
  delta 0.6368  gamma 0.0188  vega 0.3752 per vol point  theta -0.0176 per day  rho 0.5323 per rate point
European call, Monte Carlo   : 10.4763  (95% CI +/- 0.0459)
Implied vol from BS price    : 20.0000%
American put, CRR tree       : 6.0896
European put, CRR tree       : 5.5715
Down-and-out call (B=90), MC : 8.6810  (95% CI +/- 0.0727)
Down-and-out call, closed form  : 8.6655
```

## What the tests check

- Black-Scholes matches the textbook at-the-money values and put-call parity, with and without dividends
- Each analytic Greek matches a finite-difference bump of the price
- Implied volatility recovers the input volatility
- Monte Carlo lands within its confidence interval of Black-Scholes
- The binomial tree converges to Black-Scholes, the American put carries an early-exercise premium, and the American call without dividends equals the European call
- The barrier Monte Carlo matches the closed form

## Next steps

- Heston stochastic volatility by Monte Carlo and its characteristic function
- Historical and Monte Carlo VaR on an option book, using these Greeks for a delta-gamma approximation
