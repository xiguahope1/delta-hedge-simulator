"""Black–Scholes and self-financing replication for one short European option."""
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr


def option(spot, strike, tau, rate, vol, kind):
    """Return price, delta and gamma before expiry (zero dividend yield)."""
    width = vol * np.sqrt(tau)
    d1 = (np.log(spot / strike) + (rate + vol**2 / 2) * tau) / width
    d2 = d1 - width
    discounted_strike = strike * np.exp(-rate * tau)
    call = spot * ndtr(d1) - discounted_strike * ndtr(d2)
    if kind == "put":
        price = discounted_strike * ndtr(-d2) - spot * ndtr(-d1)
        delta = -ndtr(-d1)
    else:
        price = call
        delta = ndtr(d1)
    gamma = np.exp(-d1**2 / 2) / (np.sqrt(2 * np.pi) * spot * width)
    return price, delta, gamma


def gbm(spot, times, vol, drift, paths, seed):
    """Simulate GBM with exact lognormal transitions."""
    dt = np.diff(times)
    z = np.random.default_rng(seed).standard_normal((paths, len(dt)))
    log_steps = (drift - vol**2 / 2) * dt + vol * np.sqrt(dt) * z
    return spot * np.exp(np.column_stack((np.zeros(paths), log_steps.cumsum(axis=1))))


@dataclass
class HedgeResult:
    pnl: np.ndarray
    base_grid_error: np.ndarray
    stale_delta_pnl: np.ndarray
    friction: np.ndarray
    turnover: np.ndarray
    gamma_theta: np.ndarray
    unhedged_pnl: np.ndarray
    premium: np.ndarray


def hedge(prices, times, strike, vol, rate=0.0, kind="call", every=1, cost_bps=0.0):
    """Replicate the liability with stock and a cash account accruing at rate.

    Each row is a path. Rebalance at observation zero and every N observations
    strictly before expiry. Liquidate shares and settle the option at expiry.
    """
    prices = np.atleast_2d(np.asarray(prices, dtype=float))
    times = np.asarray(times, dtype=float)
    strike = np.broadcast_to(np.asarray(strike, dtype=float), (len(prices),))
    if (times.ndim != 1 or len(times) < 2 or prices.ndim != 2
            or prices.shape[1] != len(times) or len(prices) == 0
            or times[0] != 0 or np.any(np.diff(times) <= 0)
            or not np.isfinite(times).all() or not np.isfinite(prices).all()
            or not np.isfinite(strike).all() or np.any(prices <= 0)
            or np.any(strike <= 0) or not np.isfinite([vol, rate, cost_bps]).all()
            or vol <= 0 or cost_bps < 0 or not isinstance(every, (int, np.integer))
            or every < 1 or kind not in ("call", "put")):
        raise ValueError("Invalid path, time grid or hedge parameters")

    maturity = times[-1]
    premium, delta, gamma = option(prices[:, 0], strike, maturity, rate, vol, kind)
    cash = premium.copy()
    held = np.zeros_like(cash)
    friction = np.zeros_like(cash)
    turnover = np.zeros_like(cash)
    base_error = np.zeros_like(cash)
    stale_error = np.zeros_like(cash)
    gamma_theta = np.zeros_like(cash)
    fee = cost_bps / 10_000
    mark = premium
    payoff = np.maximum((prices[:, -1] - strike) * (1 if kind == "call" else -1), 0)

    for i, dt in enumerate(np.diff(times)):
        spot = prices[:, i]
        next_spot = prices[:, i + 1]
        growth = np.exp(rate * dt)
        expiry_value = np.exp(rate * (maturity - times[i + 1]))
        if i % every == 0:
            trade = delta - held
            notional = abs(trade) * spot
            cash -= trade * spot + fee * notional
            turnover += notional
            friction += fee * notional * np.exp(rate * (maturity - times[i]))
            held = delta
        cash *= growth

        if i + 1 == len(times) - 1:
            next_mark = payoff
        else:
            next_mark, next_delta, next_gamma = option(
                next_spot, strike, maturity - times[i + 1], rate, vol, kind
            )
        funded_move = next_spot - growth * spot
        base_error += (growth * mark + delta * funded_move - next_mark) * expiry_value
        stale_error += (held - delta) * funded_move * expiry_value
        gamma_theta += 0.5 * gamma * ((vol * spot)**2 * dt - (next_spot - spot)**2) * expiry_value
        if i + 1 < len(times) - 1:
            mark, delta, gamma = next_mark, next_delta, next_gamma

    liquidation = abs(held) * prices[:, -1]
    return HedgeResult(
        pnl=cash + held * prices[:, -1] - fee * liquidation - payoff,
        base_grid_error=base_error,
        stale_delta_pnl=stale_error,
        friction=friction + fee * liquidation,
        turnover=turnover + liquidation,
        gamma_theta=gamma_theta,
        unhedged_pnl=premium * np.exp(rate * maturity) - payoff,
        premium=premium,
    )
