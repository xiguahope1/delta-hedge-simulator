"""Run a matched-path hedge sensitivity study and export tables and charts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hedge import gbm, hedge


def historical_prices(ticker, interval, period, csv):
    if csv:
        frame = pd.read_csv(csv).set_index("timestamp")
        frame.index = pd.to_datetime(frame.index, utc=True)
        close = frame["close"]
    else:
        import yfinance as yf

        frame = yf.download(ticker, interval=interval, period=period,
                            auto_adjust=True, multi_level_index=False,
                            progress=False, threads=False, timeout=10)
        if frame.empty or "Close" not in frame:
            raise ValueError(f"No {ticker} bars returned. Check the interval, period and connection.")
        close = frame["Close"]
    close = close.dropna().sort_index()
    if len(close) < 2 or close.index.has_duplicates:
        raise ValueError("Historical data needs at least two distinct timestamps")
    times = (close.index - close.index[0]).total_seconds().to_numpy() / (365 * 86400)
    return close, times


def study(prices, times, args):
    strike = args.strike if args.strike is not None else prices[0, 0]
    rows, samples = [], {}
    for vol in args.hedge_vols:
        for every in args.rebalance:
            for bps in sorted({0.0, args.cost_bps}):
                result = hedge(prices, times, strike, vol, args.rate, args.kind, every, bps)
                pnl = result.pnl
                if not np.allclose(pnl, result.base_grid_error + result.stale_delta_pnl - result.friction,
                                   atol=1e-8, rtol=1e-8):
                    raise RuntimeError("Hedge ledger and P&L attribution failed to reconcile")
                key = (vol, every, bps)
                samples[key] = pd.DataFrame(vars(result))
                rows.append(dict(hedge_vol=vol, rebalance_every=every, cost_bps=bps,
                                 paths=len(pnl), premium=result.premium.mean(),
                                 mean_pnl=pnl.mean(), std_pnl=pnl.std(),
                                 rmse=np.sqrt(np.mean(pnl**2)),
                                 p05=np.quantile(pnl, 0.05), p50=np.median(pnl),
                                 p95=np.quantile(pnl, 0.95), loss_rate=np.mean(pnl < 0),
                                 mean_base_grid_error=result.base_grid_error.mean(),
                                 mean_stale_delta_pnl=result.stale_delta_pnl.mean(),
                                 mean_friction=result.friction.mean(),
                                 mean_turnover=result.turnover.mean(),
                                 mean_gamma_theta=result.gamma_theta.mean(),
                                 unhedged_rmse=np.sqrt(np.mean(result.unhedged_pnl**2))))
    return pd.DataFrame(rows), samples


def plot(summary, samples, close, args):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    selected = summary[summary.cost_bps == args.cost_bps]
    if close is None:
        frequency = min(args.rebalance)
        for vol in args.hedge_vols:
            values = samples[vol, frequency, args.cost_bps].pnl
            axes[0].hist(values, bins=45, histtype="step", linewidth=1.6,
                         density=True, label=f"{vol:.0%} hedge vol")
        axes[0].axvline(0, color="black", linewidth=0.8)
        axes[0].set(title=f"P&L distribution · every {frequency} bar(s)",
                    xlabel="Terminal P&L ($)", ylabel="Density")
        axes[0].legend()
        metric, ylabel = "rmse", "P&L RMSE ($)"
    else:
        axes[0].plot(close.index, close)
        axes[0].set(title="Historical replay · adjusted close", ylabel="Price ($)")
        axes[0].tick_params(axis="x", labelrotation=25)
        metric, ylabel = "mean_pnl", "Terminal P&L ($)"
    for vol, group in selected.groupby("hedge_vol"):
        group = group.sort_values("rebalance_every")
        axes[1].plot(group.rebalance_every, group[metric], marker="o", label=f"{vol:.0%} hedge vol")
    axes[1].set(title=f"Hedge frequency · {args.cost_bps:g} bps per trade",
                xlabel="Observations between rebalances", ylabel=ylabel)
    axes[1].set_xticks(sorted(set(args.rebalance)))
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.savefig(args.out / "study.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["synthetic", "historical"])
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--kind", choices=["call", "put"], default="call")
    parser.add_argument("--strike", type=float)
    parser.add_argument("--rate", type=float, default=0.04)
    parser.add_argument("--hedge-vols", nargs="+", type=float, default=[0.15, 0.20, 0.25])
    parser.add_argument("--rebalance", nargs="+", type=int, default=[1, 5, 21])
    parser.add_argument("--cost-bps", type=float, default=5)
    parser.add_argument("--spot", type=float, default=100)
    parser.add_argument("--duration", type=float, default=0.25, help="Synthetic maturity in years")
    parser.add_argument("--steps", type=int, default=252)
    parser.add_argument("--paths", type=int, default=5000)
    parser.add_argument("--realized-vol", type=float, default=0.20, help="GBM volatility input")
    parser.add_argument("--drift", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--interval", default="1d")
    parser.add_argument("--period", default="3mo")
    parser.add_argument("--csv", type=Path, help="Historical CSV with timestamp and close columns")
    args = parser.parse_args()

    try:
        close = None
        if args.mode == "historical":
            close, times = historical_prices(args.ticker, args.interval, args.period, args.csv)
            prices = close.to_numpy(dtype=float)[None, :]
        else:
            if (not np.isfinite([args.duration, args.spot, args.realized_vol, args.drift]).all()
                    or min(args.steps, args.paths, args.duration, args.spot) <= 0
                    or args.realized_vol < 0 or args.seed < 0):
                raise ValueError("Invalid synthetic path parameters")
            times = np.linspace(0, args.duration, args.steps + 1)
            prices = gbm(args.spot, times, args.realized_vol, args.drift, args.paths, args.seed)
        args.hedge_vols = sorted(set(args.hedge_vols))
        args.rebalance = sorted(set(args.rebalance))
        summary, samples = study(prices, times, args)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))

    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "scenarios.csv", index=False)
    pd.concat(samples, names=["hedge_vol", "rebalance_every", "cost_bps", "path_id"]).to_csv(
        args.out / "path_pnl.csv"
    )
    if close is not None:
        close.to_csv(args.out / "prices.csv", index_label="timestamp", header=["close"])
    plot(summary, samples, close, args)
    print(summary[["hedge_vol", "rebalance_every", "cost_bps", "mean_pnl", "rmse",
                   "mean_friction"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
