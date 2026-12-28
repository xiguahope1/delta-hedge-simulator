"""Interactive Monte Carlo demo for the delta-hedging simulator."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from hedge import gbm, hedge


@st.cache_data
def compare(kind, market_vol, hedge_vol, every, cost_bps):
    times = np.linspace(0, 0.25, 253)
    prices = gbm(100, times, market_vol, drift=0.04, paths=5000, seed=42)
    results = {}
    for label, frequency, cost in [
        ("Selected hedge", every, cost_bps),
        ("Every bar", 1, cost_bps),
        ("Selected hedge, zero cost", every, 0),
    ]:
        results[label] = hedge(prices, times, 100, hedge_vol, 0.04, kind, frequency, cost)
    return results


def main():
    st.set_page_config(page_title="Delta Hedge Simulator", layout="wide")
    st.title("Delta Hedge Simulator")
    st.write("Simulate a short European option and compare hedge schedules on the same price paths.")
    with st.sidebar:
        st.header("Scenario settings")
        kind = st.radio("Option type", ["Call", "Put"]).lower()
        market_vol = st.slider("Simulated stock volatility (%)", 5, 60, 20)
        hedge_vol = st.slider("Pricing volatility (%)", 5, 60, 20)
        every = st.slider("Bars between rebalances", 1, 63, 5)
        cost_bps = st.slider("Execution cost (bps per trade)", 0, 25, 5)
        st.caption("5,000 paths · 252 bars over three months · $100 spot and strike · 4% funding and drift")

    scenarios = compare(kind, market_vol / 100, hedge_vol / 100, every, cost_bps)
    selected = scenarios["Selected hedge"]
    mean_pnl = selected.pnl.mean()
    rmse = np.sqrt(np.mean(selected.pnl**2))
    metrics = st.columns(3)
    metrics[0].metric("Mean terminal P&L", f"${mean_pnl:,.2f}")
    metrics[1].metric("Terminal P&L RMSE", f"${rmse:,.2f}")
    metrics[2].metric("Mean execution cost", f"${selected.friction.mean():,.2f}")

    chart, detail = st.columns([3, 2])
    with chart:
        st.subheader("Terminal P&L distribution")
        fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
        baseline = scenarios["Every bar"].pnl
        edges = np.histogram_bin_edges(np.concatenate([selected.pnl, baseline]), bins=55)
        ax.hist(selected.pnl, bins=edges, density=True, histtype="step", linewidth=2,
                color="#00796f", label="Selected hedge")
        if every != 1:
            ax.hist(baseline, bins=edges, density=True, histtype="step", linewidth=1.6,
                    color="#5747a8", label="Every bar")
        ax.axvline(0, color="#5e6670", linestyle="--", linewidth=1)
        ax.set(xlabel="Terminal P&L ($ per option share)", ylabel="Density")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    with detail:
        st.subheader("Mean P&L attribution")
        attribution = pd.DataFrame({
            "Component": ["Every-bar replication error", "Stale delta", "Execution cost", "Terminal P&L"],
            "P&L ($)": [selected.base_grid_error.mean(), selected.stale_delta_pnl.mean(),
                        -selected.friction.mean(), mean_pnl],
        })
        st.dataframe(attribution, hide_index=True, column_config={
            "P&L ($)": st.column_config.NumberColumn(format="%.4f")
        })
        st.caption("The three components sum to mean terminal P&L before rounding.")

    st.subheader("Compare hedge schedules")
    rows = []
    for label, result in scenarios.items():
        rows.append({
            "Scenario": label,
            "Mean P&L ($)": result.pnl.mean(),
            "RMSE ($)": np.sqrt(np.mean(result.pnl**2)),
            "5th percentile ($)": np.quantile(result.pnl, 0.05),
            "Mean friction ($)": result.friction.mean(),
        })
    comparison = pd.DataFrame(rows)
    st.dataframe(comparison, hide_index=True, column_config={
        column: st.column_config.NumberColumn(format="%.4f") for column in comparison.columns[1:]
    })
    st.caption("Changing pricing volatility changes both the premium collected and the deltas traded.")


if __name__ == "__main__":
    main()
