from __future__ import annotations

import numpy as np
import pandas as pd


def assign_binary_segment(series: pd.Series, high_label: str, low_label: str) -> pd.Series:
    clean_series = series.dropna()
    if clean_series.empty:
        return pd.Series(["Unknown"] * len(series), index=series.index, dtype="string")

    threshold = clean_series.median()
    labels = np.where(series.fillna(-np.inf) >= threshold, high_label, low_label)
    return pd.Series(labels, index=series.index, dtype="string")


def _compute_trade_leverage(working: pd.DataFrame) -> pd.Series:
    """Derive implied leverage per trade fill.

    Formula: leverage = |start_position| * execution_price / size_usd
    This measures how large the existing position exposure is relative to
    the notional value of the current trade.  Values are capped at 200x
    to avoid infinities from near-zero denominators.
    """
    default = pd.Series(0.0, index=working.index)

    start_pos = pd.to_numeric(
        working["start_position"] if "start_position" in working.columns else default,
        errors="coerce",
    ).fillna(0.0)

    exec_price = pd.to_numeric(
        working["execution_price"] if "execution_price" in working.columns else default,
        errors="coerce",
    ).fillna(0.0)

    size_usd = pd.to_numeric(
        working["size_usd"] if "size_usd" in working.columns else default,
        errors="coerce",
    ).fillna(0.0)

    position_value = start_pos.abs() * exec_price
    leverage = np.where(size_usd > 0, position_value / size_usd, np.nan)
    leverage = np.clip(leverage, a_min=None, a_max=200.0)  # cap at 200x
    return pd.Series(leverage, index=working.index, name="trade_leverage")


def build_daily_account_metrics(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()

    working = trades.copy()
    for optional_column, default_value in [("order_id", pd.NA), ("transaction_hash", pd.NA), ("coin", pd.NA)]:
        if optional_column not in working.columns:
            working[optional_column] = default_value

    working["size_usd"] = pd.to_numeric(working["size_usd"], errors="coerce").fillna(0.0)
    working["closed_pnl"] = pd.to_numeric(working["closed_pnl"], errors="coerce").fillna(0.0)
    working["fee"] = pd.to_numeric(working.get("fee", 0.0), errors="coerce").fillna(0.0)
    working["net_pnl_after_fees"] = working["closed_pnl"] - working["fee"]
    working["is_realized_trade"] = working["closed_pnl"].ne(0)
    working["is_winning_trade"] = working["closed_pnl"].gt(0)
    working["buy_volume_usd"] = np.where(working["side"].eq("BUY"), working["size_usd"], 0.0)
    working["sell_volume_usd"] = np.where(working["side"].eq("SELL"), working["size_usd"], 0.0)
    working["downside_pnl"] = np.where(working["closed_pnl"].lt(0), working["closed_pnl"].abs(), 0.0)
    working["fill_count"] = 1
    working["trade_leverage"] = _compute_trade_leverage(working)

    daily_metrics = (
        working.groupby(["account", "trade_date"], as_index=False)
        .agg(
            fill_count=("fill_count", "sum"),
            trade_count=("order_id", pd.Series.nunique),
            unique_transactions=("transaction_hash", pd.Series.nunique),
            coins_traded=("coin", pd.Series.nunique),
            daily_pnl=("closed_pnl", "sum"),
            net_pnl_after_fees=("net_pnl_after_fees", "sum"),
            gross_fees=("fee", "sum"),
            avg_trade_size_usd=("size_usd", "mean"),
            median_trade_size_usd=("size_usd", "median"),
            total_volume_usd=("size_usd", "sum"),
            buy_volume_usd=("buy_volume_usd", "sum"),
            sell_volume_usd=("sell_volume_usd", "sum"),
            realized_trades=("is_realized_trade", "sum"),
            winning_trades=("is_winning_trade", "sum"),
            downside_pnl=("downside_pnl", "sum"),
            max_trade_pnl=("closed_pnl", "max"),
            min_trade_pnl=("closed_pnl", "min"),
            avg_leverage=("trade_leverage", "mean"),
            max_leverage=("trade_leverage", "max"),
        )
        .sort_values(["trade_date", "account"])
        .reset_index(drop=True)
    )

    daily_metrics["win_rate"] = np.where(
        daily_metrics["realized_trades"].gt(0),
        daily_metrics["winning_trades"] / daily_metrics["realized_trades"],
        np.nan,
    )
    daily_metrics["long_share"] = np.where(
        daily_metrics["total_volume_usd"].gt(0),
        daily_metrics["buy_volume_usd"] / daily_metrics["total_volume_usd"],
        np.nan,
    )
    daily_metrics["short_share"] = np.where(
        daily_metrics["total_volume_usd"].gt(0),
        daily_metrics["sell_volume_usd"] / daily_metrics["total_volume_usd"],
        np.nan,
    )
    daily_metrics["long_short_ratio"] = np.where(
        daily_metrics["sell_volume_usd"].gt(0),
        daily_metrics["buy_volume_usd"] / daily_metrics["sell_volume_usd"],
        np.nan,
    )
    daily_metrics["profitable_day"] = daily_metrics["daily_pnl"].gt(0)

    return daily_metrics


def build_account_profiles(daily_metrics: pd.DataFrame) -> pd.DataFrame:
    if daily_metrics.empty:
        return pd.DataFrame()

    agg_dict = dict(
        active_days=("trade_date", "nunique"),
        total_daily_pnl=("daily_pnl", "sum"),
        avg_daily_pnl=("daily_pnl", "mean"),
        median_daily_pnl=("daily_pnl", "median"),
        avg_win_rate=("win_rate", "mean"),
        avg_orders_per_day=("trade_count", "mean"),
        avg_fills_per_day=("fill_count", "mean"),
        avg_trade_size_usd=("avg_trade_size_usd", "mean"),
        total_volume_usd=("total_volume_usd", "sum"),
        positive_day_rate=("profitable_day", "mean"),
        avg_downside_pnl=("downside_pnl", "mean"),
        avg_long_share=("long_share", "mean"),
    )
    if "avg_leverage" in daily_metrics.columns:
        agg_dict["avg_leverage"] = ("avg_leverage", "mean")
        agg_dict["max_leverage"] = ("max_leverage", "max")

    profiles = (
        daily_metrics.groupby("account", as_index=False)
        .agg(**agg_dict)
        .sort_values("total_daily_pnl", ascending=False)
        .reset_index(drop=True)
    )

    profiles["frequency_segment"] = assign_binary_segment(
        profiles["avg_orders_per_day"],
        high_label="Frequent Trader",
        low_label="Infrequent Trader",
    )
    profiles["size_segment"] = assign_binary_segment(
        profiles["avg_trade_size_usd"],
        high_label="Large Size Trader",
        low_label="Small Size Trader",
    )

    consistency_median = profiles["positive_day_rate"].dropna().median()
    profiles["consistency_segment"] = np.where(
        profiles["positive_day_rate"].fillna(0).ge(consistency_median) & profiles["total_daily_pnl"].gt(0),
        "Consistent Winner",
        "Inconsistent / Losing",
    )

    if "avg_leverage" in profiles.columns:
        profiles["leverage_segment"] = assign_binary_segment(
            profiles["avg_leverage"],
            high_label="High Leverage",
            low_label="Low Leverage",
        )

    return profiles
