from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from trader_insights.config import ORDERED_SENTIMENT_BUCKETS


def build_data_quality_summary(sentiment: pd.DataFrame, trades: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = pd.DataFrame(
        [
            {
                "dataset": "fear_greed_index",
                "rows": len(sentiment),
                "columns": len(sentiment.columns),
                "duplicates": int(sentiment.duplicated().sum()),
                "missing_values": int(sentiment.isna().sum().sum()),
                "date_min": sentiment["date"].min(),
                "date_max": sentiment["date"].max(),
            },
            {
                "dataset": "historical_data",
                "rows": len(trades),
                "columns": len(trades.columns),
                "duplicates": int(trades.duplicated().sum()),
                "missing_values": int(trades.isna().sum().sum()),
                "date_min": trades["trade_date"].min(),
                "date_max": trades["trade_date"].max(),
            },
        ]
    )

    missing_frames = []
    for dataset_name, frame in [("fear_greed_index", sentiment), ("historical_data", trades)]:
        missing = frame.isna().sum().rename("missing_count").reset_index()
        missing.columns = ["column", "missing_count"]
        missing.insert(0, "dataset", dataset_name)
        missing["missing_pct"] = np.where(len(frame) > 0, missing["missing_count"] / len(frame), 0.0)
        missing_frames.append(missing.sort_values("missing_count", ascending=False))

    return summary, pd.concat(missing_frames, ignore_index=True)


def merge_daily_metrics_with_sentiment(daily_metrics: pd.DataFrame, sentiment: pd.DataFrame) -> pd.DataFrame:
    lookup_columns = ["date", "classification", "sentiment_bucket"]
    if "value" in sentiment.columns:
        lookup_columns.append("value")

    merged = daily_metrics.merge(
        sentiment[lookup_columns],
        left_on="trade_date",
        right_on="date",
        how="left",
    )
    if "value" in merged.columns:
        merged = merged.rename(columns={"value": "sentiment_value"})
    return merged


def compare_sentiment_regimes(metrics_with_sentiment: pd.DataFrame) -> pd.DataFrame:
    filtered = metrics_with_sentiment[
        metrics_with_sentiment["sentiment_bucket"].isin(ORDERED_SENTIMENT_BUCKETS)
    ].copy()

    agg_dict = dict(
        account_days=("account", "size"),
        active_accounts=("account", pd.Series.nunique),
        avg_daily_pnl=("daily_pnl", "mean"),
        median_daily_pnl=("daily_pnl", "median"),
        avg_net_pnl_after_fees=("net_pnl_after_fees", "mean"),
        avg_win_rate=("win_rate", "mean"),
        positive_day_rate=("profitable_day", "mean"),
        avg_downside_pnl=("downside_pnl", "mean"),
        avg_orders_per_day=("trade_count", "mean"),
        avg_fills_per_day=("fill_count", "mean"),
        avg_trade_size_usd=("avg_trade_size_usd", "mean"),
        avg_total_volume_usd=("total_volume_usd", "mean"),
        avg_long_share=("long_share", "mean"),
        avg_long_short_ratio=("long_short_ratio", "mean"),
    )
    if "avg_leverage" in filtered.columns:
        agg_dict["avg_leverage"] = ("avg_leverage", "mean")

    summary = (
        filtered.groupby("sentiment_bucket", as_index=False)
        .agg(**agg_dict)
        .reset_index(drop=True)
    )

    if "sentiment_value" in filtered.columns:
        sentiment_scores = (
            filtered.groupby("sentiment_bucket", as_index=False)["sentiment_value"]
            .mean()
            .rename(columns={"sentiment_value": "avg_sentiment_score"})
        )
        summary = summary.merge(sentiment_scores, on="sentiment_bucket", how="left")

    summary["sentiment_bucket"] = pd.Categorical(
        summary["sentiment_bucket"],
        categories=ORDERED_SENTIMENT_BUCKETS,
        ordered=True,
    )
    return summary.sort_values("sentiment_bucket").reset_index(drop=True)


def _detect_segment_columns(account_profiles: pd.DataFrame) -> tuple[str, ...]:
    """Return the segment columns actually present in the profiles frame."""
    candidates = ("frequency_segment", "size_segment", "consistency_segment", "leverage_segment")
    return tuple(col for col in candidates if col in account_profiles.columns)


def summarize_segments(
    metrics_with_sentiment: pd.DataFrame,
    account_profiles: pd.DataFrame,
    segment_columns: Iterable[str] | None = None,
) -> dict[str, pd.DataFrame]:
    if segment_columns is None:
        segment_columns = _detect_segment_columns(account_profiles)
    joined = metrics_with_sentiment.merge(
        account_profiles[["account", *segment_columns]],
        on="account",
        how="left",
    )

    summaries: dict[str, pd.DataFrame] = {}
    for segment_column in segment_columns:
        seg_agg = dict(
            account_days=("account", "size"),
            avg_daily_pnl=("daily_pnl", "mean"),
            avg_win_rate=("win_rate", "mean"),
            positive_day_rate=("profitable_day", "mean"),
            avg_orders_per_day=("trade_count", "mean"),
            avg_trade_size_usd=("avg_trade_size_usd", "mean"),
            avg_long_share=("long_share", "mean"),
        )
        if "avg_leverage" in joined.columns:
            seg_agg["avg_leverage"] = ("avg_leverage", "mean")

        summary = (
            joined[joined["sentiment_bucket"].isin(ORDERED_SENTIMENT_BUCKETS)]
            .groupby([segment_column, "sentiment_bucket"], as_index=False)
            .agg(**seg_agg)
        )
        summary["sentiment_bucket"] = pd.Categorical(
            summary["sentiment_bucket"],
            categories=ORDERED_SENTIMENT_BUCKETS,
            ordered=True,
        )
        summaries[segment_column] = summary.sort_values([segment_column, "sentiment_bucket"]).reset_index(drop=True)

    return summaries


def _pick_regime(summary: pd.DataFrame, bucket: str) -> pd.Series | None:
    subset = summary[summary["sentiment_bucket"].astype(str) == bucket]
    if subset.empty:
        return None
    return subset.iloc[0]


def _pick_best_segment(segment_summary: pd.DataFrame, bucket: str) -> pd.Series | None:
    subset = segment_summary[segment_summary["sentiment_bucket"].astype(str) == bucket]
    if subset.empty:
        return None
    return subset.sort_values("avg_daily_pnl", ascending=False).iloc[0]


def build_insights(sentiment_summary: pd.DataFrame, segment_summaries: dict[str, pd.DataFrame]) -> list[str]:
    insights: list[str] = []

    fear = _pick_regime(sentiment_summary, "Fear")
    greed = _pick_regime(sentiment_summary, "Greed")
    neutral = _pick_regime(sentiment_summary, "Neutral")

    if fear is not None and greed is not None:
        pnl_delta = greed["avg_daily_pnl"] - fear["avg_daily_pnl"]
        win_rate_delta = (greed["avg_win_rate"] - fear["avg_win_rate"]) * 100
        insights.append(
            "Greed days averaged "
            f"{greed['avg_daily_pnl']:.2f} daily PnL per account-day versus {fear['avg_daily_pnl']:.2f} on Fear days "
            f"({pnl_delta:+.2f} delta), while win rate moved by {win_rate_delta:+.1f} percentage points."
        )

        trade_delta = greed["avg_orders_per_day"] - fear["avg_orders_per_day"]
        size_delta_pct = 0.0
        if fear["avg_trade_size_usd"] != 0:
            size_delta_pct = ((greed["avg_trade_size_usd"] / fear["avg_trade_size_usd"]) - 1) * 100
        insights.append(
            "Trader behavior shifted with sentiment: Greed days saw "
            f"{trade_delta:+.2f} more orders per account-day and {size_delta_pct:+.1f}% change in average trade size "
            f"relative to Fear days."
        )

    if neutral is not None and fear is not None and greed is not None:
        strongest_regime = sentiment_summary.sort_values("avg_daily_pnl", ascending=False).iloc[0]
        insights.append(
            f"{strongest_regime['sentiment_bucket']} was the strongest regime in the sample, with "
            f"{strongest_regime['avg_daily_pnl']:.2f} average daily PnL and "
            f"{strongest_regime['positive_day_rate'] * 100:.1f}% profitable account-days."
        )

    consistency_summary = segment_summaries.get("consistency_segment")
    if consistency_summary is not None and not consistency_summary.empty:
        best_greed_segment = _pick_best_segment(consistency_summary, "Greed")
        best_fear_segment = _pick_best_segment(consistency_summary, "Fear")
        if best_greed_segment is not None and best_fear_segment is not None:
            insights.append(
                f"Segment dispersion matters: {best_greed_segment['consistency_segment']} performed best on Greed days "
                f"({best_greed_segment['avg_daily_pnl']:.2f} average daily PnL), while "
                f"{best_fear_segment['consistency_segment']} led on Fear days "
                f"({best_fear_segment['avg_daily_pnl']:.2f})."
            )

    return insights[:3]


def build_strategy_recommendations(
    sentiment_summary: pd.DataFrame,
    segment_summaries: dict[str, pd.DataFrame],
) -> list[str]:
    strategies: list[str] = []

    fear = _pick_regime(sentiment_summary, "Fear")
    greed = _pick_regime(sentiment_summary, "Greed")
    frequency_summary = segment_summaries.get("frequency_segment")
    consistency_summary = segment_summaries.get("consistency_segment")

    if fear is not None and greed is not None:
        if greed["avg_daily_pnl"] >= fear["avg_daily_pnl"]:
            strategies.append(
                "Use a regime-aware risk budget: keep larger size and normal activity on Greed days, "
                "but cut participation and target tighter risk limits on Fear days where account-day PnL is weaker."
            )
        else:
            strategies.append(
                "Treat Fear days as the stronger regime in this sample, but keep Greed days defensive unless realized win rate also improves."
            )

    if frequency_summary is not None and not frequency_summary.empty:
        best_frequency = frequency_summary.sort_values("avg_daily_pnl", ascending=False).iloc[0]
        strategies.append(
            f"Bias execution toward the {best_frequency['frequency_segment'].lower()} profile when "
            f"{str(best_frequency['sentiment_bucket']).lower()} conditions appear, since that segment posted the strongest "
            f"average daily PnL in the segment table."
        )

    if consistency_summary is not None and not consistency_summary.empty and len(strategies) < 2:
        laggard = consistency_summary.sort_values("avg_daily_pnl", ascending=True).iloc[0]
        strategies.append(
            f"Add a de-risking rule for {laggard['consistency_segment'].lower()} accounts on "
            f"{str(laggard['sentiment_bucket']).lower()} days: reduce size, require higher win-rate confirmation, or skip low-edge trades."
        )

    return strategies[:2]
