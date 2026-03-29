from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from trader_insights.config import ORDERED_SENTIMENT_BUCKETS

sns.set_theme(style="whitegrid", context="talk")


def save_sentiment_pnl_chart(sentiment_summary: pd.DataFrame, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=sentiment_summary,
        x="sentiment_bucket",
        y="avg_daily_pnl",
        hue="sentiment_bucket",
        order=ORDERED_SENTIMENT_BUCKETS,
        palette=["#c44536", "#95a5a6", "#27ae60"],
        legend=False,
        ax=axis,
    )
    axis.set_title("Average Daily PnL by Sentiment Regime")
    axis.set_xlabel("Sentiment")
    axis.set_ylabel("Average Daily PnL")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_behavior_comparison_chart(sentiment_summary: pd.DataFrame, output_path: Path) -> None:
    metrics = [
        ("avg_win_rate", "Average Win Rate"),
        ("avg_orders_per_day", "Orders per Account-Day"),
        ("avg_trade_size_usd", "Average Trade Size (USD)"),
        ("avg_long_share", "Average Long Share"),
    ]
    if "avg_leverage" in sentiment_summary.columns:
        metrics.append(("avg_leverage", "Average Leverage (x)"))

    melted = sentiment_summary.melt(
        id_vars="sentiment_bucket",
        value_vars=[metric for metric, _ in metrics],
        var_name="metric",
        value_name="value",
    )
    label_lookup = dict(metrics)
    melted["metric"] = melted["metric"].map(label_lookup)

    nrows, ncols = (2, 2) if len(metrics) <= 4 else (3, 2)
    figure, axes = plt.subplots(nrows, ncols, figsize=(14, 5 * nrows))
    flat_axes = axes.flat
    for axis, metric_name in zip(flat_axes, label_lookup.values()):
        subset = melted[melted["metric"] == metric_name]
        sns.barplot(
            data=subset,
            x="sentiment_bucket",
            y="value",
            hue="sentiment_bucket",
            order=ORDERED_SENTIMENT_BUCKETS,
            palette=["#c44536", "#95a5a6", "#27ae60"],
            legend=False,
            ax=axis,
        )
        axis.set_title(metric_name)
        axis.set_xlabel("")
        axis.set_ylabel("")

    # hide unused subplot(s)
    for idx in range(len(metrics), nrows * ncols):
        flat_axes[idx].set_visible(False)

    figure.suptitle("Behavior Shifts Across Sentiment Regimes", y=1.02)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_daily_pnl_distribution_chart(metrics_with_sentiment: pd.DataFrame, output_path: Path) -> None:
    filtered = metrics_with_sentiment[
        metrics_with_sentiment["sentiment_bucket"].isin(ORDERED_SENTIMENT_BUCKETS)
    ].copy()
    filtered["sentiment_bucket"] = pd.Categorical(
        filtered["sentiment_bucket"],
        categories=ORDERED_SENTIMENT_BUCKETS,
        ordered=True,
    )

    figure, axis = plt.subplots(figsize=(10, 6))
    sns.boxplot(
        data=filtered,
        x="sentiment_bucket",
        y="daily_pnl",
        hue="sentiment_bucket",
        order=ORDERED_SENTIMENT_BUCKETS,
        palette=["#c44536", "#95a5a6", "#27ae60"],
        legend=False,
        showfliers=False,
        ax=axis,
    )
    axis.set_title("Daily PnL Distribution by Sentiment Regime")
    axis.set_xlabel("Sentiment")
    axis.set_ylabel("Daily PnL")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_segment_heatmap(segment_summary: pd.DataFrame, segment_column: str, output_path: Path) -> None:
    pivot = segment_summary.pivot(index=segment_column, columns="sentiment_bucket", values="avg_daily_pnl")
    pivot = pivot.reindex(columns=ORDERED_SENTIMENT_BUCKETS)

    figure, axis = plt.subplots(figsize=(10, 5))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn", center=0, ax=axis)
    axis.set_title(f"Average Daily PnL by {segment_column.replace('_', ' ').title()} and Sentiment")
    axis.set_xlabel("Sentiment")
    axis.set_ylabel(segment_column.replace("_", " ").title())
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_model_coefficients_chart(coefficients: pd.DataFrame, output_path: Path) -> None:
    top = coefficients.head(10).iloc[::-1]
    figure, axis = plt.subplots(figsize=(11, 7))
    colors = ["#27ae60" if value >= 0 else "#c44536" for value in top["coefficient"]]
    axis.barh(top["feature"], top["coefficient"], color=colors)
    axis.set_title("Baseline Model: Top Coefficients")
    axis.set_xlabel("Coefficient")
    axis.set_ylabel("Feature")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_leverage_distribution_chart(metrics_with_sentiment: pd.DataFrame, output_path: Path) -> None:
    """Histogram of daily average leverage clipped at 95th percentile, split by sentiment."""
    if "avg_leverage" not in metrics_with_sentiment.columns:
        return

    filtered = metrics_with_sentiment[
        metrics_with_sentiment["sentiment_bucket"].isin(ORDERED_SENTIMENT_BUCKETS)
    ].copy()
    clip_val = filtered["avg_leverage"].quantile(0.95)
    filtered["avg_leverage_clipped"] = filtered["avg_leverage"].clip(upper=clip_val)

    figure, axis = plt.subplots(figsize=(10, 6))
    palette = {"Fear": "#c44536", "Neutral": "#95a5a6", "Greed": "#27ae60"}
    for bucket in ORDERED_SENTIMENT_BUCKETS:
        subset = filtered[filtered["sentiment_bucket"] == bucket]["avg_leverage_clipped"].dropna()
        if not subset.empty:
            axis.hist(subset, bins=30, alpha=0.55, label=bucket, color=palette[bucket], edgecolor="white")

    axis.set_title("Leverage Distribution by Sentiment Regime")
    axis.set_xlabel("Average Daily Leverage (x)")
    axis.set_ylabel("Account-Days")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_cluster_heatmap(cluster_summary: pd.DataFrame, output_path: Path) -> None:
    if cluster_summary.empty:
        return

    # Prepare data for heatmap: drop counts, set index
    if "account_count" in cluster_summary.columns:
        data = cluster_summary.drop(columns=["account_count"])
    else:
        data = cluster_summary.copy()

    data = data.set_index("behavioral_archetype")

    # Scale the columns manually so they are comparable in color intensity on the heatmap
    # Using MinMax scaling per column
    scaled_data = (data - data.min()) / (data.max() - data.min() + 1e-9)

    figure, axis = plt.subplots(figsize=(12, 6))
    
    # Use standard labels for columns
    def clean_name(c):
        return c.replace("avg_", "").replace("_", " ").title()

    scaled_data.columns = [clean_name(c) for c in scaled_data.columns]

    # Create annotations (actual values)
    annot_data = data.copy()
    annot_data.columns = scaled_data.columns
    
    sns.heatmap(
        scaled_data, 
        annot=annot_data, 
        fmt=".2f", 
        cmap="YlGnBu", 
        ax=axis,
        cbar_kws={'label': 'Relative Intensity (Min=0, Max=1)'}
    )
    
    axis.set_title("Trader Behavioral Archetypes (Cluster Centers)")
    axis.set_xlabel("Behavioral Metric")
    axis.set_ylabel("")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
