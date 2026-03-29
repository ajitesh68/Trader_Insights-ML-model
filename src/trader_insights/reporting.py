from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def _frame_block(title: str, df: pd.DataFrame, rows: int = 10) -> str:
    preview = df.head(rows).copy()
    return f"### {title}\n\n```text\n{preview.to_string(index=False)}\n```\n"


def build_assignment_summary_markdown(
    quality_summary: pd.DataFrame,
    sentiment_summary: pd.DataFrame,
    model_metrics: pd.DataFrame,
    insights: list[str],
    strategies: list[str],
    cluster_summary: pd.DataFrame | None = None,
) -> str:
    lines = [
        "# Trader Behavior vs Market Sentiment",
        "",
        "## Methodology",
        "",
        "- Loaded the Fear/Greed index and Hyperliquid trader history datasets.",
        "- Standardized timestamps to daily granularity and merged trader account-days with the corresponding sentiment label.",
        "- Built account-day metrics for PnL, win rate, trade frequency, average trade size, downside proxy, and long/short bias.",
        "- Segmented traders by frequency, size, and consistency to compare which profiles handled different sentiment regimes better.",
        "- Trained a logistic-regression baseline to predict whether an account's next trading day would be profitable.",
        "",
        "## Data Quality Snapshot",
        "",
        _frame_block("Dataset Summary", quality_summary),
        "## Key Insights",
        "",
    ]

    lines.extend([f"- {insight}" for insight in insights])
    lines.extend(
        [
            "",
            "## Strategy Recommendations",
            "",
        ]
    )
    lines.extend([f"- {strategy}" for strategy in strategies])
    lines.extend(
        [
            "",
            "## Basic Model",
            "",
            _frame_block("Next-Day Profitability Model Metrics", model_metrics),
            "## Sentiment Summary",
            "",
            _frame_block("Sentiment Regime Comparison", sentiment_summary),
        ]
    )
    
    if cluster_summary is not None and not cluster_summary.empty:
        lines.extend(
            [
                "## Behavioral Archetypes (Clustering)",
                "",
                "- Used K-Means clustering (k=3) on trading profiles to identify behavioral archetypes.",
                "- Features: Activity levels, trade size, win rate, long ratio, and leverage.",
                "",
                _frame_block("Cluster Centers", cluster_summary),
            ]
        )

    lines.extend(
        [
            "## Limitations",
            "",
            "- The trader extract does not expose an explicit leverage field, so segmentation relies on trade size, activity, and consistency.",
            "- Sentiment is analyzed at the day level; intraday shifts are not captured.",
            "- The predictive model is a baseline and should be treated as directional, not production-grade.",
        ]
    )

    return "\n".join(lines)
