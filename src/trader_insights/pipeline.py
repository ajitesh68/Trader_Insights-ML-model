from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from trader_insights.analysis import (
    build_data_quality_summary,
    build_insights,
    build_strategy_recommendations,
    compare_sentiment_regimes,
    merge_daily_metrics_with_sentiment,
    summarize_segments,
)
from trader_insights.config import (
    DEFAULT_SENTIMENT_PATH,
    DEFAULT_TRADES_PATH,
    FIGURES_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    TABLES_DIR,
)
from trader_insights.features import build_account_profiles, build_daily_account_metrics
from trader_insights.io import load_sentiment_data, load_trader_data
from trader_insights.modeling import ModelArtifacts, train_profitability_model, ClusterArtifacts, cluster_trader_profiles
from trader_insights.reporting import build_assignment_summary_markdown, write_csv
from trader_insights.visualization import (
    save_behavior_comparison_chart,
    save_daily_pnl_distribution_chart,
    save_leverage_distribution_chart,
    save_model_coefficients_chart,
    save_segment_heatmap,
    save_sentiment_pnl_chart,
    save_cluster_heatmap,
)


@dataclass
class PipelineArtifacts:
    quality_summary: pd.DataFrame
    missing_summary: pd.DataFrame
    daily_metrics: pd.DataFrame
    metrics_with_sentiment: pd.DataFrame
    account_profiles: pd.DataFrame
    sentiment_summary: pd.DataFrame
    segment_summaries: dict[str, pd.DataFrame]
    model: ModelArtifacts
    clusters: ClusterArtifacts
    insights: list[str]
    strategies: list[str]


def _ensure_directories() -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _write_outputs(artifacts: PipelineArtifacts) -> None:
    write_csv(artifacts.quality_summary, TABLES_DIR / "data_quality_summary.csv")
    write_csv(artifacts.missing_summary, TABLES_DIR / "missing_values_summary.csv")
    write_csv(artifacts.daily_metrics, PROCESSED_DATA_DIR / "daily_account_metrics.csv")
    write_csv(artifacts.metrics_with_sentiment, PROCESSED_DATA_DIR / "daily_metrics_with_sentiment.csv")
    write_csv(artifacts.account_profiles, PROCESSED_DATA_DIR / "account_profiles.csv")
    write_csv(artifacts.sentiment_summary, TABLES_DIR / "sentiment_regime_summary.csv")
    write_csv(artifacts.model.metrics, TABLES_DIR / "baseline_model_metrics.csv")
    write_csv(artifacts.model.predictions, TABLES_DIR / "baseline_model_predictions.csv")
    write_csv(artifacts.model.coefficients, TABLES_DIR / "baseline_model_coefficients.csv")
    
    if not artifacts.clusters.cluster_summary.empty:
        write_csv(artifacts.clusters.cluster_summary, TABLES_DIR / "cluster_summary.csv")

    for segment_name, frame in artifacts.segment_summaries.items():
        write_csv(frame, TABLES_DIR / f"{segment_name}_summary.csv")

    save_sentiment_pnl_chart(artifacts.sentiment_summary, FIGURES_DIR / "avg_daily_pnl_by_sentiment.png")
    save_behavior_comparison_chart(artifacts.sentiment_summary, FIGURES_DIR / "behavior_by_sentiment.png")
    save_daily_pnl_distribution_chart(
        artifacts.metrics_with_sentiment,
        FIGURES_DIR / "daily_pnl_distribution_by_sentiment.png",
    )
    save_segment_heatmap(
        artifacts.segment_summaries["consistency_segment"],
        "consistency_segment",
        FIGURES_DIR / "consistency_segment_pnl_heatmap.png",
    )
    if "leverage_segment" in artifacts.segment_summaries:
        save_segment_heatmap(
            artifacts.segment_summaries["leverage_segment"],
            "leverage_segment",
            FIGURES_DIR / "leverage_segment_pnl_heatmap.png",
        )
    save_leverage_distribution_chart(
        artifacts.metrics_with_sentiment,
        FIGURES_DIR / "leverage_distribution_by_sentiment.png",
    )
    save_model_coefficients_chart(
        artifacts.model.coefficients,
        FIGURES_DIR / "baseline_model_top_coefficients.png",
    )
    if not artifacts.clusters.cluster_summary.empty:
        save_cluster_heatmap(
            artifacts.clusters.cluster_summary,
            FIGURES_DIR / "archetype_characteristics.png",
        )

    summary_markdown = build_assignment_summary_markdown(
        artifacts.quality_summary,
        artifacts.sentiment_summary,
        artifacts.model.metrics,
        artifacts.insights,
        artifacts.strategies,
        artifacts.clusters.cluster_summary,
    )
    (REPORTS_DIR / "assignment_summary.md").write_text(summary_markdown, encoding="utf-8")


def run_pipeline(
    sentiment_path: Path | str = DEFAULT_SENTIMENT_PATH,
    trades_path: Path | str = DEFAULT_TRADES_PATH,
    write_outputs: bool = True,
) -> PipelineArtifacts:
    _ensure_directories()

    sentiment = load_sentiment_data(sentiment_path)
    trades = load_trader_data(trades_path)

    quality_summary, missing_summary = build_data_quality_summary(sentiment, trades)
    daily_metrics = build_daily_account_metrics(trades)
    metrics_with_sentiment = merge_daily_metrics_with_sentiment(daily_metrics, sentiment)
    account_profiles = build_account_profiles(daily_metrics)
    clusters = cluster_trader_profiles(account_profiles)
    
    # We pass the clustered profiles to segments and analysis just in case
    # it's useful, but it doesn't change existing behavior.
    sentiment_summary = compare_sentiment_regimes(metrics_with_sentiment)
    segment_summaries = summarize_segments(metrics_with_sentiment, clusters.profiles_with_clusters)
    model = train_profitability_model(metrics_with_sentiment)
    insights = build_insights(sentiment_summary, segment_summaries)
    strategies = build_strategy_recommendations(sentiment_summary, segment_summaries)

    artifacts = PipelineArtifacts(
        quality_summary=quality_summary,
        missing_summary=missing_summary,
        daily_metrics=daily_metrics,
        metrics_with_sentiment=metrics_with_sentiment,
        account_profiles=clusters.profiles_with_clusters,
        sentiment_summary=sentiment_summary,
        segment_summaries=segment_summaries,
        model=model,
        clusters=clusters,
        insights=insights,
        strategies=strategies,
    )

    if write_outputs:
        _write_outputs(artifacts)

    return artifacts
