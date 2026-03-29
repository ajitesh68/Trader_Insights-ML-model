from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trader_insights.analysis import compare_sentiment_regimes, merge_daily_metrics_with_sentiment
from trader_insights.features import assign_binary_segment, build_account_profiles, build_daily_account_metrics
from trader_insights.io import map_sentiment_bucket
from trader_insights.modeling import build_model_dataset


class FeatureEngineeringTests(unittest.TestCase):
    def test_map_sentiment_bucket(self) -> None:
        self.assertEqual(map_sentiment_bucket("Extreme Fear"), "Fear")
        self.assertEqual(map_sentiment_bucket("Greed"), "Greed")
        self.assertEqual(map_sentiment_bucket("Neutral"), "Neutral")

    def test_build_daily_account_metrics(self) -> None:
        trades = pd.DataFrame(
            {
                "account": ["a", "a", "a", "b"],
                "trade_date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]),
                "side": ["BUY", "SELL", "BUY", "SELL"],
                "size_usd": [100.0, 50.0, 70.0, 80.0],
                "closed_pnl": [10.0, -5.0, 20.0, 0.0],
                "fee": [1.0, 0.5, 0.5, 0.2],
                "order_id": ["1", "2", "3", "4"],
                "transaction_hash": ["tx1", "tx2", "tx3", "tx4"],
                "coin": ["BTC", "BTC", "ETH", "ETH"],
            }
        )

        daily = build_daily_account_metrics(trades)
        row = daily[(daily["account"] == "a") & (daily["trade_date"] == pd.Timestamp("2024-01-01"))].iloc[0]

        self.assertEqual(row["trade_count"], 2)
        self.assertAlmostEqual(row["daily_pnl"], 5.0)
        self.assertAlmostEqual(row["net_pnl_after_fees"], 3.5)
        self.assertAlmostEqual(row["win_rate"], 0.5)
        self.assertAlmostEqual(row["long_share"], 100.0 / 150.0)

    def test_build_account_profiles_and_segments(self) -> None:
        daily = pd.DataFrame(
            {
                "account": ["a", "a", "b", "b"],
                "trade_date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-01", "2024-01-02"]),
                "fill_count": [3, 4, 1, 1],
                "trade_count": [3, 4, 1, 1],
                "daily_pnl": [20.0, 10.0, -5.0, 2.0],
                "win_rate": [1.0, 0.5, 0.0, 1.0],
                "avg_trade_size_usd": [200.0, 240.0, 50.0, 60.0],
                "total_volume_usd": [600.0, 960.0, 50.0, 60.0],
                "profitable_day": [True, True, False, True],
                "downside_pnl": [0.0, 0.0, 5.0, 0.0],
                "long_share": [0.7, 0.8, 0.4, 0.3],
            }
        )

        profiles = build_account_profiles(daily)
        self.assertIn("frequency_segment", profiles.columns)
        self.assertIn("size_segment", profiles.columns)
        self.assertIn("consistency_segment", profiles.columns)
        self.assertEqual(profiles.loc[profiles["account"] == "a", "frequency_segment"].iat[0], "Frequent Trader")

    def test_compare_sentiment_regimes(self) -> None:
        daily = pd.DataFrame(
            {
                "account": ["a", "b"],
                "trade_date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                "fill_count": [2, 3],
                "trade_count": [2, 3],
                "unique_transactions": [2, 3],
                "coins_traded": [1, 2],
                "daily_pnl": [10.0, -2.0],
                "net_pnl_after_fees": [9.0, -3.0],
                "gross_fees": [1.0, 1.0],
                "avg_trade_size_usd": [100.0, 80.0],
                "median_trade_size_usd": [100.0, 80.0],
                "total_volume_usd": [200.0, 240.0],
                "buy_volume_usd": [120.0, 40.0],
                "sell_volume_usd": [80.0, 200.0],
                "realized_trades": [2, 1],
                "winning_trades": [1, 0],
                "downside_pnl": [5.0, 2.0],
                "max_trade_pnl": [10.0, -2.0],
                "min_trade_pnl": [-5.0, -2.0],
                "win_rate": [0.5, 0.0],
                "long_share": [0.6, 0.2],
                "long_short_ratio": [1.5, 0.2],
                "profitable_day": [True, False],
            }
        )
        sentiment = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                "classification": ["Fear", "Greed"],
                "sentiment_bucket": ["Fear", "Greed"],
                "value": [25, 70],
            }
        )

        merged = merge_daily_metrics_with_sentiment(daily, sentiment)
        summary = compare_sentiment_regimes(merged)

        self.assertEqual(summary["sentiment_bucket"].astype(str).tolist(), ["Fear", "Greed"])
        self.assertAlmostEqual(summary.loc[summary["sentiment_bucket"].astype(str) == "Fear", "avg_daily_pnl"].iat[0], 10.0)

    def test_build_model_dataset(self) -> None:
        metrics = pd.DataFrame(
            {
                "account": ["a", "a", "a"],
                "trade_date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
                "profitable_day": [1, 0, 1],
                "classification": ["Fear", "Greed", "Fear"],
                "sentiment_bucket": ["Fear", "Greed", "Fear"],
                "sentiment_value": [20, 70, 25],
                "trade_count": [2, 3, 1],
                "fill_count": [2, 3, 1],
                "avg_trade_size_usd": [100.0, 120.0, 80.0],
                "total_volume_usd": [200.0, 360.0, 80.0],
                "win_rate": [0.5, 0.0, 1.0],
                "long_share": [0.6, 0.3, 0.8],
                "downside_pnl": [5.0, 10.0, 0.0],
                "net_pnl_after_fees": [9.0, -3.0, 4.0],
            }
        )

        dataset = build_model_dataset(metrics)
        self.assertEqual(dataset["next_day_profitable"].tolist(), [0, 1])

    def test_assign_binary_segment(self) -> None:
        labels = assign_binary_segment(pd.Series([1, 2, 3]), "High", "Low")
        self.assertEqual(labels.tolist(), ["Low", "High", "High"])


if __name__ == "__main__":
    unittest.main()

