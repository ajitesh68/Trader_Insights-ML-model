from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from trader_insights.config import DEFAULT_SENTIMENT_PATH, DEFAULT_TRADES_PATH


def snake_case(text: str) -> str:
    normalized = re.sub(r"[^0-9A-Za-z]+", "_", text.strip())
    normalized = re.sub(r"_+", "_", normalized)
    return normalized.strip("_").lower()


def map_sentiment_bucket(label: object) -> str:
    if pd.isna(label):
        return "Unknown"

    normalized = str(label).strip().lower()
    if "fear" in normalized:
        return "Fear"
    if "greed" in normalized:
        return "Greed"
    if "neutral" in normalized:
        return "Neutral"
    return "Other"


def load_sentiment_data(path: Path | str = DEFAULT_SENTIMENT_PATH) -> pd.DataFrame:
    sentiment = pd.read_csv(path)
    sentiment = sentiment.rename(columns={column: snake_case(column) for column in sentiment.columns})

    required_columns = {"date", "classification"}
    missing_columns = required_columns.difference(sentiment.columns)
    if missing_columns:
        raise ValueError(f"Sentiment dataset is missing columns: {sorted(missing_columns)}")

    sentiment["date"] = pd.to_datetime(sentiment["date"], errors="coerce").dt.normalize()
    if "timestamp" in sentiment.columns:
        sentiment["timestamp"] = pd.to_numeric(sentiment["timestamp"], errors="coerce")
    if "value" in sentiment.columns:
        sentiment["value"] = pd.to_numeric(sentiment["value"], errors="coerce")
    sentiment["classification"] = sentiment["classification"].astype("string").str.strip()
    sentiment["sentiment_bucket"] = sentiment["classification"].apply(map_sentiment_bucket)

    return sentiment.sort_values("date").reset_index(drop=True)


def load_trader_data(path: Path | str = DEFAULT_TRADES_PATH) -> pd.DataFrame:
    trades = pd.read_csv(path, low_memory=False)
    trades = trades.rename(columns={column: snake_case(column) for column in trades.columns})

    required_columns = {"account", "side", "timestamp_ist", "closed_pnl", "size_usd"}
    missing_columns = required_columns.difference(trades.columns)
    if missing_columns:
        raise ValueError(f"Trader dataset is missing columns: {sorted(missing_columns)}")

    numeric_columns = [
        "execution_price",
        "size_tokens",
        "size_usd",
        "start_position",
        "closed_pnl",
        "fee",
        "timestamp",
    ]
    for column in numeric_columns:
        if column in trades.columns:
            trades[column] = pd.to_numeric(trades[column], errors="coerce")

    trades["timestamp_ist"] = pd.to_datetime(
        trades["timestamp_ist"],
        format="%d-%m-%Y %H:%M",
        errors="coerce",
    )
    trades["trade_date"] = trades["timestamp_ist"].dt.normalize()
    trades["account"] = trades["account"].astype("string").str.lower().str.strip()
    trades["side"] = trades["side"].astype("string").str.upper().str.strip()

    for text_column in ["direction", "coin", "order_id", "transaction_hash"]:
        if text_column in trades.columns:
            trades[text_column] = trades[text_column].astype("string").str.strip()

    return trades.sort_values(["trade_date", "account", "timestamp_ist"]).reset_index(drop=True)

