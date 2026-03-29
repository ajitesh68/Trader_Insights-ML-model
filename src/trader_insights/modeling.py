from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.cluster import KMeans


@dataclass
class ModelArtifacts:
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    coefficients: pd.DataFrame


@dataclass
class ClusterArtifacts:
    profiles_with_clusters: pd.DataFrame
    cluster_summary: pd.DataFrame


def build_model_dataset(metrics_with_sentiment: pd.DataFrame) -> pd.DataFrame:
    dataset = metrics_with_sentiment.sort_values(["account", "trade_date"]).copy()
    dataset["next_day_profitable"] = dataset.groupby("account")["profitable_day"].shift(-1)
    dataset = dataset.dropna(subset=["next_day_profitable"]).copy()
    dataset["next_day_profitable"] = dataset["next_day_profitable"].astype(int)
    return dataset


def train_profitability_model(metrics_with_sentiment: pd.DataFrame) -> ModelArtifacts:
    dataset = build_model_dataset(metrics_with_sentiment)
    feature_columns = [
        "account",
        "classification",
        "sentiment_bucket",
        "sentiment_value",
        "trade_count",
        "fill_count",
        "avg_trade_size_usd",
        "total_volume_usd",
        "win_rate",
        "long_share",
        "downside_pnl",
        "net_pnl_after_fees",
        "avg_leverage",
        "max_leverage",
    ]
    available_features = [column for column in feature_columns if column in dataset.columns]
    model_frame = dataset[["trade_date", "next_day_profitable", *available_features]].copy()

    numeric_features = [
        column
        for column in available_features
        if column
        in {
            "sentiment_value",
            "trade_count",
            "fill_count",
            "avg_trade_size_usd",
            "total_volume_usd",
            "win_rate",
            "long_share",
            "downside_pnl",
            "net_pnl_after_fees",
            "avg_leverage",
            "max_leverage",
        }
    ]
    categorical_features = [column for column in available_features if column not in numeric_features]

    unique_dates = sorted(model_frame["trade_date"].dropna().unique())
    cutoff_index = max(int(len(unique_dates) * 0.8), 1)
    cutoff_index = min(cutoff_index, len(unique_dates) - 1)
    cutoff_date = unique_dates[cutoff_index]

    train = model_frame[model_frame["trade_date"] < cutoff_date].copy()
    test = model_frame[model_frame["trade_date"] >= cutoff_date].copy()

    for column in numeric_features:
        model_frame[column] = pd.to_numeric(model_frame[column], errors="coerce")
    for column in categorical_features:
        model_frame[column] = model_frame[column].astype("object")
        model_frame[column] = model_frame[column].where(model_frame[column].notna(), None)

    train = model_frame[model_frame["trade_date"] < cutoff_date].copy()
    test = model_frame[model_frame["trade_date"] >= cutoff_date].copy()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )

    x_train = train[available_features]
    y_train = train["next_day_profitable"]
    x_test = test[available_features]
    y_test = test["next_day_profitable"]

    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "train_rows": len(train),
        "test_rows": len(test),
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "positive_rate_test": y_test.mean(),
    }
    if y_test.nunique() > 1:
        metrics["roc_auc"] = roc_auc_score(y_test, probabilities)
    else:
        metrics["roc_auc"] = float("nan")

    prediction_frame = test[["trade_date"]].copy()
    prediction_frame["actual_next_day_profitable"] = y_test.to_numpy()
    prediction_frame["predicted_next_day_profitable"] = predictions
    prediction_frame["predicted_probability"] = probabilities

    classifier = model.named_steps["classifier"]
    preprocessor_fitted = model.named_steps["preprocessor"]
    feature_names = preprocessor_fitted.get_feature_names_out()
    coefficients = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": classifier.coef_[0],
        }
    ).sort_values("coefficient", ascending=False, key=lambda series: series.abs())

    return ModelArtifacts(
        metrics=pd.DataFrame([metrics]),
        predictions=prediction_frame.reset_index(drop=True),
        coefficients=coefficients.reset_index(drop=True),
    )


def cluster_trader_profiles(account_profiles: pd.DataFrame, n_clusters: int = 3) -> ClusterArtifacts:
    if account_profiles.empty or len(account_profiles) < n_clusters:
        return ClusterArtifacts(
            profiles_with_clusters=account_profiles,
            cluster_summary=pd.DataFrame(),
        )

    # Features used for behavioral archetypes
    cluster_features = [
        "avg_orders_per_day",
        "avg_trade_size_usd",
        "avg_win_rate",
        "positive_day_rate",
        "avg_long_share",
    ]
    if "avg_leverage" in account_profiles.columns:
        cluster_features.append("avg_leverage")

    features_exist = [f for f in cluster_features if f in account_profiles.columns]
    
    X = account_profiles[features_exist].copy()
    
    # Fill missing and scale
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(imputer.fit_transform(X))
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    profiles_clustered = account_profiles.copy()
    profiles_clustered["behavioral_archetype"] = [f"Archetype {c+1}" for c in clusters]
    
    summary = (
        profiles_clustered.groupby("behavioral_archetype")
        .agg(
            account_count=("account", "count"),
            **{f: (f, "mean") for f in features_exist}
        )
        .reset_index()
    )
    
    return ClusterArtifacts(
        profiles_with_clusters=profiles_clustered,
        cluster_summary=summary,
    )
