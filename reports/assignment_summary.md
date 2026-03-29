# Trader Behavior vs Market Sentiment

## Methodology

- Loaded the Fear/Greed index and Hyperliquid trader history datasets.
- Standardized timestamps to daily granularity and merged trader account-days with the corresponding sentiment label.
- Built account-day metrics for PnL, win rate, trade frequency, average trade size, downside proxy, and long/short bias.
- Segmented traders by frequency, size, and consistency to compare which profiles handled different sentiment regimes better.
- Trained a logistic-regression baseline to predict whether an account's next trading day would be profitable.

## Data Quality Snapshot

### Dataset Summary

```text
         dataset  rows  columns  duplicates  missing_values   date_min   date_max
fear_greed_index  2644        5           0               0 2018-02-01 2025-05-02
 historical_data 77840       17           0               1 2023-12-05 2025-05-01
```

## Key Insights

- Greed days averaged 5372.37 daily PnL per account-day versus 9349.19 on Fear days (-3976.82 delta), while win rate moved by -1.9 percentage points.
- Trader behavior shifted with sentiment: Greed days saw -3.40 more orders per account-day and +1.5% change in average trade size relative to Fear days.
- Fear was the strongest regime in the sample, with 9349.19 average daily PnL and 56.0% profitable account-days.

## Strategy Recommendations

- Treat Fear days as the stronger regime in this sample, but keep Greed days defensive unless realized win rate also improves.
- Bias execution toward the infrequent trader profile when fear conditions appear, since that segment posted the strongest average daily PnL in the segment table.

## Basic Model

### Next-Day Profitability Model Metrics

```text
 train_rows  test_rows  accuracy  precision  recall       f1  positive_rate_test  roc_auc
        665        406  0.591133   0.801205     0.5 0.615741            0.655172 0.651638
```

## Sentiment Summary

### Sentiment Regime Comparison

```text
sentiment_bucket  account_days  active_accounts  avg_daily_pnl  median_daily_pnl  avg_net_pnl_after_fees  avg_win_rate  positive_day_rate  avg_downside_pnl  avg_orders_per_day  avg_fills_per_day  avg_trade_size_usd  avg_total_volume_usd  avg_long_share  avg_long_short_ratio  avg_leverage  avg_sentiment_score
            Fear           307               13    9349.186805        142.991590             9152.083309      0.892168           0.560261       1365.759765           11.061889         103.283388         8976.774729          1.135574e+06        0.567742          21579.664237     69.587528            30.859935
         Neutral           175               12    6511.879015        251.604742             6354.953246      0.881183           0.582857        837.138667            8.994286          90.600000         9555.298455          7.241273e+05        0.490721         158658.577799     67.846392            49.085714
           Greed           601               13    5372.370413        238.326075             5257.277138      0.872923           0.574043        758.935202            7.662230          50.367720         9114.037686          5.062380e+05        0.490260          16432.896465     55.755735            72.592346
```

## Behavioral Archetypes (Clustering)

- Used K-Means clustering (k=3) on trading profiles to identify behavioral archetypes.
- Features: Activity levels, trade size, win rate, long ratio, and leverage.

### Cluster Centers

```text
behavioral_archetype  account_count  avg_orders_per_day  avg_trade_size_usd  avg_win_rate  positive_day_rate  avg_long_share  avg_leverage
         Archetype 1             10            7.478621         5325.144420      0.899659           0.499499        0.485485     58.888653
         Archetype 2              2            4.302885        30586.473720      0.818752           0.615385        0.551628    131.400953
         Archetype 3              1           97.312500         5300.306443      0.921394           0.812500        0.510121    143.910635
```

## Limitations

- The trader extract does not expose an explicit leverage field, so segmentation relies on trade size, activity, and consistency.
- Sentiment is analyzed at the day level; intraday shifts are not captured.
- The predictive model is a baseline and should be treated as directional, not production-grade.