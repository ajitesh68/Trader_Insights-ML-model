# Trader Performance vs Market Sentiment

This repository implements the Primetrade.ai Round-0 assignment end to end:

- data loading and cleaning
- daily sentiment alignment
- trader/account metric engineering
- Fear vs Greed analysis
- trader segmentation
- evidence-backed charts and tables
- two strategy recommendations
- a basic predictive model for next-day account profitability

## Project layout

```text
.
|-- data/
|   |-- raw/
|   `-- processed/
|-- notebooks/
|-- reports/
|   |-- figures/
|   `-- tables/
|-- scripts/
|-- src/trader_insights/
`-- tests/
```

## Data files

Put the assignment CSVs in `data/raw/`:

- `fear_greed_index.csv`
- `historical_data.csv`

They are already present in this workspace.

## Setup

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python scripts/run_analysis.py
```

This generates:

- processed datasets in `data/processed/`
- summary tables in `reports/tables/`
- charts in `reports/figures/`
- write-up in `reports/assignment_summary.md`

## Notebook

Open `notebooks/trader_sentiment_analysis.ipynb` to inspect the same reusable pipeline interactively.

## Notes

- The Hyperliquid extract does not contain an explicit leverage column. An **implied leverage proxy** is derived as `|start_position| × execution_price / size_usd`, capped at 200×. This measures existing position exposure relative to each trade fill.
- A fourth trader segment (`leverage_segment`: High Leverage / Low Leverage) is created from the median of each account's average daily leverage.
- Fear vs Greed comparison collapses `Extreme Fear` into `Fear` and `Extreme Greed` into `Greed`.

