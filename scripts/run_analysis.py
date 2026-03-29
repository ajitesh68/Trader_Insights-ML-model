from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trader_insights.pipeline import run_pipeline


def main() -> None:
    artifacts = run_pipeline()
    print("Analysis complete.")
    print("Insights:")
    for insight in artifacts.insights:
        print(f"- {insight}")
    print("Strategies:")
    for strategy in artifacts.strategies:
        print(f"- {strategy}")
    print("Model metrics:")
    print(artifacts.model.metrics.to_string(index=False))


if __name__ == "__main__":
    main()
