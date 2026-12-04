"""End-to-end pipeline runner:

  1. generate synthetic raw data (skipped if data/raw already has files)
  2. load raw CSVs into the SQLite warehouse
  3. clean & curate (nulls, outliers, duplicates, mixed date formats)
  4. backtest 5 forecasting models (rolling origin) and forecast next-quarter demand
  5. compute safety stock / reorder points / EOQ and emit reorder alerts

Usage:  python src/run_pipeline.py [--skip-generate] [--skip-forecast]

Forecasting is the slow step (~10 minutes with Prophet, ~5 without):
5 models x 4 backtest folds x 291 series, then a 92-day forward forecast
with each series champion. Use --no-prophet to drop the slowest model,
or --skip-forecast to iterate on the rest of the pipeline.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-generate", action="store_true", help="reuse existing data/raw/*.csv")
    parser.add_argument("--skip-forecast", action="store_true", help="skip forecasting (slowest step)")
    parser.add_argument("--no-prophet", action="store_true", help="backtest without Prophet (the slowest model)")
    args = parser.parse_args()

    t0 = time.time()

    if not args.skip_generate or not (ROOT / "data" / "raw" / "daily_inventory.csv").exists():
        print("\n=== [1/5] Generating synthetic raw data ===")
        import src.generate_data  # noqa: F401 (module executes on import)
    else:
        print("\n=== [1/5] Skipped (using existing data/raw/*.csv) ===")

    print("\n=== [2/5] Loading raw CSVs into SQLite ===")
    from src.db_setup import build_database
    build_database()

    print("\n=== [3/5] Cleaning & curating ===")
    from src.data_cleaning import run as run_cleaning
    run_cleaning()

    if not args.skip_forecast:
        print("\n=== [4/5] Backtesting 5 models & forecasting demand ===")
        from src.forecasting import forecast_all
        forecast_all(run_prophet=not args.no_prophet)
    else:
        print("\n=== [4/5] Skipped forecasting ===")

    print("\n=== [5/5] Computing reorder points & alerts ===")
    from src.inventory_optimization import build_alerts
    build_alerts()

    print(f"\nPipeline complete in {time.time() - t0:.1f}s. "
          f"Run `streamlit run dashboard/app.py` to explore the results.")


if __name__ == "__main__":
    main()
