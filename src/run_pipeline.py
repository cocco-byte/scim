"""End-to-end pipeline runner:

  1. generate synthetic raw data (skipped if data/raw already has files)
  2. load raw CSVs into the SQLite warehouse
  3. clean & curate (nulls, outliers, duplicates, mixed date formats)
  4. forecast next-quarter demand (Prophet vs. Holt-Winters bake-off)
  5. compute safety stock / reorder points / EOQ and emit reorder alerts

Usage:  python src/run_pipeline.py [--skip-generate] [--skip-forecast]

Forecasting all 291 SKU x warehouse pairs takes ~3-4 minutes (each pair
fits two models on a 60-day holdout, then refits the winner on full
history). Use --skip-forecast to iterate on the rest of the pipeline
without waiting on it.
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
    parser.add_argument("--skip-forecast", action="store_true", help="skip the Prophet/Holt-Winters bake-off (slowest step)")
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
        print("\n=== [4/5] Forecasting demand (Prophet vs. Holt-Winters) ===")
        from src.forecasting import forecast_all
        forecast_all()
    else:
        print("\n=== [4/5] Skipped forecasting ===")

    print("\n=== [5/5] Computing reorder points & alerts ===")
    from src.inventory_optimization import build_alerts
    build_alerts()

    print(f"\nPipeline complete in {time.time() - t0:.1f}s. "
          f"Run `streamlit run dashboard/app.py` to explore the results.")


if __name__ == "__main__":
    main()
