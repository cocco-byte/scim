"""Load raw CSVs into the SQLite warehouse (data/inventory.db) using
sql/schema/schema.sql. This is the "raw" layer — intentionally messy,
mirroring how data actually lands from upstream operational systems.
"""
from pathlib import Path
import sqlite3

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "inventory.db"
SCHEMA_PATH = ROOT / "sql" / "schema" / "schema.sql"


def build_database() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(SCHEMA_PATH.read_text())

        table_files = {
            "raw_warehouses": "warehouses.csv",
            "raw_suppliers": "suppliers.csv",
            "raw_products": "products.csv",
            "raw_daily_inventory": "daily_inventory.csv",
            "raw_shipments": "shipments.csv",
        }
        for table, fname in table_files.items():
            df = pd.read_csv(DATA_RAW / fname)
            df.to_sql(table, conn, if_exists="append", index=False)
            print(f"Loaded {len(df):,} rows into {table}")
        conn.commit()
    finally:
        conn.close()
    print(f"Database ready at {DB_PATH}")


if __name__ == "__main__":
    build_database()
