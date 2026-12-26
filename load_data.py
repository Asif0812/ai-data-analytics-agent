import sqlite3
import pandas as pd
from pathlib import Path

CSV_PATH = Path("data/supply_chain.csv")
DB_PATH = Path("data/analytics.db")

def main():
    if not CSV_PATH.exists():
        print("CSV not found:", CSV_PATH)
        return
    conn = sqlite3.connect(DB_PATH)
    total = 0
    for chunk in pd.read_csv(CSV_PATH, encoding="latin1", chunksize=25000):
        chunk.columns = [c.strip().lower().replace(" ", "_") for c in chunk.columns]
        for col in [c for c in chunk.columns if "date" in c]:
            chunk[col] = pd.to_datetime(chunk[col]).dt.strftime("%Y-%m-%d %H:%M:%S")
        chunk.to_sql("shipments", conn, if_exists="replace" if total == 0 else "append", index=False)
        total += len(chunk)
        print("Loaded:", total)
    conn.close()
    print("Done. Total rows:", total)

if __name__ == "__main__":
    main()