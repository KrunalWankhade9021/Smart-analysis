import re
import sqlite3
import pandas as pd

CSV_PATH = "data/raw/AlphaBetaMerged_With5YAvg.csv"
DB_PATH = "data/stocksage.db"

STOCKS_COLUMNS = {
    "symbol": "symbol",
    "industry": "industry",
    "sector": "sector",
    "alpha": "alpha",
    "beta": "beta",
    "current_price": "current_price",
    "net_profit": "net_profit",
    "market_cap": "market_cap",
    "roe_ttm": "roe_ttm",
    "roce_ttm": "roce_ttm",
    "roa_ttm": "roa_ttm",
    "p_e_ttm": "pe_ttm",
    "p_bv_ttm": "pbv_ttm",
    "roe_5y_avg": "roe_5y_avg",
    "roce_5y_avg": "roce_5y_avg",
}

YEARS = [2021, 2022, 2023, 2024, 2025]
# metric prefix in cleaned CSV -> column name in stock_metrics
METRIC_MAP = {
    "roa": "roa",
    "roce": "roce",
    "roe": "roe",
    "p_bv": "pbv",
    "p_e": "pe",
    "d_e": "de",
}


def clean_column_name(name: str) -> str:
    name = name.lower()
    name = re.sub(r"[\/\.]", "_", name)
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_")


def load_and_clean_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [clean_column_name(c) for c in df.columns]
    return df


def build_stocks_df(df: pd.DataFrame) -> pd.DataFrame:
    available = {k: v for k, v in STOCKS_COLUMNS.items() if k in df.columns}
    stocks = df[list(available.keys())].copy()
    stocks = stocks.rename(columns=available)
    return stocks.reset_index(drop=True)


def build_metrics_df(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        for year in YEARS:
            record = {"symbol": row["symbol"], "year": year}
            for csv_prefix, metric_col in METRIC_MAP.items():
                col = f"{csv_prefix}_{year}"
                val = row.get(col)
                record[metric_col] = val if pd.notna(val) else None
            rows.append(record)
    return pd.DataFrame(rows)


def write_to_sqlite(stocks_df: pd.DataFrame, metrics_df: pd.DataFrame, db_path: str) -> None:
    conn = sqlite3.connect(db_path)

    stocks_df.to_sql("stocks", conn, if_exists="replace", index=False)
    metrics_df.to_sql("stock_metrics", conn, if_exists="replace", index=False)

    conn.commit()
    conn.close()
    print(f"Written to {db_path}: {len(stocks_df)} stocks, {len(metrics_df)} metric rows")


def main():
    import os
    os.makedirs("data", exist_ok=True)
    df = load_and_clean_csv(CSV_PATH)
    stocks_df = build_stocks_df(df)
    metrics_df = build_metrics_df(df)
    write_to_sqlite(stocks_df, metrics_df, DB_PATH)


if __name__ == "__main__":
    main()
