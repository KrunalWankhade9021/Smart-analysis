import sqlite3
import sys

DB_PATH = "data/stocksage.db"

EXPECTED_STOCKS_COLS = {
    "symbol", "industry", "sector", "alpha", "beta",
    "current_price", "net_profit", "market_cap",
    "roe_ttm", "roce_ttm", "roa_ttm", "pe_ttm", "pbv_ttm",
    "roe_5y_avg", "roce_5y_avg",
}
EXPECTED_METRICS_COLS = {"symbol", "year", "roa", "roce", "roe", "pbv", "pe", "de"}


def check_schema(conn: sqlite3.Connection) -> bool:
    stocks_cols = {r[1] for r in conn.execute("PRAGMA table_info(stocks)").fetchall()}
    metrics_cols = {r[1] for r in conn.execute("PRAGMA table_info(stock_metrics)").fetchall()}

    stocks_ok = EXPECTED_STOCKS_COLS.issubset(stocks_cols)
    metrics_ok = EXPECTED_METRICS_COLS.issubset(metrics_cols)

    print(f"[schema] stocks: {'OK' if stocks_ok else 'FAIL'} | stock_metrics: {'OK' if metrics_ok else 'FAIL'}")
    if not stocks_ok:
        print(f"  Missing stocks cols: {EXPECTED_STOCKS_COLS - stocks_cols}")
    if not metrics_ok:
        print(f"  Missing metrics cols: {EXPECTED_METRICS_COLS - metrics_cols}")
    return stocks_ok and metrics_ok


def check_row_counts(conn: sqlite3.Connection) -> bool:
    stock_count = conn.execute("SELECT COUNT(*) FROM stocks").fetchone()[0]
    metrics_count = conn.execute("SELECT COUNT(*) FROM stock_metrics").fetchone()[0]

    stocks_ok = stock_count == 272
    metrics_ok = metrics_count > 1000

    print(f"[rows]   stocks: {stock_count} ({'OK' if stocks_ok else 'FAIL'}) | stock_metrics: {metrics_count} ({'OK' if metrics_ok else 'FAIL'})")
    return stocks_ok and metrics_ok


def check_nulls(conn: sqlite3.Connection) -> dict:
    cols = [r[1] for r in conn.execute("PRAGMA table_info(stocks)").fetchall()]
    null_counts = {}
    for col in cols:
        count = conn.execute(f"SELECT COUNT(*) FROM stocks WHERE {col} IS NULL").fetchone()[0]
        null_counts[col] = count

    print("[nulls]  stocks table null audit:")
    for col, count in null_counts.items():
        flag = "  ⚠ high" if count > 50 else ""
        print(f"  {col:<20s}: {count}{flag}")
    return null_counts


def run_sample_query(conn: sqlite3.Connection) -> list:
    rows = conn.execute("""
        SELECT symbol, sector, roe_ttm
        FROM stocks
        ORDER BY roe_ttm DESC
        LIMIT 5
    """).fetchall()

    print("[sample] Top 5 stocks by ROE (TTM):")
    for r in rows:
        print(f"  {r[0]:<12s} | {str(r[1]):<25s} | ROE: {r[2]}")
    return rows


def main():
    conn = sqlite3.connect(DB_PATH)
    print("=" * 55)
    print("StockSage DB Validation Report")
    print("=" * 55)

    results = [
        check_schema(conn),
        check_row_counts(conn),
    ]
    check_nulls(conn)
    run_sample_query(conn)

    conn.close()
    print("=" * 55)
    if all(results):
        print("✓ All checks passed — DB is ready for Phase 1")
    else:
        print("✗ Some checks failed — fix load_data.py and re-run")
        sys.exit(1)


if __name__ == "__main__":
    main()
