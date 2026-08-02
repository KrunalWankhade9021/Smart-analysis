import sqlite3
import pytest
import pandas as pd
from scripts.load_data import (
    clean_column_name,
    load_and_clean_csv,
    build_stocks_df,
    build_metrics_df,
    write_to_sqlite,
)


# ── fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def raw_df():
    return load_and_clean_csv("data/raw/AlphaBetaMerged_With5YAvg.csv")


# ── Task 2: column cleaning ───────────────────────────────────────────────────

def test_clean_column_name_spaces():
    assert clean_column_name("ROE TTM") == "roe_ttm"


def test_clean_column_name_slash():
    assert clean_column_name("P/BV TTM") == "p_bv_ttm"


def test_clean_column_name_dots():
    assert clean_column_name("P.E 2021") == "p_e_2021"


def test_clean_column_name_already_clean():
    assert clean_column_name("symbol") == "symbol"


def test_load_and_clean_csv_returns_dataframe():
    df = load_and_clean_csv("data/raw/AlphaBetaMerged_With5YAvg.csv")
    assert isinstance(df, pd.DataFrame)


def test_load_and_clean_csv_has_no_spaces_in_columns():
    df = load_and_clean_csv("data/raw/AlphaBetaMerged_With5YAvg.csv")
    for col in df.columns:
        assert " " not in col, f"Column has space: {col}"


def test_load_and_clean_csv_row_count():
    df = load_and_clean_csv("data/raw/AlphaBetaMerged_With5YAvg.csv")
    assert len(df) == 272


# ── Task 3: build DataFrames ──────────────────────────────────────────────────

def test_build_stocks_df_columns(raw_df):
    stocks = build_stocks_df(raw_df)
    expected_cols = {
        "symbol", "industry", "sector", "alpha", "beta",
        "current_price", "net_profit", "market_cap",
        "roe_ttm", "roce_ttm", "roa_ttm", "pe_ttm", "pbv_ttm",
        "roe_5y_avg", "roce_5y_avg",
    }
    assert expected_cols == set(stocks.columns)


def test_build_stocks_df_row_count(raw_df):
    stocks = build_stocks_df(raw_df)
    assert len(stocks) == 272


def test_build_stocks_df_symbol_unique(raw_df):
    stocks = build_stocks_df(raw_df)
    assert stocks["symbol"].is_unique


def test_build_metrics_df_columns(raw_df):
    metrics = build_metrics_df(raw_df)
    assert set(metrics.columns) == {"symbol", "year", "roa", "roce", "roe", "pbv", "pe", "de"}


def test_build_metrics_df_years(raw_df):
    metrics = build_metrics_df(raw_df)
    assert set(metrics["year"].unique()) == {2021, 2022, 2023, 2024, 2025}


def test_build_metrics_df_row_count(raw_df):
    metrics = build_metrics_df(raw_df)
    assert len(metrics) <= 1360
    assert len(metrics) > 1000


# ── Task 4: write to SQLite ───────────────────────────────────────────────────

def test_write_to_sqlite_creates_tables(tmp_path, raw_df):
    db_path = str(tmp_path / "test.db")
    write_to_sqlite(build_stocks_df(raw_df), build_metrics_df(raw_df), db_path)
    conn = sqlite3.connect(db_path)
    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()]
    conn.close()
    assert "stocks" in tables
    assert "stock_metrics" in tables


def test_write_to_sqlite_row_counts(tmp_path, raw_df):
    db_path = str(tmp_path / "test.db")
    write_to_sqlite(build_stocks_df(raw_df), build_metrics_df(raw_df), db_path)
    conn = sqlite3.connect(db_path)
    stock_count = conn.execute("SELECT COUNT(*) FROM stocks").fetchone()[0]
    metrics_count = conn.execute("SELECT COUNT(*) FROM stock_metrics").fetchone()[0]
    conn.close()
    assert stock_count == 272
    assert metrics_count > 1000
