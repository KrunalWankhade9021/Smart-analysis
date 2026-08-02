import sqlite3
import pytest
from scripts.load_data import load_and_clean_csv, build_stocks_df, build_metrics_df, write_to_sqlite
from scripts.validate_db import check_schema, check_row_counts, check_nulls, run_sample_query


@pytest.fixture(scope="module")
def test_db(tmp_path_factory):
    db_path = str(tmp_path_factory.mktemp("db") / "test.db")
    df = load_and_clean_csv("data/raw/AlphaBetaMerged_With5YAvg.csv")
    write_to_sqlite(build_stocks_df(df), build_metrics_df(df), db_path)
    conn = sqlite3.connect(db_path)
    yield conn
    conn.close()


def test_check_schema_passes(test_db):
    assert check_schema(test_db) is True


def test_check_row_counts_passes(test_db):
    assert check_row_counts(test_db) is True


def test_check_nulls_returns_dict(test_db):
    result = check_nulls(test_db)
    assert isinstance(result, dict)
    assert "symbol" in result
    assert result["symbol"] == 0


def test_run_sample_query_returns_5_rows(test_db):
    rows = run_sample_query(test_db)
    assert len(rows) == 5
    assert len(rows[0]) == 3  # symbol, sector, roe_ttm
