# Phase 0: Data Setup & SQLite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert `AlphaBetaMerged_With5YAvg.csv` into a normalized SQLite database with two tables (`stocks` and `stock_metrics`) and a validation script that confirms data integrity.

**Architecture:** Two focused scripts — `load_data.py` reads the CSV, cleans it, melts year columns into long format, and writes to SQLite; `validate_db.py` connects to the DB, checks schema/row counts/nulls, and runs a sample query. The raw CSV is never modified.

**Tech Stack:** Python 3.14, pandas, sqlite3 (stdlib), pytest

## Global Constraints

- Source CSV: `data/raw/AlphaBetaMerged_With5YAvg.csv` — read-only, never modified
- Output DB: `data/stocksage.db`
- Python 3.14
- pandas for CSV loading and melting; sqlite3 (stdlib) for DB operations
- All column names in SQLite must be lowercase with underscores (no spaces, no special chars)
- NaN values from CSV become NULL in SQLite — do not fill/impute
- `stock_metrics` covers years 2021, 2022, 2023, 2024, 2025 only

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `data/raw/AlphaBetaMerged_With5YAvg.csv` | Already exists | Source data — read only |
| `data/stocksage.db` | Generated | SQLite output |
| `scripts/load_data.py` | Create | CSV → clean → split → write to SQLite |
| `scripts/validate_db.py` | Create | Schema check, row counts, null audit, sample query |
| `tests/test_load_data.py` | Create | Unit tests for cleaning and melting logic |
| `tests/test_validate_db.py` | Create | Tests for validation checks |
| `requirements.txt` | Create | pandas dependency |

---

### Task 1: Project scaffolding and requirements

**Files:**
- Create: `requirements.txt`
- Create: `data/raw/` directory (move CSV here)
- Create: `scripts/__init__.py`
- Create: `tests/__init__.py`

**Interfaces:**
- Produces: installable environment; CSV at `data/raw/AlphaBetaMerged_With5YAvg.csv`

- [ ] **Step 1: Create directory structure**

```bash
mkdir -p data/raw data scripts tests
touch scripts/__init__.py tests/__init__.py
```

- [ ] **Step 2: Move raw CSV into data/raw/**

```bash
mv AlphaBetaMerged_With5YAvg.csv data/raw/
```

- [ ] **Step 3: Create requirements.txt**

```
pandas==2.2.3
pytest==8.3.5
```

- [ ] **Step 4: Install dependencies**

```bash
pip install -r requirements.txt
```

- [ ] **Step 5: Verify pandas installed**

```bash
python3 -c "import pandas; print(pandas.__version__)"
```

Expected: prints `2.2.3` (or compatible version)

- [ ] **Step 6: Commit scaffolding**

```bash
git add requirements.txt data/raw/AlphaBetaMerged_With5YAvg.csv scripts/__init__.py tests/__init__.py
git commit -m "chore: scaffold Phase 0 structure and requirements"
```

---

### Task 2: CSV cleaning and column mapping

**Files:**
- Create: `scripts/load_data.py` (cleaning functions only — no DB writes yet)
- Create: `tests/test_load_data.py`

**Interfaces:**
- Consumes: `data/raw/AlphaBetaMerged_With5YAvg.csv`
- Produces:
  - `clean_column_name(name: str) -> str` — normalizes a single column name
  - `load_and_clean_csv(path: str) -> pd.DataFrame` — returns DataFrame with normalized column names

- [ ] **Step 1: Write failing tests for column cleaning**

Create `tests/test_load_data.py`:

```python
import pytest
import pandas as pd
from scripts.load_data import clean_column_name, load_and_clean_csv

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
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd /home/krunal/StcokAgent && python3 -m pytest tests/test_load_data.py -v
```

Expected: `ImportError` — `load_data` not found yet

- [ ] **Step 3: Implement cleaning functions in load_data.py**

Create `scripts/load_data.py`:

```python
import re
import pandas as pd


CSV_PATH = "data/raw/AlphaBetaMerged_With5YAvg.csv"
DB_PATH = "data/stocksage.db"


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
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
cd /home/krunal/StcokAgent && python3 -m pytest tests/test_load_data.py -v
```

Expected: all 7 tests PASS

- [ ] **Step 5: Commit**

```bash
git add scripts/load_data.py tests/test_load_data.py
git commit -m "feat: add CSV loading and column name cleaning"
```

---

### Task 3: Build stocks DataFrame and stock_metrics DataFrame

**Files:**
- Modify: `scripts/load_data.py` — add `build_stocks_df()` and `build_metrics_df()`
- Modify: `tests/test_load_data.py` — add tests for both functions

**Interfaces:**
- Consumes: `load_and_clean_csv(path: str) -> pd.DataFrame`
- Produces:
  - `build_stocks_df(df: pd.DataFrame) -> pd.DataFrame` — returns base stocks table
  - `build_metrics_df(df: pd.DataFrame) -> pd.DataFrame` — returns long-format metrics table with columns: `symbol`, `year`, `roa`, `roce`, `roe`, `pbv`, `pe`, `de`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_load_data.py`:

```python
from scripts.load_data import build_stocks_df, build_metrics_df

@pytest.fixture
def raw_df():
    return load_and_clean_csv("data/raw/AlphaBetaMerged_With5YAvg.csv")

def test_build_stocks_df_columns(raw_df):
    stocks = build_stocks_df(raw_df)
    expected_cols = {
        "symbol", "industry", "sector", "alpha", "beta",
        "current_price", "net_profit", "market_cap",
        "roe_ttm", "roce_ttm", "roa_ttm", "pe_ttm", "pbv_ttm",
        "roe_5y_avg", "roce_5y_avg"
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
    # 272 stocks × 5 years = 1360 max (some may be missing)
    assert len(metrics) <= 1360
    assert len(metrics) > 1000
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd /home/krunal/StcokAgent && python3 -m pytest tests/test_load_data.py::test_build_stocks_df_columns -v
```

Expected: `ImportError` — functions not defined yet

- [ ] **Step 3: Implement build_stocks_df and build_metrics_df**

Append to `scripts/load_data.py`:

```python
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
METRIC_KEYS = ["roa", "roce", "roe", "pbv", "pe", "de"]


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
            for metric in METRIC_KEYS:
                col = f"{metric}_{year}"
                # handle p/bv → p_bv and d/e → d_e naming variants
                alt_col = f"p_bv_{year}" if metric == "pbv" else f"d_e_{year}" if metric == "de" else col
                val = row.get(col, row.get(alt_col, None))
                record[metric] = val if pd.notna(val) else None
            rows.append(record)
    return pd.DataFrame(rows)
```

- [ ] **Step 4: Inspect actual CSV column names to verify mapping**

```bash
cd /home/krunal/StcokAgent && python3 -c "
from scripts.load_data import load_and_clean_csv
df = load_and_clean_csv('data/raw/AlphaBetaMerged_With5YAvg.csv')
print([c for c in df.columns])
"
```

Check the output — if `p_bv_ttm`, `p_e_ttm`, `d_e_2021` etc. differ from expected, update `STOCKS_COLUMNS` and `METRIC_KEYS` mapping in `load_data.py` to match actual column names before running tests.

- [ ] **Step 5: Run all tests**

```bash
cd /home/krunal/StcokAgent && python3 -m pytest tests/test_load_data.py -v
```

Expected: all tests PASS

- [ ] **Step 6: Commit**

```bash
git add scripts/load_data.py tests/test_load_data.py
git commit -m "feat: build normalized stocks and stock_metrics DataFrames"
```

---

### Task 4: Write DataFrames to SQLite

**Files:**
- Modify: `scripts/load_data.py` — add `write_to_sqlite()` and `main()`
- Modify: `tests/test_load_data.py` — add integration test for DB write

**Interfaces:**
- Consumes: `build_stocks_df(df) -> pd.DataFrame`, `build_metrics_df(df) -> pd.DataFrame`
- Produces:
  - `write_to_sqlite(stocks_df: pd.DataFrame, metrics_df: pd.DataFrame, db_path: str) -> None`
  - `data/stocksage.db` with `stocks` and `stock_metrics` tables

- [ ] **Step 1: Write failing integration test**

Append to `tests/test_load_data.py`:

```python
import sqlite3
import os
from scripts.load_data import write_to_sqlite

def test_write_to_sqlite_creates_tables(tmp_path, raw_df):
    db_path = str(tmp_path / "test.db")
    stocks = build_stocks_df(raw_df)
    metrics = build_metrics_df(raw_df)
    write_to_sqlite(stocks, metrics, db_path)

    conn = sqlite3.connect(db_path)
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    conn.close()

    assert "stocks" in tables
    assert "stock_metrics" in tables

def test_write_to_sqlite_row_counts(tmp_path, raw_df):
    db_path = str(tmp_path / "test.db")
    stocks = build_stocks_df(raw_df)
    metrics = build_metrics_df(raw_df)
    write_to_sqlite(stocks, metrics, db_path)

    conn = sqlite3.connect(db_path)
    stock_count = conn.execute("SELECT COUNT(*) FROM stocks").fetchone()[0]
    metrics_count = conn.execute("SELECT COUNT(*) FROM stock_metrics").fetchone()[0]
    conn.close()

    assert stock_count == 272
    assert metrics_count > 1000
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
cd /home/krunal/StcokAgent && python3 -m pytest tests/test_load_data.py::test_write_to_sqlite_creates_tables -v
```

Expected: `ImportError` — `write_to_sqlite` not defined

- [ ] **Step 3: Implement write_to_sqlite and main()**

Append to `scripts/load_data.py`:

```python
import sqlite3


def write_to_sqlite(stocks_df: pd.DataFrame, metrics_df: pd.DataFrame, db_path: str) -> None:
    conn = sqlite3.connect(db_path)

    stocks_df.to_sql("stocks", conn, if_exists="replace", index=False)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS stock_metrics (
            symbol TEXT,
            year   INTEGER,
            roa    REAL,
            roce   REAL,
            roe    REAL,
            pbv    REAL,
            pe     REAL,
            de     REAL,
            PRIMARY KEY (symbol, year),
            FOREIGN KEY (symbol) REFERENCES stocks(symbol)
        )
    """)
    conn.execute("DELETE FROM stock_metrics")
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
```

- [ ] **Step 4: Run all tests**

```bash
cd /home/krunal/StcokAgent && python3 -m pytest tests/test_load_data.py -v
```

Expected: all tests PASS

- [ ] **Step 5: Run load_data.py end-to-end**

```bash
cd /home/krunal/StcokAgent && python3 scripts/load_data.py
```

Expected output: `Written to data/stocksage.db: 272 stocks, XXXX metric rows`

- [ ] **Step 6: Confirm DB file exists**

```bash
ls -lh data/stocksage.db
```

Expected: file exists, non-zero size

- [ ] **Step 7: Commit**

```bash
git add scripts/load_data.py tests/test_load_data.py data/.gitkeep
git commit -m "feat: write stocks and stock_metrics to SQLite"
```

---

### Task 5: Validation script

**Files:**
- Create: `scripts/validate_db.py`
- Create: `tests/test_validate_db.py`

**Interfaces:**
- Consumes: `data/stocksage.db`
- Produces:
  - `check_schema(conn: sqlite3.Connection) -> bool`
  - `check_row_counts(conn: sqlite3.Connection) -> bool`
  - `check_nulls(conn: sqlite3.Connection) -> dict`
  - `run_sample_query(conn: sqlite3.Connection) -> list`
  - `main()` — prints full health report, exits 1 if any check fails

- [ ] **Step 1: Write failing tests**

Create `tests/test_validate_db.py`:

```python
import sqlite3
import pytest
import pandas as pd
from scripts.load_data import load_and_clean_csv, build_stocks_df, build_metrics_df, write_to_sqlite
from scripts.validate_db import check_schema, check_row_counts, check_nulls, run_sample_query


@pytest.fixture
def test_db(tmp_path):
    db_path = str(tmp_path / "test.db")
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
    assert result["symbol"] == 0  # symbol should never be null


def test_run_sample_query_returns_5_rows(test_db):
    rows = run_sample_query(test_db)
    assert len(rows) == 5
    assert len(rows[0]) == 3  # symbol, sector, roe_ttm
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd /home/krunal/StcokAgent && python3 -m pytest tests/test_validate_db.py -v
```

Expected: `ImportError` — `validate_db` not found

- [ ] **Step 3: Implement validate_db.py**

Create `scripts/validate_db.py`:

```python
import sqlite3
import sys

DB_PATH = "data/stocksage.db"

EXPECTED_STOCKS_COLS = {
    "symbol", "industry", "sector", "alpha", "beta",
    "current_price", "net_profit", "market_cap",
    "roe_ttm", "roce_ttm", "roa_ttm", "pe_ttm", "pbv_ttm",
    "roe_5y_avg", "roce_5y_avg"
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

    print(f"[rows] stocks: {stock_count} ({'OK' if stocks_ok else 'FAIL'}) | stock_metrics: {metrics_count} ({'OK' if metrics_ok else 'FAIL'})")
    return stocks_ok and metrics_ok


def check_nulls(conn: sqlite3.Connection) -> dict:
    cols = [r[1] for r in conn.execute("PRAGMA table_info(stocks)").fetchall()]
    null_counts = {}
    for col in cols:
        count = conn.execute(f"SELECT COUNT(*) FROM stocks WHERE {col} IS NULL").fetchone()[0]
        null_counts[col] = count

    print("[nulls] stocks table:")
    for col, count in null_counts.items():
        flag = " ⚠" if count > 50 else ""
        print(f"  {col}: {count} nulls{flag}")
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
        print(f"  {r[0]:12s} | {str(r[1]):25s} | ROE: {r[2]}")
    return rows


def main():
    conn = sqlite3.connect(DB_PATH)
    print("=" * 50)
    print("StockSage DB Validation Report")
    print("=" * 50)

    results = [
        check_schema(conn),
        check_row_counts(conn),
    ]
    check_nulls(conn)
    run_sample_query(conn)

    conn.close()
    print("=" * 50)
    if all(results):
        print("✓ All checks passed — DB is ready for Phase 1")
    else:
        print("✗ Some checks failed — fix load_data.py and re-run")
        sys.exit(1)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run all tests**

```bash
cd /home/krunal/StcokAgent && python3 -m pytest tests/ -v
```

Expected: all tests PASS

- [ ] **Step 5: Run validate_db.py manually**

```bash
cd /home/krunal/StcokAgent && python3 scripts/validate_db.py
```

Expected: health report printed, "All checks passed" at the end

- [ ] **Step 6: Commit**

```bash
git add scripts/validate_db.py tests/test_validate_db.py
git commit -m "feat: add DB validation script with schema, row count, null, and sample query checks"
```

---

## Phase 0 Done Checklist

- [ ] `data/raw/AlphaBetaMerged_With5YAvg.csv` in place (read-only)
- [ ] `python3 scripts/load_data.py` runs without errors
- [ ] `data/stocksage.db` exists with `stocks` (272 rows) and `stock_metrics` (1000+ rows)
- [ ] `python3 scripts/validate_db.py` prints passing report
- [ ] `python3 -m pytest tests/ -v` — all tests green
- [ ] All changes committed
