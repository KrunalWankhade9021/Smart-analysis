# Phase 0 Design — Data Setup & SQLite

**Date:** 2026-08-02
**Project:** StockSage Multi-Agent Stock Analysis System
**Scope:** CSV ingestion, SQLite schema creation, validation script

---

## Goal

Convert `AlphaBetaMerged_With5YAvg.csv` into a structured SQLite database with a normalized schema, and produce a validation script that confirms data integrity before Phase 1 begins.

---

## Project Structure

```
StockAgent/
├── data/
│   ├── raw/
│   │   └── AlphaBetaMerged_With5YAvg.csv   (source, read-only)
│   └── stocksage.db                         (generated SQLite)
├── scripts/
│   ├── load_data.py                         (CSV → SQLite)
│   └── validate_db.py                       (health check + sample queries)
├── requirements.txt
└── Planning.md
```

---

## SQLite Schema

### Table 1: `stocks`
One row per company. Holds static/base info and TTM (trailing twelve month) metrics.

```sql
CREATE TABLE stocks (
    symbol        TEXT PRIMARY KEY,
    industry      TEXT,
    sector        TEXT,
    alpha         REAL,
    beta          REAL,
    current_price REAL,
    net_profit    REAL,
    market_cap    REAL,
    roe_ttm       REAL,
    roce_ttm      REAL,
    roa_ttm       REAL,
    pe_ttm        REAL,
    pbv_ttm       REAL,
    roe_5y_avg    REAL,
    roce_5y_avg   REAL
);
```

### Table 2: `stock_metrics`
One row per stock per year (2021–2025). Enables year-over-year analysis.

```sql
CREATE TABLE stock_metrics (
    symbol  TEXT,
    year    INTEGER,
    roa     REAL,
    roce    REAL,
    roe     REAL,
    pbv     REAL,
    pe      REAL,
    de      REAL,
    PRIMARY KEY (symbol, year),
    FOREIGN KEY (symbol) REFERENCES stocks(symbol)
);
```

Expected rows: ~272 in `stocks`, ~1360 in `stock_metrics` (272 × 5 years).

---

## `load_data.py` — Logic

1. Read CSV from `data/raw/AlphaBetaMerged_With5YAvg.csv` using pandas
2. Clean column names — strip whitespace, lowercase, replace `/` `.` and spaces with `_`
3. Rename columns to match schema (e.g. `ROE TTM` → `roe_ttm`, `Alpha` → `alpha`)
4. Leave NaN values as NULL — pandas/SQLite handle this natively
5. Split into two DataFrames:
   - `stocks_df` — base columns for the `stocks` table
   - Melt year-suffixed columns into long format → `stock_metrics_df`
6. Write both to SQLite using `df.to_sql(if_exists='replace')`
7. Print row counts for both tables as confirmation

---

## `validate_db.py` — Logic

Runs 4 checks and prints a human-readable report:

1. **Schema check** — `PRAGMA table_info()` for both tables
2. **Row count check** — asserts ~272 stocks, ~1360 metrics rows
3. **Null audit** — counts NULLs per column in `stocks`, flags unexpected gaps
4. **Sample query** — runs and prints:
   ```sql
   SELECT symbol, sector, roe_ttm
   FROM stocks
   ORDER BY roe_ttm DESC
   LIMIT 5
   ```

---

## Deliverable Checklist

- [ ] `data/raw/AlphaBetaMerged_With5YAvg.csv` in place
- [ ] `scripts/load_data.py` runs without errors
- [ ] `data/stocksage.db` created with both tables populated
- [ ] `scripts/validate_db.py` prints passing health report and sample results
- [ ] `requirements.txt` includes `pandas`, `sqlite3` (stdlib)

---

## Why This Design

- **Normalized schema** enables year-over-year SQL queries that a wide table cannot express cleanly
- **Two focused scripts** keep loading and validation concerns separate — validate_db.py can be re-run anytime as a sanity check
- **NULL tolerance** matches the source data (some D/E values missing for certain years) without data loss
- **Read-only source** — raw CSV is never modified, only read
