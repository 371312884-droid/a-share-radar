"""SQLite persistence layer for market cache and user portfolio."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = CACHE_DIR / "a_share_radar.db"
_DB_LOCK = threading.RLock()


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _DB_LOCK, get_conn() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS kline_daily (
                symbol TEXT NOT NULL,
                asset_type TEXT NOT NULL,
                date TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume REAL,
                amount REAL,
                pct_chg REAL,
                turnover REAL,
                PRIMARY KEY (symbol, asset_type, date)
            );
            CREATE INDEX IF NOT EXISTS idx_kline_lookup
                ON kline_daily (symbol, asset_type, date);

            CREATE TABLE IF NOT EXISTS kv_cache (
                cache_key TEXT PRIMARY KEY,
                updated_at TEXT NOT NULL,
                payload TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS portfolio (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                name TEXT NOT NULL,
                asset_type TEXT NOT NULL,
                cost_price REAL NOT NULL DEFAULT 0.0,
                shares REAL NOT NULL DEFAULT 0.0,
                note TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL,
                UNIQUE(symbol, asset_type)
            );
            """
        )
        # On fresh boot (e.g. Streamlit Cloud restart), restore from PORTFOLIO_JSON secret if configured!
        seeded = conn.execute(
            "SELECT 1 FROM kv_cache WHERE cache_key = 'portfolio_seeded'"
        ).fetchone()
        if not seeded:
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            restored = False
            secret_pf = _read_portfolio_secret()
            if secret_pf:
                try:
                    items = json.loads(secret_pf) if isinstance(secret_pf, str) else secret_pf
                    if isinstance(items, list) and items:
                        rows = [
                            (
                                str(x.get("symbol", "")).strip(),
                                str(x.get("name", "")).strip(),
                                str(x.get("asset_type", "stock")).strip(),
                                float(x.get("cost_price", 0.0) or 0.0),
                                float(x.get("shares", 0.0) or 0.0),
                                str(x.get("note", "") or "").strip(),
                                now,
                            )
                            for x in items
                            if x.get("symbol")
                        ]
                        if rows:
                            conn.executemany(
                                """
                                INSERT OR IGNORE INTO portfolio
                                    (symbol, name, asset_type, cost_price, shares, note, updated_at)
                                VALUES (?, ?, ?, ?, ?, ?, ?)
                                """,
                                rows,
                            )
                            restored = True
                except Exception:
                    pass
            if not restored:
                samples = [
                    ("510300", "沪深300ETF", "etf", 0.0, 0.0, "宽基核心观察（可编辑录入持仓）", now),
                    ("512480", "半导体ETF", "etf", 0.0, 0.0, "科技主线观察（可编辑录入持仓）", now),
                    ("510880", "红利ETF", "etf", 0.0, 0.0, "红利防守观察（可编辑录入持仓）", now),
                    ("600519", "贵州茅台", "stock", 0.0, 0.0, "消费蓝筹示例（可编辑录入持仓）", now),
                ]
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO portfolio
                        (symbol, name, asset_type, cost_price, shares, note, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    samples,
                )
            conn.execute(
                "INSERT OR REPLACE INTO kv_cache (cache_key, updated_at, payload) VALUES (?, ?, ?)",
                ("portfolio_seeded", now, "true"),
            )


def save_kline(symbol: str, asset_type: str, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.strftime("%Y-%m-%d")
    for col in ("open", "high", "low", "close", "volume", "amount", "pct_chg", "turnover"):
        if col not in work.columns:
            work[col] = None
    rows = [
        (
            str(symbol),
            str(asset_type),
            r.date,
            _to_float(r.open),
            _to_float(r.high),
            _to_float(r.low),
            _to_float(r.close),
            _to_float(r.volume),
            _to_float(r.amount),
            _to_float(r.pct_chg),
            _to_float(r.turnover),
        )
        for r in work.itertuples(index=False)
    ]
    with _DB_LOCK, get_conn() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO kline_daily
                (symbol, asset_type, date, open, high, low, close, volume, amount, pct_chg, turnover)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def load_kline(symbol: str, asset_type: str, limit: int | None = None) -> pd.DataFrame:
    sql = """
        SELECT date, open, high, low, close, volume, amount, pct_chg, turnover
        FROM kline_daily
        WHERE symbol = ? AND asset_type = ?
        ORDER BY date ASC
    """
    with get_conn() as conn:
        df = pd.read_sql_query(sql, conn, params=(str(symbol), str(asset_type)))
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    if limit is not None and len(df) > limit:
        df = df.tail(limit).reset_index(drop=True)
    return df


def get_latest_kline_date(symbol: str, asset_type: str) -> str | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT MAX(date) AS max_d FROM kline_daily WHERE symbol = ? AND asset_type = ?",
            (str(symbol), str(asset_type)),
        ).fetchone()
    return row["max_d"] if row and row["max_d"] else None


def save_kv(key: str, payload: Any) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    text = json.dumps(payload, ensure_ascii=False, default=str)
    with _DB_LOCK, get_conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO kv_cache (cache_key, updated_at, payload) VALUES (?, ?, ?)",
            (key, now, text),
        )


def load_kv(key: str) -> tuple[Any, str | None]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT payload, updated_at FROM kv_cache WHERE cache_key = ?", (key,)
        ).fetchone()
    if not row:
        return None, None
    try:
        return json.loads(row["payload"]), row["updated_at"]
    except Exception:
        return None, row["updated_at"]


# --- Portfolio CRUD ---

def list_portfolio() -> pd.DataFrame:
    with get_conn() as conn:
        df = pd.read_sql_query(
            """
            SELECT id, symbol, name, asset_type, cost_price, shares, note, updated_at
            FROM portfolio
            ORDER BY CASE WHEN shares > 0 THEN 0 ELSE 1 END, updated_at DESC
            """,
            conn,
        )
    return df


def upsert_portfolio_item(
    symbol: str,
    name: str,
    asset_type: str,
    cost_price: float,
    shares: float,
    note: str = "",
) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO portfolio (symbol, name, asset_type, cost_price, shares, note, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol, asset_type) DO UPDATE SET
                name = excluded.name,
                cost_price = excluded.cost_price,
                shares = excluded.shares,
                note = excluded.note,
                updated_at = excluded.updated_at
            """,
            (
                str(symbol).strip(),
                str(name).strip(),
                str(asset_type).strip(),
                float(cost_price or 0.0),
                float(shares or 0.0),
                str(note or "").strip(),
                now,
            ),
        )


def delete_portfolio_item(item_id: int) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM portfolio WHERE id = ?", (int(item_id),))


def export_portfolio_json() -> str:
    df = list_portfolio()
    if df.empty:
        return "[]"
    recs = df[["symbol", "name", "asset_type", "cost_price", "shares", "note"]].to_dict("records")
    return json.dumps(recs, ensure_ascii=False, indent=2)


def import_portfolio_json(json_str: str, replace_all: bool = False) -> int:
    items = json.loads(json_str)
    if not isinstance(items, list):
        raise ValueError("JSON 格式应为列表 [...]")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cnt = 0
    with get_conn() as conn:
        if replace_all:
            conn.execute("DELETE FROM portfolio")
        for x in items:
            sym = str(x.get("symbol", "")).strip()
            if not sym:
                continue
            conn.execute(
                """
                INSERT INTO portfolio (symbol, name, asset_type, cost_price, shares, note, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, asset_type) DO UPDATE SET
                    name = excluded.name,
                    cost_price = excluded.cost_price,
                    shares = excluded.shares,
                    note = excluded.note,
                    updated_at = excluded.updated_at
                """,
                (
                    sym,
                    str(x.get("name", sym)).strip(),
                    str(x.get("asset_type", "stock")).strip(),
                    float(x.get("cost_price", 0.0) or 0.0),
                    float(x.get("shares", 0.0) or 0.0),
                    str(x.get("note", "") or "").strip(),
                    now,
                ),
            )
            cnt += 1
    return cnt


def _read_portfolio_secret() -> Any:
    env_v = os.environ.get("PORTFOLIO_JSON")
    if env_v:
        return env_v
    try:
        import streamlit as st
        if "PORTFOLIO_JSON" in st.secrets:
            return st.secrets["PORTFOLIO_JSON"]
    except Exception:
        pass
    return None


def _to_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    try:
        return float(val)
    except Exception:
        return None
