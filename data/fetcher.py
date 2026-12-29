"""Real A-share + External Macro + Macro Calendar + Multi-day THS Industry Flow
+ Per-Stock News Shock Fetcher (V3).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError, as_completed
from datetime import datetime, timedelta
import socket
from typing import Any, Callable

import akshare as ak
import numpy as np
import pandas as pd

# Prevent overseas cloud servers from hanging indefinitely on blocked/slow domestic endpoints
socket.setdefaulttimeout(12.0)

# Warm up V8 (py_mini_racer) ONCE on the main thread so parallel Sina/THS fetches never race V8 pool init
try:
    import py_mini_racer as _pmr

    _pmr.MiniRacer().eval("1+1")
except Exception:
    pass


def _call_with_timeout(fn: Callable[[], Any], timeout_sec: float = 16.0) -> Any:
    """Run a network fetcher with a hard wall-clock timeout without blocking shutdown."""
    ex = ThreadPoolExecutor(max_workers=1)
    fut = ex.submit(fn)
    try:
        return fut.result(timeout=timeout_sec)
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

from data.db import (
    get_latest_kline_date,
    load_kline,
    load_kv,
    save_kline,
    save_kv,
)
from engine.indicators import calc_trin


BROAD_INDICES: dict[str, dict[str, str]] = {
    "sh000300": {"name": "沪深300", "lg_name": "沪深300", "val_mode": "index", "etf": "510300", "style": "大盘核心蓝筹"},
    "sh000001": {"name": "上证指数", "lg_name": "上证", "val_mode": "market", "etf": "510050", "style": "全市场权重风向"},
    "sh000905": {"name": "中证500", "lg_name": "中证500", "val_mode": "index", "etf": "510500", "style": "中盘均衡成长"},
    "sh000852": {"name": "中证1000", "lg_name": "中证1000", "val_mode": "index", "etf": "512100", "style": "小盘弹性题材"},
    "sz399006": {"name": "创业板指", "lg_name": "创业板", "val_mode": "market", "etf": "159915", "style": "新能源/医药成长"},
    "sh000688": {"name": "科创50", "lg_name": "科创版", "val_mode": "market", "etf": "588000", "style": "硬科技/半导体"},
}


# 34 liquid core A-share industry & theme ETFs (mapped to THS real capital flow keywords!)
CORE_SECTOR_ETFS: list[dict[str, str]] = [
    {"symbol": "512480", "name": "半导体", "etf_name": "半导体ETF", "group": "科技成长", "ths_kw": "半导体"},
    {"symbol": "159995", "name": "芯片", "etf_name": "芯片ETF", "group": "科技成长", "ths_kw": "半导体"},
    {"symbol": "159819", "name": "人工智能", "etf_name": "人工智能ETF", "group": "科技成长", "ths_kw": "软件开发|计算机"},
    {"symbol": "512720", "name": "计算机", "etf_name": "计算机ETF", "group": "科技成长", "ths_kw": "计算机"},
    {"symbol": "515880", "name": "通信", "etf_name": "通信ETF", "group": "科技成长", "ths_kw": "通信"},
    {"symbol": "159732", "name": "消费电子", "etf_name": "消费电子ETF", "group": "科技成长", "ths_kw": "消费电子"},
    {"symbol": "512980", "name": "传媒", "etf_name": "传媒ETF", "group": "科技成长", "ths_kw": "文化传媒|影视|游戏"},
    {"symbol": "562500", "name": "机器人", "etf_name": "机器人ETF", "group": "高端制造", "ths_kw": "自动化设备|通用设备"},
    {"symbol": "512660", "name": "军工", "etf_name": "军工ETF", "group": "高端制造", "ths_kw": "军工"},
    {"symbol": "516110", "name": "汽车", "etf_name": "汽车ETF", "group": "高端制造", "ths_kw": "汽车"},
    {"symbol": "159755", "name": "电池/锂电", "etf_name": "电池ETF", "group": "新能源", "ths_kw": "电池"},
    {"symbol": "515790", "name": "光伏", "etf_name": "光伏ETF", "group": "新能源", "ths_kw": "光伏"},
    {"symbol": "515030", "name": "新能源车", "etf_name": "新能车ETF", "group": "新能源", "ths_kw": "汽车|电池"},
    {"symbol": "512010", "name": "医药", "etf_name": "医药ETF", "group": "医药医疗", "ths_kw": "化学制药|生物制品|中药"},
    {"symbol": "512170", "name": "医疗", "etf_name": "医疗ETF", "group": "医药医疗", "ths_kw": "医疗器械|医疗服务"},
    {"symbol": "159992", "name": "创新药", "etf_name": "创新药ETF", "group": "医药医疗", "ths_kw": "化学制药|生物制品"},
    {"symbol": "512690", "name": "白酒/消费", "etf_name": "酒ETF", "group": "大消费", "ths_kw": "白酒|饮料"},
    {"symbol": "159996", "name": "家电", "etf_name": "家电ETF", "group": "大消费", "ths_kw": "白色家电|小家电"},
    {"symbol": "159766", "name": "旅游酒店", "etf_name": "旅游ETF", "group": "大消费", "ths_kw": "旅游|酒店"},
    {"symbol": "159825", "name": "农业养殖", "etf_name": "农业ETF", "group": "大消费", "ths_kw": "养殖|种植|农产品"},
    {"symbol": "512800", "name": "银行", "etf_name": "银行ETF", "group": "大金融", "ths_kw": "银行"},
    {"symbol": "512880", "name": "证券", "etf_name": "证券ETF", "group": "大金融", "ths_kw": "证券"},
    {"symbol": "512200", "name": "房地产", "etf_name": "地产ETF", "group": "大金融", "ths_kw": "房地产"},
    {"symbol": "515220", "name": "煤炭", "etf_name": "煤炭ETF", "group": "周期资源", "ths_kw": "煤炭"},
    {"symbol": "159697", "name": "油气/石油", "etf_name": "油气ETF", "group": "周期资源", "ths_kw": "油气|石油"},
    {"symbol": "512400", "name": "有色金属", "etf_name": "有色金属ETF", "group": "周期资源", "ths_kw": "工业金属|小金属"},
    {"symbol": "516780", "name": "稀土", "etf_name": "稀土ETF", "group": "周期资源", "ths_kw": "小金属"},
    {"symbol": "516020", "name": "化工", "etf_name": "化工ETF", "group": "周期资源", "ths_kw": "化学原料|化学制品"},
    {"symbol": "515210", "name": "钢铁", "etf_name": "钢铁ETF", "group": "周期资源", "ths_kw": "钢铁"},
    {"symbol": "159745", "name": "建材", "etf_name": "建材ETF", "group": "周期资源", "ths_kw": "建筑材料"},
    {"symbol": "159611", "name": "电力", "etf_name": "电力ETF", "group": "公用防守", "ths_kw": "电力"},
    {"symbol": "510880", "name": "红利低波", "etf_name": "红利ETF", "group": "公用防守", "ths_kw": "银行|煤炭|电力"},
    {"symbol": "518880", "name": "黄金(现货)", "etf_name": "黄金ETF", "group": "避险贵金属", "ths_kw": "贵金属"},
    {"symbol": "517520", "name": "黄金股", "etf_name": "黄金股ETF", "group": "避险贵金属", "ths_kw": "贵金属"},
]


def normalize_a_symbol(code: str, asset_type: str) -> tuple[str, str]:
    raw = str(code).strip()
    low = raw.lower()
    if asset_type == "sector":
        digits = low.replace("sh", "").replace("sz", "")
        if digits.isdigit() and len(digits) == 6:
            prefix = "sh" if digits.startswith(("5", "6")) else "sz"
            return digits, f"{prefix}{digits}"
        return raw, raw

    if asset_type == "index":
        if low.startswith(("sh", "sz")):
            return low, low
        prefix = "sz" if low.startswith("399") else "sh"
        return f"{prefix}{low}", f"{prefix}{low}"

    digits = low.replace("sh", "").replace("sz", "").replace("bj", "")
    if asset_type == "etf":
        prefix = "sh" if digits.startswith("5") else "sz"
        return digits, f"{prefix}{digits}"

    if digits.startswith(("6", "9")):
        prefix = "sh"
    elif digits.startswith(("0", "2", "3")):
        prefix = "sz"
    else:
        prefix = "bj"
    return digits, f"{prefix}{digits}"


def _std_kline(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    col_map = {
        "日期": "date",
        "开盘价": "open",
        "开盘": "open",
        "最高价": "high",
        "最高": "high",
        "最低价": "low",
        "最低": "low",
        "收盘价": "close",
        "收盘": "close",
        "成交量": "volume",
        "成交额": "amount",
        "涨跌幅": "pct_chg",
        "换手率": "turnover",
    }
    work = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns}).copy()
    if "date" not in work.columns or "close" not in work.columns:
        return pd.DataFrame()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates("date")
    for c in ("open", "high", "low", "close", "volume", "amount", "pct_chg", "turnover"):
        if c in work.columns:
            work[c] = pd.to_numeric(work[c], errors="coerce")
        else:
            work[c] = np.nan
    if work["amount"].isna().all() and not work["volume"].isna().all():
        work["amount"] = work["close"] * work["volume"]
    if work["pct_chg"].isna().all():
        work["pct_chg"] = work["close"].pct_change() * 100
    return work[
        ["date", "open", "high", "low", "close", "volume", "amount", "pct_chg", "turnover"]
    ].reset_index(drop=True)


def fetch_index_kline(symbol: str = "sh000300", force: bool = False) -> pd.DataFrame:
    key, prefixed = normalize_a_symbol(symbol, "index")
    if not force:
        cached = load_kline(key, "index")
        if not cached.empty and _is_fresh(get_latest_kline_date(key, "index")):
            return cached
    try:
        raw = ak.index_zh_daily_sina(symbol=prefixed)
        df = _std_kline(raw)
        if not df.empty:
            df = df.tail(3200).reset_index(drop=True)
            save_kline(key, "index", df)
            return df
    except Exception:
        pass
    return load_kline(key, "index")


def fetch_etf_kline(symbol: str, force: bool = False) -> pd.DataFrame:
    code, prefixed = normalize_a_symbol(symbol, "etf")
    if not force:
        cached = load_kline(code, "etf")
        if not cached.empty and _is_fresh(get_latest_kline_date(code, "etf")):
            return cached
    try:
        raw = ak.fund_etf_hist_sina(symbol=prefixed)
        df = _std_kline(raw)
        if not df.empty:
            df = df.tail(1500).reset_index(drop=True)
            save_kline(code, "etf", df)
            return df
    except Exception:
        pass
    return load_kline(code, "etf")


def fetch_stock_kline(
    symbol: str,
    force: bool = False,
    years: int = 4,
    allow_sina_fallback: bool = True,
) -> pd.DataFrame:
    code, prefixed = normalize_a_symbol(symbol, "stock")
    if not force:
        cached = load_kline(code, "stock")
        if not cached.empty and _is_fresh(get_latest_kline_date(code, "stock")):
            return cached
    start_str = (datetime.now() - timedelta(days=365 * years)).strftime("%Y%m%d")
    end_str = (datetime.now() + timedelta(days=1)).strftime("%Y%m%d")

    df = pd.DataFrame()
    try:
        raw = ak.stock_zh_a_hist_tx(
            symbol=prefixed, start_date=start_str, end_date=end_str, adjust="qfq"
        )
        df = _std_kline(raw)
    except Exception:
        pass

    if df.empty and allow_sina_fallback:
        try:
            raw = ak.stock_zh_a_hist_sina(
                symbol=prefixed, start_date=start_str, end_date=end_str, adjust="qfq"
            )
            df = _std_kline(raw)
        except Exception:
            pass

    if not df.empty:
        save_kline(code, "stock", df)
        return df
    return load_kline(code, "stock")


def fetch_sector_kline(symbol_or_name: str, force: bool = False) -> pd.DataFrame:
    clean, _ = normalize_a_symbol(symbol_or_name, "sector")
    if clean.isdigit() and len(clean) == 6:
        return fetch_etf_kline(clean, force=force)

    if not force:
        cached = load_kline(clean, "sector")
        if not cached.empty and _is_fresh(get_latest_kline_date(clean, "sector")):
            return cached

    start_str = (datetime.now() - timedelta(days=365 * 4)).strftime("%Y%m%d")
    end_str = (datetime.now() + timedelta(days=1)).strftime("%Y%m%d")
    try:
        raw = ak.stock_board_industry_index_ths(
            symbol=clean, start_date=start_str, end_date=end_str
        )
        df = _std_kline(raw)
        if not df.empty:
            save_kline(clean, "sector", df)
            return df
    except Exception:
        pass
    return load_kline(clean, "sector")


def fetch_any_asset_kline(symbol: str, asset_type: str, force: bool = False) -> pd.DataFrame:
    if asset_type == "index":
        return fetch_index_kline(symbol, force=force)
    if asset_type == "etf":
        return fetch_etf_kline(symbol, force=force)
    if asset_type == "sector":
        return fetch_sector_kline(symbol, force=force)
    return fetch_stock_kline(symbol, force=force)


def fetch_market_valuation(index_symbol: str = "sh000300", force: bool = False) -> dict[str, Any]:
    cache_key = f"valuation_v45_{index_symbol}"
    if not force:
        data, updated = load_kv(cache_key)
        if data and _is_timestamp_today(updated):
            return data

    meta = BROAD_INDICES.get(index_symbol, BROAD_INDICES["sh000300"])
    lg_name = meta["lg_name"]
    val_mode = meta.get("val_mode", "index")

    result: dict[str, Any] = {
        "index_symbol": index_symbol,
        "lg_name": lg_name,
        "val_source": f"{lg_name}{'全板块' if val_mode == 'market' else '指数'}真实PE",
        "pe_history": [],
        "pb_history": [],
        "bond10y_history": [],
        "erp_history": [],
        "latest": {},
    }

    pe_df = pd.DataFrame()
    pb_df = pd.DataFrame()
    bond_df = pd.DataFrame()

    if val_mode == "market":
        try:
            pe_df = ak.stock_market_pe_lg(symbol=lg_name)
        except Exception:
            # Resilient fallback to CSIndex (for STAR50) or Legu index PE if market PE temporarily 504s
            try:
                if index_symbol == "sh000688":
                    cs = ak.index_value_csindex(symbol="000688")
                    if cs is not None and not cs.empty and "市盈率1" in cs.columns:
                        pe_df = cs[["日期", "市盈率1"]].rename(columns={"市盈率1": "市盈率"})
                elif index_symbol == "sz399006":
                    pe_df = ak.stock_index_pe_lg(symbol="创业板50")
            except Exception:
                pass
    else:
        try:
            pe_df = ak.stock_index_pe_lg(symbol=lg_name)
        except Exception:
            pass
        try:
            pb_df = ak.stock_index_pb_lg(symbol=lg_name)
        except Exception:
            pass

    try:
        bond_df = ak.bond_zh_us_yield_em(start_date="20100101")
    except Exception:
        pass

    pe_series = pd.DataFrame()
    eq_pe_series = pd.DataFrame()
    if not pe_df.empty and "日期" in pe_df.columns:
        pe_col = next((c for c in ("滚动市盈率", "平均市盈率", "市盈率", "静态市盈率") if c in pe_df.columns), None)
        if pe_col:
            pe_series = pe_df[["日期", pe_col]].rename(columns={"日期": "date", pe_col: "pe"}).copy()
            pe_series["date"] = pd.to_datetime(pe_series["date"], errors="coerce")
            pe_series["pe"] = pd.to_numeric(pe_series["pe"], errors="coerce")
            pe_series = pe_series.dropna().sort_values("date")
            # Keep ~10 years of points cleanly (monthly or daily)
            result["pe_history"] = [
                {"date": r.date.strftime("%Y-%m-%d"), "pe": float(r.pe)}
                for r in pe_series.tail(2500).itertuples(index=False)
            ]
        if "等权滚动市盈率" in pe_df.columns:
            eq_pe_series = pe_df[["日期", "等权滚动市盈率"]].rename(columns={"日期": "date", "等权滚动市盈率": "eq_pe"}).copy()
            eq_pe_series["date"] = pd.to_datetime(eq_pe_series["date"], errors="coerce")
            eq_pe_series["eq_pe"] = pd.to_numeric(eq_pe_series["eq_pe"], errors="coerce")
            eq_pe_series = eq_pe_series.dropna().sort_values("date")

    pb_series = pd.DataFrame()
    if not pb_df.empty and "日期" in pb_df.columns and "市净率" in pb_df.columns:
        pb_series = pb_df[["日期", "市净率"]].rename(columns={"日期": "date", "市净率": "pb"}).copy()
        pb_series["date"] = pd.to_datetime(pb_series["date"])
        pb_series["pb"] = pd.to_numeric(pb_series["pb"], errors="coerce")
        pb_series = pb_series.dropna().sort_values("date")
        result["pb_history"] = [
            {"date": r.date.strftime("%Y-%m-%d"), "pb": float(r.pb)}
            for r in pb_series.itertuples(index=False)
        ]

    bond_series = pd.DataFrame()
    if not bond_df.empty and "日期" in bond_df.columns and "中国国债收益率10年" in bond_df.columns:
        bond_series = (
            bond_df[["日期", "中国国债收益率10年"]]
            .rename(columns={"日期": "date", "中国国债收益率10年": "cn10y"})
            .copy()
        )
        bond_series["date"] = pd.to_datetime(bond_series["date"])
        bond_series["cn10y"] = pd.to_numeric(bond_series["cn10y"], errors="coerce")
        bond_series = bond_series.dropna().sort_values("date")
        result["bond10y_history"] = [
            {"date": r.date.strftime("%Y-%m-%d"), "cn10y": float(r.cn10y)}
            for r in bond_series.tail(2500).itertuples(index=False)
        ]

    if not pe_series.empty and not bond_series.empty:
        merged = pd.merge_asof(
            pe_series.sort_values("date"),
            bond_series.sort_values("date"),
            on="date",
            direction="backward",
        ).dropna()
        merged["erp"] = (100.0 / merged["pe"]) - merged["cn10y"]
        result["erp_history"] = [
            {
                "date": r.date.strftime("%Y-%m-%d"),
                "pe": float(r.pe),
                "cn10y": float(r.cn10y),
                "erp": round(float(r.erp), 3),
            }
            for r in merged.itertuples(index=False)
        ]

    latest: dict[str, Any] = {}
    ten_yr_ago = pd.Timestamp(datetime.now() - timedelta(days=3650))
    if not pe_series.empty:
        w = pe_series[pe_series["date"] >= ten_yr_ago]
        if len(w) < 20:
            w = pe_series.tail(120)
        latest["pe"] = round(float(w["pe"].iloc[-1]), 2)
        latest["pe_pct"] = round(float((w["pe"] <= w["pe"].iloc[-1]).mean() * 100), 1)
        latest["pe_date"] = w["date"].iloc[-1].strftime("%Y-%m-%d")
    if not eq_pe_series.empty:
        w_eq = eq_pe_series[eq_pe_series["date"] >= ten_yr_ago]
        if len(w_eq) < 20:
            w_eq = eq_pe_series.tail(120)
        latest["eq_pe"] = round(float(w_eq["eq_pe"].iloc[-1]), 2)
        latest["eq_pe_pct"] = round(float((w_eq["eq_pe"] <= w_eq["eq_pe"].iloc[-1]).mean() * 100), 1)
        latest["eq_pe_date"] = w_eq["date"].iloc[-1].strftime("%Y-%m-%d")
    if not pb_series.empty:
        w = pb_series[pb_series["date"] >= ten_yr_ago]
        if len(w) < 20:
            w = pb_series.tail(120)
        latest["pb"] = round(float(w["pb"].iloc[-1]), 2)
        latest["pb_pct"] = round(float((w["pb"] <= w["pb"].iloc[-1]).mean() * 100), 1)
    if not bond_series.empty:
        latest["cn10y"] = round(float(bond_series["cn10y"].iloc[-1]), 3)
    if result["erp_history"]:
        erp_df = pd.DataFrame(result["erp_history"])
        erp_df["dt"] = pd.to_datetime(erp_df["date"])
        ew = erp_df[erp_df["dt"] >= ten_yr_ago]
        if len(ew) < 20:
            ew = erp_df.tail(120)
        latest["erp"] = round(float(ew["erp"].iloc[-1]), 2)
        latest["erp_pct"] = round(float((ew["erp"] <= ew["erp"].iloc[-1]).mean() * 100), 1)

    result["latest"] = latest
    if latest:
        save_kv(cache_key, result)
        return result

    old, _ = load_kv(cache_key)
    return old or result


def fetch_market_sentiment_breadth(force: bool = False) -> dict[str, Any]:
    cache_key = "market_sentiment_breadth"
    if not force:
        data, updated = load_kv(cache_key)
        if data and _is_timestamp_today(updated):
            return data

    payload: dict[str, Any] = {
        "activity": {},
        "high_low_history": [],
        "margin_history": [],
        "ths_boards": [],
        "trin": None,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    try:
        act = ak.stock_market_activity_legu()
        if not act.empty:
            act_map = dict(zip(act["item"].astype(str), act["value"]))
            payload["activity"] = {k: str(v) for k, v in act_map.items()}
    except Exception:
        pass

    try:
        hl = ak.stock_a_high_low_statistics(symbol="all")
        if not hl.empty:
            hl["date"] = pd.to_datetime(hl["date"]).dt.strftime("%Y-%m-%d")
            payload["high_low_history"] = hl.tail(250).to_dict("records")
    except Exception:
        pass

    try:
        start_m = (datetime.now() - timedelta(days=540)).strftime("%Y%m%d")
        end_m = datetime.now().strftime("%Y%m%d")
        m_df = ak.stock_margin_sse(start_date=start_m, end_date=end_m)
        if not m_df.empty and "信用交易日期" in m_df.columns:
            m_df = m_df.copy()
            m_df["date"] = pd.to_datetime(m_df["信用交易日期"], format="%Y%m%d", errors="coerce")
            m_df["margin_bal"] = pd.to_numeric(m_df["融资余额"], errors="coerce") / 1e8
            m_df = m_df.dropna(subset=["date", "margin_bal"]).sort_values("date")
            payload["margin_history"] = [
                {"date": r.date.strftime("%Y-%m-%d"), "margin_bal": round(float(r.margin_bal), 2)}
                for r in m_df.tail(260).itertuples(index=False)
            ]
    except Exception:
        pass

    try:
        ths = ak.stock_board_industry_summary_ths()
        if not ths.empty:
            ths = ths.copy()
            for col in ("涨跌幅", "总成交量", "总成交额", "净流入", "上涨家数", "下跌家数"):
                if col in ths.columns:
                    ths[col] = pd.to_numeric(ths[col], errors="coerce")
            payload["ths_boards"] = ths.to_dict("records")

            adv_cnt = ths["上涨家数"].sum()
            dec_cnt = ths["下跌家数"].sum()
            adv_amt = ths.loc[ths["涨跌幅"] > 0, "总成交额"].sum()
            dec_amt = ths.loc[ths["涨跌幅"] < 0, "总成交额"].sum()
            trin = calc_trin(adv_cnt, dec_cnt, adv_amt, dec_amt)
            if trin is not None:
                payload["trin"] = round(trin, 2)
    except Exception:
        pass

    if payload["activity"] or payload["high_low_history"]:
        save_kv(cache_key, payload)
        return payload

    old, _ = load_kv(cache_key)
    return old or payload


def fetch_ths_industry_flow_multi(force: bool = False) -> dict[str, dict[str, float]]:
    """Fetch REAL THS industry main-force net capital flow across 1d / 5d / 10d / 20d (亿元).
    Fixes the V2 blindspot where sectors like pharma had 5d/10d/20d outflows yet looked strong on RPS60.
    """
    cache_key = "ths_industry_flow_multi_v3"
    if not force:
        data, updated = load_kv(cache_key)
        if data and _is_timestamp_today(updated):
            return data

    result: dict[str, dict[str, float]] = {}
    periods = [("即时", "flow_1d"), ("5日排行", "flow_5d"), ("10日排行", "flow_10d"), ("20日排行", "flow_20d")]
    for p_name, out_k in periods:
        try:
            df = ak.stock_fund_flow_industry_ths(symbol=p_name)
            if df is not None and not df.empty and "行业" in df.columns and "净额" in df.columns:
                for r in df.itertuples(index=False):
                    ind_name = str(getattr(r, "行业", "")).strip()
                    net_val = pd.to_numeric(getattr(r, "净额", None), errors="coerce")
                    if ind_name and pd.notna(net_val):
                        result.setdefault(ind_name, {})[out_k] = round(float(net_val), 2)
        except Exception:
            pass

    if result:
        save_kv(cache_key, result)
        return result
    old, _ = load_kv(cache_key)
    return old or {}


def fetch_macro_event_radar(force: bool = False) -> dict[str, Any]:
    """Scan WallstreetCN global economic calendar (today - 2d to +30d, full 1-month horizon!)
    concurrently for high-impact events (Fed FOMC, CPI, PCE, Nonfarm, LPR, PMI, GDP)
    + extract high-impact geopolitical/liquidity news.
    """
    cache_key = "macro_event_radar_v45"
    if not force:
        data, updated = load_kv(cache_key)
        if data and _is_timestamp_recent(updated, days=1):
            return data

    today = datetime.now().date()
    cal_events: list[dict[str, Any]] = []
    key_regions = {"美国", "中国", "欧元区", "日本", "英国"}
    high_impact_kw = ["FOMC", "美联储", "利率", "加息", "降息", "CPI", "非农", "PCE", "GDP", "PMI", "LPR", "央行", "社融", "MLF", "贸易", "关税", "原油"]

    def _fetch_one_day(offset: int) -> list[dict[str, Any]]:
        dt = today + timedelta(days=offset)
        ds = dt.strftime("%Y%m%d")
        day_rows: list[dict[str, Any]] = []
        try:
            df = ak.macro_calendar_ws(date=ds)
            if df is None or df.empty:
                return []
            for r in df.itertuples(index=False):
                imp = pd.to_numeric(getattr(r, "重要性", 0), errors="coerce")
                region = str(getattr(r, "地区", "") or "")
                ev = str(getattr(r, "事件", "") or "")
                # For dates > 7 days out, keep only top-tier macro events (imp >= 3 & key keywords/regions)
                min_imp = 3 if offset <= 10 else 4
                is_kw = any(k in ev for k in high_impact_kw)
                if pd.isna(imp) or imp < min_imp:
                    if not (is_kw and pd.notna(imp) and imp >= 3 and region in key_regions):
                        continue
                if region not in key_regions and not is_kw:
                    continue
                exp_v = getattr(r, "预期", None)
                prev_v = getattr(r, "前值", None)
                act_v = getattr(r, "今值", None)
                hint = _evaluate_calendar_hint(ev, act_v, exp_v, prev_v)
                countdown = "已公布/今日" if offset == 0 else (f"{abs(offset)}天前" if offset < 0 else f"还有 {offset} 天")
                day_rows.append(
                    {
                        "时间": str(getattr(r, "时间", ""))[:16],
                        "倒计时": countdown,
                        "days_left": offset,
                        "地区": region,
                        "重要度": "★" * int(min(5, imp if pd.notna(imp) else 3)),
                        "事件": ev,
                        "前值/预期/今值": f"{_fmt_val(prev_v)} / {_fmt_val(exp_v)} / {_fmt_val(act_v)}",
                        "市场影响评估": hint,
                    }
                )
        except Exception:
            return []
        return day_rows

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_fetch_one_day, off) for off in range(-2, 31)]
        for fut in as_completed(futs):
            cal_events.extend(fut.result())
    cal_events.sort(key=lambda x: (x["days_left"], x["时间"]))

    # Scan high-impact global news for liquidity / war / tariff / US-market-structure shocks
    shock_news: list[dict[str, str]] = []
    shock_rules = [
        ("流动性/制度扰动", ["23小时", "24小时", "交易时间", "抽吸", "流动性", "缩表", "加息", "美债飙升", "日央行加息"]),
        ("地缘战争冲突", ["美伊", "伊朗", "俄乌", "战争", "油轮", "导弹", "军事", "中东", "冲突", "击中", "袭击"]),
        ("关税与贸易战", ["关税", "贸易战", "制裁", "禁令", "出口管制", "实体清单"]),
        ("重磅政策/会议", ["政治局", "降准", "降息", "财政", "特别国债", "证监会", "平准基金", "国务院"]),
    ]

    news_sources = []
    for fn_name, fn in [
        ("东方财富全球", lambda: ak.stock_news_global_em()),
        ("财联社", lambda: ak.stock_news_global_cls(symbol="重点")),
        ("富途快讯", lambda: ak.stock_news_global_futu()),
    ]:
        try:
            ndf = fn()
            if ndf is not None and not ndf.empty:
                for r in ndf.head(80).itertuples(index=False):
                    title = str(getattr(r, "标题", "") or "")
                    body = str(getattr(r, "摘要", None) or getattr(r, "内容", None) or "")
                    tm = str(getattr(r, "发布时间", "") or getattr(r, "发布日期", ""))
                    txt = f"{title} {body}".strip()
                    if txt:
                        news_sources.append((tm, fn_name, txt))
        except Exception:
            pass

    seen_s = set()
    for tm, src, txt in news_sources:
        sig = txt[:30]
        if sig in seen_s:
            continue
        for cat, kws in shock_rules:
            if any(k in txt for k in kws):
                seen_s.add(sig)
                is_neg = cat in ("流动性/制度扰动", "地缘战争冲突", "关税与贸易战")
                shock_news.append(
                    {
                        "时间": tm[:19],
                        "冲击类型": cat,
                        "影响方向": "⚠️ 偏利空/避险升温" if is_neg else "📢 重磅政策催化",
                        "来源": src,
                        "摘要": txt[:170] + ("..." if len(txt) > 170 else ""),
                    }
                )
                break

    # Overall event risk assessment (feeds directly into Left-Side Ice-Point Reversal Strategy!)
    imminent_major = [e for e in cal_events if 0 <= e["days_left"] <= 3 and ("FOMC" in e["事件"] or "利率" in e["事件"] or "CPI" in e["事件"] or "非农" in e["事件"])]
    imminent_hawkish = [e for e in imminent_major if "偏利空" in e["市场影响评估"] or "加息" in e["市场影响评估"]]
    neg_shocks = [n for n in shock_news if "偏利空" in n["影响方向"]]

    if imminent_hawkish:
        risk_level = "🚨 重大利空落地前高压窗口"
        risk_summary = (
            f"未来 3 天内有重磅事件【{imminent_hawkish[0]['事件']}（{imminent_hawkish[0]['倒计时']}，{imminent_hawkish[0]['市场影响评估']}）】。"
            "落地前市场易提前释放恐慌形成冰点，落地前后 1~2 天往往出现「利空出尽」强反弹窗口！"
        )
        event_catalyst_window = True
    elif imminent_major or len(neg_shocks) >= 3:
        risk_level = "⚠️ 重大宏观/地缘高扰动期"
        ev_name = imminent_major[0]["事件"] if imminent_major else neg_shocks[0]["冲击类型"]
        risk_summary = f"近期存在高影响因子【{ev_name}】及 {len(neg_shocks)} 条地缘/流动性扰动消息，短线波动放大，严禁追高，以左侧分批低吸或等落地为主。"
        event_catalyst_window = bool(imminent_major)
    else:
        risk_level = "⚪ 宏观事件常规期"
        risk_summary = "未来数日无极端黑天鹅日程冲击，A股走势主要由内部估值、资金与板块轮动主导。"
        event_catalyst_window = False

    payload = {
        "risk_level": risk_level,
        "risk_summary": risk_summary,
        "event_catalyst_window": event_catalyst_window,
        "imminent_events": imminent_major[:8],
        "calendar": cal_events[:80],
        "shock_news": shock_news[:25],
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_kv(cache_key, payload)
    return payload


def fetch_stock_news_shock(symbol: str, force: bool = False) -> dict[str, Any]:
    """Fetch per-stock latest news (e.g. 603501 豪威集团) and detect acute negative/positive catalysts."""
    code, _ = normalize_a_symbol(symbol, "stock")
    cache_key = f"stock_news_shock_v3_{code}"
    if not force:
        data, updated = load_kv(cache_key)
        if data and _is_timestamp_today(updated):
            return data

    neg_kws = ["问询函", "跌停", "立案", "调查", "高溢价", "亏损", "预亏", "暴雷", "减持", "违约", "退市", "ST", "警示函", "监管函", "诉讼", "质押爆仓", "制裁", "下修"]
    pos_kws = ["涨停", "超预期", "大额回购", "回购", "增持", "预增", "扭亏", "中标", "重大合同", "获批", "突破", "分红"]

    items: list[dict[str, str]] = []
    neg_hits: list[str] = []
    pos_hits: list[str] = []

    try:
        df = ak.stock_news_em(symbol=code)
        if df is not None and not df.empty:
            for r in df.head(10).itertuples(index=False):
                title = str(getattr(r, "新闻标题", "") or "")
                content = str(getattr(r, "新闻内容", "") or "")
                pub = str(getattr(r, "发布时间", "") or "")
                src = str(getattr(r, "文章来源", "") or "")
                txt = f"{title} {content}"
                nh = [k for k in neg_kws if k in txt]
                ph = [k for k in pos_kws if k in txt]
                if nh:
                    neg_hits.extend(nh)
                if ph:
                    pos_hits.extend(ph)
                tone = "🔴 利空警惕" if len(nh) > len(ph) else ("🟢 利好催化" if len(ph) > len(nh) else "⚪ 中性")
                items.append(
                    {
                        "时间": pub[:16],
                        "倾向": tone,
                        "来源": src,
                        "标题": title,
                        "摘要": content[:140] + ("..." if len(content) > 140 else ""),
                    }
                )
    except Exception:
        pass

    uniq_neg = list(dict.fromkeys(neg_hits))[:5]
    uniq_pos = list(dict.fromkeys(pos_hits))[:5]
    has_severe_neg = len(uniq_neg) >= 2 or any(k in uniq_neg for k in ("问询函", "立案", "调查", "暴雷", "退市", "警示函", "高溢价"))

    if has_severe_neg:
        shock_badge = f"🚨 重大利空消息冲击（关键词：{' / '.join(uniq_neg)}）"
        shock_advice = "该股近期存在明确负面消息/监管问询/利空刺激，切勿误当作普通技术超跌去左侧接飞刀！必须等利空充分消化、放量止跌后再重新评估。"
    elif len(uniq_pos) >= 2 and not uniq_neg:
        shock_badge = f"🟢 积极消息催化（关键词：{' / '.join(uniq_pos)}）"
        shock_advice = "近期消息面偏暖，注意结合股价位置判断是否已提前兑现（防利好高开派发）。"
    else:
        shock_badge = "⚪ 近期无重大异常消息冲击"
        shock_advice = "消息面整体平稳，可正常按基本面、筹码资金与技术结构分析。"

    payload = {
        "symbol": code,
        "has_severe_neg": has_severe_neg,
        "neg_keywords": uniq_neg,
        "pos_keywords": uniq_pos,
        "shock_badge": shock_badge,
        "shock_advice": shock_advice,
        "news": items,
    }
    if items:
        save_kv(cache_key, payload)
    return payload


def fetch_external_macro(force: bool = False) -> dict[str, Any]:
    cache_key = "external_macro_v2"
    if not force:
        data, updated = load_kv(cache_key)
        if data and _is_timestamp_recent(updated, days=1):
            return data

    items: list[dict[str, Any]] = []
    score = 50
    drivers: list[str] = []

    def _summarize_series(name: str, cat: str, df: pd.DataFrame, weight: float = 0.0, invert: bool = False) -> None:
        nonlocal score
        if df is None or len(df) < 6:
            return
        w = _std_kline(df)
        if len(w) < 6:
            return
        c0 = float(w["close"].iloc[-1])
        c1 = float(w["close"].iloc[-2])
        c5 = float(w["close"].iloc[-6])
        d_str = w["date"].iloc[-1].strftime("%Y-%m-%d")
        chg1 = (c0 / c1 - 1.0) * 100 if c1 else 0.0
        chg5 = (c0 / c5 - 1.0) * 100 if c5 else 0.0
        effect_val = -chg1 if invert else chg1
        if weight > 0:
            delta = float(np.clip(effect_val * weight, -12, 12))
            score += delta
            if abs(chg1) >= 1.2:
                tone = "利好外盘情绪" if delta > 0 else "压制外盘情绪"
                drivers.append(f"{name}近1日{chg1:+.2f}%({tone})")
        items.append(
            {
                "类别": cat,
                "指标": name,
                "最新值": round(c0, 2),
                "近1日%": round(chg1, 2),
                "近5日%": round(chg5, 2),
                "日期": d_str,
                "对A股影响": (
                    "偏利好" if (effect_val > 0.4) else ("偏压制" if effect_val < -0.4 else "中性")
                ) if weight > 0 else ("避险升温" if chg1 > 0.8 else ("风险偏好回暖" if chg1 < -0.8 else "平稳")),
            }
        )

    def _fetch_ext_tasks() -> dict[str, Any]:
        tasks = {
            "IXIC": lambda: ak.index_us_daily_sina(symbol=".IXIC"),
            "INX": lambda: ak.index_us_daily_sina(symbol=".INX"),
            "HSTECH": lambda: ak.index_hk_daily_sina(symbol="HSTECH"),
            "HSI": lambda: ak.index_hk_daily_sina(symbol="HSI"),
            "FX": lambda: ak.fx_boc_rate_sina(
                symbol="美元",
                start_date=(datetime.now() - timedelta(days=45)).strftime("%Y%m%d"),
                end_date=datetime.now().strftime("%Y%m%d"),
            ),
            "US10Y": lambda: ak.bond_zh_us_yield_em(
                start_date=(datetime.now() - timedelta(days=90)).strftime("%Y%m%d")
            ),
            "AU0": lambda: ak.futures_zh_daily_sina(symbol="AU0"),
            "SC0": lambda: ak.futures_zh_daily_sina(symbol="SC0"),
        }
        out: dict[str, Any] = {}
        ex = ThreadPoolExecutor(max_workers=6)
        fmap = {ex.submit(fn): k for k, fn in tasks.items()}
        try:
            for fut in as_completed(fmap, timeout=14.0):
                k = fmap[fut]
                try:
                    out[k] = fut.result(timeout=1.0)
                except Exception:
                    out[k] = None
        except Exception:
            pass
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
        return out

    ext_raw = _fetch_ext_tasks()
    for key_name, disp, cat, wt in (
        ("IXIC", "纳斯达克综合", "美股", 3.5),
        ("INX", "标普500", "美股", 3.0),
        ("HSTECH", "恒生科技指数", "港股/中概", 5.0),
        ("HSI", "恒生指数", "港股/中概", 3.5),
    ):
        try:
            if ext_raw.get(key_name) is not None:
                _summarize_series(disp, cat, ext_raw[key_name], weight=wt)
        except Exception:
            pass

    try:
        fx = ext_raw.get("FX")
        if fx is not None and len(fx) >= 6 and "央行中间价" in fx.columns:
            fx = fx.copy()
            fx["date"] = pd.to_datetime(fx["日期"])
            fx["val"] = pd.to_numeric(fx["央行中间价"], errors="coerce") / 100.0
            fx = fx.dropna(subset=["date", "val"]).sort_values("date")
            if len(fx) >= 6:
                v0, v1, v5 = float(fx["val"].iloc[-1]), float(fx["val"].iloc[-2]), float(fx["val"].iloc[-6])
                c1, c5 = (v0 / v1 - 1.0) * 100, (v0 / v5 - 1.0) * 100
                score += float(np.clip(-c5 * 10.0, -10, 10))
                items.append(
                    {
                        "类别": "汇率",
                        "指标": "美元兑人民币(中间价)",
                        "最新值": round(v0, 4),
                        "近1日%": round(c1, 2),
                        "近5日%": round(c5, 2),
                        "日期": fx["date"].iloc[-1].strftime("%Y-%m-%d"),
                        "对A股影响": "人民币升值(利好外资)" if c5 < -0.15 else ("人民币贬值(压制外资)" if c5 > 0.15 else "汇率平稳"),
                    }
                )
    except Exception:
        pass

    try:
        b = ext_raw.get("US10Y")
        if b is not None and not b.empty and "美国国债收益率10年" in b.columns:
            us10 = b[["日期", "美国国债收益率10年"]].dropna().copy()
            us10["val"] = pd.to_numeric(us10["美国国债收益率10年"], errors="coerce")
            us10 = us10.dropna().sort_values("日期")
            if len(us10) >= 6:
                u0, u1, u5 = float(us10["val"].iloc[-1]), float(us10["val"].iloc[-2]), float(us10["val"].iloc[-6])
                items.append(
                    {
                        "类别": "海外利率",
                        "指标": "美国10年期国债(%)",
                        "最新值": round(u0, 3),
                        "近1日%": round(u0 - u1, 3),
                        "近5日%": round(u0 - u5, 3),
                        "日期": str(us10["日期"].iloc[-1])[:10],
                        "对A股影响": "美债回落(利好成长)" if (u0 - u5) < -0.08 else ("美债走高(压制估值)" if (u0 - u5) > 0.08 else "利率平稳"),
                    }
                )
    except Exception:
        pass

    for key_name, disp in (("AU0", "沪金期货主连(黄金)"), ("SC0", "上海原油主连")):
        try:
            if ext_raw.get(key_name) is not None:
                _summarize_series(disp, "贵金属/商品", ext_raw[key_name], weight=0.0)
        except Exception:
            pass

    score = int(np.clip(round(score), 0, 100))
    if score >= 62:
        env_label = "🟢 外围顺风（外部情绪偏暖）"
        env_advice = "隔夜外盘/港股与汇率整体偏暖，对A股开盘情绪有正向支撑。"
    elif score <= 38:
        env_label = "🔴 外围逆风（外部扰动承压）"
        env_advice = "外盘下跌或汇率承压，A股短线易受外围拖累，开盘慎追高、优先防守。"
    else:
        env_label = "⚪ 外围中性（以内因为主）"
        env_advice = "外围市场波动温和，A股走势主要由国内资金与行业主线主导。"

    result = {
        "score": score,
        "label": env_label,
        "advice": env_advice,
        "drivers": drivers[:4],
        "items": items,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if items:
        save_kv(cache_key, result)
        return result
    old, _ = load_kv(cache_key)
    return old or result


def fetch_policy_news(force: bool = False) -> list[dict[str, Any]]:
    cache_key = "policy_news_v2"
    if not force:
        data, updated = load_kv(cache_key)
        if data and _is_timestamp_recent(updated, days=1):
            return data

    raw_items: list[dict[str, str]] = []
    for sym in ("重点", "全部"):
        try:
            df = ak.stock_news_global_cls(symbol=sym)
            if df is not None and not df.empty:
                for r in df.itertuples(index=False):
                    d = str(getattr(r, "发布日期", ""))
                    t = str(getattr(r, "发布时间", ""))
                    title = str(getattr(r, "标题", "") or "").strip()
                    body = str(getattr(r, "内容", "") or "").strip()
                    text = f"【{title}】{body}" if title else body
                    if text:
                        raw_items.append({"时间": f"{d} {t}".strip(), "来源": f"财联社({sym})", "内容": text})
        except Exception:
            pass

    try:
        df_s = ak.stock_news_global_sina()
        if df_s is not None and not df_s.empty:
            for r in df_s.itertuples(index=False):
                t = str(getattr(r, "时间", ""))
                body = str(getattr(r, "内容", "") or "").strip()
                if body:
                    raw_items.append({"时间": t, "来源": "新浪财经", "内容": body})
    except Exception:
        pass

    seen = set()
    tagged: list[dict[str, Any]] = []
    topic_rules = [
        ("货币/政策", ["央行", "降准", "降息", "LPR", "MLF", "财政", "国务院", "发改委", "政治局", "证监会", "医保", "刺激", "补贴"]),
        ("海外/地缘", ["美联储", "鲍威尔", "沃什", "美债", "关税", "贸易", "油轮", "中东", "伊朗", "俄乌", "23小时", "美元", "通胀", "CPI", "非农"]),
        ("科技/产业", ["芯片", "半导体", "AI", "人工智能", "算力", "机器人", "新能源", "锂电", "电池", "光伏", "航天"]),
        ("黄金/大宗", ["黄金", "金价", "贵金属", "原油", "铜", "煤炭", "有色"]),
    ]
    pos_kw = ["利好", "降准", "降息", "增持", "回购", "大涨", "新高", "突破", "超预期", "支持", "加码", "增长"]
    neg_kw = ["利空", "关税", "制裁", "跌停", "大跌", "下滑", "立案", "违约", "减持", "冲突", "击中", "加息", "警告", "问询函"]

    for item in raw_items:
        sig = item["内容"][:36]
        if sig in seen:
            continue
        seen.add(sig)
        txt = item["内容"]
        matched_topics = [tp for tp, kws in topic_rules if any(k in txt for k in kws)]
        topic = " / ".join(matched_topics[:2]) if matched_topics else "市场动态"
        p_hit = sum(1 for k in pos_kw if k in txt)
        n_hit = sum(1 for k in neg_kw if k in txt)
        tone = "偏利好" if p_hit > n_hit else ("偏警惕" if n_hit > p_hit else "中性")
        priority = 2 if ("货币/政策" in topic or "重点" in item["来源"]) else (1 if matched_topics else 0)
        tagged.append(
            {
                "时间": item["时间"],
                "分类": topic,
                "倾向": tone,
                "来源": item["来源"],
                "内容": txt[:180] + ("..." if len(txt) > 180 else ""),
                "priority": priority,
            }
        )

    tagged.sort(key=lambda x: (x["priority"], x["时间"]), reverse=True)
    result = tagged[:40]
    if result:
        save_kv(cache_key, result)
        return result
    old, _ = load_kv(cache_key)
    return old or []


def fetch_stock_micro_chips(symbol: str, force: bool = False) -> dict[str, Any]:
    """Official Shareholder Count (筹码集中度) + 15-Minute Intraday Microstructure Flow
    (Late-session 14:30~15:00 stealth buying vs Morning 9:30~10:15 distribution) + Recent LHB Seat Check.
    """
    code, prefixed = normalize_a_symbol(symbol, "stock")
    cache_key = f"stock_micro_chips_v45_{code}"
    if not force:
        data, updated = load_kv(cache_key)
        if data and _is_timestamp_today(updated):
            return data

    out: dict[str, Any] = {
        "symbol": code,
        "holder_latest": None,
        "holder_chg_pct": None,
        "holder_2p_chg_pct": None,
        "holder_avg_mv_wan": None,
        "holder_date": "-",
        "chip_label": "暂无股东户数公告",
        "late_session_flow_pct": None,
        "morning_flow_pct": None,
        "intraday_micro_label": "暂无15分钟微观流数据",
        "lhb_note": "近10日未上龙虎榜",
    }

    # 1. Official Shareholder Count (筹码干净/集中度的硬核官方公告数据!)
    try:
        gd = ak.stock_zh_a_gdhs_detail_em(symbol=code)
        if gd is not None and not gd.empty and "股东户数-本次" in gd.columns:
            gd = gd.sort_values("股东户数统计截止日").copy()
            last = gd.iloc[-1]
            h_now = pd.to_numeric(last.get("股东户数-本次"), errors="coerce")
            h_chg = pd.to_numeric(last.get("股东户数-增减比例"), errors="coerce")
            avg_mv = pd.to_numeric(last.get("户均持股市值"), errors="coerce")
            out["holder_date"] = str(last.get("股东户数统计截止日", "-"))[:10]
            if pd.notna(h_now):
                out["holder_latest"] = int(h_now)
            if pd.notna(h_chg):
                out["holder_chg_pct"] = round(float(h_chg), 2)
            if pd.notna(avg_mv):
                out["holder_avg_mv_wan"] = round(float(avg_mv) / 10000.0, 1)
            if len(gd) >= 3:
                h_2ago = pd.to_numeric(gd.iloc[-3].get("股东户数-本次"), errors="coerce")
                if pd.notna(h_now) and pd.notna(h_2ago) and h_2ago > 0:
                    out["holder_2p_chg_pct"] = round(float((h_now / h_2ago - 1.0) * 100.0), 2)

            c1 = out["holder_chg_pct"] or 0.0
            c2 = out["holder_2p_chg_pct"] if out["holder_2p_chg_pct"] is not None else c1
            if c1 <= -5.0 or c2 <= -10.0:
                out["chip_label"] = f"🟢 筹码明显集中（最新户数 {c1:+.1f}%，近2期 {c2:+.1f}%，散户减少、主力吸筹）"
            elif c1 >= 8.0 or c2 >= 15.0:
                out["chip_label"] = f"🔴 筹码趋于分散（最新户数 {c1:+.1f}%，近2期 {c2:+.1f}%，散户蜂拥接盘警惕）"
            else:
                out["chip_label"] = f"⚪ 筹码变动平稳（最新户数 {c1:+.1f}%，户均持股 {out['holder_avg_mv_wan'] or '-'} 万）"
    except Exception:
        pass

    # 2. 15-Minute Intraday Microstructure (Last 5 trading days = ~80 bars -> Tail 14:30-15:00 vs Morning 9:30-10:15)
    try:
        m15 = ak.stock_zh_a_hist_min_sina(symbol=prefixed, period="15", adjust="qfq")
        if m15 is not None and len(m15) >= 32:
            sub = m15.tail(80).copy()
            for col in ("open", "high", "low", "close", "volume", "amount"):
                if col in sub.columns:
                    sub[col] = pd.to_numeric(sub[col], errors="coerce")
            sub["amt"] = sub["amount"].fillna(sub["close"] * sub["volume"]).fillna(0.0)
            span = (sub["high"] - sub["low"]).replace(0, np.nan)
            clv = ((sub["close"] - sub["low"]) / span).fillna(0.5)
            sub["bar_flow"] = (clv * 2.0 - 1.0) * sub["amt"]
            sub["hhmm"] = sub["day"].astype(str).str.slice(11, 16)

            late = sub[sub["hhmm"].isin(["14:45", "15:00"])]
            morn = sub[sub["hhmm"].isin(["09:45", "10:00", "10:15"])]
            if not late.empty and late["amt"].sum() > 0:
                late_pct = float(late["bar_flow"].sum() / late["amt"].sum() * 100.0)
                out["late_session_flow_pct"] = round(late_pct, 1)
            if not morn.empty and morn["amt"].sum() > 0:
                morn_pct = float(morn["bar_flow"].sum() / morn["amt"].sum() * 100.0)
                out["morning_flow_pct"] = round(morn_pct, 1)

            lp = out["late_session_flow_pct"]
            mp = out["morning_flow_pct"]
            if lp is not None and lp >= 12.0:
                out["intraday_micro_label"] = f"🎯 尾盘暗盘偷袭吸筹（近5日14:30后净买压 {lp:+.1f}%，主力尾盘抢筹特征）"
            elif lp is not None and lp <= -12.0:
                out["intraday_micro_label"] = f"🔴 尾盘暗中出货压盘（近5日14:30后净压 {lp:+.1f}%，主力借尾盘派发）"
            elif mp is not None and mp <= -15.0 and (lp or 0) > 0:
                out["intraday_micro_label"] = f"🔵 早盘洗盘/尾盘承接（早盘 {mp:+.1f}% → 尾盘 {lp:+.1f}%，典型震仓手法）"
            else:
                out["intraday_micro_label"] = f"⚪ 分时盘口平稳（早盘 {mp or 0:+.1f}% / 尾盘 {lp or 0:+.1f}%）"
    except Exception:
        pass

    # 3. Cached Recent 10-Day LHB Check (Institutional Seat)
    try:
        lhb_cache, lhb_upd = load_kv("lhb_recent_10d_v45")
        if not lhb_cache or not _is_timestamp_today(lhb_upd):
            s_d = (datetime.now() - timedelta(days=14)).strftime("%Y%m%d")
            e_d = datetime.now().strftime("%Y%m%d")
            ldf = ak.stock_lhb_detail_em(start_date=s_d, end_date=e_d)
            lhb_cache = {}
            if ldf is not None and not ldf.empty and "代码" in ldf.columns:
                for r in ldf.itertuples(index=False):
                    c_str = str(getattr(r, "代码", "")).zfill(6)
                    lhb_cache[c_str] = f"{str(getattr(r, '上榜日', ''))[:10]}：{getattr(r, '解读', '')}（净买额 {round(float(getattr(r, '龙虎榜净买额', 0) or 0)/1e4, 0):.0f}万）"
            save_kv("lhb_recent_10d_v45", lhb_cache)
        if code in lhb_cache:
            out["lhb_note"] = f"🏛️ 近期上龙虎榜：{lhb_cache[code]}"
    except Exception:
        pass

    save_kv(cache_key, out)
    return out


def fetch_stock_fundamental(symbol: str, force: bool = False) -> dict[str, Any]:
    code, _ = normalize_a_symbol(symbol, "stock")
    cache_key = f"fund_stock_v2_{code}"
    if not force:
        data, updated = load_kv(cache_key)
        if data and _is_timestamp_recent(updated, days=7):
            return data

    info: dict[str, Any] = {"symbol": code}
    for indicator, key in [("市盈率(TTM)", "pe_ttm"), ("市净率", "pb")]:
        try:
            df = ak.stock_zh_valuation_baidu(symbol=code, indicator=indicator, period="近五年")
            if df is not None and not df.empty and "value" in df.columns:
                vals = pd.to_numeric(df["value"], errors="coerce").dropna()
                if not vals.empty:
                    latest_v = float(vals.iloc[-1])
                    info[key] = round(latest_v, 2)
                    info[f"{key}_5y_pct"] = round(float((vals <= latest_v).mean() * 100), 1)
                    vals_1y = vals.tail(250)
                    info[f"{key}_1y_pct"] = round(float((vals_1y <= latest_v).mean() * 100), 1)
                    info[f"{key}_5y_median"] = round(float(vals.median()), 2)
        except Exception:
            pass

    try:
        start_y = str(datetime.now().year - 4)
        fin = ak.stock_financial_analysis_indicator(symbol=code, start_year=start_y)
        if fin is not None and not fin.empty:
            fin = fin.sort_values("日期").copy()
            last = fin.iloc[-1]
            info["report_date"] = str(last.get("日期", ""))

            roe_col = "加权净资产收益率(%)" if "加权净资产收益率(%)" in fin.columns else "净资产收益率(%)"
            if roe_col in fin.columns:
                fin["roe_num"] = pd.to_numeric(fin[roe_col], errors="coerce")
                annual = fin[fin["日期"].astype(str).str.endswith("12-31")]["roe_num"].dropna()
                if len(annual) >= 2:
                    info["roe_3y_avg"] = round(float(annual.tail(3).mean()), 2)
                    info["roe_3y_min"] = round(float(annual.tail(3).min()), 2)
                latest_roe = pd.to_numeric(last.get(roe_col), errors="coerce")
                if pd.notna(latest_roe):
                    info["roe"] = round(float(latest_roe), 2)
                    rdate = str(last.get("日期", ""))
                    if rdate.endswith("09-30"):
                        info["roe_est_annual"] = round(float(latest_roe) * 4 / 3, 2)
                    elif rdate.endswith("06-30"):
                        info["roe_est_annual"] = round(float(latest_roe) * 2, 2)
                    elif rdate.endswith("03-31"):
                        info["roe_est_annual"] = round(float(latest_roe) * 4, 2)
                    else:
                        info["roe_est_annual"] = round(float(latest_roe), 2)

            for col_name, out_key in [
                ("主营业务收入增长率(%)", "revenue_yoy"),
                ("净利润增长率(%)", "profit_yoy"),
                ("经营现金净流量与净利润的比率(%)", "ocf_to_np"),
                ("资产负债率(%)", "debt_ratio"),
            ]:
                if col_name in fin.columns:
                    v = pd.to_numeric(last.get(col_name), errors="coerce")
                    if pd.notna(v):
                        val_f = float(v)
                        if out_key == "ocf_to_np" and abs(val_f) <= 15.0:
                            val_f *= 100.0
                        info[out_key] = round(val_f, 2)
    except Exception:
        pass

    if len(info) > 1:
        save_kv(cache_key, info)
    return info


def get_stock_name_map(force: bool = False) -> dict[str, str]:
    cache_key = "a_share_code_name_map"
    if not force:
        data, updated = load_kv(cache_key)
        if data and _is_timestamp_recent(updated, days=15):
            return data
    try:
        df = ak.stock_info_a_code_name()
        if df is not None and not df.empty:
            mapping = dict(zip(df["code"].astype(str), df["name"].astype(str)))
            save_kv(cache_key, mapping)
            return mapping
    except Exception:
        pass
    data, _ = load_kv(cache_key)
    return data or {}


def lookup_asset_name(symbol: str, asset_type: str) -> str:
    clean, _ = normalize_a_symbol(symbol, asset_type)
    for m in CORE_SECTOR_ETFS:
        if m["symbol"] == clean:
            return m["etf_name"] if asset_type == "etf" else m["name"]
    etf_common = {
        "510300": "沪深300ETF",
        "510050": "上证50ETF",
        "510500": "中证500ETF",
        "512100": "中证1000ETF",
        "159915": "创业板ETF",
        "588000": "科创50ETF",
        "513100": "纳指ETF",
        "513500": "标普500ETF",
        "513180": "恒生科技ETF",
    }
    if clean in etf_common:
        return etf_common[clean]
    if asset_type == "stock":
        cmap = get_stock_name_map(force=False)
        if clean in cmap:
            return cmap[clean]
    return clean


def fetch_bruce_three_layer_data(force: bool = False) -> dict[str, Any]:
    """Fetch official exchange / China Money Net data for Bruce's 3-Layer Capital Tracking System:
    - Environment Layer: DR007 (FDR007), China 10Y trend
    - Structure Layer: Total Market Cap / GDP (Buffett), IF0 futures basis vs HS300, Wide-base ETF share rate
    - Volatility Layer: SSE Option Volume PCR (flow) & Open-Interest PCR (stock) trend (strictly separated!)
    """
    cache_key = "bruce_three_layer_v4"
    if not force:
        data, updated = load_kv(cache_key)
        if data and _is_timestamp_today(updated):
            return data

    today = datetime.now().date()
    payload: dict[str, Any] = {
        "dr007_history": [],
        "buffett_history": [],
        "if_basis_history": [],
        "option_pcr_history": [],
        "wide_etf_shares": [],
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    # Fetch all 5 Bruce 3-layer components concurrently with strict timeouts so overseas cloud never hangs!
    recent_weekdays = [
        today - timedelta(days=back)
        for back in range(0, 12)
        if (today - timedelta(days=back)).weekday() < 5
    ][:8]

    def _task_dr007() -> list[dict[str, Any]]:
        start_r = (today - timedelta(days=340)).strftime("%Y%m%d")
        end_r = today.strftime("%Y%m%d")
        dr = ak.interest_rate_repo_hist_cm(start_date=start_r, end_date=end_r)
        if dr is None or dr.empty or "FDR007" not in dr.columns:
            return []
        dr = dr[["date", "FDR007"]].copy()
        dr["date"] = pd.to_datetime(dr["date"], errors="coerce")
        dr["dr007"] = pd.to_numeric(dr["FDR007"], errors="coerce")
        dr = dr.dropna().sort_values("date")
        return [
            {"date": r.date.strftime("%Y-%m-%d"), "dr007": round(float(r.dr007), 3)}
            for r in dr.tail(260).itertuples(index=False)
        ]

    def _task_buffett() -> list[dict[str, Any]]:
        bf = ak.stock_buffett_index_lg()
        if bf is None or bf.empty or "总市值" not in bf.columns or "GDP" not in bf.columns:
            return []
        bf = bf.copy()
        bf["date"] = pd.to_datetime(bf["日期"], errors="coerce")
        bf["mv"] = pd.to_numeric(bf["总市值"], errors="coerce")
        bf["gdp"] = pd.to_numeric(bf["GDP"], errors="coerce")
        bf = bf.dropna(subset=["date", "mv", "gdp"])
        bf = bf[bf["gdp"] > 0].sort_values("date")
        bf["ratio_pct"] = (bf["mv"] / bf["gdp"]) * 100.0
        return [
            {
                "date": r.date.strftime("%Y-%m-%d"),
                "ratio_pct": round(float(r.ratio_pct), 2),
                "mv": round(float(r.mv), 1),
                "gdp": round(float(r.gdp), 1),
            }
            for r in bf.tail(2500).itertuples(index=False)
        ]

    def _task_if_basis() -> list[dict[str, Any]]:
        if_df = _std_kline(ak.futures_zh_daily_sina(symbol="IF0"))
        hs_df = fetch_index_kline("sh000300", force=False)
        if if_df.empty or hs_df.empty:
            return []
        m = pd.merge(
            if_df[["date", "close"]].rename(columns={"close": "if_close"}),
            hs_df[["date", "close"]].rename(columns={"close": "spot_close"}),
            on="date",
            how="inner",
        ).sort_values("date")
        m["basis_pts"] = m["if_close"] - m["spot_close"]
        m["basis_pct"] = (m["basis_pts"] / m["spot_close"]) * 100.0
        m["ann_basis_pct"] = m["basis_pct"] * 12.0
        return [
            {
                "date": r.date.strftime("%Y-%m-%d"),
                "if_close": round(float(r.if_close), 2),
                "spot_close": round(float(r.spot_close), 2),
                "basis_pts": round(float(r.basis_pts), 2),
                "basis_pct": round(float(r.basis_pct), 2),
                "ann_basis_pct": round(float(r.ann_basis_pct), 2),
            }
            for r in m.tail(250).itertuples(index=False)
        ]

    def _task_pcr() -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        def _one_pcr(d_try):
            odf = ak.option_daily_stats_sse(date=d_try.strftime("%Y%m%d"))
            if odf is None or odf.empty:
                return None
            call_vol = pd.to_numeric(odf["认购成交量"], errors="coerce").sum()
            put_vol = pd.to_numeric(odf["认沽成交量"], errors="coerce").sum()
            call_oi = pd.to_numeric(odf["未平仓认购合约数"], errors="coerce").sum()
            put_oi = pd.to_numeric(odf["未平仓认沽合约数"], errors="coerce").sum()
            if call_vol > 0 and call_oi > 0:
                return {
                    "date": d_try.strftime("%Y-%m-%d"),
                    "vol_pcr": round(float(put_vol / call_vol * 100.0), 2),
                    "oi_pcr": round(float(put_oi / call_oi * 100.0), 2),
                    "total_vol": int(call_vol + put_vol),
                }
            return None

        ex_p = ThreadPoolExecutor(max_workers=4)
        futs = [ex_p.submit(_one_pcr, d) for d in recent_weekdays]
        try:
            for f in as_completed(futs, timeout=12.0):
                try:
                    r = f.result(timeout=1.0)
                    if r:
                        rows.append(r)
                except Exception:
                    pass
        except Exception:
            pass
        finally:
            ex_p.shutdown(wait=False, cancel_futures=True)
        return sorted(rows, key=lambda x: x["date"])

    def _task_wide_etf() -> list[dict[str, Any]]:
        core_wide_codes = {"510300", "510050", "510500", "512100", "588000", "510330", "510310", "512050"}
        rows: list[dict[str, Any]] = []
        def _one_etf(d_try):
            sdf = ak.fund_etf_scale_sse(date=d_try.strftime("%Y%m%d"))
            if sdf is None or sdf.empty or "基金代码" not in sdf.columns:
                return None
            sub = sdf[sdf["基金代码"].astype(str).isin(core_wide_codes)]
            tot_sh = pd.to_numeric(sub["基金份额"], errors="coerce").sum() / 1e8
            if tot_sh > 0:
                return {"date": d_try.strftime("%Y-%m-%d"), "shares_yi": round(float(tot_sh), 2)}
            return None

        ex_e = ThreadPoolExecutor(max_workers=4)
        futs = [ex_e.submit(_one_etf, d) for d in recent_weekdays]
        try:
            for f in as_completed(futs, timeout=12.0):
                try:
                    r = f.result(timeout=1.0)
                    if r:
                        rows.append(r)
                except Exception:
                    pass
        except Exception:
            pass
        finally:
            ex_e.shutdown(wait=False, cancel_futures=True)
        return sorted(rows, key=lambda x: x["date"])

    bruce_tasks = {
        "dr007_history": _task_dr007,
        "buffett_history": _task_buffett,
        "if_basis_history": _task_if_basis,
        "option_pcr_history": _task_pcr,
        "wide_etf_shares": _task_wide_etf,
    }
    ex_b = ThreadPoolExecutor(max_workers=5)
    fmap_b = {ex_b.submit(fn): k for k, fn in bruce_tasks.items()}
    try:
        for fut in as_completed(fmap_b, timeout=16.0):
            k = fmap_b[fut]
            try:
                res = fut.result(timeout=1.0)
                if res:
                    payload[k] = res
            except Exception:
                pass
    except Exception:
        pass
    finally:
        ex_b.shutdown(wait=False, cancel_futures=True)

    if payload["dr007_history"] or payload["if_basis_history"] or payload["option_pcr_history"]:
        save_kv(cache_key, payload)
        return payload
    old, _ = load_kv(cache_key)
    return old or payload


def sync_all_core_data(
    force: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
    fast_mode: bool = False,
) -> dict[str, Any]:
    """Parallel + timeout-protected sync (works fast on both local PC and overseas Streamlit Cloud/mobile)."""
    summary = {"indices": 0, "sectors": 0, "errors": []}
    target_etfs = CORE_SECTOR_ETFS[:12] if fast_mode else CORE_SECTOR_ETFS
    total_steps = len(BROAD_INDICES) + 7 + len(target_etfs)
    step = 0

    def _tick(msg: str) -> None:
        nonlocal step
        step += 1
        if progress_cb:
            progress_cb(min(1.0, step / total_steps), msg)

    # Stage 1: 6 Broad Indices in parallel
    ex_idx = ThreadPoolExecutor(max_workers=6)
    fmap_idx = {ex_idx.submit(fetch_index_kline, sym, force): (sym, meta) for sym, meta in BROAD_INDICES.items()}
    try:
        for fut in as_completed(fmap_idx, timeout=18.0):
            sym, meta = fmap_idx[fut]
            try:
                df = fut.result(timeout=1.0)
                if df is not None and not df.empty:
                    summary["indices"] += 1
            except Exception as e:
                summary["errors"].append(f"{meta['name']}: {e}")
            _tick(f"已同步大盘指数：{meta['name']}")
    except Exception:
        summary["errors"].append("部分大盘指数超时已跳过")
    finally:
        ex_idx.shutdown(wait=False, cancel_futures=True)

    # Stage 2: Valuations + Breadth + Bruce 3-Layer + THS Flow + External Macro + Calendar + News in parallel
    def _sync_valuations():
        ex_v = ThreadPoolExecutor(max_workers=6)
        futs_v = [ex_v.submit(fetch_market_valuation, s, force) for s in BROAD_INDICES]
        try:
            for fv in as_completed(futs_v, timeout=18.0):
                try:
                    fv.result(timeout=1.0)
                except Exception:
                    pass
        except Exception:
            pass
        finally:
            ex_v.shutdown(wait=False, cancel_futures=True)

    macro_jobs = [
        ("六大指数估值与国债收益率(ERP)", _sync_valuations),
        ("市场宽度、两融与涨跌停", lambda: fetch_market_sentiment_breadth(force=force)),
        ("布鲁斯三层资金(DR007/IF基差/PCR/ETF份额)", lambda: fetch_bruce_three_layer_data(force=force)),
        ("同花顺 1/5/10/20日真实行业主力资金", lambda: fetch_ths_industry_flow_multi(force=force)),
        ("外围市场(美股/港股/汇率/美债/黄金原油)", lambda: fetch_external_macro(force=force)),
        ("全球重磅事件日历(美联储/CPI/地缘)", lambda: fetch_macro_event_radar(force=force)),
        ("财联社/新浪政策与财经快讯", lambda: fetch_policy_news(force=force)),
    ]
    ex_m = ThreadPoolExecutor(max_workers=6)
    fmap_m = {ex_m.submit(fn): label for label, fn in macro_jobs}
    try:
        for fut in as_completed(fmap_m, timeout=24.0):
            label = fmap_m[fut]
            try:
                fut.result(timeout=1.0)
            except Exception as e:
                summary["errors"].append(f"{label}: {e}")
            _tick(f"已完成：{label}")
    except Exception:
        summary["errors"].append("部分海外延迟较高的数据源已自动跳过（不影响核心行情）")
    finally:
        ex_m.shutdown(wait=False, cancel_futures=True)

    # Save checkpoint immediately so mobile disconnects during ETF phase never lose core sync!
    save_kv(
        "last_full_sync",
        {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "summary": summary},
    )

    # Stage 3: Sector ETFs in parallel (10 workers -> ~3-5s instead of 40s!)
    ex_etf = ThreadPoolExecutor(max_workers=10)
    fmap_etf = {ex_etf.submit(fetch_etf_kline, meta["symbol"], force): meta for meta in target_etfs}
    try:
        for fut in as_completed(fmap_etf, timeout=22.0):
            meta = fmap_etf[fut]
            try:
                df = fut.result(timeout=1.0)
                if df is not None and not df.empty:
                    summary["sectors"] += 1
            except Exception as e:
                summary["errors"].append(f"{meta['name']}: {e}")
            _tick(f"已同步行业ETF：{meta['name']}({meta['symbol']})")
    except Exception:
        summary["errors"].append("部分行业ETF超时已跳过")
    finally:
        ex_etf.shutdown(wait=False, cancel_futures=True)

    save_kv(
        "last_full_sync",
        {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "summary": summary},
    )
    return summary


def fetch_full_market_funnel_candidates(
    max_stocks: int = 120,
    force: bool = False,
) -> dict[str, Any]:
    """Stage-1 Official + Institutional Research Bulk Funnel across ALL ~5,500 A-shares (~4s parallel!).
    Combines:
      1. Official Shareholder Count (全市场 5,500+ 股最新股东户数变化 -> 抓筹码骤降/主力吸筹)
      2. Broker Earnings Consensus (全市场 2,700+ 股券商研报盈利预测 -> Forward PE & 2027 EPS增速 & 买入评级)
      3. Institutional Research Visits (近45天机构密集调研家数 -> 抓缩量市活跃弹性股)
      4. Sina Latest Broker Ratings & Sub-Industry Map (5,900+ 研报评级 + 细分行业 + 目标价)
      5. Official CSIndex CSI500 (中证500中盘) + CSI1000 (中证1000小盘) constituents
    """
    cache_key = "market_funnel_pool_v46"
    if not force:
        cached, updated = load_kv(cache_key)
        if isinstance(cached, dict) and cached.get("candidates") and _is_timestamp_today(updated):
            return cached

    d_jg = (datetime.now() - timedelta(days=45)).strftime("%Y%m%d")
    tasks = {
        "gdhs": lambda: ak.stock_zh_a_gdhs(symbol="最新"),
        "pf": lambda: ak.stock_profit_forecast_em(),
        "jgdy": lambda: ak.stock_jgdy_tj_em(date=d_jg),
        "sina_res": lambda: ak.stock_institute_recommend(symbol="最新投资评级"),
        "csi500": lambda: ak.index_stock_cons_csindex(symbol="000905"),
        "csi1000": lambda: ak.index_stock_cons_csindex(symbol="000852"),
    }
    raw: dict[str, pd.DataFrame] = {}
    ex = ThreadPoolExecutor(max_workers=6)
    fmap = {ex.submit(fn): k for k, fn in tasks.items()}
    try:
        for fut in as_completed(fmap, timeout=16.0):
            k = fmap[fut]
            try:
                df = fut.result(timeout=1.0)
                if isinstance(df, pd.DataFrame) and not df.empty:
                    raw[k] = df
            except Exception:
                pass
    except Exception:
        pass
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    # Index sets for CSI500 / CSI1000 elasticity tagging
    csi500_set: set[str] = set()
    csi1000_set: set[str] = set()
    if "csi500" in raw and "成分券代码" in raw["csi500"].columns:
        csi500_set = set(raw["csi500"]["成分券代码"].astype(str).str.zfill(6))
    if "csi1000" in raw and "成分券代码" in raw["csi1000"].columns:
        csi1000_set = set(raw["csi1000"]["成分券代码"].astype(str).str.zfill(6))

    # Build unified per-stock institutional profile dict keyed by 6-digit code
    book: dict[str, dict[str, Any]] = {}

    def _ensure(code: str, name: str = "") -> dict[str, Any] | None:
        c = str(code).strip().zfill(6)
        if not c.isdigit() or len(c) != 6 or c.startswith(("8", "4", "9", "2")):
            return None
        nm = str(name or "").strip()
        if any(bad in nm.upper() for bad in ("ST", "退")):
            return None
        rec = book.get(c)
        if rec is None:
            rec = {
                "symbol": c,
                "name": nm,
                "sector": "",
                "price": None,
                "mkt_cap_yi": None,
                "holder_chg_pct": None,
                "holder_interval_ret": None,
                "research_count": 0,
                "buy_ratings": 0,
                "overweight_ratings": 0,
                "eps_2026": None,
                "eps_2027": None,
                "eps_growth_pct": None,
                "forward_pe": None,
                "jgdy_count": 0,
                "target_price": None,
                "in_csi500": c in csi500_set,
                "in_csi1000": c in csi1000_set,
                "funnel_tags": [],
            }
            book[c] = rec
        elif nm and not rec["name"]:
            rec["name"] = nm
        return rec

    # 1. Official Shareholder Count (5,500+ stocks)
    gd_df = raw.get("gdhs")
    if gd_df is not None and not gd_df.empty and "代码" in gd_df.columns:
        for r in gd_df.itertuples(index=False):
            rec = _ensure(getattr(r, "代码", ""), getattr(r, "名称", ""))
            if rec is None:
                continue
            p = pd.to_numeric(getattr(r, "最新价", None), errors="coerce")
            mv = pd.to_numeric(getattr(r, "总市值", None), errors="coerce")
            hc = pd.to_numeric(getattr(r, "_7", None), errors="coerce")  # fallback below
            # Robust column read via dict-free fast access:
            if pd.notna(p) and p > 0:
                rec["price"] = float(p)
            if pd.notna(mv) and mv > 0:
                rec["mkt_cap_yi"] = round(float(mv) / 1e8, 1)
        if "股东户数-增减比例" in gd_df.columns:
            codes_col = gd_df["代码"].astype(str).str.zfill(6)
            hc_col = pd.to_numeric(gd_df["股东户数-增减比例"], errors="coerce")
            ret_col = pd.to_numeric(gd_df.get("区间涨跌幅"), errors="coerce") if "区间涨跌幅" in gd_df.columns else pd.Series([np.nan] * len(gd_df))
            for c, hc, ir in zip(codes_col, hc_col, ret_col):
                rec = book.get(c)
                if rec is not None:
                    if pd.notna(hc):
                        rec["holder_chg_pct"] = round(float(hc), 2)
                    if pd.notna(ir):
                        rec["holder_interval_ret"] = round(float(ir), 2)

    # 2. Broker Earnings Consensus (2,765 stocks)
    pf_df = raw.get("pf")
    if pf_df is not None and not pf_df.empty and "代码" in pf_df.columns:
        eps_cols = [c for c in pf_df.columns if "预测每股收益" in str(c)]
        eps_cols_sorted = sorted(eps_cols)
        c_curr_eps = eps_cols_sorted[-3] if len(eps_cols_sorted) >= 3 else (eps_cols_sorted[0] if eps_cols_sorted else None)
        c_next_eps = eps_cols_sorted[-2] if len(eps_cols_sorted) >= 2 else None
        # Prefer 2026 & 2027 explicitly when present
        for ec in eps_cols_sorted:
            if "2026" in str(ec):
                c_curr_eps = ec
            if "2027" in str(ec):
                c_next_eps = ec
        buy_col = next((c for c in pf_df.columns if "买入" in str(c)), None)
        ow_col = next((c for c in pf_df.columns if "增持" in str(c)), None)

        for row in pf_df.to_dict(orient="records"):
            rec = _ensure(row.get("代码", ""), row.get("名称", ""))
            if rec is None:
                continue
            rc = pd.to_numeric(row.get("研报数"), errors="coerce")
            bc = pd.to_numeric(row.get(buy_col), errors="coerce") if buy_col else np.nan
            oc = pd.to_numeric(row.get(ow_col), errors="coerce") if ow_col else np.nan
            e0 = pd.to_numeric(row.get(c_curr_eps), errors="coerce") if c_curr_eps else np.nan
            e1 = pd.to_numeric(row.get(c_next_eps), errors="coerce") if c_next_eps else np.nan
            if pd.notna(rc):
                rec["research_count"] = int(rc)
            if pd.notna(bc):
                rec["buy_ratings"] = int(bc)
            if pd.notna(oc):
                rec["overweight_ratings"] = int(oc)
            if pd.notna(e0) and e0 > 0:
                rec["eps_2026"] = round(float(e0), 3)
                if rec["price"] and rec["price"] > 0:
                    rec["forward_pe"] = round(rec["price"] / float(e0), 1)
            if pd.notna(e1) and e1 > 0:
                rec["eps_2027"] = round(float(e1), 3)
                if pd.notna(e0) and e0 > 0.05:
                    g = (float(e1) / float(e0) - 1.0) * 100.0
                    if -60.0 <= g <= 300.0:
                        rec["eps_growth_pct"] = round(g, 1)

    # 3. Institutional Research Visits (last 45 days)
    jg_df = raw.get("jgdy")
    if jg_df is not None and not jg_df.empty and "代码" in jg_df.columns and "接待机构数量" in jg_df.columns:
        jg_work = jg_df[["代码", "名称", "接待机构数量"]].copy()
        jg_work["代码"] = jg_work["代码"].astype(str).str.zfill(6)
        jg_work["cnt"] = pd.to_numeric(jg_work["接待机构数量"], errors="coerce").fillna(0)
        agg = jg_work.groupby("代码", as_index=False).agg({"名称": "first", "cnt": "sum"})
        for r in agg.itertuples(index=False):
            rec = _ensure(r.代码, r.名称)
            if rec is not None:
                rec["jgdy_count"] = int(r.cnt)

    # 4. Sina Latest Broker Ratings + Sub-Industry Mapping (5,941 records)
    sr_df = raw.get("sina_res")
    if sr_df is not None and not sr_df.empty and "股票代码" in sr_df.columns:
        sr_dedup = sr_df.drop_duplicates(subset=["股票代码"], keep="first")
        for row in sr_dedup.to_dict(orient="records"):
            rec = _ensure(row.get("股票代码", ""), row.get("股票名称", ""))
            if rec is None:
                continue
            ind_nm = str(row.get("行业", "") or "").strip()
            if ind_nm and ind_nm != "nan":
                rec["sector"] = ind_nm
            tp = pd.to_numeric(row.get("目标价"), errors="coerce")
            if pd.notna(tp) and tp > 0:
                rec["target_price"] = round(float(tp), 2)
            rating = str(row.get("最新评级", "") or "")
            if rec["research_count"] == 0 and any(k in rating for k in ("买入", "增持", "强推", "推荐")):
                rec["research_count"] = 1
                rec["buy_ratings"] = 1

    # 5. CSI500 / CSI1000 fallback ensure (in case Eastmoney bulk endpoints timeout on overseas cloud)
    for key_idx, label in (("csi500", "中证500弹性"), ("csi1000", "中证1000弹性")):
        idf = raw.get(key_idx)
        if idf is not None and not idf.empty and "成分券代码" in idf.columns:
            for r in idf.itertuples(index=False):
                rec = _ensure(getattr(r, "成分券代码", ""), getattr(r, "成分券名称", ""))
                if rec is not None and not rec["sector"]:
                    rec["sector"] = label

    # Clean invalid names & build 4 high-elasticity institutional tracks
    valid_recs = [
        r for r in book.values()
        if r["name"] and not any(bad in r["name"].upper() for bad in ("ST", "退"))
        and (r["mkt_cap_yi"] is None or r["mkt_cap_yi"] >= 45.0)
    ]

    # Track A: Official Shareholder Count Sharply Shrinking (筹码集中主力吸筹, 45亿~1500亿弹性池)
    track_chip = sorted(
        [
            r for r in valid_recs
            if r["holder_chg_pct"] is not None
            and r["holder_chg_pct"] <= -4.5
            and (r["mkt_cap_yi"] is None or 45.0 <= r["mkt_cap_yi"] <= 1500.0)
            and (r["research_count"] >= 2 or r["in_csi500"] or r["in_csi1000"])
        ],
        key=lambda x: x["holder_chg_pct"],
    )[:36]
    for r in track_chip:
        r["funnel_tags"].append("筹码骤降")

    # Track B: Dense Institutional Research Visits (缩量市机构扎堆调研弹性股)
    track_jgdy = sorted(
        [
            r for r in valid_recs
            if r["jgdy_count"] >= 15
            and (r["mkt_cap_yi"] is None or 45.0 <= r["mkt_cap_yi"] <= 1500.0)
            and (r["research_count"] >= 1 or r["in_csi500"] or r["in_csi1000"])
        ],
        key=lambda x: x["jgdy_count"],
        reverse=True,
    )[:36]
    for r in track_jgdy:
        r["funnel_tags"].append("机构密调")

    # Track C: Broker Consensus High Growth + Reasonable Forward PE (中证500/1000 & 研报高成长弹性)
    track_growth = sorted(
        [
            r for r in valid_recs
            if r["research_count"] >= 4
            and (r["buy_ratings"] + r["overweight_ratings"]) >= max(3, int(r["research_count"] * 0.7))
            and r["eps_growth_pct"] is not None
            and r["eps_growth_pct"] >= 15.0
            and (r["forward_pe"] is None or 6.0 <= r["forward_pe"] <= 50.0)
            and (r["mkt_cap_yi"] is None or 50.0 <= r["mkt_cap_yi"] <= 1500.0)
        ],
        key=lambda x: (x["in_csi500"] or x["in_csi1000"], x["research_count"] * 1.5 + (x["eps_growth_pct"] or 0) * 0.4),
        reverse=True,
    )[:36]
    for r in track_growth:
        r["funnel_tags"].append("研报高增")

    # Track D: Sina Recent Broker Upgrade + CSI500/1000 Active Mid-Small Caps (resilient fallback)
    track_mid = sorted(
        [
            r for r in valid_recs
            if (r["in_csi500"] or r["in_csi1000"]) and r["research_count"] >= 1
        ],
        key=lambda x: (x["research_count"] + (10 if x["jgdy_count"] >= 10 else 0) + (8 if (x["holder_chg_pct"] or 0) <= -3 else 0)),
        reverse=True,
    )[:36]
    for r in track_mid:
        if "中盘弹性" not in r["funnel_tags"]:
            r["funnel_tags"].append("中盘弹性")

    # Merge & deduplicate while preserving highest multi-track overlap first
    merged_map: dict[str, dict[str, Any]] = {}
    for bucket in (track_chip, track_jgdy, track_growth, track_mid):
        for r in bucket:
            merged_map[r["symbol"]] = r

    candidates = sorted(
        merged_map.values(),
        key=lambda x: (
            len(x["funnel_tags"]),
            (1 if (x["holder_chg_pct"] or 0) <= -5 else 0) + (1 if x["jgdy_count"] >= 20 else 0),
            x["research_count"],
        ),
        reverse=True,
    )[:max_stocks]

    for c in candidates:
        if not c["sector"]:
            c["sector"] = "中证500成长" if c["in_csi500"] else ("中证1000弹性" if c["in_csi1000"] else "A股活跃精选")

    result = {
        "candidates": candidates,
        "stats": {
            "total_market_scanned": len(book),
            "gdhs_n": len(gd_df) if gd_df is not None else 0,
            "pf_n": len(pf_df) if pf_df is not None else 0,
            "jgdy_n": len(jg_df) if jg_df is not None else 0,
            "sina_n": len(sr_df) if sr_df is not None else 0,
            "selected_n": len(candidates),
        },
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if candidates:
        save_kv(cache_key, result)
    return result


def load_all_indices_dfs() -> dict[str, pd.DataFrame]:
    res = {}
    for sym in BROAD_INDICES:
        df = load_kline(sym, "index")
        if not df.empty:
            res[sym] = df
    return res


def load_all_sector_dfs(auto_fetch_missing: bool = False) -> dict[str, pd.DataFrame]:
    result = {}
    for meta in CORE_SECTOR_ETFS:
        sym = meta["symbol"]
        df = load_kline(sym, "etf")
        if df.empty and auto_fetch_missing:
            df = fetch_etf_kline(sym, force=True)
        if not df.empty:
            result[sym] = df
    return result


def _evaluate_calendar_hint(ev: str, act_v: Any, exp_v: Any, prev_v: Any) -> str:
    ev_u = ev.upper()
    e_num = pd.to_numeric(exp_v, errors="coerce")
    p_num = pd.to_numeric(prev_v, errors="coerce")
    if "利率" in ev or "FOMC" in ev_u:
        if pd.notna(e_num) and pd.notna(p_num):
            if e_num > p_num:
                return f"⚠️ 预期加息({p_num}→{e_num})，落地前偏利空压制，落地前后留意利空出尽反弹"
            if e_num < p_num:
                return f"🟢 预期降息({p_num}→{e_num})，利好全球流动性"
            return "预期维持利率不变，关注发布会鹰鸽表态"
        return "全球核心货币政策事件，落地前后波动放大"
    if "CPI" in ev_u or "PCE" in ev_u:
        if pd.notna(e_num) and pd.notna(p_num) and e_num > p_num:
            return "通胀预期升温，可能压制降息预期"
        return "核心通胀数据，直接影响利率与成长股估值"
    if "非农" in ev:
        return "美国就业重磅数据，影响美元与美债走势"
    if "PMI" in ev_u or "社融" in ev or "GDP" in ev_u:
        return "实体经济景气度风向标"
    return "高重要性宏观日程，留意市场波动"


def _fmt_val(v: Any) -> str:
    if v is None or pd.isna(v):
        return "-"
    return str(v)


def _is_fresh(latest_date_str: str | None) -> bool:
    if not latest_date_str:
        return False
    try:
        d = datetime.strptime(latest_date_str, "%Y-%m-%d").date()
        today = datetime.now().date()
        max_gap = 0 if today.weekday() < 5 and datetime.now().hour >= 16 else 2
        return (today - d).days <= max_gap
    except Exception:
        return False


def _is_timestamp_today(ts: str | None) -> bool:
    if not ts:
        return False
    return ts[:10] == datetime.now().strftime("%Y-%m-%d")


def _is_timestamp_recent(ts: str | None, days: int = 7) -> bool:
    if not ts:
        return False
    try:
        dt = datetime.strptime(ts[:19], "%Y-%m-%d %H:%M:%S")
        return (datetime.now() - dt).days < days
    except Exception:
        return False
