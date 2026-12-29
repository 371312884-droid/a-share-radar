"""V4.5 Multi-Stock Historical Backtest Verification Lab (Zero Look-Ahead Bias).
Upgrades the Left-Side Trading System with 'Left-Side Location + Right-Side Micro-Confirmation
(CCI turn / VW-MACD convergence / stabilization candle)' + Market Regime filter to raise win-rate & P/L ratio!
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from data.fetcher import fetch_index_kline, fetch_stock_kline
from engine.indicators import add_technical_indicators, compute_adaptive_top_bottom


DIVERSIFIED_TEST_POOL: list[dict[str, str]] = [
    {"symbol": "300750", "name": "宁德时代", "style": "电池/成长龙头"},
    {"symbol": "002594", "name": "比亚迪", "style": "汽车/成长龙头"},
    {"symbol": "600519", "name": "贵州茅台", "style": "白马消费"},
    {"symbol": "000333", "name": "美的集团", "style": "白马家电"},
    {"symbol": "600887", "name": "伊利股份", "style": "消费白马"},
    {"symbol": "002371", "name": "北方华创", "style": "硬科技/半导体"},
    {"symbol": "688981", "name": "中芯国际", "style": "硬科技/半导体"},
    {"symbol": "002475", "name": "立讯精密", "style": "消费电子"},
    {"symbol": "600036", "name": "招商银行", "style": "高股息/银行"},
    {"symbol": "601318", "name": "中国平安", "style": "高股息/保险"},
    {"symbol": "601088", "name": "中国神华", "style": "高股息/煤炭"},
    {"symbol": "600276", "name": "恒瑞医药", "style": "创新药"},
    {"symbol": "300760", "name": "迈瑞医疗", "style": "医疗器械"},
    {"symbol": "601899", "name": "紫金矿业", "style": "黄金/有色"},
    {"symbol": "600547", "name": "山东黄金", "style": "黄金"},
    {"symbol": "600309", "name": "万华化学", "style": "化工周期"},
    {"symbol": "601857", "name": "中国石油", "style": "能源权重"},
    {"symbol": "000001", "name": "平安银行", "style": "金融蓝筹"},
]


def run_multi_stock_backtest(
    sample_size: int = 15,
    random_seed: int = 42,
    use_random_window: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Compare V4.5 Left-Side + Right-Side Micro-Confirmation vs Right-Side Chasing vs Random Baseline."""
    rng = np.random.default_rng(int(random_seed))
    n = min(max(5, int(sample_size)), len(DIVERSIFIED_TEST_POOL))
    chosen_idx = rng.choice(len(DIVERSIFIED_TEST_POOL), size=n, replace=False)
    pool = [DIVERSIFIED_TEST_POOL[i] for i in sorted(chosen_idx)]

    # Load HS300 regime filter (avoid catching knives when broad market is at extreme top_score >= 60!)
    hs_df = fetch_index_kline("sh000300", force=False)
    mkt_safe_dates: set[str] = set()
    if hs_df is not None and len(hs_df) > 100:
        hs_ind = compute_adaptive_top_bottom(add_technical_indicators(hs_df), min_gap=15)
        mkt_safe_dates = set(
            pd.to_datetime(hs_ind.loc[hs_ind["top_score"] < 55, "date"]).dt.strftime("%Y-%m-%d").tolist()
        )

    events: dict[str, list[dict[str, Any]]] = {
        "💎 V4左侧+微确认·短波段 (5日)": [],
        "💎 V4左侧+微确认·中波段 (20日)": [],
        "💎 V4左侧+微确认·长波段 (60日)": [],
        "💎 V4左侧深跌+微确认·长线 (120日)": [],
        "📈 对照·纯右侧追涨 (20日)": [],
        "📈 对照·纯右侧追涨 (60日)": [],
        "🎲 随机买入基准 (5日)": [],
        "🎲 随机买入基准 (20日)": [],
        "🎲 随机买入基准 (60日)": [],
        "🎲 随机买入基准 (120日)": [],
    }
    per_stock_rows: list[dict[str, Any]] = []

    for i, meta in enumerate(pool):
        if progress_cb:
            progress_cb((i + 1) / len(pool), f"回测 {meta['name']}({meta['symbol']}) ...")
        df = fetch_stock_kline(meta["symbol"], force=False, years=4)
        if df is None or len(df) < 260:
            df = fetch_stock_kline(meta["symbol"], force=True, years=4)
        if df is None or len(df) < 260:
            continue

        ind = compute_adaptive_top_bottom(add_technical_indicators(df), min_gap=15)
        if use_random_window and len(ind) > 520:
            max_start = len(ind) - 480
            start_i = int(rng.integers(60, max(61, max_start)))
            ind = ind.iloc[start_i : start_i + 480].reset_index(drop=True)

        for h in (5, 20, 60, 120):
            ind[f"fwd_{h}"] = (ind["close"].shift(-h) / ind["close"] - 1.0) * 100

        # Broad market non-overheated mask (zero look-ahead)
        if mkt_safe_dates:
            mkt_ok = pd.to_datetime(ind["date"]).dt.strftime("%Y-%m-%d").isin(mkt_safe_dates)
        else:
            mkt_ok = pd.Series(True, index=ind.index)

        # Micro-confirmation trigger (NEVER buy on a freefall panic bar; wait for 1st stabilization / CCI hook / VW-MACD shrink!)
        cci_hook = (ind["cci14"].shift(1) <= -120) & (ind["cci14"] > ind["cci14"].shift(1))
        vw_shrink = (ind["vwmacd_hist"] < 0) & (ind["vwmacd_hist"] > ind["vwmacd_hist"].shift(1))
        stabilize_bar = (ind["close"] >= ind["open"]) & (ind["close"] >= ind["close"].shift(1))
        recent_bottom_zone = ind["bottom_score"].rolling(5, min_periods=1).max() >= 52

        # 1. V4 Short (5d): Recent bottom extreme + CCI hook or dark-pool absorption + stabilization bar
        sig_l5 = (
            recent_bottom_zone
            & (cci_hook | ind["hidden_accum"] | vw_shrink)
            & stabilize_bar
            & (ind["vol_ratio_20"] <= 1.8)
            & mkt_ok
        )
        # 2. V4 Medium (20d): Strong bottom zone (>=56) + VW-MACD green bar shrinking OR CCI hook + stabilization
        sig_l20 = (
            (ind["bottom_score"].rolling(6, min_periods=1).max() >= 56)
            & (vw_shrink | cci_hook)
            & (stabilize_bar | ind["hidden_accum"])
            & (ind["boll_pct_b"] <= 0.35)
            & mkt_ok
        )
        # 3. V4 Long (60d / 120d): Deep drawdown >= 20% from 250d high + extreme bottom zone + stabilization micro-confirm
        sig_llong = (
            (ind["dd_from_high250"] <= -20.0)
            & (ind["bottom_score"].rolling(8, min_periods=1).max() >= 55)
            & (vw_shrink | cci_hook | stabilize_bar)
            & (ind["boll_pct_b"] <= 0.30)
            & mkt_ok
        )
        # Control: Pure Right-Side Chasing
        sig_rc = (ind["close"] > ind["ma250"]) & (ind["ma60"] > ind["ma250"]) & (ind["boll_pct_b"] >= 0.70)

        r_l5 = _sample_non_overlapping(ind, sig_l5, "fwd_5", gap=6)
        r_l20 = _sample_non_overlapping(ind, sig_l20, "fwd_20", gap=20)
        r_l60 = _sample_non_overlapping(ind, sig_llong, "fwd_60", gap=30)
        r_l120 = _sample_non_overlapping(ind, sig_llong, "fwd_120", gap=40)
        r_rc20 = _sample_non_overlapping(ind, sig_rc, "fwd_20", gap=20)
        r_rc60 = _sample_non_overlapping(ind, sig_rc, "fwd_60", gap=30)

        for r in r_l5:
            events["💎 V4左侧+微确认·短波段 (5日)"].append({"stock": meta["name"], "ret": r})
        for r in r_l20:
            events["💎 V4左侧+微确认·中波段 (20日)"].append({"stock": meta["name"], "ret": r})
        for r in r_l60:
            events["💎 V4左侧+微确认·长波段 (60日)"].append({"stock": meta["name"], "ret": r})
        for r in r_l120:
            events["💎 V4左侧深跌+微确认·长线 (120日)"].append({"stock": meta["name"], "ret": r})
        for r in r_rc20:
            events["📈 对照·纯右侧追涨 (20日)"].append({"stock": meta["name"], "ret": r})
        for r in r_rc60:
            events["📈 对照·纯右侧追涨 (60日)"].append({"stock": meta["name"], "ret": r})

        valid_pool = ind.index[60 : max(61, len(ind) - 125)].to_numpy()
        if len(valid_pool) >= 12:
            rand_picks = rng.choice(valid_pool, size=min(15, len(valid_pool)), replace=False)
            for h, key in [
                (5, "🎲 随机买入基准 (5日)"),
                (20, "🎲 随机买入基准 (20日)"),
                (60, "🎲 随机买入基准 (60日)"),
                (120, "🎲 随机买入基准 (120日)"),
            ]:
                for r in ind.loc[rand_picks, f"fwd_{h}"].dropna().tolist():
                    events[key].append({"stock": meta["name"], "ret": float(r)})

        per_stock_rows.append(
            {
                "代码": meta["symbol"],
                "名称": meta["name"],
                "类型": meta["style"],
                "左侧5日胜率%": _win_rate(r_l5),
                "左侧20日胜率%": _win_rate(r_l20),
                "左侧60日胜率%": _win_rate(r_l60),
                "左侧120日胜率%": _win_rate(r_l120),
                "左侧120日均收益%": round(float(np.mean(r_l120)), 2) if r_l120 else None,
                "右侧追涨60日胜率%": _win_rate(r_rc60),
            }
        )

    summary_rows = []
    for strat_name, ev_list in events.items():
        rets = [e["ret"] for e in ev_list]
        if not rets:
            summary_rows.append({"策略": strat_name, "触发次数": 0, "真实胜率%": None, "盈亏比": None, "平均收益%": None, "中位收益%": None, "最差10%风险%": None})
            continue
        arr = np.array(rets, dtype=float)
        wins = arr[arr > 0]
        losses = arr[arr <= 0]
        win_rate = float(len(wins) / len(arr) * 100)
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(abs(losses.mean())) if len(losses) > 0 else 0.01
        summary_rows.append(
            {
                "策略": strat_name,
                "触发次数": len(arr),
                "真实胜率%": round(win_rate, 1),
                "盈亏比": round(avg_win / max(0.01, avg_loss), 2),
                "平均收益%": round(float(arr.mean()), 2),
                "中位收益%": round(float(np.median(arr)), 2),
                "最差10%风险%": round(float(np.percentile(arr, 10)), 2),
            }
        )

    return {
        "tested_count": len(per_stock_rows),
        "summary_df": pd.DataFrame(summary_rows),
        "per_stock_df": pd.DataFrame(per_stock_rows),
    }


def _sample_non_overlapping(df: pd.DataFrame, mask: pd.Series, ret_col: str, gap: int) -> list[float]:
    idxs = df.index[mask.fillna(False) & df[ret_col].notna()].tolist()
    out: list[float] = []
    last_i = -999
    for ix in idxs:
        if ix - last_i >= gap:
            out.append(float(df.at[ix, ret_col]))
            last_i = ix
    return out


def _win_rate(rets: list[float]) -> float | None:
    if not rets:
        return None
    return round(float((np.array(rets) > 0).mean() * 100), 1)
