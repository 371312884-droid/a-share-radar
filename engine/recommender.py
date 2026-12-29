"""Page 6 Engine: Multi-Strategy Left-Side & Swing Stock/ETF Recommender.
Implements 5 institutional & left-side strategies with explicit buy/target/stop prices:
  1. [短期·冰点事件反转] Market ice-point + imminent macro event catalyst reversal
  2. [中长期·威科夫深跌洗盘/缩量筑底] Deep drawdown + >6m quiet base + washout/spring
  3. [中长期·深度价值左侧定投] High ROE moat + low 5Y PE/PB + pullback support
  4. [中短期·主力暗盘控盘回踩] High control score + shrink-vol pullback to MA60/Fib + dark-pool buying
  5. [中波段·行业ETF困境反转] Oversold low-crowding ETF with early dark-pool/flow reversal
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from data.db import list_portfolio, load_kline, load_kv, save_kv
from data.fetcher import (
    CORE_SECTOR_ETFS,
    fetch_etf_kline,
    fetch_stock_fundamental,
    fetch_stock_kline,
    fetch_stock_micro_chips,
    fetch_stock_news_shock,
)
from engine.asset_analyzer import analyze_asset
from engine.indicators import resample_weekly


# Curated 36 liquid, high-quality A-share scan universe across all major industries
RECOMMEND_STOCK_UNIVERSE: list[dict[str, str]] = [
    {"symbol": "300750", "name": "宁德时代", "sector": "电池/新能源"},
    {"symbol": "002594", "name": "比亚迪", "sector": "汽车/新能源"},
    {"symbol": "002074", "name": "国轩高科", "sector": "电池"},
    {"symbol": "300014", "name": "亿纬锂能", "sector": "电池"},
    {"symbol": "601012", "name": "隆基绿能", "sector": "光伏"},
    {"symbol": "300274", "name": "阳光电源", "sector": "光伏储能"},
    {"symbol": "600519", "name": "贵州茅台", "sector": "白酒消费"},
    {"symbol": "000858", "name": "五粮液", "sector": "白酒消费"},
    {"symbol": "000333", "name": "美的集团", "sector": "家电"},
    {"symbol": "000651", "name": "格力电器", "sector": "家电"},
    {"symbol": "600887", "name": "伊利股份", "sector": "消费食品"},
    {"symbol": "601888", "name": "中国中免", "sector": "旅游消费"},
    {"symbol": "002371", "name": "北方华创", "sector": "半导体"},
    {"symbol": "688981", "name": "中芯国际", "sector": "半导体"},
    {"symbol": "688012", "name": "中微公司", "sector": "半导体"},
    {"symbol": "002475", "name": "立讯精密", "sector": "消费电子"},
    {"symbol": "300308", "name": "中际旭创", "sector": "AI算力/通信"},
    {"symbol": "000977", "name": "浪潮信息", "sector": "AI算力"},
    {"symbol": "300124", "name": "汇川技术", "sector": "机器人/工控"},
    {"symbol": "002230", "name": "科大讯飞", "sector": "人工智能"},
    {"symbol": "600276", "name": "恒瑞医药", "sector": "创新药"},
    {"symbol": "300760", "name": "迈瑞医疗", "sector": "医疗器械"},
    {"symbol": "603259", "name": "药明康德", "sector": "医药研发"},
    {"symbol": "600036", "name": "招商银行", "sector": "银行"},
    {"symbol": "601318", "name": "中国平安", "sector": "保险金融"},
    {"symbol": "600030", "name": "中信证券", "sector": "证券"},
    {"symbol": "601088", "name": "中国神华", "sector": "煤炭红利"},
    {"symbol": "600900", "name": "长江电力", "sector": "电力红利"},
    {"symbol": "601857", "name": "中国石油", "sector": "油气红利"},
    {"symbol": "601899", "name": "紫金矿业", "sector": "黄金/铜"},
    {"symbol": "600547", "name": "山东黄金", "sector": "黄金"},
    {"symbol": "600489", "name": "中金黄金", "sector": "黄金"},
    {"symbol": "600309", "name": "万华化学", "sector": "化工"},
    {"symbol": "600111", "name": "北方稀土", "sector": "稀土"},
    {"symbol": "002714", "name": "牧原股份", "sector": "农业养殖"},
    {"symbol": "600893", "name": "航发动力", "sector": "军工"},
]

BROAD_ETFS_FOR_SCAN: list[dict[str, str]] = [
    {"symbol": "510300", "name": "沪深300ETF", "sector": "大盘宽基"},
    {"symbol": "510500", "name": "中证500ETF", "sector": "中盘宽基"},
    {"symbol": "512100", "name": "中证1000ETF", "sector": "小盘宽基"},
    {"symbol": "159915", "name": "创业板ETF", "sector": "创业板宽基"},
    {"symbol": "588000", "name": "科创50ETF", "sector": "科创板宽基"},
]


def _check_wyckoff_deep_washout(ind: pd.DataFrame, value_score: int) -> tuple[bool, int, str]:
    """Strategy 2 (STRICT WEEKLY-LEVEL V4.5):
    1. Weekly drawdown >= 32% from historical high (deep clearing after prior bull run)
    2. Last 24+ weeks (>6 months) quiet low-volume base consolidation (chips washed clean)
    3. WITHIN LAST 1~6 WEEKS, a genuine WEEKLY volume-spike washout ('周线下杀取量'):
       a down week (weekly drop <= -3.0% OR intraday low probing near 20-week base floor)
       WITH weekly volume >= 1.30x of prior 12-week average weekly volume, followed by stabilization / lower shadow!
    """
    if len(ind) < 220 or value_score < 45:
        return False, 0, ""

    wk = resample_weekly(ind)
    if wk is None or len(wk) < 40:
        return False, 0, ""

    hist_high = float(wk["high"].max())
    curr = float(wk["close"].iloc[-1])
    dd_peak = (curr / hist_high - 1.0) * 100
    if dd_peak > -32.0:
        return False, 0, ""

    # 6-month (24-week) quiet base check
    last24 = wk.tail(24)
    base_low = float(last24["low"].min())
    base_high = float(last24["high"].max())
    base_amp = (base_high / max(1e-6, base_low) - 1.0) * 100
    if base_amp > 58.0 or curr > base_low * 1.22:
        return False, 0, ""

    # Volume shrunk compared to prior peak 12-week volume
    vol_24 = float(last24["volume"].mean())
    vol_peak_12 = float(wk["volume"].rolling(12, min_periods=6).mean().max())
    vol_shrink = vol_24 / max(1e-6, vol_peak_12)
    if vol_shrink > 0.78:
        return False, 0, ""

    # STRICT WEEKLY WASHOUT CHECK in last 6 weeks (excluding incomplete/tiny-volume weeks)
    wk = wk.copy()
    wk["wk_vol_ma12"] = wk["volume"].rolling(12, min_periods=6).mean().shift(1)
    wk["wk_vol_ratio"] = wk["volume"] / wk["wk_vol_ma12"].replace(0, np.nan)
    recent6 = wk.tail(6)

    washout_week = None
    for r in recent6.itertuples(index=False):
        w_pct = float(r.pct_chg) if pd.notna(r.pct_chg) else 0.0
        w_vr = float(r.wk_vol_ratio) if pd.notna(r.wk_vol_ratio) else 0.0
        probed_low = float(r.low) <= base_low * 1.07
        # Real weekly flush with volume expansion >= 1.30x!
        if w_vr >= 1.30 and (w_pct <= -3.0 or (probed_low and w_pct <= -1.0)):
            washout_week = {
                "date": pd.to_datetime(r.date).strftime("%Y-%m-%d"),
                "pct": round(w_pct, 1),
                "vr": round(w_vr, 2),
            }

    if washout_week is None:
        return False, 0, ""

    # Confirm price has not broken down into freefall (holding near or above washout low)
    if curr < base_low * 0.96:
        return False, 0, ""

    pts = 78 + (6 if dd_peak <= -45 else 0) + (6 if washout_week["vr"] >= 1.6 else 0) + (5 if value_score >= 65 else 0)
    reason = (
        f"周线自高点深跌 {dd_peak:.0f}% 并缩量筑底超半年(周均量降至峰值 {vol_shrink*100:.0f}%)；"
        f"且 {washout_week['date']} 当周出现真实【周线下杀取量】（周跌 {washout_week['pct']}%，周量放大至12周均量 {washout_week['vr']} 倍）后企稳，典型威科夫左侧震仓。"
    )
    return True, int(min(96, pts)), reason


def scan_recommendations(
    regime: dict[str, Any],
    macro_events: dict[str, Any] | None,
    sector_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    force_refresh_stocks: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Run all 5 left-side & swing strategies across stocks + ETFs, filter news shocks, and rank."""
    ice_days = int(regime.get("ice_point_days", 0)) if regime else 0
    mkt_bot = int(regime.get("bottom_score", 0)) if regime else 0
    event_win = bool(macro_events and macro_events.get("event_catalyst_window"))
    ice_event_active = (ice_days >= 2 or mkt_bot >= 45) and (event_win or ice_days >= 3)

    # Merge curated stocks + user's portfolio stocks
    stock_list = list(RECOMMEND_STOCK_UNIVERSE)
    seen_s = {x["symbol"] for x in stock_list}
    pf = list_portfolio()
    if not pf.empty:
        for r in pf.itertuples(index=False):
            if r.asset_type == "stock" and r.symbol not in seen_s:
                stock_list.append({"symbol": r.symbol, "name": r.name, "sector": "我的自选"})
                seen_s.add(r.symbol)

    etf_list = list(BROAD_ETFS_FOR_SCAN) + [
        {"symbol": m["symbol"], "name": m["etf_name"], "sector": m["name"]}
        for m in CORE_SECTOR_ETFS
    ]
    total = len(stock_list) + len(etf_list)
    step = 0

    def _tick(msg: str) -> None:
        nonlocal step
        step += 1
        if progress_cb:
            progress_cb(min(1.0, step / max(1, total)), msg)

    recs: list[dict[str, Any]] = []
    excluded_shocks: list[dict[str, str]] = []

    # 1. Scan Stocks
    for meta in stock_list:
        sym, nm = meta["symbol"], meta["name"]
        _tick(f"扫描个股：{nm}({sym})")
        df = load_kline(sym, "stock")
        if df.empty or force_refresh_stocks:
            df = fetch_stock_kline(sym, force=force_refresh_stocks, years=4)
        if df is None or len(df) < 120:
            continue

        fund = fetch_stock_fundamental(sym, force=False)
        diag = analyze_asset(
            symbol=sym,
            name=nm,
            asset_type="stock",
            df=df,
            benchmark_df=benchmark_df,
            fundamental=fund,
            trading_style="left",
        )
        if not diag.get("ok"):
            continue

        # Reject overheated top-risk candidates outright
        if diag["top_risk"] >= 58:
            continue

        ind = diag["df"]
        ve = diag["value_eval"]
        sf = diag["smart_flow"]
        sw = diag["swing_t"]
        fb = diag["fib_info"]
        mc = diag["macd_info"]
        bot_o = diag["bottom_opp"]

        matched_strats: list[tuple[str, str, int, str]] = []  # (strat_name, horizon, score, reason)

        # Strategy 1: Short-term Ice-Point + Event Reversal
        if ice_event_active and (bot_o >= 45 or sf.get("accum_days_10", 0) >= 1) and ("底背离" in mc["state"] or "缩短" in mc["state"] or sf.get("control_score", 0) >= 55):
            sc = 72 + min(18, (bot_o - 35) // 2) + (6 if sf.get("accum_days_10", 0) >= 1 else 0)
            matched_strats.append(
                ("冰点事件强反弹", "短期(1~2周)", int(min(95, sc)), f"大盘连续冰点({ice_days}天)+重磅事件窗口，该股超跌(底分{bot_o})且现暗盘承接/跌势收敛，博弈落地前后反抽。")
            )

        # Strategy 2: Wyckoff Deep Drawdown + >6m Quiet Base + Washout/Spring (User's favorite!)
        hit_w, sc_w, rsn_w = _check_wyckoff_deep_washout(ind, ve["score"])
        if hit_w:
            matched_strats.append(("威科夫深跌洗盘筑底", "中长期(2~6月)", sc_w, rsn_w))

        # Strategy 3: Deep Value Left-Side Accumulation
        if ve["has_value_data"] and ve["score"] >= 72 and (bot_o >= 35 or diag["medium"]["score"] <= 52):
            sc = int(min(96, ve["score"] * 0.72 + bot_o * 0.28 + (6 if "底背离" in mc["state"] else 0)))
            matched_strats.append(
                ("深度价值左侧定投", "长期(3~12月)", sc, f"{ve['grade']}({ve['score']}分)，{ve['summary']}，当前回调提供高安全边际分批买点。")
            )

        # Strategy 4: Main-Force Control + Shrink-Vol Pullback to Support
        if sf.get("control_score", 0) >= 60 and ("暗盘吸筹" in sf.get("behavior_tag", "") or "高度控盘" in sf.get("behavior_tag", "") or "缩量健康回调" in diag["vp_pattern"]["pattern"]):
            sc = int(min(92, sf["control_score"] * 0.65 + bot_o * 0.35 + 10))
            matched_strats.append(
                ("主力暗盘控盘低吸", "中期(2~6周)", sc, f"主力控盘度 {sf['control_score']} 分({sf['behavior_tag'].split('（')[0]})，缩量回踩支撑区，筹码锁定较好。")
            )

        if not matched_strats:
            continue

        # For matched stock candidates, check real-time news shock AND official holder-count chip concentration!
        shock = fetch_stock_news_shock(sym, force=False)
        if shock.get("has_severe_neg") or (diag["returns"].get("2d") or 0) <= -9.0:
            excluded_shocks.append({"代码": sym, "名称": nm, "剔除原因": shock.get("shock_badge", "近期暴跌/利空冲击")})
            continue

        chips = fetch_stock_micro_chips(sym, force=False)
        chip_bonus = 0
        chip_note = ""
        h_chg = chips.get("holder_chg_pct")
        if h_chg is not None:
            if h_chg <= -5.0:
                chip_bonus = 5
                chip_note = f"｜官方筹码集中(股东户数 {h_chg:+.1f}%)"
            elif h_chg >= 10.0:
                chip_bonus = -5
                chip_note = f"｜⚠️股东户数激增({h_chg:+.1f}%)"

        # Aggregate best strategy + multi-strategy synergy bonus + chip concentration bonus
        matched_strats.sort(key=lambda x: x[2], reverse=True)
        best_strat, best_horizon, best_sc, best_reason = matched_strats[0]
        final_score = int(np.clip(best_sc + (len(matched_strats) - 1) * 4 + chip_bonus, 60, 98))
        all_strat_names = " + ".join(x[0] for x in matched_strats)
        best_reason = best_reason + chip_note

        close = diag["close"]
        buy_low, buy_high = sw["support_zone"][0], round(min(close * 1.005, max(sw["support_zone"][1], close * 0.98)), 2)
        if buy_low > buy_high:
            buy_low, buy_high = buy_high, buy_low
        target_p = round(max(sw["resistance_zone"][1], close * 1.10 if "长期" not in best_horizon else close * 1.22), 2)
        stop_p = round(sw["stop_loss"], 2)

        recs.append(
            {
                "代码": sym,
                "名称": nm,
                "类型": "个股",
                "所属板块": meta["sector"],
                "推荐评分": final_score,
                "适用周期": best_horizon,
                "命中策略": all_strat_names,
                "主力控盘": f"{sf.get('control_score', 50)}分 · {sf.get('behavior_tag', '').split('（')[0]}",
                "现价": round(close, 2),
                "建议左侧分批买点": f"{buy_low:.2f} ~ {buy_high:.2f}",
                "目标止盈参考": f"{target_p:.2f} (+{(target_p/close-1)*100:.1f}%)",
                "严格止损位": f"{stop_p:.2f} ({(stop_p/close-1)*100:.1f}%)",
                "底分/价值分": f"底{bot_o} / 价{ve['score'] if ve['has_value_data'] else '-'}",
                "核心推荐理由": best_reason,
            }
        )

    # 2. Scan ETFs (Broad + 34 Sector ETFs)
    crowd_map = {}
    flow5_map = {}
    if sector_df is not None and not sector_df.empty:
        crowd_map = dict(zip(sector_df["代码"].astype(str), sector_df["拥挤度分位%"]))
        if "5日主力(亿)" in sector_df.columns:
            flow5_map = dict(zip(sector_df["代码"].astype(str), sector_df["5日主力(亿)"]))

    for meta in etf_list:
        sym, nm = meta["symbol"], meta["name"]
        _tick(f"扫描ETF：{nm}({sym})")
        df = load_kline(sym, "etf")
        if df.empty:
            df = fetch_etf_kline(sym, force=False)
        if df is None or len(df) < 100:
            continue

        diag = analyze_asset(
            symbol=sym,
            name=nm,
            asset_type="etf",
            df=df,
            benchmark_df=benchmark_df,
            trading_style="left",
        )
        if not diag.get("ok") or diag["top_risk"] >= 58:
            continue

        sf = diag["smart_flow"]
        sw = diag["swing_t"]
        mc = diag["macd_info"]
        bot_o = diag["bottom_opp"]
        crowd = crowd_map.get(sym, 50.0)
        f5 = flow5_map.get(sym)

        etf_hits: list[tuple[str, str, int, str]] = []

        # Strategy 1 (ETF): Ice-point Event Reversal on Broad/Tech ETFs
        if ice_event_active and bot_o >= 48:
            sc = int(min(94, 72 + (bot_o - 40) // 2 + (5 if "暗盘吸筹" in sf.get("behavior_tag", "") else 0)))
            etf_hits.append(
                ("冰点事件强反弹(ETF)", "短期(1~2周)", sc, f"大盘连续冰点+事件窗口，该ETF超跌(底分{bot_o})，用ETF博弈反弹无个股暴雷风险。")
            )

        # Strategy 5: Industry ETF Contrarian Reversal (Oversold + Low Crowding + Flow/Dark-Pool Turning)
        if (bot_o >= 48 or (crowd <= 32 and (diag["returns"].get("20d") or 0) <= -3.0)) and ("暗盘吸筹" in sf.get("behavior_tag", "") or "底背离" in mc["state"] or (f5 is not None and f5 > 0)):
            sc = int(min(93, 68 + (bot_o // 4) + (8 if crowd <= 30 else 0) + (6 if (f5 is not None and f5 > 0) else 0)))
            etf_hits.append(
                ("行业ETF困境反转", "中波段(1~3月)", sc, f"交易冷清(拥挤度{crowd:.0f}%)+超跌(底分{bot_o})，且出现暗盘承接/资金拐头，适合左侧分批潜伏。")
            )

        # Strategy 2 (ETF): Wyckoff deep drawdown base
        hit_w, sc_w, rsn_w = _check_wyckoff_deep_washout(diag["df"], 65)
        if hit_w:
            etf_hits.append(("威科夫深跌筑底(ETF)", "中长期(2~6月)", sc_w, rsn_w))

        if not etf_hits:
            continue

        etf_hits.sort(key=lambda x: x[2], reverse=True)
        best_strat, best_horizon, best_sc, best_reason = etf_hits[0]
        final_score = int(min(96, best_sc + (len(etf_hits) - 1) * 4))
        close = diag["close"]
        buy_low, buy_high = sw["support_zone"][0], round(min(close * 1.005, max(sw["support_zone"][1], close * 0.985)), 3)
        if buy_low > buy_high:
            buy_low, buy_high = buy_high, buy_low
        target_p = round(max(sw["resistance_zone"][1], close * 1.08), 3)
        stop_p = round(sw["stop_loss"], 3)

        recs.append(
            {
                "代码": sym,
                "名称": nm,
                "类型": "ETF",
                "所属板块": meta["sector"],
                "推荐评分": final_score,
                "适用周期": best_horizon,
                "命中策略": " + ".join(x[0] for x in etf_hits),
                "主力控盘": f"{sf.get('control_score', 50)}分 · {sf.get('behavior_tag', '').split('（')[0]}",
                "现价": round(close, 3),
                "建议左侧分批买点": f"{buy_low:.3f} ~ {buy_high:.3f}",
                "目标止盈参考": f"{target_p:.3f} (+{(target_p/close-1)*100:.1f}%)",
                "严格止损位": f"{stop_p:.3f} ({(stop_p/close-1)*100:.1f}%)",
                "底分/价值分": f"底{bot_o} / 挤{crowd:.0f}%",
                "核心推荐理由": best_reason,
            }
        )

    rec_df = pd.DataFrame(recs).sort_values("推荐评分", ascending=False).reset_index(drop=True) if recs else pd.DataFrame()
    payload = {
        "ice_event_active": ice_event_active,
        "ice_days": ice_days,
        "event_win": event_win,
        "recommendations": rec_df.to_dict("records") if not rec_df.empty else [],
        "excluded_shocks": excluded_shocks,
    }
    save_kv("recommendations_v3", payload)
    return {
        **payload,
        "rec_df": rec_df,
    }


def load_cached_recommendations() -> dict[str, Any] | None:
    data, updated = load_kv("recommendations_v3")
    if not data:
        return None
    data["rec_df"] = pd.DataFrame(data.get("recommendations", []))
    data["updated_at"] = updated
    return data
