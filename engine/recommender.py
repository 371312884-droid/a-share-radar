"""Page 6 Engine: High-Speed 2-Stage Full-Market Institutional Funnel + 12-Thread Parallel Recommender.
Implements 6 practical left-side & swing strategies with explicit buy/target/stop prices:
  1. [短期·冰点事件反转] Market ice-point + imminent macro event catalyst reversal
  2. [中长期·威科夫深跌洗盘/周线下杀取量] Deep drawdown + >6m quiet base + weekly volume-spike washout
  3. [中长期·深度价值左侧定投] High ROE / Broker consensus low Forward PE + pullback support
  4. [中短期·主力暗盘控盘回踩] High control score + shrink-vol pullback to support + dark-pool buying
  5. [中波段·行业ETF困境反转] Oversold low-crowding ETF with early dark-pool/flow reversal
  6. [中短波段·研报调研+筹码集中弹性低吸] Built specifically for low-volume markets:
     Mid/small-cap elasticity (50~1500亿) + Broker research growth + Dense institutional visits / Shrinking holder count!
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from data.db import list_portfolio, load_kline, load_kv, save_kv
from data.fetcher import (
    CORE_SECTOR_ETFS,
    fetch_etf_kline,
    fetch_full_market_funnel_candidates,
    fetch_stock_fundamental,
    fetch_stock_kline,
    fetch_stock_news_shock,
)
from engine.asset_analyzer import analyze_asset
from engine.indicators import resample_weekly

SNAPSHOT_PATH = Path(__file__).resolve().parent.parent / "data" / "cloud_recommend_snapshot.json"

# Curated 36 liquid industry leaders (always included alongside the 5,500-stock official/research funnel!)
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
       WITH weekly volume >= 1.30x of prior 12-week average weekly volume, followed by stabilization!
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

    last24 = wk.tail(24)
    base_low = float(last24["low"].min())
    base_high = float(last24["high"].max())
    base_amp = (base_high / max(1e-6, base_low) - 1.0) * 100
    if base_amp > 58.0 or curr > base_low * 1.22:
        return False, 0, ""

    vol_24 = float(last24["volume"].mean())
    vol_peak_12 = float(wk["volume"].rolling(12, min_periods=6).mean().max())
    vol_shrink = vol_24 / max(1e-6, vol_peak_12)
    if vol_shrink > 0.78:
        return False, 0, ""

    wk = wk.copy()
    wk["wk_vol_ma12"] = wk["volume"].rolling(12, min_periods=6).mean().shift(1)
    wk["wk_vol_ratio"] = wk["volume"] / wk["wk_vol_ma12"].replace(0, np.nan)
    recent6 = wk.tail(6)

    washout_week = None
    for r in recent6.itertuples(index=False):
        w_pct = float(r.pct_chg) if pd.notna(r.pct_chg) else 0.0
        w_vr = float(r.wk_vol_ratio) if pd.notna(r.wk_vol_ratio) else 0.0
        probed_low = float(r.low) <= base_low * 1.07
        if w_vr >= 1.30 and (w_pct <= -3.0 or (probed_low and w_pct <= -1.0)):
            washout_week = {
                "date": pd.to_datetime(r.date).strftime("%Y-%m-%d"),
                "pct": round(w_pct, 1),
                "vr": round(w_vr, 2),
            }

    if washout_week is None:
        return False, 0, ""

    if curr < base_low * 0.96:
        return False, 0, ""

    pts = 78 + (6 if dd_peak <= -45 else 0) + (6 if washout_week["vr"] >= 1.6 else 0) + (5 if value_score >= 65 else 0)
    reason = (
        f"周线自高点深跌 {dd_peak:.0f}% 并缩量筑底超半年(周均量降至峰值 {vol_shrink*100:.0f}%)；"
        f"且 {washout_week['date']} 当周出现真实【周线下杀取量】（周跌 {washout_week['pct']}%，周量放大至12周均量 {washout_week['vr']} 倍）后企稳，典型威科夫左侧震仓。"
    )
    return True, int(min(96, pts)), reason


def _build_fast_research_value_score(meta: dict[str, Any]) -> tuple[int, str]:
    """Compute a fast, zero-HTTP fundamental/research score from Stage-1 bulk broker consensus."""
    rc = int(meta.get("research_count") or 0)
    buy_n = int(meta.get("buy_ratings") or 0) + int(meta.get("overweight_ratings") or 0)
    fpe = meta.get("forward_pe")
    eg = meta.get("eps_growth_pct")
    if rc == 0 and fpe is None and eg is None:
        return 55, ""

    sc = 52
    parts = []
    if rc >= 8:
        sc += 10
    elif rc >= 3:
        sc += 6
    if rc > 0:
        parts.append(f"研报{rc}篇(买/增{buy_n})")

    if fpe is not None and fpe > 0:
        if fpe <= 15:
            sc += 14
        elif fpe <= 25:
            sc += 9
        elif fpe <= 38:
            sc += 3
        elif fpe >= 70:
            sc -= 10
        parts.append(f"预测PE {fpe:.1f}x")

    if eg is not None:
        if eg >= 25:
            sc += 14
        elif eg >= 15:
            sc += 9
        elif eg >= 8:
            sc += 4
        elif eg < 0:
            sc -= 10
        parts.append(f"27年预期增速{eg:+.0f}%")

    return int(np.clip(sc, 25, 95)), " / ".join(parts)


def _format_inst_badge(meta: dict[str, Any]) -> str:
    bits = []
    rc = int(meta.get("research_count") or 0)
    eg = meta.get("eps_growth_pct")
    jg = int(meta.get("jgdy_count") or 0)
    hc = meta.get("holder_chg_pct")
    if rc > 0:
        bits.append(f"研报{rc}")
    if eg is not None:
        bits.append(f"预增{eg:+.0f}%")
    if jg >= 10:
        bits.append(f"调研{jg}家")
    if hc is not None:
        bits.append(f"户数{hc:+.1f}%")
    return " · ".join(bits) if bits else "技术/资金驱动"


def scan_recommendations(
    regime: dict[str, Any],
    macro_events: dict[str, Any] | None,
    sector_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    force_refresh_stocks: bool = False,
    scan_mode: str = "funnel",
    max_funnel_stocks: int = 120,
    include_portfolio: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """2-Stage High-Speed Institutional Funnel + 12-Thread Parallel Scan."""
    t_start = time.time()
    ice_days = int(regime.get("ice_point_days", 0)) if regime else 0
    mkt_bot = int(regime.get("bottom_score", 0)) if regime else 0
    event_win = bool(macro_events and macro_events.get("event_catalyst_window"))
    ice_event_active = (ice_days >= 2 or mkt_bot >= 45) and (event_win or ice_days >= 3)

    def _prog(frac: float, msg: str) -> None:
        if progress_cb:
            progress_cb(float(np.clip(frac, 0.0, 1.0)), msg)

    # --- STAGE 1: Build Stock Universe via 5,500-Stock Official & Research Funnel (~4s) ---
    funnel_stats: dict[str, Any] = {"total_market_scanned": 36, "selected_n": 36}
    stock_map: dict[str, dict[str, Any]] = {}

    if scan_mode == "funnel":
        _prog(0.05, "阶段1/3：正在从全市场 5,500+ 股拉取官方股东户数、券商研报、机构调研与中证500/1000池...")
        funnel_res = fetch_full_market_funnel_candidates(max_stocks=max_funnel_stocks, force=force_refresh_stocks)
        funnel_stats = funnel_res.get("stats", funnel_stats)
        for item in funnel_res.get("candidates", []):
            stock_map[item["symbol"]] = dict(item)

    # Always merge curated 36 core leaders (preserving any funnel metadata if already present)
    for core in RECOMMEND_STOCK_UNIVERSE:
        sym = core["symbol"]
        if sym not in stock_map:
            stock_map[sym] = {
                "symbol": sym,
                "name": core["name"],
                "sector": core["sector"],
                "mkt_cap_yi": None,
                "holder_chg_pct": None,
                "research_count": 0,
                "buy_ratings": 0,
                "overweight_ratings": 0,
                "eps_growth_pct": None,
                "forward_pe": None,
                "jgdy_count": 0,
                "funnel_tags": ["核心龙头"],
            }
        else:
            if "核心龙头" not in stock_map[sym].get("funnel_tags", []):
                stock_map[sym].setdefault("funnel_tags", []).append("核心龙头")

    if include_portfolio:
        pf = list_portfolio()
        if not pf.empty:
            for r in pf.itertuples(index=False):
                if r.asset_type == "stock" and r.symbol not in stock_map:
                    stock_map[r.symbol] = {
                        "symbol": r.symbol,
                        "name": r.name,
                        "sector": "我的自选",
                        "mkt_cap_yi": None,
                        "holder_chg_pct": None,
                        "research_count": 0,
                        "buy_ratings": 0,
                        "overweight_ratings": 0,
                        "eps_growth_pct": None,
                        "forward_pe": None,
                        "jgdy_count": 0,
                        "funnel_tags": ["自选"],
                    }

    stock_list = list(stock_map.values())
    etf_list = list(BROAD_ETFS_FOR_SCAN) + [
        {"symbol": m["symbol"], "name": m["etf_name"], "sector": m["name"]}
        for m in CORE_SECTOR_ETFS
    ]

    # --- STAGE 2: 12-Thread Parallel K-Line Fetch (~6-10s for 140+ stocks!) ---
    _prog(0.15, f"阶段2/3：12线程并发拉取 {len(stock_list)} 只精选活跃股 + {len(etf_list)} 只ETF历史K线...")
    kline_map: dict[str, pd.DataFrame] = {}

    def _get_stk_df(sym: str) -> tuple[str, pd.DataFrame]:
        df = load_kline(sym, "stock")
        if df.empty or force_refresh_stocks:
            df = fetch_stock_kline(sym, force=force_refresh_stocks, years=3, allow_sina_fallback=False)
        return sym, df

    ex_k = ThreadPoolExecutor(max_workers=12)
    fmap_k = {ex_k.submit(_get_stk_df, m["symbol"]): m for m in stock_list}
    done_k = 0
    total_k = max(1, len(stock_list))
    t_k0 = time.time()
    try:
        for fut in as_completed(fmap_k, timeout=20.0):
            done_k += 1
            try:
                sym, df = fut.result(timeout=1.0)
                if df is not None and len(df) >= 120:
                    kline_map[sym] = df
            except Exception:
                pass
            if done_k % 10 == 0 or done_k == total_k:
                _prog(0.15 + 0.50 * (done_k / total_k), f"阶段2/3：并发拉取K线 {done_k}/{total_k}（已就绪 {len(kline_map)} 只）...")
            # Don't let 2~3 slow straggler stocks delay 95%+ completed results!
            if done_k >= int(total_k * 0.94) and (time.time() - t_k0) >= 12.0:
                break
    except Exception:
        pass
    finally:
        ex_k.shutdown(wait=False, cancel_futures=True)

    # --- STAGE 3A: Ultra-Fast Pure-Local Multi-Strategy Scoring (0 HTTP calls, <1s!) ---
    _prog(0.68, f"阶段3/3：本地高速策略打分（{len(kline_map)} 只股票 + {len(etf_list)} 只ETF）...")
    pre_candidates: list[dict[str, Any]] = []

    for meta in stock_list:
        sym, nm = meta["symbol"], meta["name"]
        df = kline_map.get(sym)
        if df is None or len(df) < 120:
            continue

        diag = analyze_asset(
            symbol=sym,
            name=nm,
            asset_type="stock",
            df=df,
            benchmark_df=benchmark_df,
            fundamental=None,  # Zero-HTTP fast pass! We use Stage-1 bulk broker consensus + verify finalists!
            trading_style="left",
        )
        if not diag.get("ok"):
            continue
        if diag["top_risk"] >= 56:
            continue
        if (diag["returns"].get("2d") or 0) <= -9.5:
            continue

        ind = diag["df"]
        sf = diag["smart_flow"]
        sw = diag["swing_t"]
        mc = diag["macd_info"]
        bot_o = diag["bottom_opp"]

        res_val_score, res_summary = _build_fast_research_value_score(meta)
        rc = int(meta.get("research_count") or 0)
        jg = int(meta.get("jgdy_count") or 0)
        hc = meta.get("holder_chg_pct")
        eg = meta.get("eps_growth_pct")
        fpe = meta.get("forward_pe")
        mv_yi = meta.get("mkt_cap_yi")

        matched_strats: list[tuple[str, str, int, str]] = []

        # Strategy 1: Short-term Ice-Point + Event Reversal
        if ice_event_active and (bot_o >= 45 or sf.get("accum_days_10", 0) >= 1) and ("底背离" in mc["state"] or "缩短" in mc["state"] or sf.get("control_score", 0) >= 55):
            sc = 72 + min(18, (bot_o - 35) // 2) + (6 if sf.get("accum_days_10", 0) >= 1 else 0)
            matched_strats.append(
                ("冰点事件强反弹", "短期(1~2周)", int(min(95, sc)), f"大盘连续冰点({ice_days}天)+重磅事件窗口，该股超跌(底分{bot_o})且现暗盘承接/跌势收敛，博弈落地前后反抽。")
            )

        # Strategy 2: STRICT Weekly Wyckoff Deep Drawdown + >6m Quiet Base + Weekly Volume Washout
        hit_w, sc_w, rsn_w = _check_wyckoff_deep_washout(ind, res_val_score)
        if hit_w:
            matched_strats.append(("威科夫深跌洗盘筑底", "中长期(2~6月)", sc_w, rsn_w))

        # Strategy 3: Deep Value + Broker Consensus Left-Side Accumulation
        if res_val_score >= 74 and (bot_o >= 34 or diag["medium"]["score"] <= 52):
            sc = int(min(95, res_val_score * 0.72 + bot_o * 0.28 + (5 if "底背离" in mc["state"] else 0)))
            matched_strats.append(
                ("深度价值左侧定投", "长期(3~12月)", sc, f"机构一致预期优质({res_summary})，当前回调至中低位提供高安全边际分批买点。")
            )

        # Strategy 4: Main-Force Control + Shrink-Vol Pullback to Support
        if sf.get("control_score", 0) >= 60 and (
            "暗盘吸筹" in sf.get("behavior_tag", "")
            or "高度控盘" in sf.get("behavior_tag", "")
            or "缩量健康回调" in diag["vp_pattern"]["pattern"]
        ):
            sc = int(min(92, sf["control_score"] * 0.65 + bot_o * 0.35 + 10))
            matched_strats.append(
                ("主力暗盘控盘低吸", "中期(2~6周)", sc, f"主力控盘度 {sf['control_score']} 分({sf['behavior_tag'].split('（')[0]})，缩量回踩支撑区，筹码锁定较好。")
            )

        # Strategy 6 (NEW!): Low-Volume Rotation Active Elasticity — Broker Research + Dense Visits / Shrinking Holders!
        has_chip_edge = hc is not None and hc <= -4.5
        has_visit_edge = jg >= 18
        has_growth_edge = rc >= 4 and (eg is not None and eg >= 15.0) and (fpe is None or fpe <= 48.0)
        is_elastic_size = mv_yi is None or (45.0 <= mv_yi <= 1500.0)
        is_good_entry = (
            bot_o >= 30
            or "缩量" in diag["vp_pattern"]["pattern"]
            or "暗盘吸筹" in sf.get("behavior_tag", "")
            or diag["short"]["score"] <= 55
        )
        if is_elastic_size and is_good_entry and (
            (has_chip_edge and (rc >= 2 or has_visit_edge))
            or (has_visit_edge and has_growth_edge)
            or (has_chip_edge and sf.get("control_score", 0) >= 54)
        ):
            sc6 = 71
            reasons6 = []
            if has_chip_edge:
                sc6 += 7 if hc <= -8.0 else 4
                reasons6.append(f"官方股东户数骤降 {hc:+.1f}%(筹码向主力集中)")
            if has_visit_edge:
                sc6 += 6 if jg >= 35 else 4
                reasons6.append(f"近45天获 {jg} 家机构密集调研")
            if has_growth_edge:
                sc6 += 6
                reasons6.append(f"{rc}篇研报覆盖/27年预期增速{eg:+.0f}%")
            if sf.get("control_score", 0) >= 55:
                sc6 += 4
                reasons6.append(f"暗盘控盘{sf['control_score']}分")
            if bot_o >= 45:
                sc6 += 4
            matched_strats.append(
                (
                    "研报调研+筹码集中弹性",
                    "中短波段(2~8周)",
                    int(min(95, sc6)),
                    "；".join(reasons6) + "，适合缩量轮动市在支撑区做高弹性左侧波段。",
                )
            )

        if not matched_strats:
            continue

        matched_strats.sort(key=lambda x: x[2], reverse=True)
        best_strat, best_horizon, best_sc, best_reason = matched_strats[0]
        chip_bonus = 4 if (hc is not None and hc <= -6.0) else (-4 if (hc is not None and hc >= 10.0) else 0)
        pre_score = int(np.clip(best_sc + (len(matched_strats) - 1) * 4 + chip_bonus, 60, 98))

        pre_candidates.append(
            {
                "meta": meta,
                "diag": diag,
                "matched_strats": matched_strats,
                "pre_score": pre_score,
                "res_val_score": res_val_score,
                "res_summary": res_summary,
            }
        )

    # Sort & take Top 28 stock finalists for parallel real-time News Shock landmine check (~3s!)
    pre_candidates.sort(key=lambda x: x["pre_score"], reverse=True)
    finalists = pre_candidates[:28]

    _prog(0.80, f"阶段3/3：对入围 Top {len(finalists)} 只高分股并发执行利空排雷与筹码核验...")
    shock_map: dict[str, dict[str, Any]] = {}
    if finalists:
        ex_s = ThreadPoolExecutor(max_workers=8)
        fmap_s = {ex_s.submit(fetch_stock_news_shock, c["meta"]["symbol"], False): c["meta"]["symbol"] for c in finalists}
        try:
            for fut in as_completed(fmap_s, timeout=14.0):
                sym = fmap_s[fut]
                try:
                    shock_map[sym] = fut.result(timeout=1.0) or {}
                except Exception:
                    shock_map[sym] = {}
        except Exception:
            pass
        finally:
            ex_s.shutdown(wait=False, cancel_futures=True)

    recs: list[dict[str, Any]] = []
    excluded_shocks: list[dict[str, str]] = []

    for c in finalists:
        meta = c["meta"]
        diag = c["diag"]
        sym, nm = meta["symbol"], meta["name"]
        shock = shock_map.get(sym, {})
        if shock.get("has_severe_neg"):
            excluded_shocks.append({"代码": sym, "名称": nm, "剔除原因": shock.get("shock_badge", "突发重大利空冲击")})
            continue

        matched_strats = c["matched_strats"]
        best_strat, best_horizon, _, best_reason = matched_strats[0]
        all_strat_names = " + ".join(x[0] for x in matched_strats)
        sf = diag["smart_flow"]
        sw = diag["swing_t"]
        bot_o = diag["bottom_opp"]
        close = diag["close"]
        buy_low, buy_high = sw["support_zone"][0], round(min(close * 1.005, max(sw["support_zone"][1], close * 0.98)), 2)
        if buy_low > buy_high:
            buy_low, buy_high = buy_high, buy_low
        target_p = round(max(sw["resistance_zone"][1], close * 1.12 if "长期" not in best_horizon else close * 1.25), 2)
        stop_p = round(sw["stop_loss"], 2)
        mv_yi = meta.get("mkt_cap_yi")

        recs.append(
            {
                "代码": sym,
                "名称": nm,
                "类型": "个股",
                "所属板块": meta.get("sector") or "A股精选",
                "市值(亿)": f"{mv_yi:.0f}" if mv_yi else "-",
                "推荐评分": c["pre_score"],
                "适用周期": best_horizon,
                "命中策略": all_strat_names,
                "机构研报/筹码": _format_inst_badge(meta),
                "主力控盘": f"{sf.get('control_score', 50)}分 · {sf.get('behavior_tag', '').split('（')[0]}",
                "现价": round(close, 2),
                "建议左侧分批买点": f"{buy_low:.2f} ~ {buy_high:.2f}",
                "目标止盈参考": f"{target_p:.2f} (+{(target_p/close-1)*100:.1f}%)",
                "严格止损位": f"{stop_p:.2f} ({(stop_p/close-1)*100:.1f}%)",
                "底分/价值分": f"底{bot_o} / 研{c['res_val_score']}",
                "核心推荐理由": best_reason,
            }
        )

    # --- STAGE 3B: Parallel ETF Scan (Broad + 34 Sector ETFs, mostly cached -> <1s!) ---
    _prog(0.90, f"阶段3/3：并发扫描 {len(etf_list)} 只宽基与行业 ETF 困境反转机会...")
    crowd_map = {}
    flow5_map = {}
    if sector_df is not None and not sector_df.empty:
        crowd_map = dict(zip(sector_df["代码"].astype(str), sector_df["拥挤度分位%"]))
        if "5日主力(亿)" in sector_df.columns:
            flow5_map = dict(zip(sector_df["代码"].astype(str), sector_df["5日主力(亿)"]))

    etf_kline_map: dict[str, pd.DataFrame] = {}
    missing_etfs = []
    for m in etf_list:
        df_e = load_kline(m["symbol"], "etf")
        if not df_e.empty:
            etf_kline_map[m["symbol"]] = df_e
        else:
            missing_etfs.append(m)

    if missing_etfs:
        ex_e = ThreadPoolExecutor(max_workers=10)
        fmap_e = {ex_e.submit(fetch_etf_kline, m["symbol"], False): m["symbol"] for m in missing_etfs}
        try:
            for fut in as_completed(fmap_e, timeout=14.0):
                sym = fmap_e[fut]
                try:
                    df_e = fut.result(timeout=1.0)
                    if df_e is not None and not df_e.empty:
                        etf_kline_map[sym] = df_e
                except Exception:
                    pass
        except Exception:
            pass
        finally:
            ex_e.shutdown(wait=False, cancel_futures=True)

    for meta in etf_list:
        sym, nm = meta["symbol"], meta["name"]
        df = etf_kline_map.get(sym)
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
        if ice_event_active and bot_o >= 48:
            sc = int(min(94, 72 + (bot_o - 40) // 2 + (5 if "暗盘吸筹" in sf.get("behavior_tag", "") else 0)))
            etf_hits.append(
                ("冰点事件强反弹(ETF)", "短期(1~2周)", sc, f"大盘连续冰点+事件窗口，该ETF超跌(底分{bot_o})，用ETF博弈反弹无个股暴雷风险。")
            )

        if (bot_o >= 48 or (crowd <= 32 and (diag["returns"].get("20d") or 0) <= -3.0)) and (
            "暗盘吸筹" in sf.get("behavior_tag", "") or "底背离" in mc["state"] or (f5 is not None and f5 > 0)
        ):
            sc = int(min(93, 68 + (bot_o // 4) + (8 if crowd <= 30 else 0) + (6 if (f5 is not None and f5 > 0) else 0)))
            etf_hits.append(
                ("行业ETF困境反转", "中波段(1~3月)", sc, f"交易冷清(拥挤度{crowd:.0f}%)+超跌(底分{bot_o})，且出现暗盘承接/资金拐头，适合左侧分批潜伏。")
            )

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
                "市值(亿)": "ETF",
                "推荐评分": final_score,
                "适用周期": best_horizon,
                "命中策略": " + ".join(x[0] for x in etf_hits),
                "机构研报/筹码": f"拥挤度{crowd:.0f}%",
                "主力控盘": f"{sf.get('control_score', 50)}分 · {sf.get('behavior_tag', '').split('（')[0]}",
                "现价": round(close, 3),
                "建议左侧分批买点": f"{buy_low:.3f} ~ {buy_high:.3f}",
                "目标止盈参考": f"{target_p:.3f} (+{(target_p/close-1)*100:.1f}%)",
                "严格止损位": f"{stop_p:.3f} ({(stop_p/close-1)*100:.1f}%)",
                "底分/价值分": f"底{bot_o} / 挤{crowd:.0f}%",
                "核心推荐理由": best_reason,
            }
        )

    elapsed_sec = round(time.time() - t_start, 1)
    rec_df = pd.DataFrame(recs).sort_values("推荐评分", ascending=False).reset_index(drop=True) if recs else pd.DataFrame()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    payload = {
        "ice_event_active": ice_event_active,
        "ice_days": ice_days,
        "event_win": event_win,
        "scan_mode": scan_mode,
        "elapsed_sec": elapsed_sec,
        "scanned_stocks": len(kline_map),
        "scanned_etfs": len(etf_kline_map),
        "funnel_stats": funnel_stats,
        "updated_at": now_str,
        "recommendations": rec_df.to_dict("records") if not rec_df.empty else [],
        "excluded_shocks": excluded_shocks,
    }
    save_kv("recommendations_v4", payload)
    _prog(1.0, f"扫描完成！耗时 {elapsed_sec} 秒。")
    return {
        **payload,
        "rec_df": rec_df,
    }


def load_cached_recommendations() -> dict[str, Any] | None:
    """Load latest recommendations from SQLite cache OR precomputed cloud snapshot (0-second mobile open!)."""
    data, updated = load_kv("recommendations_v4")
    if not data:
        data, updated = load_kv("recommendations_v3")

    snap = None
    if SNAPSHOT_PATH.exists():
        try:
            snap = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        except Exception:
            snap = None

    chosen = data
    chosen_upd = updated or (data.get("updated_at") if isinstance(data, dict) else None)
    if snap and isinstance(snap, dict) and snap.get("recommendations"):
        snap_upd = str(snap.get("updated_at", ""))
        if not chosen or (snap_upd and snap_upd > str(chosen_upd or "")):
            chosen = snap
            chosen_upd = f"{snap_upd}（本地/云端预计算秒开）"

    if not chosen:
        return None
    chosen["rec_df"] = pd.DataFrame(chosen.get("recommendations", []))
    chosen["updated_at"] = chosen_upd
    return chosen
