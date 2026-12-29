"""V3 Broad Market Engine:
- 6-Index Panoramic Matrix (with Left-Side Position/Odds vs Overbought Risk — NOT blindly bullish on rallies!)
- Volatility-Adaptive Top/Bottom Calibration (fixes SSE top scarcity & CSI500 bottom misses)
- Consecutive Ice-Point Detector + Macro Event Calendar Catalyst Integration
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from engine.indicators import (
    add_technical_indicators,
    analyze_smart_money_control,
    calc_percentile,
    calc_return,
    compute_adaptive_top_bottom,
    detect_macd_signal,
    detect_rsi_divergence,
    detect_volume_price_pattern,
    evaluate_bruce_4in1_tech,
    forecast_price_intervals,
)


def build_all_indices_matrix(
    indices_dfs: dict[str, pd.DataFrame],
    indices_meta: dict[str, dict[str, str]],
) -> tuple[pd.DataFrame, str]:
    """Evaluate all 6 core indices side-by-side with adaptive top/bottom & left-side awareness."""
    rows = []
    for sym, meta in indices_meta.items():
        df = indices_dfs.get(sym)
        if df is None or len(df) < 60:
            continue
        ind = compute_adaptive_top_bottom(add_technical_indicators(df))
        last = ind.iloc[-1]
        close = float(last["close"])
        pct = _f(last.get("pct_chg"), 0.0)
        ma20 = _f(last.get("ma20"))
        ma60 = _f(last.get("ma60"))
        ma250 = _f(last.get("ma250"))
        boll_u = _f(last.get("boll_upper"), close * 1.04)
        boll_l = _f(last.get("boll_lower"), close * 0.96)
        h20 = _f(last.get("high_20"), boll_u)
        l20 = _f(last.get("low_20"), boll_l)
        sup_l = round(min(boll_l, l20), 1)
        sup_h = round(min(close * 0.995, max(boll_l, l20, ma20 or boll_l)), 1)
        if sup_l > sup_h:
            sup_l, sup_h = sup_h, sup_l
        res_l = round(max(close * 1.005, min(boll_u, h20)), 1)
        res_h = round(max(boll_u, h20), 1)
        if res_l > res_h:
            res_l, res_h = res_h, res_l
        s20 = _f(last.get("ma20_slope"), 0.0)
        s60 = _f(last.get("ma60_slope"), 0.0)
        top_s = int(round(_f(last.get("top_score"), 0.0)))
        bot_s = int(round(_f(last.get("bottom_score"), 0.0)))
        ret20 = calc_return(ind, 20)
        ret60 = calc_return(ind, 60)

        # Short/Mid/Long NOT blindly "up=good, down=bad" — explicitly flag overbought top & oversold bottom!
        if top_s >= 55:
            short_dir = "⚠️高位超买(防顶)"
        elif bot_s >= 55:
            short_dir = "💎超跌待反弹(左侧)"
        elif ma20 and close > ma20 and s20 > 0:
            short_dir = "偏强"
        elif ma20 and close < ma20 and s20 < 0:
            short_dir = "偏弱"
        else:
            short_dir = "震荡"

        mid_dir = "偏强" if (ma60 and close > ma60 and s60 > 0) else ("偏弱" if (ma60 and close < ma60 and s60 < 0) else "震荡")
        long_dir = "多头(年线上)" if (ma250 and close > ma250) else ("空头(年线下)" if ma250 else "整理")

        if top_s >= 55:
            verdict = f"涨高承压(顶风险{top_s}分)，逢高减仓不追"
        elif bot_s >= 55:
            verdict = f"短期超跌(底机会{bot_s}分)，左侧分批低吸观察"
        elif mid_dir == "偏强" and short_dir == "偏强":
            verdict = "中期顺风，可持底仓或回踩低吸"
        elif mid_dir == "偏弱":
            verdict = "中期承压，控仓等左侧冰点或放量企稳"
        else:
            verdict = "箱体震荡，适合高抛低吸做T"

        rows.append(
            {
                "指数": meta["name"],
                "代表风格": meta.get("style", ""),
                "最新点位": round(close, 2),
                "今日%": round(pct, 2),
                "20日%": round(ret20, 2) if ret20 is not None else np.nan,
                "60日%": round(ret60, 2) if ret60 is not None else np.nan,
                "短线状态": short_dir,
                "中线趋势": mid_dir,
                "长线趋势": long_dir,
                "支撑位": f"{sup_l:.0f}~{sup_h:.0f}",
                "压力位": f"{res_l:.0f}~{res_h:.0f}",
                "顶部风险": top_s,
                "底部机会": bot_s,
                "一句话建议": verdict,
            }
        )

    if not rows:
        return pd.DataFrame(), "暂无指数数据，请先同步。"

    mat = pd.DataFrame(rows)
    best_left = mat.sort_values("底部机会", ascending=False).iloc[0]
    best_mom = mat.sort_values("20日%", ascending=False).iloc[0]
    max_top = mat.sort_values("顶部风险", ascending=False).iloc[0]

    parts = []
    if best_left["底部机会"] >= 45:
        parts.append(f"左侧赔率最高的是【{best_left['指数']}】(底部机会 {best_left['底部机会']} 分，超跌反弹潜质最大)")
    parts.append(f"近期相对抗跌/领跑的是【{best_mom['指数']}·{best_mom['代表风格']}】(20日 {best_mom['20日%']:+.1f}%)")
    if max_top["顶部风险"] >= 50:
        parts.append(f"警惕【{max_top['指数']}】短线偏热(顶风险 {max_top['顶部风险']} 分)")
    return mat, "；".join(parts) + "。"


def evaluate_market_regime(
    index_symbol: str,
    index_name: str,
    index_df: pd.DataFrame,
    valuation: dict[str, Any] | None,
    sentiment: dict[str, Any] | None,
    wide_etf_df: pd.DataFrame | None = None,
    external_macro: dict[str, Any] | None = None,
    macro_events: dict[str, Any] | None = None,
    trading_style: str = "left",  # 'left' (左侧优先) or 'right' (右侧优先)
) -> dict[str, Any]:
    if index_df is None or len(index_df) < 60:
        return {"ok": False, "error": "大盘行情数据不足，请先点击左侧「一键同步真实数据」。"}

    ind = add_technical_indicators(index_df)

    # Merge ERP history strictly backward for adaptive top/bottom calibration
    erp_hist = (valuation or {}).get("erp_history", [])
    val_series = None
    if erp_hist:
        edf = pd.DataFrame(erp_hist)
        edf["date"] = pd.to_datetime(edf["date"])
        edf["erp"] = pd.to_numeric(edf["erp"], errors="coerce")
        edf = edf.dropna().sort_values("date")
        m_erp = pd.merge_asof(
            ind[["date"]].sort_values("date"),
            edf[["date", "erp"]],
            on="date",
            direction="backward",
        )
        val_series = (
            m_erp["erp"]
            .rolling(1250, min_periods=200)
            .apply(lambda x: (x <= x.iloc[-1]).mean() * 100, raw=False)
        )
        ind["erp_pct"] = val_series.values

    # Apply volatility-adaptive top/bottom engine (fixes SSE top & CSI500 bottom accuracy!)
    ind = compute_adaptive_top_bottom(ind, val_series=val_series, min_gap=18)

    latest = ind.iloc[-1]
    close = float(latest["close"])
    pct_chg = _f(latest.get("pct_chg"), 0.0)
    date_str = pd.to_datetime(latest["date"]).strftime("%Y-%m-%d")

    ma20 = _f(latest.get("ma20"))
    ma60 = _f(latest.get("ma60"))
    ma250 = _f(latest.get("ma250"))
    ma20_slope = _f(latest.get("ma20_slope"), 0.0)
    ma60_slope = _f(latest.get("ma60_slope"), 0.0)
    adx = _f(latest.get("adx"), 18.0)
    plus_di = _f(latest.get("plus_di"), 20.0)
    minus_di = _f(latest.get("minus_di"), 20.0)
    boll_pct_b = _f(latest.get("boll_pct_b"), 0.5)
    boll_width_pct = _f(latest.get("boll_width_pct"), 50.0)
    boll_upper = _f(latest.get("boll_upper"), close * 1.04)
    boll_lower = _f(latest.get("boll_lower"), close * 0.96)
    high_20 = _f(latest.get("high_20"), boll_upper)
    low_20 = _f(latest.get("low_20"), boll_lower)
    atr = _f(latest.get("atr"), close * 0.015)
    rsi14 = _f(latest.get("rsi14"), 50.0)
    bias_20 = _f(latest.get("bias_20"), 0.0)

    # Broad market support & resistance levels (Bollinger + 20d Box + MA20/60)
    sup_candidates = [x for x in (boll_lower, low_20, ma20, ma60) if x is not None and x < close * 1.005]
    res_candidates = [x for x in (boll_upper, high_20, ma20, ma60) if x is not None and x > close * 0.995]
    mkt_sup_low = round(min(sup_candidates) if sup_candidates else close - 2.0 * atr, 2)
    mkt_sup_high = round(max(sup_candidates) if sup_candidates else close - 0.8 * atr, 2)
    if mkt_sup_high > close:
        mkt_sup_high = round(min(close * 0.992, mkt_sup_low * 1.02), 2)
    if mkt_sup_low > mkt_sup_high:
        mkt_sup_low, mkt_sup_high = mkt_sup_high, mkt_sup_low

    mkt_res_low = round(min(res_candidates) if res_candidates else close + 0.8 * atr, 2)
    mkt_res_high = round(max(res_candidates) if res_candidates else close + 2.0 * atr, 2)
    if mkt_res_low < close:
        mkt_res_low = round(max(close * 1.008, mkt_res_high * 0.98), 2)
    if mkt_res_low > mkt_res_high:
        mkt_res_low, mkt_res_high = mkt_res_high, mkt_res_low
    mkt_defense = round(close - 2.0 * atr, 2)
    top_score = int(round(_f(latest.get("top_score"), 0.0)))
    bottom_score = int(round(_f(latest.get("bottom_score"), 0.0)))

    rsi_div = detect_rsi_divergence(ind)
    macd_info = detect_macd_signal(ind)
    vp_info = detect_volume_price_pattern(ind)
    flow_info = analyze_smart_money_control(ind)
    bruce_4in1 = evaluate_bruce_4in1_tech(ind)

    val_latest = (valuation or {}).get("latest", {})
    pe = _f(val_latest.get("pe"))
    pe_pct = _f(val_latest.get("pe_pct"))
    pb = _f(val_latest.get("pb"))
    pb_pct = _f(val_latest.get("pb_pct"))
    erp = _f(val_latest.get("erp"))
    erp_pct = _f(val_latest.get("erp_pct"))
    cn10y = _f(val_latest.get("cn10y"))

    sent = sentiment or {}
    act = sent.get("activity", {})
    hl_list = sent.get("high_low_history", [])
    margin_list = sent.get("margin_history", [])
    trin = _f(sent.get("trin"))

    up_cnt = _parse_num(act.get("上涨"))
    down_cnt = _parse_num(act.get("下跌"))
    limit_up = _parse_num(act.get("真实涨停") or act.get("涨停"))
    limit_down = _parse_num(act.get("真实跌停") or act.get("跌停"))
    activity_pct = _parse_num(str(act.get("活跃度", "")).replace("%", ""))

    # Market breadth & consecutive ice-point days (crucial for Strategy A: Ice-Point + Event Reversal!)
    nh60_ratio = None
    nh60_pct = None
    ice_point_days = 0
    if hl_list:
        hl_df = pd.DataFrame(hl_list)
        for c in ("high20", "low20", "high60", "low60"):
            hl_df[c] = pd.to_numeric(hl_df[c], errors="coerce")
        hl_df["nh20_ratio"] = hl_df["high20"] / (hl_df["high20"] + hl_df["low20"]).replace(0, np.nan) * 100
        hl_df["nh60_ratio"] = hl_df["high60"] / (hl_df["high60"] + hl_df["low60"]).replace(0, np.nan) * 100
        nh60_ratio = _f(hl_df["nh60_ratio"].iloc[-1])
        nh60_pct = calc_percentile(hl_df["nh60_ratio"], window=250)
        # Count consecutive recent days where short-term new-high ratio < 38% (ice-point sentiment)
        for v in reversed(hl_df["nh20_ratio"].tail(10).tolist()):
            if pd.notna(v) and v < 38:
                ice_point_days += 1
            else:
                break
    if activity_pct is not None and activity_pct <= 32 and ice_point_days == 0:
        ice_point_days = 1

    margin_latest = None
    margin_chg_20 = None
    margin_pct = None
    if margin_list:
        m_df = pd.DataFrame(margin_list)
        m_df["margin_bal"] = pd.to_numeric(m_df["margin_bal"], errors="coerce")
        margin_latest = _f(m_df["margin_bal"].iloc[-1])
        margin_pct = calc_percentile(m_df["margin_bal"], window=250)
        if len(m_df) > 20:
            margin_chg_20 = (m_df["margin_bal"].iloc[-1] / m_df["margin_bal"].iloc[-21] - 1.0) * 100

    etf_amt_ratio = None
    if wide_etf_df is not None and len(wide_etf_df) >= 25 and "amount" in wide_etf_df.columns:
        a5 = wide_etf_df["amount"].tail(5).mean()
        a20 = wide_etf_df["amount"].tail(20).mean()
        if pd.notna(a5) and pd.notna(a20) and a20 > 0:
            etf_amt_ratio = float(a5 / a20)

    # =========================================================================
    # Orthogonal Extreme Voting Table (Adaptive!)
    # =========================================================================
    votes: list[dict[str, Any]] = []

    def _add_vote(dim: str, cycle: str, name: str, val_str: str, pct_str: str, vote: str, note: str) -> None:
        votes.append({"维度": dim, "周期": cycle, "指标": name, "当前值": val_str, "历史位置": pct_str, "信号投票": vote, "一句话解读": note})

    if erp is not None and erp_pct is not None:
        v = "底票" if erp_pct >= 72 else ("顶票" if erp_pct <= 22 else "中性")
        _add_vote("估值锚", "长期", "ERP 股债性价比", f"{erp:.2f}% (10Y国债 {cn10y:.2f}%)" if cn10y else f"{erp:.2f}%", f"近10年 {erp_pct:.0f}% 分位", v, "越高越便宜，高分位代表长线左侧赔率极佳")
    if pe is not None and pe_pct is not None:
        v = "底票" if pe_pct <= 28 else ("顶票" if pe_pct >= 78 else "中性")
        _add_vote("估值锚", "长期", "指数 PE(TTM)", f"{pe:.2f} 倍", f"近10年 {pe_pct:.0f}% 分位", v, "低于28%分位偏便宜，高于78%分位偏贵")
    if pb is not None and pb_pct is not None:
        v = "底票" if pb_pct <= 28 else ("顶票" if pb_pct >= 78 else "中性")
        _add_vote("估值锚", "长期", "指数 PB(市净率)", f"{pb:.2f} 倍", f"近10年 {pb_pct:.0f}% 分位", v, "净资产估值安全边际")

    if margin_latest is not None:
        v = "顶票" if (margin_chg_20 and margin_chg_20 >= 5.0 and (margin_pct or 50) >= 82) else ("底票" if (margin_chg_20 and margin_chg_20 <= -4.5 and (margin_pct or 50) <= 30) else "中性")
        _add_vote("资金与杠杆", "中期", "上交所融资余额", f"{margin_latest:.0f} 亿 (20日 {margin_chg_20:+.1f}%)" if margin_chg_20 is not None else f"{margin_latest:.0f} 亿", f"近1年 {margin_pct:.0f}% 分位" if margin_pct is not None else "-", v, "高位急加杠杆防见顶，去杠杆尾声多近底部")
    if etf_amt_ratio is not None:
        v = "底票" if (etf_amt_ratio >= 1.3 and (bias_20 or 0) < -1.5) else ("顶票" if (etf_amt_ratio >= 1.5 and (bias_20 or 0) > 4.0) else "中性")
        _add_vote("资金与杠杆", "中期", "宽基ETF量能比(5/20日)", f"{etf_amt_ratio:.2f} 倍", "资金活跃" if etf_amt_ratio >= 1.2 else "温和/缩量", v, "低位放量常有大资金护盘，高位天量防派发")

    if flow_info.get("ok"):
        v = "底票" if ("暗盘吸筹" in flow_info["behavior_tag"] or flow_info["streak_days"] <= -4) else ("顶票" if "拉高派发" in flow_info["behavior_tag"] else "中性")
        _add_vote("暗盘与量价", "短期", "主力暗盘流向 & 量价", f"{flow_info['behavior_tag']}", f"控盘度 {flow_info['control_score']} | {vp_info['pattern']}", v, vp_info["meaning"])

    if nh60_ratio is not None:
        v = "底票" if nh60_ratio <= 25 else ("顶票" if nh60_ratio >= 78 else "中性")
        _add_vote("市场宽度", "中期", "60日新高占比 & 冰点天数", f"{nh60_ratio:.1f}% (连续冰点 {ice_point_days} 天)", f"近1年 {nh60_pct:.0f}% 分位" if nh60_pct is not None else "-", v, "连续冰点后临近利空落地常孕育强反弹")
    if activity_pct is not None:
        v = "底票" if activity_pct <= 28 else ("顶票" if activity_pct >= 75 else "中性")
        _add_vote("市场宽度", "短期", "全市场赚钱效应", f"{activity_pct:.1f}%（涨{int(up_cnt or 0)} / 跌{int(down_cnt or 0)}）", "冰点" if activity_pct <= 30 else ("火热" if activity_pct >= 72 else "常态"), v, "冰点区赔率高，火热区防次日分歧")

    if trin is not None:
        v = "底票" if trin >= 1.65 else ("顶票" if trin <= 0.70 else "中性")
        _add_vote("情绪与波动", "短期", "阿姆氏指标 TRIN", f"{trin:.2f}", "恐慌超卖" if trin >= 1.65 else ("亢奋超买" if trin <= 0.70 else "均衡"), v, ">1.65恐慌抛压集中易出低点，<0.70买盘过热")
    if limit_up is not None and limit_down is not None:
        ld_ratio = limit_down / max(1.0, limit_up + limit_down) * 100
        v = "底票" if (limit_down >= 35 and ld_ratio >= 40) else ("顶票" if (limit_up >= 100 and limit_down <= 10) else "中性")
        _add_vote("情绪与波动", "短期", "全市场真实涨跌停", f"涨停 {int(limit_up)} / 跌停 {int(limit_down)}", "恐慌" if limit_down >= 30 else ("高潮" if limit_up >= 90 else "平稳"), v, "跌停潮近恐慌尾声，百股涨停易现高潮顶")

    # Adaptive top/bottom score vote (calibrated to each index's own volatility!)
    v_adapt = "底票" if bottom_score >= 52 else ("顶票" if top_score >= 52 else "中性")
    _add_vote("自适应顶底", "中短期", f"{index_name} 波动率自适应顶底分", f"底机会 {bottom_score} 分 / 顶风险 {top_score} 分", f"%B={boll_pct_b*100:.0f}% | 乖离 {bias_20:+.1f}%", v_adapt, "按本指数近1年自身波动分位自适应校准，解决高低波指数漏判")

    v_macd = "底票" if ("底背离" in macd_info["state"] or "底背离" in rsi_div) else ("顶票" if ("顶背离" in macd_info["state"] or "顶背离" in rsi_div) else "中性")
    _add_vote("技术与动能", "中短期", "MACD & RSI背离", f"{macd_info['state']}", f"RSI={rsi14:.1f} | {rsi_div}", v_macd, "捕捉动能拐点与顶底背离")

    if macro_events:
        _add_vote("重大宏观事件", "短期", "事件日历与地缘扰动", macro_events.get("risk_level", "常规"), "事件窗口" if macro_events.get("event_catalyst_window") else "常规", "中性", macro_events.get("risk_summary", ""))

    bottom_votes = sum(1 for x in votes if x["信号投票"] == "底票")
    top_votes = sum(1 for x in votes if x["信号投票"] == "顶票")

    # Dual-anchor valuation classification (PE absolute + 10Y PE pct + ERP bond-yield spread) + EXPLICIT EVIDENCE!
    val_src = (valuation or {}).get("val_source", f"{index_name}估值")
    if (pe is not None and pe >= 55.0) or (pe_pct is not None and pe_pct >= 78.0 and (erp_pct is None or erp_pct <= 35.0)):
        val_bucket = "高估（偏贵）"
    elif (erp_pct is not None and erp_pct >= 68.0 and (pe_pct is None or pe_pct <= 55.0)) or (pe_pct is not None and pe_pct <= 32.0):
        val_bucket = "低估（便宜）"
    else:
        val_bucket = "估值合理（中性）"

    ev_parts = [f"依据【{val_src}】"]
    if pe is not None:
        ev_parts.append(f"PE={pe:.2f}倍" + (f"(近10年{pe_pct:.0f}%分位)" if pe_pct is not None else ""))
    if cn10y is not None:
        ev_parts.append(f"10年国债={cn10y:.2f}%")
    if erp is not None:
        ev_parts.append(f"股债性价比ERP={erp:.2f}%" + (f"(近10年{erp_pct:.0f}%分位)" if erp_pct is not None else ""))
    val_evidence = "，".join(ev_parts) + f" → 综合判定：**{val_bucket}**（影响长期 6~12 个月安全边际）。"

    mid_above = bool(ma60 and close > ma60)
    mid_dir = "上升趋势" if (mid_above and ma60_slope > 0) else ("调整趋势" if (not mid_above and ma60_slope < 0) else "震荡整理")
    market_style = f"震荡做T市（ADX={adx:.1f}）" if adx <= 20 else (f"多头趋势市（ADX={adx:.1f}）" if plus_di >= minus_di else f"空头下跌市（ADX={adx:.1f}）")

    # =========================================================================
    # Historical Probability Backtest (Extreme-Aware Dual Layer!)
    # =========================================================================
    if bottom_score >= 48:
        cond_mask = ind["bottom_score"] >= 48
        cond_label = f"左侧超跌/底分≥48"
    elif top_score >= 48:
        cond_mask = ind["top_score"] >= 48
        cond_label = f"高位过热/顶分≥48"
    elif "erp_pct" in ind.columns and ind["erp_pct"].notna().sum() > 200:
        c_val = (ind["erp_pct"] >= 65) if "低估" in val_bucket else ((ind["erp_pct"] <= 25) if "高估" in val_bucket else ((ind["erp_pct"] > 25) & (ind["erp_pct"] < 65)))
        c_tr = (ind["close"] > ind["ma60"]) if mid_above else (ind["close"] <= ind["ma60"])
        cond_mask = c_val & c_tr
        cond_label = f"{val_bucket}×{'60日线上' if mid_above else '60日线下'}"
    else:
        cond_mask = (ind["close"] > ind["ma60"]) if mid_above else (ind["close"] <= ind["ma60"])
        cond_label = "60日线上" if mid_above else "60日线下"

    forecast_table = forecast_price_intervals(ind, condition_mask=cond_mask, condition_label=cond_label)

    # Also compute explicit Left-Side Ice-Point historical win rate (so user sees WHY waiting for extremes lifts odds!)
    extreme_bot_mask = ind["bottom_score"] >= 55
    ext_bot_stats = _quick_horizon_winrate(ind, extreme_bot_mask)

    bt = {
        "regime_desc": cond_label,
        "sample_count": int(cond_mask.sum()),
        "forecast_table": forecast_table,
        "extreme_bottom_stats": ext_bot_stats,
        "bottom_marks": ind.loc[ind["hist_bottom_mark"], ["date", "close"]].tail(80),
        "top_marks": ind.loc[ind["hist_top_mark"], ["date", "close"]].tail(80),
    }

    # Build Left-Side / Right-Side Aware Position & Action Advice
    pos_low, pos_high, headline_advice = _build_v3_advice(
        val_bucket=val_bucket,
        mid_dir=mid_dir,
        top_score=top_score,
        bottom_score=bottom_score,
        bottom_votes=bottom_votes,
        top_votes=top_votes,
        ice_point_days=ice_point_days,
        external_macro=external_macro,
        macro_events=macro_events,
        trading_style=trading_style,
    )

    return {
        "ok": True,
        "index_symbol": index_symbol,
        "index_name": index_name,
        "date": date_str,
        "close": close,
        "pct_chg": pct_chg,
        "val_bucket": val_bucket,
        "val_evidence": val_evidence,
        "market_style": market_style,
        "support_zone": (mkt_sup_low, mkt_sup_high),
        "resistance_zone": (mkt_res_low, mkt_res_high),
        "defense_level": mkt_defense,
        "top_score": top_score,
        "bottom_score": bottom_score,
        "bottom_votes": bottom_votes,
        "top_votes": top_votes,
        "total_indicators": len(votes),
        "ice_point_days": ice_point_days,
        "position_range": f"{pos_low}% ~ {pos_high}%",
        "headline_advice": headline_advice,
        "votes_table": votes,
        "backtest": bt,
        "forecast_table": forecast_table,
        "smart_flow": flow_info,
        "vp_pattern": vp_info,
        "macd_info": macd_info,
        "bruce_4in1": bruce_4in1,
        "df": ind,
        "high_low_history": hl_list,
        "margin_history": margin_list,
    }


def _quick_horizon_winrate(ind: pd.DataFrame, mask: pd.Series) -> dict[str, Any]:
    out = {}
    idxs = ind.index[mask.fillna(False)].tolist()
    sampled = []
    last_i = -999
    for ix in idxs:
        if ix - last_i >= 15 and ix + 60 < len(ind):
            sampled.append(ix)
            last_i = ix
    out["count"] = len(sampled)
    for h in (5, 20, 60):
        if len(sampled) >= 3:
            rets = [(ind["close"].iloc[i + h] / ind["close"].iloc[i] - 1.0) * 100 for i in sampled]
            out[f"win_{h}d"] = round(float((np.array(rets) > 0).mean() * 100), 1)
            out[f"med_{h}d"] = round(float(np.median(rets)), 2)
        else:
            out[f"win_{h}d"] = None
            out[f"med_{h}d"] = None
    return out


def _build_v3_advice(
    val_bucket: str,
    mid_dir: str,
    top_score: int,
    bottom_score: int,
    bottom_votes: int,
    top_votes: int,
    ice_point_days: int,
    external_macro: dict[str, Any] | None,
    macro_events: dict[str, Any] | None,
    trading_style: str,
) -> tuple[int, int, str]:
    is_event_win = bool(macro_events and macro_events.get("event_catalyst_window"))

    # Top warning ALWAYS overrides naive rally bullishness!
    if top_score >= 58 or top_votes >= 4:
        low, high = 30, 45
        msg = f"【⚠️ 高位超买/阶段顶预警（顶风险 {top_score} 分）】短期涨幅偏大或出现放量滞涨，虽趋势仍强但赔率下降，切忌追高，建议分批止盈或做高抛 T。"
    elif (bottom_score >= 52 or bottom_votes >= 4 or ice_point_days >= 3) and is_event_win:
        low, high = 55, 70
        msg = f"【💎 左侧冰点 + 重大事件落地窗口（底机会 {bottom_score} 分，连续冰点 {ice_point_days} 天）】市场已在重磅事件落地前提前释放恐慌，极易在事件落地前后 1~2 天触发强力反弹！左侧交易者可分批埋伏抗跌主线/宽基。"
    elif bottom_score >= 52 or bottom_votes >= 4:
        low, high = (55, 70) if trading_style == "left" else (45, 60)
        msg = f"【💎 左侧超跌高赔率区（底机会 {bottom_score} 分）】当前跌透/情绪偏冷且{val_bucket}，向下空间有限、随时有反弹需求；左侧交易者可分批低吸布局，留好补仓子弹。"
    elif "低估" in val_bucket and mid_dir == "上升趋势":
        low, high = 70, 85
        msg = "【高性价比顺风区】估值便宜且中期趋势向上，中长线底仓建议拿稳（7~8.5成），回调至支撑位可低吸。"
    elif "低估" in val_bucket:
        low, high = (50, 65) if trading_style == "left" else (40, 55)
        msg = f"【左侧低估磨底区】估值便宜但中期趋势偏弱。{'左侧风格可按支撑位分批定投积累筹码，越跌越有赔率；' if trading_style == 'left' else '右侧风格建议控仓在4~5成，等放量站上20/60日线再重仓；'}切勿一把梭哈。"
    elif "高估" in val_bucket:
        low, high = 20, 35
        msg = "【高估防守区】整体估值偏贵、安全边际不足，仓位控制在 3 成左右，逢反弹减仓为主。"
    else:
        low, high = 45, 60
        msg = "【均衡震荡区】无极端顶底信号，维持 5 成左右底仓，聚焦超跌反弹与主力暗盘吸筹的波段标的。"

    if macro_events and "高压" in macro_events.get("risk_level", "") and not (ice_point_days >= 3):
        msg += f" 📅 注意：{macro_events['risk_level']}，未出冰点前先控制节奏。"
    elif external_macro and external_macro.get("score", 50) <= 38:
        msg += " ⚠️外围逆风，开盘防低开波动。"

    return low, high, msg


def _f(val: Any, default: float | None = None) -> float | None:
    if val is None or pd.isna(val):
        return default
    try:
        return float(val)
    except Exception:
        return default


def _parse_num(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return float(str(val).strip().replace("%", ""))
    except Exception:
        return None
