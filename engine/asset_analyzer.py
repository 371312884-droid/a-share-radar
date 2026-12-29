"""Unified V3 analyzer for stocks, ETFs, and sectors:
- Breaks "up=bullish, down=bearish" bias with decoupled Position/Odds (Left-Side), Momentum (Right-Side), and Smart Money Control
- Adaptive Top Risk Score & Bottom Opportunity Score + K-line historical top/bottom markers
- Hidden dark-pool accumulation (下杀震仓) vs distribution (明涨暗出) & Main-Force Control Score
- Acute per-stock negative news shock guard (e.g., 603501 豪威集团 inquiry/limit-down alert)
- Dedicated Long-Term Value Investment Grade + Dual-Layer 1D/1W/1M/3M Probability Forecast + Swing-T
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from engine.indicators import (
    add_technical_indicators,
    analyze_smart_money_control,
    calc_return,
    calc_swing_structure_fib,
    compute_adaptive_top_bottom,
    detect_macd_signal,
    detect_obv_divergence,
    detect_rsi_divergence,
    detect_volume_price_pattern,
    evaluate_bruce_4in1_tech,
    forecast_price_intervals,
)


ASSET_TYPE_LABELS = {
    "stock": "个股",
    "etf": "ETF",
    "sector": "行业/板块",
}


def analyze_asset(
    symbol: str,
    name: str,
    asset_type: str,
    df: pd.DataFrame,
    benchmark_df: pd.DataFrame | None = None,
    fundamental: dict[str, Any] | None = None,
    news_shock: dict[str, Any] | None = None,
    cost_price: float = 0.0,
    shares: float = 0.0,
    trading_style: str = "left",  # 'left' (左侧优先) or 'right' (右侧优先)
) -> dict[str, Any]:
    if df is None or df.empty or len(df) < 20:
        return {"ok": False, "error": f"{name}({symbol}) 历史行情不足，请先同步数据或检查代码。"}

    ind = compute_adaptive_top_bottom(add_technical_indicators(df), min_gap=15)
    latest = ind.iloc[-1]
    close = float(latest["close"])
    pct_chg = _safe_float(latest.get("pct_chg"), 0.0)
    date_str = pd.to_datetime(latest["date"]).strftime("%Y-%m-%d")

    ma20 = _safe_float(latest.get("ma20"))
    ma60 = _safe_float(latest.get("ma60"))
    ma250 = _safe_float(latest.get("ma250"))
    ma20_slope = _safe_float(latest.get("ma20_slope"), 0.0)
    ma60_slope = _safe_float(latest.get("ma60_slope"), 0.0)
    ma250_slope = _safe_float(latest.get("ma250_slope"), 0.0)

    adx = _safe_float(latest.get("adx"), 18.0)
    plus_di = _safe_float(latest.get("plus_di"), 20.0)
    minus_di = _safe_float(latest.get("minus_di"), 20.0)
    boll_upper = _safe_float(latest.get("boll_upper"), close * 1.05)
    boll_lower = _safe_float(latest.get("boll_lower"), close * 0.95)
    boll_pct_b = _safe_float(latest.get("boll_pct_b"), 0.5)
    boll_width_pct = _safe_float(latest.get("boll_width_pct"), 50.0)
    atr = _safe_float(latest.get("atr"), close * 0.02)
    atr_pct = _safe_float(latest.get("atr_pct"), 2.0)
    amp_20 = _safe_float(latest.get("amp_20_avg"), atr_pct)
    rsi6 = _safe_float(latest.get("rsi6"), 50.0)
    rsi14 = _safe_float(latest.get("rsi14"), 50.0)
    high_20 = _safe_float(latest.get("high_20"), boll_upper)
    low_20 = _safe_float(latest.get("low_20"), boll_lower)
    dd_250 = _safe_float(latest.get("dd_from_high250"), 0.0)
    top_risk = int(round(_safe_float(latest.get("top_score"), 0.0)))
    bottom_opp = int(round(_safe_float(latest.get("bottom_score"), 0.0)))

    rsi_div = detect_rsi_divergence(ind)
    obv_div = detect_obv_divergence(ind)
    macd_info = detect_macd_signal(ind)
    vp_info = detect_volume_price_pattern(ind)
    fib_info = calc_swing_structure_fib(ind, lookback=60)
    smart_flow = analyze_smart_money_control(ind, benchmark_df=benchmark_df)
    bruce_4in1 = evaluate_bruce_4in1_tech(ind)

    ret_2 = calc_return(ind, 2)
    ret_5 = calc_return(ind, 5)
    ret_20 = calc_return(ind, 20)
    ret_60 = calc_return(ind, 60)
    ret_120 = calc_return(ind, 120)

    rs_20 = rs_60 = None
    if benchmark_df is not None and len(benchmark_df) > 60:
        b_ret_20 = calc_return(benchmark_df, 20)
        b_ret_60 = calc_return(benchmark_df, 60)
        if ret_20 is not None and b_ret_20 is not None:
            rs_20 = ret_20 - b_ret_20
        if ret_60 is not None and b_ret_60 is not None:
            rs_60 = ret_60 - b_ret_60

    # =========================================================================
    # 0. Value Investing Anchor & Acute News Shock Guard (e.g. 603501 豪威集团)
    # =========================================================================
    fund = fundamental or {}
    value_eval = _evaluate_long_term_value(asset_type, fund)

    shock = news_shock or {}
    has_severe_neg = bool(shock.get("has_severe_neg", False))
    # Also detect unexplained 2-day crash > 9% with high volume as acute shock warning
    acute_crash = bool((ret_2 is not None and ret_2 <= -9.0) or (pct_chg <= -8.5))
    if acute_crash and not has_severe_neg and asset_type == "stock":
        shock = {
            **shock,
            "has_severe_neg": True,
            "shock_badge": shock.get("shock_badge") if "🚨" in str(shock.get("shock_badge", "")) else f"🚨 短期异常暴跌警报（近2日 {ret_2:+.1f}%）",
            "shock_advice": shock.get("shock_advice") or "短期出现急跌/跌停级冲击，先核查最新公告与利空原因，切勿在情绪恐慌首日盲目抄底！",
        }
        has_severe_neg = True

    # =========================================================================
    # 1. Three-Cycle State (Explicitly distinguishes Overbought Top vs Healthy Up,
    #    and Oversold Rebound/Washout vs Aimless Downtrend!)
    # =========================================================================
    # Long-term
    long_trend_score = 50
    long_reasons: list[str] = []
    if ma250 is not None:
        if close > ma250 and ma250_slope >= -0.2:
            long_trend_score += 20
            long_reasons.append("站稳年线(MA250)上方")
        elif close > ma250:
            long_trend_score += 10
            long_reasons.append("站上年线整理")
        else:
            long_trend_score -= 14
            long_reasons.append(f"暂处年线下方(距近1年高点回撤 {dd_250:.1f}%)")
    if dd_250 <= -35 and value_eval["score"] >= 62:
        long_trend_score += 10
        long_reasons.append("深度回撤后长线安全边际显著提升")
    long_trend_score = int(np.clip(long_trend_score, 0, 100))

    if value_eval["has_value_data"]:
        long_score = int(round(value_eval["score"] * 0.60 + long_trend_score * 0.40))
        long_reasons.insert(0, f"价值锚 {value_eval['grade']}({value_eval['score']}分)")
    else:
        long_score = long_trend_score

    long_dir = _score_to_dir(long_score)
    long_summary = f"长期{long_dir}（{long_score}分）：" + "；".join(long_reasons) + "。"

    # Medium-term (considers BOTH momentum AND overextension/oversold!)
    mid_score = 50
    mid_reasons: list[str] = []
    if ma60 is not None:
        if close > ma60 and ma60_slope > 0.2:
            mid_score += 16
            mid_reasons.append("运行在60日线上方")
        elif close < ma60 and ma60_slope < -0.2:
            mid_score -= 16
            mid_reasons.append("受压于60日线下方")
        else:
            mid_reasons.append("围绕60日线震荡")
    if "暗盘吸筹" in smart_flow.get("behavior_tag", "") or "高度控盘" in smart_flow.get("behavior_tag", ""):
        mid_score += 12
        mid_reasons.append(smart_flow["behavior_tag"].split("（")[0])
    elif "拉高派发" in smart_flow.get("behavior_tag", "") or "真流出" in smart_flow.get("behavior_tag", ""):
        mid_score -= 14
        mid_reasons.append(smart_flow["behavior_tag"].split("（")[0])
    if "底背离" in macd_info["state"]:
        mid_score += 10
        mid_reasons.append("出现MACD底背离(中期筑底信号)")
    elif "顶背离" in macd_info["state"]:
        mid_score -= 12
        mid_reasons.append("出现MACD顶背离(防中期见顶)")
    if top_risk >= 60:
        mid_score -= 10
        mid_reasons.append(f"中期偏离过高(顶风险{top_risk}分，防回撤)")

    mid_score = int(np.clip(mid_score, 0, 100))
    mid_dir = "⚠️高位防压制" if top_risk >= 62 else ("💎左侧筑底观察" if (bottom_opp >= 55 and not has_severe_neg) else _score_to_dir(mid_score))
    mid_summary = f"中期{mid_dir}（{mid_score}分）：" + "；".join(mid_reasons) + "。"

    # Short-term (explicitly flags Overbought Top & Oversold Rebound instead of blind momentum!)
    short_score = 50
    short_reasons: list[str] = []
    if has_severe_neg:
        short_score = 18
        short_dir = "🚨利空冲击"
        short_reasons.append(shock.get("shock_badge", "突发利空冲击"))
    elif top_risk >= 58 or "放量滞涨" in vp_info["pattern"] or "明涨暗出" in vp_info["pattern"]:
        short_score = max(25, 45 - (top_risk - 50) // 2)
        short_dir = "⚠️涨高防顶"
        short_reasons.append(f"顶风险 {top_risk} 分")
        short_reasons.append(vp_info["pattern"].split(" ", 1)[-1])
    elif bottom_opp >= 52 or "暗盘承接" in vp_info["pattern"] or "地量" in vp_info["pattern"]:
        short_score = min(78, 55 + bottom_opp // 3)
        short_dir = "💎超跌待反弹"
        short_reasons.append(f"底机会 {bottom_opp} 分")
        short_reasons.append(vp_info["pattern"].split(" ", 1)[-1])
        if "底背离" in rsi_div:
            short_reasons.append("RSI底背离")
    else:
        if ma20 and close > ma20 and ma20_slope > 0.1:
            short_score += 14
            short_reasons.append("站稳20日线")
        elif ma20 and close < ma20:
            short_score -= 12
            short_reasons.append("处于20日线下方")
        short_reasons.append(vp_info["pattern"].split(" ", 1)[-1])
        short_score = int(np.clip(short_score, 0, 100))
        short_dir = _score_to_dir(short_score)
    short_summary = f"短期{short_dir}（{short_score}分）：" + "；".join(short_reasons) + "。"

    # =========================================================================
    # 2. Swing-T & Risk Parameters
    # =========================================================================
    if adx >= 25:
        trend_side = "上升趋势" if plus_di >= minus_di else "下跌趋势"
        regime_mode = f"趋势市（{trend_side}，ADX={adx:.1f}）"
        regime_t_rule = (
            "上升趋势明显，底仓拿稳少做正T防卖飞；若顶风险≥60可分批高抛。"
            if plus_di >= minus_di
            else "单边下行中，除非触发深度左侧超跌+暗盘承接，否则不盲目重仓抄底。"
        )
    elif adx <= 20:
        regime_mode = f"震荡市（箱体拉锯，ADX={adx:.1f}）"
        regime_t_rule = "最适合左侧高抛低吸做T：靠近支撑/黄金分割位小仓低吸，靠近压力/上轨高抛。"
    else:
        regime_mode = f"趋势过渡期（ADX={adx:.1f}）"
        regime_t_rule = "结合布林带与暗盘资金流做波段T，留意放量变盘方向。"

    if amp_20 < 1.8:
        t_feasibility = f"不适合日内做T（近20日均振幅 {amp_20:.2f}%，空间偏小，以中长线为主）"
    elif amp_20 <= 3.8:
        t_feasibility = f"适合波段做T（近20日均振幅 {amp_20:.2f}%，建议 3~5 天小波段高抛低吸）"
    else:
        t_feasibility = f"波动活跃（近20日均振幅 {amp_20:.2f}%，做T空间足，单次机动仓建议 ≤ 25%）"

    support_low = round(min(boll_lower, low_20), 3)
    support_high = round(min(close * 0.99, max(boll_lower, ma20 or boll_lower, ma60 or boll_lower)), 3)
    if support_high < support_low:
        support_low, support_high = support_high, support_low
    resist_low = round(max(close * 1.01, min(boll_upper, high_20)), 3)
    resist_high = round(max(boll_upper, high_20), 3)
    stop_loss = round(max(0.01, close - 2.0 * atr), 3)
    stop_loss_pct = (stop_loss / close - 1.0) * 100
    squeeze_hint = "⚠️ 布林带宽压缩至近一年低位，近期随时变盘，紧盯量能方向。" if boll_width_pct <= 20 else ""

    if has_severe_neg:
        t_action = "🚨 利空消息冲击期：暂停低吸做T！等待消息明朗、放量止跌且不再创新低再评估。"
    elif top_risk >= 58 or boll_pct_b >= 0.88 or "明涨暗出" in vp_info["pattern"]:
        t_action = f"🟡 高抛/止盈区（顶风险 {top_risk} 分）：短期涨高或主力暗中派发，有持仓先逢高减仓/做T，严禁追高。"
    elif bottom_opp >= 52 or "暗盘承接" in vp_info["pattern"] or boll_pct_b <= 0.16:
        t_action = f"🟢 左侧低吸观察区（底机会 {bottom_opp} 分）：超跌或出现暗盘下杀承接，左侧可分批小仓低吸（跌破 {stop_loss:.2f} 止损）。"
    else:
        t_action = "⚪ 通道中段：赔率一般，底仓不动，耐心等靠近上下沿或出极端顶底信号再动手。"

    # =========================================================================
    # 3. Left-Side Aware Overall Conclusion (Zero "Up=Good, Down=Bad"!)
    # =========================================================================
    total_score = round(long_score * 0.35 + mid_score * 0.35 + short_score * 0.30)

    if has_severe_neg:
        action_badge = "🚨 突发利空冲击（严禁盲目左侧抄底）"
        overall_advice = f"{shock.get('shock_badge', '')}。{shock.get('shock_advice', '')}"
    elif top_risk >= 58 or "明涨暗出" in vp_info["pattern"] or "放量滞涨" in vp_info["pattern"]:
        action_badge = f"⚠️ 高位超买/见顶风险（顶风险 {top_risk} 分，防压制回调）"
        overall_advice = (
            f"注意不要看到涨了就追！当前已出现高位乖离或「{vp_info['pattern'].split(' ', 1)[-1]}」，"
            "短期面临获利盘压制或主力派发，持仓者建议逢高分批止盈/做T，空仓者耐心等回踩支撑再买。"
        )
    elif value_eval["has_value_data"] and value_eval["score"] >= 70 and (bottom_opp >= 42 or mid_score < 50):
        action_badge = f"💎 优质价值左侧击球区（价值 {value_eval['score']} 分 / 底机会 {bottom_opp} 分）"
        overall_advice = (
            f"优质白马/龙头遭遇回调（{value_eval['grade']}），中长线赔率极高！"
            f"{'主力已现暗盘吸筹迹象，' if smart_flow.get('accum_days_10', 0) >= 1 else ''}适合左侧分批定投建仓，越近强支撑越有性价比。"
        )
    elif bottom_opp >= 55 or ("暗盘承接" in vp_info["pattern"] and dd_250 <= -15):
        action_badge = f"💎 左侧超跌/主力震仓机会（底机会 {bottom_opp} 分）"
        overall_advice = (
            f"该标的短期跌透或出现「{smart_flow.get('behavior_tag', '暗盘承接')}」，具备明显超跌反弹需求！"
            "左侧风格可在支撑区轻仓试探分批低吸，以 2×ATR 作为防守底线。"
        )
    elif long_score >= 60 and mid_score >= 60 and top_risk < 50:
        action_badge = "🟢 健康多头趋势（未过热，可持底仓/回调低吸）"
        overall_advice = "长中期结构健康且尚未达到过热顶部，底仓安心持有；左侧交易者勿追红盘，等缩量回踩20日线或黄金分割位再加仓。"
    elif "真流出" in smart_flow.get("behavior_tag", "") and value_eval["score"] < 55:
        action_badge = "🔴 阴跌无度/主力真流出（建议回避）"
        overall_advice = "基本面护城河一般且主力资金持续真流出（下跌放量无承接），属于阴跌无度类型，切勿盲目接飞刀。"
    else:
        action_badge = "⚪ 震荡整理（等极端顶底或围绕箱体做T）"
        overall_advice = (
            f"当前顶风险 {top_risk} 分、底机会 {bottom_opp} 分，处于中间震荡区。"
            "左侧交易讲究耐心：靠近支撑区再低吸，靠近压力区再高抛，中间位置多看少动。"
        )

    # =========================================================================
    # 4. Dual-Layer Conditional Probability Forecast (1D / 1W / 1M / 3M)
    # =========================================================================
    if bottom_opp >= 48:
        f_mask = ind["bottom_score"] >= 48
        f_label = "历史相似超跌/左侧底区"
    elif top_risk >= 48:
        f_mask = ind["top_score"] >= 48
        f_label = "历史相似高位/过热顶区"
    else:
        f_mask = (ind["close"] > ind["ma60"]) if (ma60 and close > ma60) else (ind["close"] <= ind["ma60"])
        f_label = "常规趋势环境"
    forecast_table = forecast_price_intervals(ind, condition_mask=f_mask, condition_label=f_label)

    # =========================================================================
    # 5. Portfolio Holding P&L Card
    # =========================================================================
    holding = None
    if shares > 0 and cost_price > 0:
        market_value = close * shares
        cost_value = cost_price * shares
        pnl_amount = market_value - cost_value
        pnl_pct = (close / cost_price - 1.0) * 100
        protect_price = round(max(cost_price * 1.02, stop_loss), 3) if pnl_pct >= 12 else stop_loss
        if has_severe_neg:
            pos_advice = f"当前盈亏 {pnl_pct:+.1f}%，但遭遇重大利空消息冲击！严禁急跌中补仓摊平，先核查公告基本面是否恶化，反抽减仓控风险。"
        elif pnl_pct >= 20 and top_risk >= 55:
            pos_advice = f"当前浮盈 {pnl_pct:+.1f}% 且顶风险高达 {top_risk} 分，强烈建议先止盈锁定 30% 利润，其余底仓保护线上移至 {protect_price}。"
        elif pnl_pct <= -10 and (value_eval["score"] >= 70 or bottom_opp >= 55):
            pos_advice = f"当前浮亏 {pnl_pct:+.1f}%，但已进入高性价比左侧区间(底机会 {bottom_opp} 分 / 价值 {value_eval['score']} 分)，不建议底部恐慌割肉，可在支撑区用小仓做T逐步降成本。"
        elif pnl_pct <= -10:
            pos_advice = f"当前浮亏 {pnl_pct:+.1f}% 且暂未出明确止跌暗盘信号，切忌盲目补仓，先看 {stop_loss} 防守位或等底背离再动。"
        else:
            pos_advice = f"当前盈亏 {pnl_pct:+.1f}% 在成本线附近，底仓按计划拿稳，以 {stop_loss} 为防守线，靠近支撑/压力区做波段T。"
        holding = {
            "cost_price": cost_price,
            "shares": shares,
            "cost_value": cost_value,
            "market_value": market_value,
            "pnl_amount": pnl_amount,
            "pnl_pct": pnl_pct,
            "protect_price": protect_price,
            "advice": pos_advice,
        }

    # =========================================================================
    # 6. Top/Bottom & Orthogonal 10-Dimension Table
    # =========================================================================
    top_bot_marks = {
        "top_risk": top_risk,
        "bottom_opp": bottom_opp,
        "top_marks": ind.loc[ind["hist_top_mark"], ["date", "high", "close"]].tail(30),
        "bottom_marks": ind.loc[ind["hist_bottom_mark"], ["date", "low", "close"]].tail(30),
    }

    metrics_rows = [
        {"维度": "顶底雷达", "指标": "自适应顶部风险 / 底部机会", "当前值": f"顶风险 {top_risk} 分 | 底机会 {bottom_opp} 分", "状态": "⚠️高顶风险" if top_risk >= 55 else ("💎左侧底区" if bottom_opp >= 55 else "中间区域"), "新手解读": "按本标的自身波动率校准，防止涨高追顶、辅助超跌低吸"},
        {"维度": "暗盘控盘", "指标": "主力控盘度 & 暗盘意图", "当前值": f"控盘 {smart_flow.get('control_score', 50)} 分 | {smart_flow.get('behavior_tag', '-')}", "状态": f"涨跌量比 {smart_flow.get('up_dn_vol_ratio', 1.0)}", "新手解读": f"近10日暗吸 {smart_flow.get('accum_days_10', 0)} 次 / 暗出 {smart_flow.get('distrib_days_10', 0)} 次，区分洗盘与真出货"},
        {"维度": "资金流向", "指标": "暗盘资金连续流向 & 回测", "当前值": f"{smart_flow.get('curr_label', '-')} | CMF20={smart_flow.get('cmf_20', 0):+.1f}%", "状态": "净流入" if smart_flow.get("streak_days", 0) > 0 else "净流出", "新手解读": smart_flow.get("hist_text", "")},
        {"维度": "量价关系", "指标": "显性量价形态", "当前值": vp_info["pattern"], "状态": "偏多/洗盘" if ("🟢" in vp_info["pattern"] or "🎯" in vp_info["pattern"]) else ("警惕/派发" if ("🚨" in vp_info["pattern"] or "🔴" in vp_info["pattern"]) else "中性"), "新手解读": vp_info["meaning"]},
        {"维度": "消息冲击", "指标": "个股近期新闻/公告排雷", "当前值": shock.get("shock_badge", "无异常消息"), "状态": "🚨高危" if has_severe_neg else "正常", "新手解读": shock.get("shock_advice", "无重大异常消息")},
        {"维度": "中期动能", "指标": "MACD (12,26,9)", "当前值": f"{macd_info['state']} | {macd_info['detail']}", "状态": "偏多" if macd_info.get("is_bullish") == "True" else "偏空", "新手解读": "看金叉死叉、红绿柱缩脚拐点与顶底背离"},
        {"维度": "波段结构", "指标": "高低点结构 & 黄金分割", "当前值": f"{fib_info['structure']} | 0.382={fib_info['fib_382']} / 0.618={fib_info['fib_618']}", "状态": f"波段位置 {fib_info.get('pos_pct', 50)}%", "新手解读": fib_info["summary"]},
        {"维度": "均线周期", "指标": "MA20 / MA60 / MA250", "当前值": f"20={ma20:.2f} | 60={ma60:.2f} | 250={ma250:.2f}" if (ma20 and ma60 and ma250) else "部分均线不足", "状态": f"年高回撤 {dd_250:.1f}%", "新手解读": "用于锚定短中长趋势方向与回调支撑"},
        {"维度": "行情性质", "指标": "ADX(14) & 振幅/ATR", "当前值": f"ADX={adx:.1f} | 均振幅 {amp_20:.2f}% | 止损 {stop_loss:.2f}", "状态": "震荡做T" if adx <= 20 else "趋势市", "新手解读": f"ADX<20宜高抛低吸；2×ATR防守位 {stop_loss:.2f} ({stop_loss_pct:.1f}%)"},
        {"维度": "相对大盘", "指标": "超额收益(vs沪深300) & OBV", "当前值": f"20日 {rs_20:+.1f}% | 60日 {rs_60:+.1f}% | {obv_div}" if (rs_20 is not None and rs_60 is not None) else obv_div, "状态": "抗跌/跑赢" if (rs_20 is not None and rs_20 > 2) else "跟随/跑输", "新手解读": "下跌市抗跌跑赢大盘说明有主力护盘"},
    ]

    return {
        "ok": True,
        "symbol": symbol,
        "name": name,
        "asset_type": asset_type,
        "asset_type_label": ASSET_TYPE_LABELS.get(asset_type, asset_type),
        "date": date_str,
        "close": close,
        "pct_chg": pct_chg,
        "total_score": total_score,
        "top_risk": top_risk,
        "bottom_opp": bottom_opp,
        "top_bot_marks": top_bot_marks,
        "action_badge": action_badge,
        "overall_advice": overall_advice,
        "value_eval": value_eval,
        "news_shock": shock,
        "short": {"dir": short_dir, "score": short_score, "summary": short_summary},
        "medium": {"dir": mid_dir, "score": mid_score, "summary": mid_summary},
        "long": {"dir": long_dir, "score": long_score, "summary": long_summary},
        "fundamental": fund,
        "fundamental_tag": value_eval["summary"],
        "vp_pattern": vp_info,
        "macd_info": macd_info,
        "fib_info": fib_info,
        "smart_flow": smart_flow,
        "bruce_4in1": bruce_4in1,
        "forecast_table": forecast_table,
        "swing_t": {
            "regime_mode": regime_mode,
            "regime_t_rule": regime_t_rule,
            "t_feasibility": t_feasibility,
            "support_zone": (support_low, support_high),
            "resistance_zone": (resist_low, resist_high),
            "stop_loss": stop_loss,
            "stop_loss_pct": stop_loss_pct,
            "t_action": t_action,
            "squeeze_hint": squeeze_hint,
            "adx": adx,
            "amp_20": amp_20,
        },
        "holding": holding,
        "returns": {"2d": ret_2, "5d": ret_5, "20d": ret_20, "60d": ret_60, "120d": ret_120},
        "metrics_table": metrics_rows,
        "df": ind,
    }


def _evaluate_long_term_value(asset_type: str, fund: dict[str, Any]) -> dict[str, Any]:
    if asset_type != "stock" or not fund or len(fund) <= 1:
        return {"has_value_data": False, "score": 50, "grade": "无独立财报（按指数/ETF周期看）", "summary": "非个股或暂无完整财报，请结合行业周期与顶底评分判断。"}

    score = 50
    highlights: list[str] = []
    risks: list[str] = []

    pe = _safe_float(fund.get("pe_ttm"))
    pe_5y = _safe_float(fund.get("pe_ttm_5y_pct"))
    pb_5y = _safe_float(fund.get("pb_5y_pct"))
    roe_3y = _safe_float(fund.get("roe_3y_avg"))
    roe_est = _safe_float(fund.get("roe_est_annual") or fund.get("roe"))
    ocf_np = _safe_float(fund.get("ocf_to_np"))
    rev_yoy = _safe_float(fund.get("revenue_yoy"))
    prof_yoy = _safe_float(fund.get("profit_yoy"))

    roe_ref = roe_3y if roe_3y is not None else roe_est
    if roe_ref is not None:
        if roe_ref >= 18:
            score += 22
            highlights.append(f"极强盈利护城河(ROE {roe_ref:.1f}%)")
        elif roe_ref >= 12:
            score += 14
            highlights.append(f"盈利能力优良(ROE {roe_ref:.1f}%)")
        elif roe_ref >= 8:
            score += 4
        elif roe_ref < 5:
            score -= 14
            risks.append(f"ROE偏低({roe_ref:.1f}%)")

    if pe is not None and pe < 0:
        score -= 22
        risks.append("当前处于亏损状态(PE<0)")
    else:
        if pe_5y is not None:
            if pe_5y <= 25:
                score += 18
                highlights.append(f"5年PE低估区({pe_5y:.0f}%分位)")
            elif pe_5y <= 45:
                score += 10
                highlights.append(f"5年PE合理偏低({pe_5y:.0f}%分位)")
            elif pe_5y >= 80:
                score -= 12
                risks.append(f"5年PE偏贵({pe_5y:.0f}%分位)")
        if pb_5y is not None:
            if pb_5y <= 25:
                score += 8
            elif pb_5y >= 85:
                score -= 8

    if ocf_np is not None:
        if ocf_np >= 80:
            score += 8
            highlights.append(f"现金流健康(净现比{ocf_np:.0f}%)")
        elif ocf_np < 30:
            score -= 6
            risks.append(f"现金流偏弱(净现比{ocf_np:.0f}%)")

    if prof_yoy is not None:
        if prof_yoy >= 15:
            score += 8
            highlights.append(f"净利高增({prof_yoy:+.1f}%)")
        elif prof_yoy < -25:
            score -= 10
            risks.append(f"净利明显下滑({prof_yoy:+.1f}%)")
    if rev_yoy is not None and rev_yoy < -15:
        score -= 5
        risks.append(f"营收萎缩({rev_yoy:+.1f}%)")

    score = int(np.clip(score, 0, 100))
    if score >= 75:
        grade = "A级（优质高性价比价值股）"
    elif score >= 62:
        grade = "B级（质地良好/估值合理）"
    elif score >= 45:
        grade = "C级（基本面中性/偏周期波段）"
    else:
        grade = "D级（基本面偏弱/谨慎长持）"

    parts = []
    if highlights:
        parts.append("亮点：" + "、".join(highlights))
    if risks:
        parts.append("注意：" + "、".join(risks))
    return {"has_value_data": True, "score": score, "grade": grade, "summary": "；".join(parts) if parts else "基本面均衡。"}


def _score_to_dir(score: int) -> str:
    if score >= 62:
        return "偏强"
    if score <= 42:
        return "偏弱"
    return "震荡"


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if val is None or pd.isna(val):
        return default
    try:
        return float(val)
    except Exception:
        return default
