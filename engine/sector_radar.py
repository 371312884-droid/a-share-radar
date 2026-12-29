"""V3 Industry & Sector Rotation Radar (34 Core ETFs incl. Battery & Gold):
- Cross-verifies REAL THS multi-day industry main-force net flow (1d/5d/10d/20d)
- Fixes the V2 Pharma bug (blocks 'Mainline' tag when 5d/10d real institutional flow is negative!)
- Adds Adaptive Top Risk & Bottom Opportunity scores + Left-Side Reversal detection
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from data.fetcher import CORE_SECTOR_ETFS
from engine.asset_analyzer import analyze_asset
from engine.indicators import add_technical_indicators, calc_percentile, calc_return


def _match_ths_flow(ths_kw: str, ths_flow_multi: dict[str, dict[str, float]] | None) -> dict[str, float | None]:
    if not ths_kw or not ths_flow_multi:
        return {"flow_1d": None, "flow_5d": None, "flow_10d": None, "flow_20d": None}
    kws = [k.strip() for k in ths_kw.split("|") if k.strip()]
    matched = [vals for ind_name, vals in ths_flow_multi.items() if any(k in ind_name for k in kws)]
    if not matched:
        return {"flow_1d": None, "flow_5d": None, "flow_10d": None, "flow_20d": None}
    out: dict[str, float | None] = {}
    for k in ("flow_1d", "flow_5d", "flow_10d", "flow_20d"):
        vals = [m[k] for m in matched if k in m and m[k] is not None]
        out[k] = round(float(sum(vals)), 2) if vals else None
    return out


def build_sector_radar(
    sector_dfs: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame | None = None,
    ths_flow_multi: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    if not sector_dfs:
        return pd.DataFrame()

    # Build aligned amount matrix for crowding (turnover share percentile)
    amount_series = {}
    for meta in CORE_SECTOR_ETFS:
        sym = meta["symbol"]
        df = sector_dfs.get(sym)
        if df is not None and not df.empty and "amount" in df.columns:
            s = df[["date", "amount"]].dropna().drop_duplicates("date").set_index("date")["amount"].astype(float)
            if not s.empty:
                amount_series[sym] = s

    amount_panel = pd.DataFrame(amount_series).sort_index().ffill(limit=3)
    total_amount = amount_panel.sum(axis=1).replace(0, np.nan)
    share_panel = amount_panel.div(total_amount, axis=0) * 100.0
    share_5d = share_panel.rolling(5, min_periods=2).mean()

    rows: list[dict[str, Any]] = []
    for meta in CORE_SECTOR_ETFS:
        sym = meta["symbol"]
        df = sector_dfs.get(sym)
        if df is None or len(df) < 30:
            continue

        ind = add_technical_indicators(df)
        diag = analyze_asset(
            symbol=sym,
            name=meta["name"],
            asset_type="sector",
            df=ind,
            benchmark_df=benchmark_df,
        )
        if not diag.get("ok"):
            continue

        ret_5 = calc_return(ind, 5)
        ret_20 = calc_return(ind, 20)
        ret_60 = calc_return(ind, 60)
        ret_120 = calc_return(ind, 120)

        crowding_pct = 50.0
        crowding_share = 0.0
        if sym in share_5d.columns:
            s_col = share_5d[sym].dropna()
            if not s_col.empty:
                crowding_share = float(s_col.iloc[-1])
                p = calc_percentile(s_col, window=250)
                if p is not None:
                    crowding_pct = p

        amt_5 = ind["amount"].tail(5).mean()
        amt_20 = ind["amount"].tail(20).mean()
        amt_ratio = float(amt_5 / amt_20) if (pd.notna(amt_5) and pd.notna(amt_20) and amt_20 > 0) else 1.0

        # Real THS industry main-force flow (1d/5d/10d/20d)
        tf = _match_ths_flow(meta.get("ths_kw", ""), ths_flow_multi)
        f1, f5, f10, f20 = tf["flow_1d"], tf["flow_5d"], tf["flow_10d"], tf["flow_20d"]
        sf = diag["smart_flow"]

        # Honest multi-day capital flow summary
        if f5 is not None and f10 is not None:
            if f5 > 3 and f10 > 0:
                flow_tag = f"🟢 主力持续流入(5日{f5:+.1f}亿)"
            elif f5 < -5 and f10 < -5:
                flow_tag = f"🔴 主力持续流出(5日{f5:+.1f}亿)"
            elif f1 is not None and f1 > 5 and f5 < -3:
                flow_tag = f"🟡 今日回流/5日仍出({f1:+.1f}/{f5:+.1f}亿)"
            elif f5 < -3:
                flow_tag = f"🟠 5日主力净流出({f5:+.1f}亿)"
            else:
                flow_tag = f"⚪ 资金均衡(5日{f5:+.1f}亿)"
        else:
            flow_tag = sf.get("behavior_tag", "资金平稳").split("（")[0]

        rows.append(
            {
                "代码": sym,
                "板块": meta["name"],
                "对应ETF": meta["etf_name"],
                "风格大类": meta["group"],
                "最新价": round(diag["close"], 3),
                "今日涨跌%": round(diag["pct_chg"], 2),
                "5日%": round(ret_5, 2) if ret_5 is not None else np.nan,
                "20日%": round(ret_20, 2) if ret_20 is not None else np.nan,
                "60日%": round(ret_60, 2) if ret_60 is not None else np.nan,
                "120日%": round(ret_120, 2) if ret_120 is not None else np.nan,
                "1日主力(亿)": f1,
                "5日主力(亿)": f5,
                "10日主力(亿)": f10,
                "20日主力(亿)": f20,
                "拥挤度分位%": round(crowding_pct, 1),
                "成交占比%": round(crowding_share, 2),
                "量能比(5/20日)": round(amt_ratio, 2),
                "资金动向": flow_tag,
                "暗盘特征": sf.get("behavior_tag", "").split("（")[0],
                "顶部风险": diag["top_risk"],
                "底部机会": diag["bottom_opp"],
                "短期": diag["short"]["dir"],
                "中期": diag["medium"]["dir"],
                "长期": diag["long"]["dir"],
                "短期分": diag["short"]["score"],
                "中期分": diag["medium"]["score"],
                "长期分": diag["long"]["score"],
                "综合分": diag["total_score"],
                "ADX": round(diag["swing_t"]["adx"], 1),
            }
        )

    if not rows:
        return pd.DataFrame()

    res = pd.DataFrame(rows)
    for col, rps_col in [("20日%", "RPS20"), ("60日%", "RPS60"), ("120日%", "RPS120")]:
        res[rps_col] = (res[col].rank(pct=True) * 100).round(1)

    res["趋势强度"] = (
        res["RPS20"].fillna(50) * 0.35
        + res["RPS60"].fillna(50) * 0.45
        + res["综合分"].fillna(50) * 0.20
    ).round(1)

    records = res.to_dict("records")
    for rec in records:
        rps20 = rec["RPS20"] if pd.notna(rec["RPS20"]) else 50
        rps60 = rec["RPS60"] if pd.notna(rec["RPS60"]) else 50
        crowd = rec["拥挤度分位%"]
        top_r = rec["顶部风险"]
        bot_o = rec["底部机会"]
        f5 = rec["5日主力(亿)"]
        f10 = rec["10日主力(亿)"]
        f1 = rec["1日主力(亿)"]

        # Hard institutional flow veto: persistent 5d & 10d real outflow NEVER gets '主线启动'!
        persistent_outflow = (f5 is not None and f5 < -5.0) and (f10 is not None and f10 < -5.0)
        flow_positive = (f5 is not None and f5 > 0) or (f5 is None and "吸筹" in rec["暗盘特征"])

        if top_r >= 58 or ((rps20 >= 70 or rps60 >= 75) and crowd >= 75):
            rec["阶段标签"] = "🚨 高位过热/见顶警惕"
            rec["简易结论"] = f"涨高且拥挤(顶风险{top_r}分/拥挤度{crowd:.0f}%)，已有持仓逢高减仓或做T，切忌追高。"
        elif persistent_outflow and rps60 >= 55:
            rec["阶段标签"] = "⚠️ 反弹但主力流出（防诱多）"
            rec["简易结论"] = (
                f"虽阶段走势抗跌{'且今日回流' if (f1 and f1 > 3) else ''}，但近5日/10日真实主力合计净流出({f5:+.1f}/{f10:+.1f}亿)，"
                "先按存量博弈/反弹对待，等主力连续回流再重仓。"
            )
        elif bot_o >= 52 or (crowd <= 30 and (bot_o >= 40 or "暗盘吸筹" in rec["暗盘特征"]) and (rec["20日%"] or 0) < -3):
            rec["阶段标签"] = "💎 左侧超跌/冰点潜伏"
            rec["简易结论"] = f"跌透且交易冷清(底机会{bot_o}分/拥挤度{crowd:.0f}%)，具备高赔率左侧反弹潜质，适合分批低吸潜伏。"
        elif rps60 >= 60 and crowd < 75 and rec["中期分"] >= 55 and flow_positive:
            rec["阶段标签"] = "🟢 主线启动（强且资金真流入）"
            rec["简易结论"] = "中长期强势、交易尚未过热且主力真实净流入，优先关注的核心主线，回踩支撑低吸。"
        elif rps60 < 45 and rec["中期分"] < 48 and bot_o < 45:
            rec["阶段标签"] = "🔴 弱势阴跌（暂回避）"
            rec["简易结论"] = "资金持续流失且未到超跌冰点，暂回避观望。"
        else:
            rec["阶段标签"] = "⚪ 震荡轮动（观察）"
            rec["简易结论"] = "多空均衡，等出现左侧冰点或主力连续回流信号再动手。"

    final_df = pd.DataFrame(records).sort_values(["底部机会", "趋势强度"], ascending=[False, False]).reset_index(drop=True)
    return final_df
