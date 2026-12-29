"""Page 1: Daily Decision Overview (V4.5 Cloud-Ready: Broad Support/Resistance + Full Portfolio 3-Cycle & Support/Resistance)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from data.db import list_portfolio
from data.fetcher import fetch_any_asset_kline, fetch_stock_fundamental
from engine.asset_analyzer import analyze_asset


def render_overview_page(
    regime: dict,
    indices_matrix: pd.DataFrame,
    style_summary: str,
    external_macro: dict,
    macro_events: dict,
    policy_news: list[dict],
    sector_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    trading_style: str = "left",
    bruce_layers: dict | None = None,
) -> None:
    st.header("每日决策总览（V4.5 · 左侧 + 三层资金追踪）")
    st.caption("先看大盘支撑/压力与三层资金水位 → 再看六大指数全景 → 重点核对你的持仓短/中/长线评估与支撑压力位。")

    if not regime.get("ok"):
        st.warning(regime.get("error", "云端首次启动尚未拉取缓存，请先点击左侧边栏「🔄 一键同步真实数据」（约 30 秒）。"))
        return

    # 1. Top 5 executive metric cards (including Broad Market Support & Resistance!)
    sup_z = regime.get("support_zone", (0, 0))
    res_z = regime.get("resistance_zone", (0, 0))
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric(
            label=f"基准 {regime['index_name']} ({regime['date']})",
            value=f"{regime['close']:.2f}",
            delta=f"{regime['pct_chg']:+.2f}%",
        )
    with c2:
        st.metric(
            label=f"{regime['index_name']} 支撑位 / 压力位",
            value=f"{sup_z[0]:.0f} / {res_z[1]:.0f}",
            delta=f"支撑区 {sup_z[0]:.0f}~{sup_z[1]:.0f} | 压力区 {res_z[0]:.0f}~{res_z[1]:.0f}",
            delta_color="off",
        )
    with c3:
        st.metric(
            label="自适应顶底评分（0~100）",
            value=f"底{regime['bottom_score']} / 顶{regime['top_score']}",
            delta=f"连续冰点 {regime.get('ice_point_days', 0)} 天",
            delta_color="off",
        )
    with c4:
        st.metric(
            label="建议中长线底仓",
            value=regime["position_range"],
            delta=f"估值：{regime['val_bucket'].split('（')[0]}",
            delta_color="off",
        )
    with c5:
        ev_lvl = (macro_events or {}).get("risk_level", "⚪ 宏观常规期")
        ext_score = (external_macro or {}).get("score", 50)
        st.metric(
            label="宏观事件与外围扰动",
            value=ev_lvl.split(" ")[0] + " " + ev_lvl.split(" ")[-1][:6],
            delta=f"外围评分 {ext_score}/100",
            delta_color="off",
        )

    st.info(f"**今日简易结论（{'左侧交易优先' if trading_style == 'left' else '右侧趋势优先'}）**：{regime['headline_advice']}")
    if regime.get("val_evidence"):
        st.caption(f"📐 **估值依据说明**：{regime['val_evidence']} ｜ **大盘防守参考线(2×ATR)**：`{regime.get('defense_level', '-')}`")

    # Bruce 3-Layer Compact Strip
    if bruce_layers:
        b1, b2, b3 = st.columns(3)
        b1.metric("① 环境层水位(月/季·慢变量)", bruce_layers["env"]["water_short"], delta="估值×国债 / DR007 / 汇率", delta_color="off")
        st_s = bruce_layers["struct"]["four_sentences"]["① 状态"]
        b2.metric("② 结构层状态(周·中变量)", st_s.split("（")[0][:14], delta="总市值GDP / ERP±2σ / IF基差 / ETF份额", delta_color="off")
        bp = bruce_layers["vol"].get("breadth_pct")
        ag = bruce_layers["vol"].get("amt_gap_pt")
        b3.metric(
            "③ 波动层(日·14天窗口)",
            f"广度 {bp:.1f}%" if bp is not None else "待同步",
            delta=f"额价差 {ag:+.1f}pt（{'警惕假红' if (ag and ag >= 15) else '结构正常'}）" if ag is not None else "广度/TRIN/双口径PCR",
            delta_color="off",
        )

    if macro_events and ("高压" in macro_events.get("risk_level", "") or "高扰动" in macro_events.get("risk_level", "")):
        st.warning(f"📅 **{macro_events['risk_level']}**：{macro_events['risk_summary']}")

    # 2. Six Core Indices Panoramic Matrix (WITH Support & Resistance for EVERY index!)
    st.subheader("六大核心指数全景矩阵（含创业板、科创50 + 支撑位 / 压力位）")
    if not indices_matrix.empty:
        st.caption(f"🧭 **市场风格与左侧赔率**：{style_summary}")
        cols_idx = [
            c for c in ["指数", "代表风格", "最新点位", "今日%", "支撑位", "压力位", "短线状态", "中线趋势", "长线趋势", "顶部风险", "底部机会", "一句话建议"]
            if c in indices_matrix.columns
        ]
        st.dataframe(indices_matrix[cols_idx], width="stretch", hide_index=True)

    # 3. FULL-WIDTH My Portfolio / Watchlist Daily Assessment (Short / Medium / Long + Support & Resistance!)
    st.divider()
    st.subheader("💼 我的持仓 / 自选今日全景评估（短 / 中 / 长线 + 支撑位 / 压力位）")
    pf = list_portfolio()
    if pf.empty:
        st.caption("尚未录入持仓或自选，请前往「4. 持仓管理与标的体检」添加或导入备份。")
    else:
        rows = []
        total_mv = 0.0
        total_cost = 0.0
        for item in pf.itertuples(index=False):
            df_a = fetch_any_asset_kline(item.symbol, item.asset_type, force=False)
            if df_a.empty:
                rows.append(
                    {
                        "名称": f"{item.name}({item.symbol})",
                        "现价": None,
                        "今日%": None,
                        "持仓盈亏": "待同步",
                        "短线评估": "待同步",
                        "中线评估": "待同步",
                        "长线评估": "待同步",
                        "支撑位(低吸)": "-",
                        "压力位(高抛)": "-",
                        "止损位": "-",
                        "暗盘与操作提示": "请去第4页刷新或点左侧同步",
                    }
                )
                continue
            fund_a = fetch_stock_fundamental(item.symbol, force=False) if item.asset_type == "stock" else None
            diag = analyze_asset(
                symbol=item.symbol,
                name=item.name,
                asset_type=item.asset_type,
                df=df_a,
                benchmark_df=benchmark_df,
                fundamental=fund_a,
                cost_price=item.cost_price,
                shares=item.shares,
                trading_style=trading_style,
            )
            if not diag.get("ok"):
                continue
            pnl_str = "观察"
            if diag["holding"]:
                h = diag["holding"]
                total_mv += h["market_value"]
                total_cost += h["cost_value"]
                pnl_str = f"{h['pnl_pct']:+.1f}% ({h['pnl_amount']:+.0f}元)"

            sw = diag["swing_t"]
            ve = diag["value_eval"]
            fmt = "{:.2f}" if diag["close"] >= 20 else "{:.3f}"
            sup_str = f"{fmt.format(sw['support_zone'][0])} ~ {fmt.format(sw['support_zone'][1])}"
            res_str = f"{fmt.format(sw['resistance_zone'][0])} ~ {fmt.format(sw['resistance_zone'][1])}"
            stop_str = f"{fmt.format(sw['stop_loss'])}"

            long_tag = f"{diag['long']['dir']}({diag['long']['score']})"
            if ve["has_value_data"]:
                long_tag += f"·价{ve['grade'][:2]}"

            t_hint = sw["t_action"].split("：")[0]
            rows.append(
                {
                    "名称": f"{item.name}({item.symbol})",
                    "现价": round(diag["close"], 2 if diag["close"] >= 20 else 3),
                    "今日%": round(diag["pct_chg"], 2),
                    "持仓盈亏": pnl_str,
                    "短线评估": f"{diag['short']['dir']}({diag['short']['score']})",
                    "中线评估": f"{diag['medium']['dir']}({diag['medium']['score']})",
                    "长线评估": long_tag,
                    "支撑位(低吸)": sup_str,
                    "压力位(高抛)": res_str,
                    "止损位": stop_str,
                    "暗盘与操作提示": f"{diag['smart_flow'].get('behavior_tag', '').split('（')[0]} | {t_hint}",
                }
            )

        if total_cost > 0:
            tot_pnl = total_mv - total_cost
            tot_pct = (total_mv / total_cost - 1.0) * 100
            m1, m2, m3 = st.columns(3)
            m1.metric("持仓总市值", f"¥{total_mv:,.0f}")
            m2.metric("持仓总成本", f"¥{total_cost:,.0f}")
            m3.metric("总浮动盈亏", f"¥{tot_pnl:+,.0f}", delta=f"{tot_pct:+.2f}%")

        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption("💡 支撑位靠近可考虑分批低吸做T，压力位靠近可考虑高抛减仓；详细 K 线与股东筹码请点左侧「4. 持仓管理与标的体检」。")

    # 4. Dual-Layer 1D/1W/1M/3M Probability Intervals
    fc = regime.get("forecast_table", [])
    if fc:
        st.subheader(f"{regime['index_name']} 未来 1天 / 1周 / 1个月 / 3个月 概率点位区间（条件 vs 基准）")
        st.dataframe(pd.DataFrame(fc), width="stretch", hide_index=True)

    # 5. Macro Calendar (30d) + 34-Sector Quick View
    with st.expander("🌍 未来 30 天重磅宏观日历（美联储/CPI/地缘）与 34 行业主力资金速览", expanded=False):
        ec1, ec2 = st.columns([1.15, 1.25])
        with ec1:
            st.markdown("**未来 30 天（一个月内）重磅宏观日历**")
            cal = (macro_events or {}).get("calendar", [])
            if cal:
                cdf = pd.DataFrame(cal[:12])[["时间", "倒计时", "地区", "事件", "前值/预期/今值", "市场影响评估"]]
                st.dataframe(cdf, width="stretch", hide_index=True)
            else:
                st.caption("暂无未来30天宏观事件缓存。")
        with ec2:
            st.markdown("**34 行业左侧机会与主力资金 Top 8**")
            if sector_df is not None and not sector_df.empty:
                cols_s = ["板块", "对应ETF", "今日涨跌%", "5日主力(亿)", "顶部风险", "底部机会", "阶段标签"]
                st.dataframe(sector_df.head(8)[cols_s], width="stretch", hide_index=True)
            else:
                st.caption("暂无板块缓存，点击左侧同步即可加载。")
