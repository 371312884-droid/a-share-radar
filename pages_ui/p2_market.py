"""Page 2: Broad Market 6-Index Monitor, Adaptive Top/Bottom Calibration & Macro Event Radar."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


def render_market_page(
    regime: dict,
    indices_matrix: pd.DataFrame,
    style_summary: str,
    external_macro: dict,
    macro_events: dict,
    policy_news: list[dict],
    bruce_layers: dict | None = None,
) -> None:
    st.header(f"大盘周期与资金追踪监控 V4 — 当前细看：{regime.get('index_name', '沪深300')}")
    st.caption("集成布鲁斯三层资金追踪（环境层DR007 / 结构层ERP±2σ与IF基差 / 波动层假红额价差与双口径PCR）+ 周/日四合一技术与自适应顶底校准。")

    if not indices_matrix.empty:
        st.subheader("六大核心指数全景对比（含创业板、科创50 + 各自顶底分）")
        st.caption(f"🧭 {style_summary}（可在左侧边栏切换下方深度拆解的基准指数）")
        cols_idx = [
            c for c in ["指数", "代表风格", "最新点位", "今日%", "20日%", "支撑位", "压力位", "短线状态", "中线趋势", "长线趋势", "顶部风险", "底部机会", "一句话建议"]
            if c in indices_matrix.columns
        ]
        st.dataframe(indices_matrix[cols_idx], width="stretch", hide_index=True)

    if not regime.get("ok"):
        st.warning(regime.get("error", "请先点击左侧「一键同步真实数据」。"))
        return

    st.divider()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("自适应底部机会 / 顶部风险", f"底 {regime['bottom_score']} / 顶 {regime['top_score']}", delta=f"连续冰点 {regime.get('ice_point_days', 0)} 天", delta_color="off")
    k2.metric("极值底灯 / 顶灯数", f"底 {regime['bottom_votes']} / 顶 {regime['top_votes']}", delta=f"共 {regime['total_indicators']} 维", delta_color="off")
    k3.metric("暗盘控盘 / 量价", regime["smart_flow"].get("behavior_tag", "-").split("（")[0], delta=f"控盘 {regime['smart_flow'].get('control_score', 50)} 分", delta_color="off")
    k4.metric("估值定位 × 性质", regime["val_bucket"].split("（")[0], delta=regime["market_style"], delta_color="off")

    st.info(f"**大盘综合建议**：{regime['headline_advice']}")
    sup_z = regime.get("support_zone", (0, 0))
    res_z = regime.get("resistance_zone", (0, 0))
    st.caption(
        f"🎯 **{regime['index_name']} 关键点位**：支撑区 `{sup_z[0]:.1f} ~ {sup_z[1]:.1f}` ｜ "
        f"压力区 `{res_z[0]:.1f} ~ {res_z[1]:.1f}` ｜ 2×ATR 防守参考 `{regime.get('defense_level', '-')}`"
    )
    if regime.get("val_evidence"):
        st.caption(f"📐 **当前指数估值判定依据**：{regime['val_evidence']}")
    if regime["smart_flow"].get("ok"):
        st.caption(f"💰 **大盘暗盘资金连续流向统计**：{regime['smart_flow']['hist_text']}")

    # =========================================================================
    # Bruce 3-Layer Capital-Tracking System (Ep.43 / Ep.44 / Ep.45 / Ep.19)
    # =========================================================================
    if bruce_layers:
        st.subheader("🧭 布鲁斯三层资金追踪体检表（环境层 × 结构层 × 波动层 + 周/日四合一）")
        bt1, bt2, bt3, bt4 = st.tabs([
            f"① 环境层 · 慢变量 ({bruce_layers['env']['water_short']})",
            "② 结构层 · 中变量 (6项体检+四句话)",
            "③ 波动层 · 快变量 (14天窗口+假红/PCR)",
            "④ 周线→日线 四合一技术 (一目均衡/VWMACD/CCI)",
        ])
        with bt1:
            st.info(f"**环境层水位管读数**：{bruce_layers['env']['water_level']}（原则：只给水位读数，不武断给单日结论）")
            st.dataframe(pd.DataFrame(bruce_layers["env"]["rows"]), width="stretch", hide_index=True)
            dr_h = bruce_layers["env"].get("dr007_history", [])
            if dr_h:
                ddf = pd.DataFrame(dr_h)
                ddf["date"] = pd.to_datetime(ddf["date"])
                f_dr = go.Figure()
                f_dr.add_trace(go.Scatter(x=ddf["date"], y=ddf["dr007"], name="DR007(%)", line=dict(color="#1f6feb", width=1.6)))
                f_dr.add_hline(y=float(ddf["dr007"].mean()), line_dash="dash", line_color="#d29922", annotation_text=f"均值 {ddf['dr007'].mean():.2f}%")
                f_dr.update_layout(title="中国货币网 DR007 银行间资金价格（决定折现率分母）", height=250, margin=dict(l=10, r=10, t=36, b=10))
                st.plotly_chart(f_dr, width="stretch")

        with bt2:
            fs = bruce_layers["struct"]["four_sentences"]
            st.success(
                f"**结构层四句话强制记录**：\n"
                f"- **① 状态**：{fs['① 状态']}\n"
                f"- **② 期限**：{fs['② 期限']}\n"
                f"- **③ 依据**：{fs['③ 依据']}\n"
                f"- **④ 失效条件**：{fs['④ 失效条件']}"
            )
            st.dataframe(pd.DataFrame(bruce_layers["struct"]["rows"]), width="stretch", hide_index=True)
            sc1, sc2 = st.columns(2)
            with sc1:
                eb = bruce_layers["struct"].get("erp_bands", {})
                if eb and eb.get("history"):
                    edf = pd.DataFrame(eb["history"])
                    edf["date"] = pd.to_datetime(edf["date"])
                    f_erp = go.Figure()
                    f_erp.add_trace(go.Scatter(x=edf["date"], y=edf["erp"], name="股债利差ERP%", line=dict(color="#1f2328", width=1.7)))
                    f_erp.add_hline(y=eb["up2"], line_dash="dash", line_color="#1a7f37", annotation_text=f"+2σ 极端便宜 ({eb['up2']}%)")
                    f_erp.add_hline(y=eb["mean"], line_dash="dot", line_color="#6e7781", annotation_text=f"均值 ({eb['mean']}%)")
                    f_erp.add_hline(y=eb["dn2"], line_dash="dash", line_color="#cf222e", annotation_text=f"-2σ 债券更香 ({eb['dn2']}%)")
                    f_erp.update_layout(title="股债利差 ERP ± 2σ 轨道", height=260, margin=dict(l=10, r=10, t=36, b=10))
                    st.plotly_chart(f_erp, width="stretch")
            with sc2:
                if_h = bruce_layers["struct"].get("if_basis_history", [])
                if if_h:
                    idf = pd.DataFrame(if_h).tail(160)
                    idf["date"] = pd.to_datetime(idf["date"])
                    f_if = go.Figure()
                    f_if.add_trace(go.Bar(x=idf["date"], y=idf["basis_pts"], name="IF期货-现货基差(点)", marker_color=["#1a7f37" if v < 0 else "#cf222e" for v in idf["basis_pts"]]))
                    f_if.update_layout(title="IF 沪深300期货基差（贴水越深=套保对冲成本越高）", height=260, margin=dict(l=10, r=10, t=36, b=10))
                    st.plotly_chart(f_if, width="stretch")

        with bt3:
            st.caption(bruce_layers["vol"]["window_note"])
            st.dataframe(pd.DataFrame(bruce_layers["vol"]["rows"]), width="stretch", hide_index=True)
            pcr_h = bruce_layers["vol"].get("pcr_history", [])
            if pcr_h:
                pdf = pd.DataFrame(pcr_h)
                f_pcr = go.Figure()
                f_pcr.add_trace(go.Scatter(x=pdf["date"], y=pdf["vol_pcr"], name="成交量PCR%(流水)", mode="lines+markers", line=dict(color="#1f6feb", width=1.8)))
                f_pcr.add_trace(go.Scatter(x=pdf["date"], y=pdf["oi_pcr"], name="持仓量PCR%(存量)", mode="lines+markers", line=dict(color="#8250df", width=1.8)))
                f_pcr.update_layout(title="上交所期权 PCR 双口径趋势（量仓分离，高=机构防守强）", height=250, margin=dict(l=10, r=10, t=36, b=10))
                st.plotly_chart(f_pcr, width="stretch")

        with bt4:
            b4 = regime.get("bruce_4in1") or {}
            if b4.get("ok"):
                st.info(f"**周线 → 日线四合一结论**：{b4['verdict']}")
                w_res, d_res = b4.get("weekly"), b4.get("daily")
                rows_4 = []
                if w_res:
                    rows_4.append({"周期": "周K线（定中线方向）", "综合": w_res["dir"], "一目均衡(7,22,44)": f"{w_res['ichi_pos']} (云:{w_res['cloud_range']})", "VW-MACD(12,26,9)": w_res["vwmacd_state"], "CCI(14)": w_res["cci_state"]})
                if d_res:
                    rows_4.append({"周期": "日K线（抓短线拐点）", "综合": d_res["dir"], "一目均衡(7,22,44)": f"{d_res['ichi_pos']} (云:{d_res['cloud_range']})", "VW-MACD(12,26,9)": d_res["vwmacd_state"], "CCI(14)": d_res["cci_state"]})
                st.dataframe(pd.DataFrame(rows_4), width="stretch", hide_index=True)

    # Probability Intervals
    fc = regime.get("forecast_table", [])
    bt = regime["backtest"]
    st.subheader(f"未来 1天 / 1周 / 1个月 / 3个月 预期点位区间与概率（条件：{bt['regime_desc']}）")
    if fc:
        st.dataframe(pd.DataFrame(fc), width="stretch", hide_index=True)

    # Orthogonal Voting Table
    st.subheader("多维正交指标明细（平时中性，极端亮灯）")
    votes_df = pd.DataFrame(regime["votes_table"])
    cycle_filter = st.radio("按周期筛选：", ["全部", "长期", "中期", "中短期", "短期"], horizontal=True)
    show_df = votes_df if cycle_filter == "全部" else votes_df[votes_df["周期"] == cycle_filter]

    def _style_vote(val: str) -> str:
        if val == "底票":
            return "background-color: #dafbe1; color: #116329; font-weight: 600;"
        if val == "顶票":
            return "background-color: #ffebe9; color: #cf222e; font-weight: 600;"
        return "color: #57606a;"

    st.dataframe(show_df.style.map(_style_vote, subset=["信号投票"]), width="stretch", hide_index=True)

    # Calibrated Adaptive Top/Bottom Chart (3 years)
    st.subheader(f"{regime['index_name']} 自适应历史顶底信号验证（近 3 年）")
    df = regime["df"].tail(750).copy()
    min_d = df["date"].min()
    b_marks = bt["bottom_marks"]
    t_marks = bt["top_marks"]
    if not b_marks.empty:
        b_marks = b_marks[b_marks["date"] >= min_d]
    if not t_marks.empty:
        t_marks = t_marks[t_marks["date"] >= min_d]
    st.caption(f"近 3 年共识别阶段顶部信号 **{len(t_marks)}** 次（红倒三角）、阶段底部信号 **{len(b_marks)}** 次（绿三角），均严格基于当日之前数据无未来函数。")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.70, 0.30],
        subplot_titles=(f"{regime['index_name']} 收盘价 / MA20 / MA60 / MA250 与自适应顶底标记", "自适应 底部机会分(绿) vs 顶部风险分(红)"),
    )
    fig.add_trace(go.Scatter(x=df["date"], y=df["close"], name="收盘价", line=dict(color="#1f2328", width=1.8)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["date"], y=df["ma20"], name="MA20", line=dict(color="#1f6feb", width=1.1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["date"], y=df["ma60"], name="MA60", line=dict(color="#d29922", width=1.3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["date"], y=df["ma250"], name="MA250年线", line=dict(color="#8250df", width=1.4, dash="dot")), row=1, col=1)
    if not b_marks.empty:
        fig.add_trace(go.Scatter(x=b_marks["date"], y=b_marks["close"] * 0.985, mode="markers", name="自适应阶段底", marker=dict(symbol="triangle-up", size=9, color="#1a7f37")), row=1, col=1)
    if not t_marks.empty:
        fig.add_trace(go.Scatter(x=t_marks["date"], y=t_marks["close"] * 1.015, mode="markers", name="自适应阶段顶", marker=dict(symbol="triangle-down", size=9, color="#cf222e")), row=1, col=1)

    fig.add_trace(go.Scatter(x=df["date"], y=df["bottom_score"], name="底部机会分", line=dict(color="#1a7f37", width=1.4)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df["date"], y=df["top_score"], name="顶部风险分", line=dict(color="#cf222e", width=1.4)), row=2, col=1)
    fig.add_hline(y=60, line_dash="dash", line_color="#6e7781", row=2, col=1)

    fig.update_layout(height=560, margin=dict(l=10, r=10, t=35, b=10), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    # Breadth & Margin
    col_a, col_b = st.columns(2)
    with col_a:
        hl_list = regime.get("high_low_history", [])
        if hl_list:
            hl_df = pd.DataFrame(hl_list).tail(160)
            hl_df["date"] = pd.to_datetime(hl_df["date"])
            hl_df["nh60_ratio"] = hl_df["high60"] / (hl_df["high60"] + hl_df["low60"]).replace(0, pd.NA) * 100
            f_hl = go.Figure()
            f_hl.add_trace(go.Scatter(x=hl_df["date"], y=hl_df["nh60_ratio"], name="60日新高占比%", fill="tozeroy", line=dict(color="#1f6feb", width=1.6)))
            f_hl.add_hline(y=20, line_dash="dash", line_color="#1a7f37", annotation_text="冰点 20%")
            f_hl.add_hline(y=80, line_dash="dash", line_color="#cf222e", annotation_text="过热 80%")
            f_hl.update_layout(title="全市场宽度：60日新高占比趋势", height=260, margin=dict(l=10, r=10, t=38, b=10))
            st.plotly_chart(f_hl, width="stretch")

    with col_b:
        m_list = regime.get("margin_history", [])
        if m_list:
            m_df = pd.DataFrame(m_list).tail(160)
            m_df["date"] = pd.to_datetime(m_df["date"])
            f_m = go.Figure()
            f_m.add_trace(go.Scatter(x=m_df["date"], y=m_df["margin_bal"], name="上交所融资余额(亿元)", line=dict(color="#8250df", width=1.8)))
            f_m.update_layout(title="杠杆资金：上交所融资余额趋势（亿元）", height=260, margin=dict(l=10, r=10, t=38, b=10))
            st.plotly_chart(f_m, width="stretch")

    # Macro Calendar, Shock News & External Hard Data
    st.divider()
    st.subheader("🌍 未来 30 天（一个月内）全球重大事件日历、地缘冲击与外围市场")
    t1, t2, t3 = st.tabs(["📅 未来30天重磅事件日历（美联储/CPI/非农/LPR）", "🚨 地缘/流动性/政策冲击监测", "📊 外围硬数据（美股/港股/汇率/黄金原油）"])
    with t1:
        if macro_events:
            st.warning(f"**{macro_events.get('risk_level', '')}**：{macro_events.get('risk_summary', '')}")
            cal = macro_events.get("calendar", [])
            if cal:
                st.dataframe(pd.DataFrame(cal)[["时间", "倒计时", "地区", "重要度", "事件", "前值/预期/今值", "市场影响评估"]], width="stretch", hide_index=True)
    with t2:
        shocks = (macro_events or {}).get("shock_news", [])
        if shocks:
            st.dataframe(pd.DataFrame(shocks), width="stretch", hide_index=True)
        if policy_news:
            with st.expander("展开全部财联社/新浪实时快讯"):
                st.dataframe(pd.DataFrame(policy_news)[["时间", "分类", "倾向", "来源", "内容"]], width="stretch", hide_index=True)
    with t3:
        st.info(f"**{external_macro.get('label', '外围中性')}**（评分 {external_macro.get('score', 50)}/100）：{external_macro.get('advice', '')}")
        if external_macro and external_macro.get("items"):
            st.dataframe(pd.DataFrame(external_macro["items"]), width="stretch", hide_index=True)
