"""Page 3: V3 Industry & Sector Radar (34 Core ETFs incl. Battery & Gold + Real THS Multi-Day Flow)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from data.fetcher import fetch_sector_kline
from engine.asset_analyzer import analyze_asset


def render_sector_page(
    sector_df: pd.DataFrame,
    ths_boards: list[dict],
    benchmark_df: pd.DataFrame,
) -> None:
    st.header("行业与板块轮动雷达 V3（34大行业含电池/黄金 + 真实主力资金校验）")
    st.caption(
        "已接入同花顺 1日/5日/10日/20日 真实行业主力净流入作为一票否决项："
        "若板块近5~10日主力持续净流出（如前期医药），绝不再误判为「主线启动」；同时标注「顶部风险」与「左侧冰点潜伏」。"
    )

    if sector_df is None or sector_df.empty:
        st.warning("暂无行业数据，请先点击左侧「一键同步真实数据」。")
        return

    # 1. Summary KPIs
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("💎 左侧超跌/潜伏", f"{int(sector_df['阶段标签'].str.contains('左侧超跌', na=False).sum())} 个")
    c2.metric("🟢 真主线(资金流入)", f"{int(sector_df['阶段标签'].str.contains('主线启动', na=False).sum())} 个")
    c3.metric("⚠️ 反弹但主力流出", f"{int(sector_df['阶段标签'].str.contains('主力流出', na=False).sum())} 个")
    c4.metric("🚨 高位过热/防顶", f"{int(sector_df['阶段标签'].str.contains('高位过热', na=False).sum())} 个")
    c5.metric("🔴 弱势阴跌", f"{int(sector_df['阶段标签'].str.contains('弱势阴跌', na=False).sum())} 个")

    # Special focus strip: Gold & Battery
    focus_df = sector_df[sector_df["板块"].isin(["黄金(现货)", "黄金股", "电池/锂电", "医药", "医疗"])]
    if not focus_df.empty:
        st.subheader("🎯 重点关注板块核查（黄金 / 电池 / 医药医疗真实资金校验）")
        st.dataframe(
            focus_df[["板块", "对应ETF", "今日涨跌%", "1日主力(亿)", "5日主力(亿)", "10日主力(亿)", "20日主力(亿)", "顶部风险", "底部机会", "阶段标签", "简易结论"]],
            width="stretch",
            hide_index=True,
        )

    # 2. Quadrant Chart: Bottom Opportunity / Trend Strength vs Crowding
    st.subheader("34 行业「趋势强度 × 拥挤度」四象限图")
    fig = px.scatter(
        sector_df,
        x="趋势强度",
        y="拥挤度分位%",
        color="阶段标签",
        size="量能比(5/20日)",
        text="板块",
        hover_data=["对应ETF", "今日涨跌%", "5日主力(亿)", "10日主力(亿)", "顶部风险", "底部机会", "暗盘特征"],
        color_discrete_map={
            "💎 左侧超跌/冰点潜伏": "#0969da",
            "🟢 主线启动（强且资金真流入）": "#1a7f37",
            "⚠️ 反弹但主力流出（防诱多）": "#bf8700",
            "🚨 高位过热/见顶警惕": "#cf222e",
            "🔴 弱势阴跌（暂回避）": "#8250df",
            "⚪ 震荡轮动（观察）": "#6e7781",
        },
        height=450,
    )
    fig.update_traces(textposition="top center", textfont_size=10)
    fig.add_vline(x=55, line_dash="dash", line_color="#8c959f")
    fig.add_hline(y=75, line_dash="dash", line_color="#cf222e")
    fig.update_layout(margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")

    # 3. Full 34-Sector Table
    st.subheader("全部 34 大核心行业真实主力资金、顶底分与结论表")
    f1, f2, f3 = st.columns(3)
    with f1:
        chosen_tag = st.selectbox("按阶段标签筛选：", ["全部"] + sector_df["阶段标签"].unique().tolist())
    with f2:
        chosen_grp = st.selectbox("按风格大类筛选：", ["全部"] + sector_df["风格大类"].unique().tolist())
    with f3:
        sort_by = st.selectbox("排序方式：", ["底部机会（左侧低吸优先）", "5日主力(亿)（资金流入优先）", "趋势强度（右侧强势优先）", "顶部风险（防见顶排查）"])

    view_df = sector_df.copy()
    if chosen_tag != "全部":
        view_df = view_df[view_df["阶段标签"] == chosen_tag]
    if chosen_grp != "全部":
        view_df = view_df[view_df["风格大类"] == chosen_grp]

    sort_col = {"底部机会（左侧低吸优先）": "底部机会", "5日主力(亿)（资金流入优先）": "5日主力(亿)", "趋势强度（右侧强势优先）": "趋势强度", "顶部风险（防见顶排查）": "顶部风险"}[sort_by]
    view_df = view_df.sort_values(sort_col, ascending=False, na_position="last")

    display_cols = [
        "板块", "对应ETF", "代码", "今日涨跌%", "20日%", "1日主力(亿)", "5日主力(亿)", "10日主力(亿)",
        "拥挤度分位%", "顶部风险", "底部机会", "暗盘特征", "短期", "中期", "长期", "阶段标签", "简易结论",
    ]
    st.dataframe(view_df[display_cols], width="stretch", hide_index=True)

    # 4. On-demand Sector Top/Bottom + 3-Cycle + Forecast Diagnosis
    st.divider()
    st.subheader("单板块顶底判断与短 / 中 / 长期体检")
    ths_names = [str(r.get("板块", "")) for r in (ths_boards or []) if r.get("板块")]
    col_sel1, col_sel2 = st.columns([1.2, 1.8])
    with col_sel1:
        source_mode = st.radio("选择板块来源：", ["核心行业ETF（34个，含电池/黄金）", "同花顺细分行业（90个）"], horizontal=True)
    with col_sel2:
        if source_mode.startswith("核心"):
            opts = [f"{r['板块']} ({r['代码']})" for _, r in sector_df.iterrows()]
            pick = st.selectbox("选择要诊断的板块：", opts)
            sec_name = pick.split(" (")[0]
            sec_code = pick.split("(")[1].rstrip(")")
        else:
            if not ths_names:
                sec_name, sec_code = "", ""
            else:
                sec_name = st.selectbox("选择同花顺行业板块：", ths_names)
                sec_code = sec_name

    if sec_code:
        df_s = fetch_sector_kline(sec_code, force=False)
        if df_s.empty:
            with st.spinner(f"正在拉取 {sec_name} 历史行情..."):
                df_s = fetch_sector_kline(sec_code, force=True)
        diag = analyze_asset(symbol=sec_code, name=sec_name, asset_type="sector", df=df_s, benchmark_df=benchmark_df)
        if diag.get("ok"):
            st.success(f"**{sec_name} 综合结论**：{diag['action_badge']} —— {diag['overall_advice']}")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("板块顶部风险", f"{diag['top_risk']} / 100")
            m2.metric("板块底部机会", f"{diag['bottom_opp']} / 100")
            m3.metric("暗盘与主力控盘", f"{diag['smart_flow'].get('control_score', 50)} 分", delta=diag["smart_flow"].get("behavior_tag", "").split("（")[0], delta_color="off")
            m4.metric("量价形态", diag["vp_pattern"]["pattern"].split(" ")[-1])

            s1, s2, s3 = st.columns(3)
            s1.info(diag["short"]["summary"])
            s2.info(diag["medium"]["summary"])
            s3.info(diag["long"]["summary"])
            if diag.get("forecast_table"):
                st.dataframe(pd.DataFrame(diag["forecast_table"]), width="stretch", hide_index=True)

    if ths_boards:
        with st.expander("展开查看：同花顺 90 个细分行业当日真实资金净流入排行"):
            tdf = pd.DataFrame(ths_boards)
            cols_keep = [c for c in ["板块", "涨跌幅", "净流入", "总成交额", "上涨家数", "下跌家数", "领涨股", "领涨股-涨跌幅"] if c in tdf.columns]
            if "净流入" in tdf.columns:
                tdf = tdf.sort_values("净流入", ascending=False)
            st.dataframe(tdf[cols_keep], width="stretch", hide_index=True)
