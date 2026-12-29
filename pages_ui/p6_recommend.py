"""Page 6: Multi-Strategy Left-Side & Swing Stock/ETF Recommender."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from engine.recommender import load_cached_recommendations, scan_recommendations


def render_recommend_page(
    regime: dict,
    macro_events: dict,
    sector_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
) -> None:
    st.header("左侧与波段选股推荐（个股 + ETF）")
    st.caption(
        "内置 5 大专业实战策略，专为「左侧低吸 + 波段做T + 中长线价值」打造，自动排除高位过热与突发利空暴雷股，"
        "并直接给出推荐评分、适用周期与左侧分批买卖/止损参考区间。"
    )

    # Strategy Dictionary Box
    with st.expander("📘 查看系统内置的 5 大专业选股策略说明", expanded=False):
        st.markdown(
            """
            1. **【短期·冰点事件强反弹】**：当大盘连续处于情绪冰点且临近重磅宏观事件落地（如美联储议息/CPI落地前 1~3 天）时，精选超跌且已有暗盘承接/跌势收敛的高弹性个股或宽基ETF，博弈事件落地前后 1~2 天的强力反弹。
            2. **【中长期·威科夫深跌洗盘筑底（下杀取量）】**：经历主升后深幅回撤（≥32%~50%），低位缩量横盘筑底超半年（筹码沉淀洗净）、基本面无硬伤，近期出现放量下杀震仓/长下影暗盘承接的经典左侧大波段买点。
            3. **【中长期·深度价值左侧定投】**：独立价值评级 A/B 级（高 ROE 护城河 + 5 年 PE/PB 低位安全边际 + 现金流健康）且股价处于中期回调支撑区，适合中长线分批定投。
            4. **【中短期·主力暗盘控盘回踩】**：主力控盘度高（涨放量跌缩量 + 暗盘吸筹），近期缩量回踩支撑区/黄金分割位，筹码锁定良好。
            5. **【中波段·行业 ETF 困境反转】**：从 34 大行业 ETF 中挑选交易极度冷清（拥挤度低分位）+ 超跌 + 暗盘承接或资金初现回流的左侧潜伏 ETF。
            """
        )

    c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
    with c1:
        cached = load_cached_recommendations()
        upd = cached.get("updated_at", "尚未扫描") if cached else "尚未扫描"
        st.caption(f"上次全池扫描时间：{upd}（覆盖 36 只核心行业龙头 + 你的自选股 + 39 只宽基/行业 ETF）")
    with c2:
        force_stk = st.checkbox("扫描前强制拉取个股最新行情", value=False)
    with c3:
        scan_btn = st.button("🔍 立即运行全策略选股扫描", type="primary", width="stretch")

    if scan_btn or cached is None:
        pbar = st.progress(0.0, text="正在扫描个股与 ETF 左侧机会...")
        res = scan_recommendations(
            regime=regime,
            macro_events=macro_events,
            sector_df=sector_df,
            benchmark_df=benchmark_df,
            force_refresh_stocks=force_stk,
            progress_cb=lambda f, m: pbar.progress(f, text=m),
        )
        pbar.empty()
    else:
        res = cached

    # Banner on Market Ice-Point + Event Window status
    if res.get("ice_event_active"):
        st.success(
            f"🔥 **短期策略【冰点事件强反弹】当前已激活！** "
            f"（大盘连续冰点 {res.get('ice_days', 0)} 天 + 重大事件窗口={'是' if res.get('event_win') else '否'}，重点关注下方标注「短期」的反弹标的）"
        )
    else:
        st.info(
            f"当前大盘连续冰点 {res.get('ice_days', 0)} 天（未同时触发极端冰点+重磅事件窗口），"
            "系统当前以 **中长期威科夫筑底、深度价值左侧定投、暗盘控盘回踩与行业ETF困境反转** 推荐为主。"
        )

    rec_df = res.get("rec_df", pd.DataFrame())
    if rec_df is None or rec_df.empty:
        st.warning("当前全市场暂无完全符合左侧严选条件的标的（宁缺毋滥，可点击上方按钮重新扫描最新行情）。")
        return

    # Filters
    f1, f2, f3 = st.columns(3)
    with f1:
        t_filter = st.radio("标的类型：", ["全部", "个股", "ETF"], horizontal=True)
    with f2:
        h_opts = ["全部"] + sorted(rec_df["适用周期"].unique().tolist())
        h_filter = st.selectbox("适用周期筛选：", h_opts)
    with f3:
        min_sc = st.slider("最低推荐评分：", 60, 95, 72)

    view = rec_df[rec_df["推荐评分"] >= min_sc].copy()
    if t_filter != "全部":
        view = view[view["类型"] == t_filter]
    if h_filter != "全部":
        view = view[view["适用周期"] == h_filter]

    st.subheader(f"精选推荐标的池（共 {len(view)} 只，按综合推荐评分排序）")
    cols_show = [
        "推荐评分", "代码", "名称", "类型", "所属板块", "适用周期", "命中策略",
        "主力控盘", "现价", "建议左侧分批买点", "目标止盈参考", "严格止损位", "底分/价值分", "核心推荐理由",
    ]
    st.dataframe(view[cols_show], width="stretch", hide_index=True)

    # Show excluded landmine stocks transparently!
    excl = res.get("excluded_shocks", [])
    if excl:
        with st.expander(f"🛡️ 已自动排雷拦截的利空冲击标的（{len(excl)} 只）"):
            st.caption("以下标的虽短期超跌，但系统监测到重大利空消息或异常暴跌，已自动从推荐池剔除：")
            st.dataframe(pd.DataFrame(excl), width="stretch", hide_index=True)

    st.caption("⚠️ 左侧操作纪律：推荐标的严禁一次性满仓梭哈！建议在「建议左侧分批买点」区间分 2~3 批建仓，跌破「严格止损位」必须执行风控。")
