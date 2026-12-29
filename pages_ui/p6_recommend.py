"""Page 6: High-Speed 2-Stage Full-Market Institutional Funnel & Left-Side Recommender."""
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
    st.header("左侧与波段选股推荐（全市场5500股漏斗 + 12线程极速版）")
    st.caption(
        "升级为「官方硬数据/券商研报两阶段漏斗 + 12线程并发精筛」：先从全市场 5,500+ 只股票中按【官方股东户数骤降、近45天机构密集调研、券商研报高成长一致预期、中证500/1000中盘弹性】筛出高弹性活跃池，"
        "再叠加 6 大左侧与波段策略自动排雷并给出分批买点与止损位（专治缩量市大盘蓝筹不动弹！）。"
    )

    with st.expander("📘 查看系统内置的 6 大实战选股策略说明", expanded=False):
        st.markdown(
            """
            1. **【短期·冰点事件强反弹】**：大盘连续处于情绪冰点 + 临近重磅宏观事件落地（如美联储议息/CPI前 1~3 天），精选超跌且已有暗盘承接的高弹性标的博弈反抽。
            2. **【中长期·威科夫深跌洗盘筑底（周线下杀取量）】**：周线深幅回撤（≥32%）、低位缩量筑底超半年、近 6 周出现真实【周线放量下杀震仓】后企稳的左侧大波段买点。
            3. **【中长期·深度价值左侧定投】**：券商一致预期高评级 + 低预测 PE / 高盈利增速，叠加股价中期回调支撑区，适合中长线分批低吸。
            4. **【中短期·主力暗盘控盘回踩】**：主力控盘度高（涨放量跌缩量 + 暗盘吸筹），近期缩量回踩支撑区，筹码锁定良好。
            5. **【中波段·行业 ETF 困境反转】**：从 34 大行业 ETF 中挑选交易极度冷清（低拥挤度）+ 超跌 + 暗盘承接或主力资金回流的左侧潜伏 ETF。
            6. **【中短波段·研报调研+筹码集中弹性低吸（缩量市专杀）】**：专抓 **50亿~1500亿中盘高弹性股**，叠加「官方股东户数骤降(主力暗中吸筹) + 近45天机构扎堆调研 + 券商研报高成长预期」+ 股价处于中低位未过热，缩量轮动市里最易走出独立波段！
            """
        )

    cached = load_cached_recommendations()
    upd = cached.get("updated_at", "尚未扫描") if cached else "尚未扫描"
    f_stats = (cached or {}).get("funnel_stats", {}) if isinstance(cached, dict) else {}
    total_mkt = f_stats.get("total_market_scanned", 0)
    sc_stk = (cached or {}).get("scanned_stocks", 36)
    sc_etf = (cached or {}).get("scanned_etfs", 39)
    elap = (cached or {}).get("elapsed_sec")
    elap_txt = f"，耗时 {elap}s" if elap else ""

    st.caption(
        f"上次扫描：{upd} ｜ 全市场初筛 {total_mkt or '5,500+'} 股 → 12线程精筛 **{sc_stk} 只活跃股 + {sc_etf} 只ETF**{elap_txt}"
    )

    c1, c2, c3 = st.columns([1.8, 1.0, 1.0])
    with c1:
        mode_label = st.radio(
            "股池扫描范围：",
            options=[
                "🔥 全市场智能漏斗（5500股初筛→~130只弹性活跃股+ETF，约15秒）",
                "⚡ 极速核心池（36只龙头+自选+ETF，约5秒）",
            ],
            index=0,
            horizontal=True,
        )
        scan_mode = "funnel" if "全市场" in mode_label else "core"
    with c2:
        force_stk = st.checkbox("强制刷新最新K线/研报", value=False)
    with c3:
        scan_btn = st.button("🔍 立即极速扫描", type="primary", width="stretch")

    if scan_btn or cached is None:
        pbar = st.progress(0.0, text="正在启动全市场官方/研报漏斗 + 12线程极速扫描...")
        res = scan_recommendations(
            regime=regime,
            macro_events=macro_events,
            sector_df=sector_df,
            benchmark_df=benchmark_df,
            force_refresh_stocks=force_stk,
            scan_mode=scan_mode,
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
            "当前重点推荐 **【研报调研+筹码集中弹性低吸】、【威科夫周线下杀洗盘】、【主力暗盘控盘】与【行业ETF困境反转】**。"
        )

    rec_df = res.get("rec_df", pd.DataFrame())
    if rec_df is None or rec_df.empty:
        st.warning("当前暂无完全符合左侧严选条件的标的（宁缺毋滥，可点击上方按钮重新扫描最新行情）。")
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
    desired_cols = [
        "推荐评分", "代码", "名称", "类型", "所属板块", "市值(亿)", "适用周期", "命中策略",
        "机构研报/筹码", "主力控盘", "现价", "建议左侧分批买点", "目标止盈参考", "严格止损位",
        "底分/价值分", "核心推荐理由",
    ]
    cols_show = [c for c in desired_cols if c in view.columns]
    st.dataframe(view[cols_show], width="stretch", hide_index=True)

    excl = res.get("excluded_shocks", [])
    if excl:
        with st.expander(f"🛡️ 已自动排雷拦截的利空冲击标的（{len(excl)} 只）"):
            st.caption("以下标的虽短期超跌，但系统监测到重大利空消息或异常暴跌，已自动从推荐池剔除：")
            st.dataframe(pd.DataFrame(excl), width="stretch", hide_index=True)

    st.caption(
        "💡 **本地电脑极速算力联动**：在家双击 `D:\\AI\\A\\precompute_to_cloud.bat`，电脑 15 秒算完最新全市场严选榜单并同步到云端，手机出门点开本页 **0 秒秒出**！"
    )
    st.caption("⚠️ 左侧操作纪律：推荐标的严禁一次性满仓梭哈！建议在「建议左侧分批买点」区间分 2~3 批建仓，跌破「严格止损位」必须执行风控。")
