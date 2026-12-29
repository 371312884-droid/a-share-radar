"""Page 4: Portfolio Management (Cost/Shares) + V3 Unified Stock/ETF/Sector Analyzer
(Adaptive Top/Bottom Radar + News Shock Guard + Dark-Pool Control + Value Anchor + Swing-T).
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from data.db import (
    delete_portfolio_item,
    export_portfolio_json,
    import_portfolio_json,
    list_portfolio,
    upsert_portfolio_item,
)
from data.fetcher import (
    fetch_any_asset_kline,
    fetch_stock_fundamental,
    fetch_stock_micro_chips,
    fetch_stock_news_shock,
    lookup_asset_name,
    normalize_a_symbol,
)
from engine.asset_analyzer import analyze_asset


TYPE_UI_MAP = {
    "个股 (如 300750 / 603501 / 600519)": "stock",
    "ETF (如 159755 / 518880 / 510300)": "etf",
    "行业/板块 (ETF代码或同花顺行业名，如 半导体)": "sector",
}
TYPE_CN = {"stock": "个股", "etf": "ETF", "sector": "行业/板块"}


def render_portfolio_page(
    benchmark_df: pd.DataFrame,
    ths_boards: list[dict],
    policy_news: list[dict] | None = None,
    trading_style: str = "left",
) -> None:
    st.header("持仓管理与标的体检 V3（顶底判断 / 消息排雷 / 暗盘控盘 / 波段做T）")
    st.caption("录入你的真实持仓成本与股数，或查任意个股/ETF/板块：看清顶部风险与底部机会、突发利空消息、主力暗盘控盘与做T区间。")

    # Section A: Portfolio CRUD
    with st.expander("📌 录入 / 修改我的持仓成本与股数（点击展开）", expanded=False):
        with st.form("portfolio_upsert_form", clear_on_submit=False):
            fc1, fc2, fc3 = st.columns([1.2, 1.0, 1.0])
            with fc1:
                ui_type = st.selectbox("标的类型", list(TYPE_UI_MAP.keys()))
                asset_type = TYPE_UI_MAP[ui_type]
            with fc2:
                raw_sym = st.text_input("代码或板块名", placeholder="例：300750 / 159755 / 518880 / 半导体")
            with fc3:
                custom_name = st.text_input("名称（留空自动识别）", placeholder="留空自动匹配名称")

            fc4, fc5, fc6 = st.columns([1.0, 1.0, 1.5])
            with fc4:
                cost_price = st.number_input("持仓成本价（元，仅观察填 0）", min_value=0.0, value=0.0, step=0.01, format="%.3f")
            with fc5:
                shares = st.number_input("持股/持有份数（仅观察填 0）", min_value=0.0, value=0.0, step=100.0, format="%.0f")
            with fc6:
                note = st.text_input("备注（可选）", placeholder="例：中长线底仓 / 左侧低吸")

            if st.form_submit_button("💾 保存到我的持仓/自选", type="primary"):
                if not raw_sym.strip():
                    st.error("请输入有效的代码或板块名。")
                else:
                    clean_sym, _ = normalize_a_symbol(raw_sym.strip(), asset_type)
                    final_name = custom_name.strip() or lookup_asset_name(clean_sym, asset_type)
                    upsert_portfolio_item(clean_sym, final_name, asset_type, cost_price, shares, note)
                    with st.spinner(f"正在同步 {final_name}({clean_sym}) 最新真实行情..."):
                        fetch_any_asset_kline(clean_sym, asset_type, force=True)
                    st.success(f"已保存：{final_name} ({clean_sym})，成本 {cost_price:.3f}，数量 {shares:.0f}")
                    st.rerun()

    pf = list_portfolio()
    if not pf.empty:
        pf_display = []
        total_mv = total_cost = 0.0
        for row in pf.itertuples(index=False):
            df_k = fetch_any_asset_kline(row.symbol, row.asset_type, force=False)
            last_p = float(df_k["close"].iloc[-1]) if not df_k.empty else None
            chg = float(df_k["pct_chg"].iloc[-1]) if (not df_k.empty and pd.notna(df_k["pct_chg"].iloc[-1])) else None
            mv = last_p * row.shares if (last_p and row.shares > 0) else 0.0
            cv = row.cost_price * row.shares if (row.cost_price > 0 and row.shares > 0) else 0.0
            pnl_amt = mv - cv if cv > 0 else 0.0
            pnl_pct = (last_p / row.cost_price - 1.0) * 100 if (last_p and cv > 0) else None
            total_mv += mv
            total_cost += cv
            pf_display.append(
                {
                    "ID": row.id,
                    "类型": TYPE_CN.get(row.asset_type, row.asset_type),
                    "代码": row.symbol,
                    "名称": row.name,
                    "最新价": round(last_p, 3) if last_p is not None else None,
                    "今日%": round(chg, 2) if chg is not None else None,
                    "成本价": round(row.cost_price, 3) if row.cost_price > 0 else None,
                    "持股数": int(row.shares) if row.shares > 0 else 0,
                    "持仓市值": round(mv, 1) if mv > 0 else None,
                    "浮盈亏(元)": round(pnl_amt, 1) if cv > 0 else None,
                    "盈亏%": round(pnl_pct, 2) if pnl_pct is not None else None,
                    "备注": row.note,
                }
            )
        if total_cost > 0:
            tot_pnl = total_mv - total_cost
            tot_pct = (total_mv / total_cost - 1.0) * 100
            pm1, pm2, pm3, pm4 = st.columns(4)
            pm1.metric("持仓总市值", f"¥{total_mv:,.2f}")
            pm2.metric("持仓总成本", f"¥{total_cost:,.2f}")
            pm3.metric("总浮动盈亏", f"¥{tot_pnl:+,.2f}", delta=f"{tot_pct:+.2f}%")
            pm4.metric("已录入标的数", f"{len(pf)} 只")
        st.dataframe(pd.DataFrame(pf_display), width="stretch", hide_index=True)

        # Portfolio "去弱留强" (Keep Strong, Trim Weak) horizontal ranker
        with st.expander("⚖️ 持仓/自选「去弱留强」横向体检对比（点击展开）"):
            rk_rows = []
            for row in pf.itertuples(index=False):
                df_k = fetch_any_asset_kline(row.symbol, row.asset_type, force=False)
                if df_k.empty or len(df_k) < 30:
                    continue
                f_k = fetch_stock_fundamental(row.symbol, force=False) if row.asset_type == "stock" else None
                d_k = analyze_asset(row.symbol, row.name, row.asset_type, df_k, benchmark_df=benchmark_df, fundamental=f_k, trading_style=trading_style)
                if not d_k.get("ok"):
                    continue
                keep_score = round(
                    d_k["value_eval"]["score"] * 0.35
                    + d_k["smart_flow"].get("control_score", 50) * 0.30
                    + d_k["bottom_opp"] * 0.20
                    + (100 - d_k["top_risk"]) * 0.15
                )
                if keep_score >= 65:
                    action_kw = "🟢 优先保留/逢低加仓（留强）"
                elif keep_score <= 42 or d_k["top_risk"] >= 62:
                    action_kw = "🔴 优先减仓/调仓换股（去弱/止盈）"
                else:
                    action_kw = "⚪ 继续持有观察/波段做T"
                rk_rows.append(
                    {
                        "留强综合分": keep_score,
                        "代码": row.symbol,
                        "名称": row.name,
                        "价值分": d_k["value_eval"]["score"] if d_k["value_eval"]["has_value_data"] else "-",
                        "控盘度": d_k["smart_flow"].get("control_score", 50),
                        "底/顶分": f"底{d_k['bottom_opp']}/顶{d_k['top_risk']}",
                        "去弱留强建议": action_kw,
                    }
                )
            if rk_rows:
                st.dataframe(pd.DataFrame(rk_rows).sort_values("留强综合分", ascending=False), width="stretch", hide_index=True)

        del_col1, del_col2 = st.columns([3, 1])
        with del_col1:
            del_opts = {f"#{r.id} {r.name} ({r.symbol})": r.id for r in pf.itertuples(index=False)}
            del_pick = st.selectbox("管理已存条目（如需删除可在此选择）：", ["(不删除)"] + list(del_opts.keys()))
        with del_col2:
            st.write("")
            if del_pick != "(不删除)" and st.button("🗑️ 删除选中项"):
                delete_portfolio_item(del_opts[del_pick])
                st.rerun()

        # Cloud Anti-Loss Portfolio Backup / Secrets Generator
        with st.expander("☁️ 云端持仓防丢失（一键导出备份 / 导入恢复 / 生成 Streamlit Secrets）", expanded=False):
            st.caption(
                "Streamlit 免费云端休眠重启后会重置本地临时盘。录入好你的持仓后，可点击下方按钮下载 JSON 备份，"
                "或把生成的 `PORTFOLIO_JSON` 粘贴到 Streamlit Cloud 的 `Settings → Secrets`，以后重启会自动恢复！"
            )
            exp_json = export_portfolio_json()
            bk1, bk2 = st.columns(2)
            with bk1:
                st.download_button(
                    "📥 下载持仓备份文件 (portfolio_backup.json)",
                    data=exp_json.encode("utf-8"),
                    file_name="portfolio_backup.json",
                    mime="application/json",
                    width="stretch",
                )
                compact_json = exp_json.replace("\n", " ")
                st.code(f"PORTFOLIO_JSON = '''{compact_json}'''", language="toml")
            with bk2:
                up_file = st.file_uploader("📤 上传 JSON 备份一键恢复", type=["json"], key="pf_restore_file")
                replace_flag = st.checkbox("覆盖现有列表（不勾选则合并更新）", value=False)
                if up_file is not None and st.button("执行恢复持仓", type="primary"):
                    try:
                        n_restored = import_portfolio_json(up_file.read().decode("utf-8"), replace_all=replace_flag)
                        st.success(f"已成功恢复 {n_restored} 条持仓记录！")
                        st.rerun()
                    except Exception as e:
                        st.error(f"恢复失败：{e}")

    st.divider()

    # Section B: Target Selector
    st.subheader("🔍 标的顶底判断、消息排雷与短 / 中 / 长期体检")
    mode = st.radio("分析方式：", ["从我的持仓/自选中选择", "自由输入任意个股 / ETF / 行业板块"], horizontal=True)

    target_sym = target_name = ""
    target_type = "stock"
    target_cost = target_shares = 0.0
    force_refresh = False

    if mode == "从我的持仓/自选中选择":
        if pf.empty:
            st.info("请先添加标的或切换到「自由输入」模式。")
            return
        options = [
            f"{r.name} ({r.symbol}) [{TYPE_CN.get(r.asset_type, r.asset_type)}]"
            + (f" - 持仓 {int(r.shares)}" if r.shares > 0 else " - 观察")
            for r in pf.itertuples(index=False)
        ]
        idx = st.selectbox("选择要体检的标的：", range(len(options)), format_func=lambda i: options[i])
        row = pf.iloc[idx]
        target_sym, target_name, target_type = str(row["symbol"]), str(row["name"]), str(row["asset_type"])
        target_cost, target_shares = float(row["cost_price"]), float(row["shares"])
        force_refresh = st.button("🔄 刷新该标的最新行情、新闻与多年财报")
    else:
        q1, q2, q3 = st.columns([1.2, 1.3, 0.8])
        with q1:
            free_type_label = st.selectbox("选择类型", list(TYPE_UI_MAP.keys()), key="free_type")
            target_type = TYPE_UI_MAP[free_type_label]
        with q2:
            if target_type == "sector" and ths_boards:
                ths_names = [str(x.get("板块", "")) for x in ths_boards if x.get("板块")]
                target_sym = st.selectbox("选择行业板块", ths_names, key="free_sector")
            else:
                target_sym = st.text_input("输入 6 位代码（例：300750 宁德 / 603501 豪威 / 159755 电池ETF）", value="300750" if target_type == "stock" else "159755", key="free_sym")
        with q3:
            st.write("")
            force_refresh = st.button("刷新行情与新闻", width="stretch")
        target_sym, _ = normalize_a_symbol(target_sym, target_type)
        target_name = lookup_asset_name(target_sym, target_type)

    if not target_sym:
        return

    with st.spinner(f"正在深度分析 {target_name}({target_sym})（含股东户数筹码、15分钟微观盘口与个股新闻）..."):
        df_asset = fetch_any_asset_kline(target_sym, target_type, force=force_refresh)
        if df_asset.empty:
            df_asset = fetch_any_asset_kline(target_sym, target_type, force=True)
        fund = fetch_stock_fundamental(target_sym, force=force_refresh) if target_type == "stock" else None
        news_shock = fetch_stock_news_shock(target_sym, force=force_refresh) if target_type == "stock" else None
        micro_chips = fetch_stock_micro_chips(target_sym, force=force_refresh) if target_type == "stock" else None

    diag = analyze_asset(
        symbol=target_sym,
        name=target_name,
        asset_type=target_type,
        df=df_asset,
        benchmark_df=benchmark_df,
        fundamental=fund,
        news_shock=news_shock,
        cost_price=target_cost,
        shares=target_shares,
        trading_style=trading_style,
    )
    if not diag.get("ok"):
        st.error(diag.get("error", "无法获取该标的行情，请核对代码是否正确。"))
        return

    # Acute Negative News Shock Banner (e.g. 603501 豪威集团!)
    ns = diag.get("news_shock") or {}
    if ns.get("has_severe_neg"):
        st.error(f"**{ns.get('shock_badge', '🚨 重大利空消息冲击')}**\n\n{ns.get('shock_advice', '')}")

    # Top KPI Strip (includes Adaptive Top Risk & Bottom Opportunity + Main-Force Control!)
    ve = diag["value_eval"]
    sf = diag["smart_flow"]
    h1, h2, h3, h4, h5 = st.columns(5)
    h1.metric(f"{diag['name']} ({diag['symbol']})", f"{diag['close']:.3f}", delta=f"{diag['pct_chg']:+.2f}%")
    h2.metric("底部机会 / 顶部风险", f"底{diag['bottom_opp']} / 顶{diag['top_risk']}", delta="0~100 自适应顶底", delta_color="off")
    h3.metric("主力控盘度", f"{sf.get('control_score', 50)} 分", delta=sf.get("behavior_tag", "").split("（")[0], delta_color="off")
    if ve["has_value_data"]:
        h4.metric("长线价值锚", f"{ve['score']} 分", delta=ve["grade"].split("（")[0], delta_color="off")
    else:
        h4.metric("行情性质", diag["swing_t"]["regime_mode"].split("（")[0], delta=f"ADX={diag['swing_t']['adx']:.1f}", delta_color="off")
    h5.metric("ATR 建议止损位", f"{diag['swing_t']['stop_loss']:.3f}", delta=f"距现价 {diag['swing_t']['stop_loss_pct']:.1f}%", delta_color="off")

    if "🚨" in diag["action_badge"] or "⚠️" in diag["action_badge"]:
        st.warning(f"**综合结论**：{diag['action_badge']} —— {diag['overall_advice']}")
    else:
        st.success(f"**综合结论**：{diag['action_badge']} —— {diag['overall_advice']}")

    # 3-Cycle Simple Conclusions
    t1, t2, t3 = st.columns(3)
    with t1:
        st.markdown(f"#### 短期：`{diag['short']['dir']}` ({diag['short']['score']}分)")
        st.info(diag["short"]["summary"])
    with t2:
        st.markdown(f"#### 中期：`{diag['medium']['dir']}` ({diag['medium']['score']}分)")
        st.info(diag["medium"]["summary"])
    with t3:
        st.markdown(f"#### 长期：`{diag['long']['dir']}` ({diag['long']['score']}分)")
        st.info(diag["long"]["summary"])

    # Dedicated Stock News Panel (Shows exact reason for sudden drops like 603501!)
    if target_type == "stock" and ns.get("news"):
        with st.expander(f"📰 个股专属最新新闻与公告排雷（{ns.get('shock_badge', '')}）", expanded=bool(ns.get("has_severe_neg"))):
            st.dataframe(pd.DataFrame(ns["news"][:8])[["时间", "倾向", "来源", "标题", "摘要"]], width="stretch", hide_index=True)

    # Dedicated Value Investing Panel
    if target_type == "stock" and diag["fundamental"]:
        f = diag["fundamental"]
        st.subheader(f"💎 长线价值投资锚：{ve['grade']}（{ve['score']}分）")
        fc1, fc2, fc3, fc4 = st.columns(4)
        fc1.metric("PE(TTM) / 5年分位", f"{f['pe_ttm']:.2f}" if "pe_ttm" in f else "-", delta=f"近5年 {f['pe_ttm_5y_pct']:.0f}% 分位" if "pe_ttm_5y_pct" in f else None, delta_color="off")
        fc2.metric("PB / 5年分位", f"{f['pb']:.2f}" if "pb" in f else "-", delta=f"近5年 {f['pb_5y_pct']:.0f}% 分位" if "pb_5y_pct" in f else None, delta_color="off")
        roe_show = f.get("roe_3y_avg") or f.get("roe_est_annual") or f.get("roe")
        fc3.metric("3年均ROE / 净现比", f"{roe_show:.1f}%" if roe_show is not None else "-", delta=f"净现比 {f['ocf_to_np']:.0f}%" if "ocf_to_np" in f else f.get("report_date", ""), delta_color="off")
        fc4.metric("营收 / 净利同比", f"{f.get('revenue_yoy', '-')} / {f.get('profit_yoy', '-')}%", delta=f.get("report_date", ""), delta_color="off")
        st.caption(f"价值面解读：{ve['summary']}")

    # 1D / 1W / 1M / 3M Probability Price Intervals
    if diag.get("forecast_table"):
        st.subheader("🎯 未来 1天 / 1周 / 1个月 / 3个月 预期点位区间与上涨概率")
        st.dataframe(pd.DataFrame(diag["forecast_table"]), width="stretch", hide_index=True)

    # Official Shareholder Count (Chip Concentration) + 15-Min Intraday Microstructure + LHB!
    if target_type == "stock" and micro_chips:
        st.subheader("🔬 官方筹码集中度 & 15分钟盘口微观暗盘流（中长期看户数，短期看尾盘）")
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric(
            "最新股东户数变化（官方公告）",
            f"{micro_chips['holder_chg_pct']:+.1f}%" if micro_chips.get("holder_chg_pct") is not None else "-",
            delta=f"截止 {micro_chips.get('holder_date', '-')} | 户均 {micro_chips.get('holder_avg_mv_wan') or '-'}万",
            delta_color="off",
        )
        mc2.metric(
            "15分钟尾盘净买压 (14:30~15:00)",
            f"{micro_chips['late_session_flow_pct']:+.1f}%" if micro_chips.get("late_session_flow_pct") is not None else "-",
            delta=f"早盘(9:30~10:15) {micro_chips.get('morning_flow_pct') or 0:+.1f}%",
            delta_color="off",
        )
        mc3.metric("近期龙虎榜机构席位", "已上榜" if "已上榜" in micro_chips.get("lhb_note", "") or "🏛️" in micro_chips.get("lhb_note", "") else "未上榜")
        st.caption(
            f"- **筹码集中（影响中长期）**：{micro_chips.get('chip_label', '-')}\n"
            f"- **分时盘口（影响短期1~5日）**：{micro_chips.get('intraday_micro_label', '-')}\n"
            f"- **机构席位**：{micro_chips.get('lhb_note', '-')}"
        )

    # Smart Money Dark-Pool Control + Volume-Price + MACD + Fibonacci + Bruce Ep.19 4-in-1
    st.subheader("💰 主力暗盘控盘、量价、黄金分割与「周线→日线 四合一技术」")
    vp, mc, fb = diag["vp_pattern"], diag["macd_info"], diag["fib_info"]
    s_col1, s_col2 = st.columns(2)
    with s_col1:
        st.markdown(
            f"- **主力意图与暗盘控盘**：{sf.get('behavior_tag', '-')}（控盘度 `{sf.get('control_score', 50)}/100`，涨跌量比 `{sf.get('up_dn_vol_ratio', 1.0)}`）\n"
            f"- **近10日暗盘统计**：暗盘承接/洗盘 `{sf.get('accum_days_10', 0)}` 次 ｜ 拉高暗出 `{sf.get('distrib_days_10', 0)}` 次 ｜ {sf.get('curr_label', '-')}\n"
            f"- **历史同流向后续**：{sf.get('hist_text', '-')}"
        )
    with s_col2:
        st.markdown(
            f"- **显性量价形态**：{vp['pattern']} —— {vp['meaning']}\n"
            f"- **MACD (12,26,9)**：{mc['state']}（`{mc['detail']}`）\n"
            f"- **客观波段结构与黄金分割**：{fb['structure']} ｜ {fb['summary']}"
        )

    b4 = diag.get("bruce_4in1") or {}
    if b4.get("ok"):
        st.info(f"**布鲁斯第 19 集（周线定方向 → 日线找拐点）四合一诊断**：{b4['verdict']}")
        w_res, d_res = b4.get("weekly"), b4.get("daily")
        b4_rows = []
        if w_res:
            b4_rows.append({"周期": "周K线(中线)", "综合": w_res["dir"], "一目均衡(7,22,44)": f"{w_res['ichi_pos']} (云:{w_res['cloud_range']})", "VW-MACD(12,26,9)": w_res["vwmacd_state"], "CCI(14)": w_res["cci_state"]})
        if d_res:
            b4_rows.append({"周期": "日K线(短线)", "综合": d_res["dir"], "一目均衡(7,22,44)": f"{d_res['ichi_pos']} (云:{d_res['cloud_range']})", "VW-MACD(12,26,9)": d_res["vwmacd_state"], "CCI(14)": d_res["cci_state"]})
        st.dataframe(pd.DataFrame(b4_rows), width="stretch", hide_index=True)

    # Holding P&L Card
    if diag["holding"]:
        h = diag["holding"]
        st.subheader("💼 你的持仓盈亏与风控提示")
        hc1, hc2, hc3, hc4 = st.columns(4)
        hc1.metric("持仓成本价", f"{h['cost_price']:.3f}", delta=f"数量 {int(h['shares'])}", delta_color="off")
        hc2.metric("当前持仓市值", f"¥{h['market_value']:,.2f}")
        hc3.metric("浮动盈亏", f"¥{h['pnl_amount']:+,.2f}", delta=f"{h['pnl_pct']:+.2f}%")
        hc4.metric("建议保护/止损线", f"{h['protect_price']:.3f}")
        st.warning(f"**针对你当前持仓的建议**：{h['advice']}")

    # Swing-T Card
    sw = diag["swing_t"]
    st.subheader("⚡ 波段做T与区间参考卡")
    tc1, tc2 = st.columns(2)
    with tc1:
        st.markdown(f"- **行情模式**：{sw['regime_mode']}\n- **做T策略**：{sw['regime_t_rule']}\n- **振幅评估**：{sw['t_feasibility']}")
    with tc2:
        st.markdown(
            f"- **参考支撑/低吸区**：`{sw['support_zone'][0]:.3f} ~ {sw['support_zone'][1]:.3f}`\n"
            f"- **参考压力/高抛区**：`{sw['resistance_zone'][0]:.3f} ~ {sw['resistance_zone'][1]:.3f}`\n"
            f"- **风控止损线(2×ATR)**：`{sw['stop_loss']:.3f}`（{sw['stop_loss_pct']:.1f}%）"
        )
    st.info(f"**今日做T信号**：{sw['t_action']}")
    if sw["squeeze_hint"]:
        st.warning(sw["squeeze_hint"])

    # 3-Pane Chart with OPTIONAL Historical Top/Bottom Markers + Ichimoku Cloud & CCI/VWMACD toggle!
    st.subheader("📈 极简走势、一目均衡云层、顶底标记与 VW-MACD / CCI 复盘图")
    ch1, ch2, ch3 = st.columns([1.1, 1.1, 1.4])
    with ch1:
        show_tb = st.checkbox("显示「历史顶底标记」", value=True)
        show_ichi = st.checkbox("叠加「一目均衡云层(7,22,44)」", value=True)
    with ch2:
        sub_pane = st.radio("第 3 副图指标：", ["VW-MACD(12,26,9)", "CCI(14) ±150"], horizontal=False)
    with ch3:
        lookback_bars = st.radio("K线窗口：", [120, 250], format_func=lambda x: f"近 {x} 交易日", horizontal=True)

    kdf = diag["df"].tail(lookback_bars).copy()
    min_d = kdf["date"].min()
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.58, 0.19, 0.23])
    fig.add_trace(
        go.Candlestick(
            x=kdf["date"], open=kdf["open"], high=kdf["high"], low=kdf["low"], close=kdf["close"],
            name="K线", increasing_line_color="#cf222e", decreasing_line_color="#1a7f37",
        ),
        row=1, col=1,
    )
    if show_ichi and "ichi_span_a" in kdf.columns:
        fig.add_trace(go.Scatter(x=kdf["date"], y=kdf["ichi_span_a"], name="一目先行A", line=dict(color="rgba(26,127,55,0.45)", width=1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=kdf["date"], y=kdf["ichi_span_b"], name="一目先行B(云层)", fill="tonexty", fillcolor="rgba(31,111,235,0.08)", line=dict(color="rgba(207,34,46,0.45)", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=kdf["date"], y=kdf["ma20"], name="MA20", line=dict(color="#1f6feb", width=1.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=kdf["date"], y=kdf["ma60"], name="MA60", line=dict(color="#d29922", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=kdf["date"], y=kdf["boll_upper"], name="布林上轨", line=dict(color="#8c959f", width=1, dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=kdf["date"], y=kdf["boll_lower"], name="布林下轨", line=dict(color="#8c959f", width=1, dash="dot")), row=1, col=1)

    if show_tb:
        bm = diag["top_bot_marks"]["bottom_marks"]
        tm = diag["top_bot_marks"]["top_marks"]
        bm = bm[bm["date"] >= min_d] if not bm.empty else bm
        tm = tm[tm["date"] >= min_d] if not tm.empty else tm
        if not bm.empty:
            fig.add_trace(go.Scatter(x=bm["date"], y=bm["low"] * 0.985, mode="markers", name="阶段底信号", marker=dict(symbol="triangle-up", size=9, color="#1a7f37")), row=1, col=1)
        if not tm.empty:
            fig.add_trace(go.Scatter(x=tm["date"], y=tm["high"] * 1.015, mode="markers", name="阶段顶信号", marker=dict(symbol="triangle-down", size=9, color="#cf222e")), row=1, col=1)

    fig.add_hline(y=sw["stop_loss"], line_dash="dash", line_color="#cf222e", annotation_text=f"止损 {sw['stop_loss']:.2f}", row=1, col=1)
    if diag["holding"]:
        cp = diag["holding"]["cost_price"]
        fig.add_hline(y=cp, line_dash="solid", line_color="#8250df", annotation_text=f"我的成本 {cp:.2f}", row=1, col=1)

    vol_colors = ["#cf222e" if c >= o else "#1a7f37" for c, o in zip(kdf["close"], kdf["open"])]
    fig.add_trace(go.Bar(x=kdf["date"], y=kdf["volume"], name="成交量", marker_color=vol_colors, opacity=0.65), row=2, col=1)

    if sub_pane.startswith("VW-MACD") and "vwmacd_hist" in kdf.columns:
        m_colors = ["#cf222e" if v >= 0 else "#1a7f37" for v in kdf["vwmacd_hist"].fillna(0)]
        fig.add_trace(go.Bar(x=kdf["date"], y=kdf["vwmacd_hist"], name="VWMACD柱", marker_color=m_colors, opacity=0.65), row=3, col=1)
        fig.add_trace(go.Scatter(x=kdf["date"], y=kdf["vwmacd_dif"], name="VWDIF", line=dict(color="#1f6feb", width=1.2)), row=3, col=1)
        fig.add_trace(go.Scatter(x=kdf["date"], y=kdf["vwmacd_dea"], name="VWDEA", line=dict(color="#d29922", width=1.2)), row=3, col=1)
    else:
        fig.add_trace(go.Scatter(x=kdf["date"], y=kdf["cci14"], name="CCI(14)", line=dict(color="#0969da", width=1.5)), row=3, col=1)
        fig.add_hline(y=150, line_dash="dash", line_color="#cf222e", row=3, col=1)
        fig.add_hline(y=-150, line_dash="dash", line_color="#1a7f37", row=3, col=1)
        fig.add_hline(y=0, line_dash="dot", line_color="#6e7781", row=3, col=1)

    fig.update_layout(height=640, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    with st.expander("展开查看：10 维顶底、暗盘控盘、量价、消息与技术明细"):
        st.dataframe(pd.DataFrame(diag["metrics_table"]), width="stretch", hide_index=True)
