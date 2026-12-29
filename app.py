"""Main Streamlit V3 application entrypoint:
6-Page A-Share Left-Side & Institutional Research, Portfolio & Stock Recommender Platform.
"""
from __future__ import annotations

import hmac
import os
import socket

import streamlit as st

from data.db import init_db, load_kv
from pages_ui.glossary import render_glossary_expander
from data.fetcher import (
    BROAD_INDICES,
    fetch_bruce_three_layer_data,
    fetch_etf_kline,
    fetch_external_macro,
    fetch_index_kline,
    fetch_macro_event_radar,
    fetch_market_sentiment_breadth,
    fetch_market_valuation,
    fetch_policy_news,
    fetch_ths_industry_flow_multi,
    load_all_indices_dfs,
    load_all_sector_dfs,
    sync_all_core_data,
)
from engine.bruce_system import evaluate_bruce_three_layers
from engine.market_regime import build_all_indices_matrix, evaluate_market_regime
from engine.sector_radar import build_sector_radar
from pages_ui.p1_overview import render_overview_page
from pages_ui.p2_market import render_market_page
from pages_ui.p3_sector import render_sector_page
from pages_ui.p4_portfolio import render_portfolio_page
from pages_ui.p5_backtest import render_backtest_page
from pages_ui.p6_recommend import render_recommend_page


st.set_page_config(
    page_title="A股周期、三层资金追踪与左侧投研平台 V4",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.35rem; padding-bottom: 2rem; }
    [data-testid="stMetricValue"] { font-size: 1.42rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _get_configured_password() -> str:
    env_pw = os.environ.get("APP_PASSWORD", "").strip()
    if env_pw:
        return env_pw
    try:
        if "APP_PASSWORD" in st.secrets:
            return str(st.secrets["APP_PASSWORD"]).strip()
    except Exception:
        pass
    return ""


def _require_login() -> bool:
    """Enforce password gate whenever APP_PASSWORD is set in Secrets or env."""
    expected = _get_configured_password()
    if not expected:
        return True
    if st.session_state.get("auth_ok"):
        return True

    st.markdown("### 🔒 个人 A 股投研与持仓平台 — 请输入访问密码")
    st.caption("本平台包含你的个人持仓成本与分析记录，已开启访问密码保护。")
    with st.form("login_gate_form"):
        entered = st.text_input("访问密码", type="password", placeholder="请输入你在 Secrets 中设置的密码")
        ok_btn = st.form_submit_button("🔓 登录进入平台", type="primary")
    if ok_btn:
        if hmac.compare_digest(entered, expected):
            st.session_state["auth_ok"] = True
            st.rerun()
        else:
            st.error("密码不正确，请重试。")
    st.stop()
    return False


_require_login()
init_db()


@st.cache_data(ttl=300, show_spinner=False)
def _load_core_state(index_symbol: str, trading_style: str, sync_token: str) -> dict:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    del sync_token
    idx_meta = BROAD_INDICES.get(index_symbol, BROAD_INDICES["sh000300"])

    tasks = {
        "idx_df": lambda: fetch_index_kline(index_symbol, force=False),
        "hs300_df": lambda: fetch_index_kline("sh000300", force=False),
        "wide_etf_df": lambda: fetch_etf_kline(idx_meta["etf"], force=False),
        "valuation": lambda: fetch_market_valuation(index_symbol, force=False),
        "sentiment": lambda: fetch_market_sentiment_breadth(force=False),
        "bruce_raw": lambda: fetch_bruce_three_layer_data(force=False),
        "ths_flow_multi": lambda: fetch_ths_industry_flow_multi(force=False),
        "external_macro": lambda: fetch_external_macro(force=False),
        "macro_events": lambda: fetch_macro_event_radar(force=False),
        "policy_news": lambda: fetch_policy_news(force=False),
    }
    fetched: dict = {}
    ex = ThreadPoolExecutor(max_workers=6)
    fmap = {ex.submit(fn): k for k, fn in tasks.items()}
    try:
        for fut in as_completed(fmap, timeout=22.0):
            k = fmap[fut]
            try:
                fetched[k] = fut.result(timeout=1.0)
            except Exception:
                fetched[k] = None
    except Exception:
        pass
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    import pandas as pd

    idx_df = fetched.get("idx_df") if isinstance(fetched.get("idx_df"), pd.DataFrame) else pd.DataFrame()
    hs300_df = idx_df if index_symbol == "sh000300" else (
        fetched.get("hs300_df") if isinstance(fetched.get("hs300_df"), pd.DataFrame) else pd.DataFrame()
    )
    wide_etf_df = fetched.get("wide_etf_df") if isinstance(fetched.get("wide_etf_df"), pd.DataFrame) else pd.DataFrame()
    valuation = fetched.get("valuation") or {}
    sentiment = fetched.get("sentiment") or {}
    bruce_raw = fetched.get("bruce_raw") or {}
    ths_flow_multi = fetched.get("ths_flow_multi") or {}
    external_macro = fetched.get("external_macro") or {}
    macro_events = fetched.get("macro_events") or {}
    policy_news = fetched.get("policy_news") or []

    bruce_layers = evaluate_bruce_three_layers(
        valuation=valuation,
        sentiment=sentiment,
        external_macro=external_macro,
        bruce_data=bruce_raw,
        hs300_df=hs300_df,
    )

    indices_dfs = load_all_indices_dfs()
    indices_matrix, style_summary = build_all_indices_matrix(indices_dfs, BROAD_INDICES)

    regime = evaluate_market_regime(
        index_symbol=index_symbol,
        index_name=idx_meta["name"],
        index_df=idx_df,
        valuation=valuation,
        sentiment=sentiment,
        wide_etf_df=wide_etf_df,
        external_macro=external_macro,
        macro_events=macro_events,
        trading_style=trading_style,
    )

    sector_dfs = load_all_sector_dfs(auto_fetch_missing=False)
    sector_df = build_sector_radar(sector_dfs, benchmark_df=hs300_df, ths_flow_multi=ths_flow_multi)
    ths_boards = (sentiment or {}).get("ths_boards", [])
    return {
        "regime": regime,
        "indices_matrix": indices_matrix,
        "style_summary": style_summary,
        "external_macro": external_macro,
        "macro_events": macro_events,
        "policy_news": policy_news,
        "sector_df": sector_df,
        "hs300_df": hs300_df,
        "ths_boards": ths_boards,
        "bruce_layers": bruce_layers,
    }


with st.sidebar:
    st.title("📊 A股投研与资金追踪 V4")
    page = st.radio(
        "功能导航",
        options=[
            "1. 每日决策总览",
            "2. 大盘周期与情绪监控",
            "3. 行业与板块轮动雷达",
            "4. 持仓管理与标的体检",
            "5. 多股回测验证实验室",
            "6. 左侧与波段选股推荐",
        ],
    )

    st.divider()
    style_label = st.radio(
        "我的交易风格偏好",
        options=["💎 左侧低吸优先（默认）", "📈 右侧趋势优先"],
        index=0,
    )
    trading_style = "left" if "左侧" in style_label else "right"

    idx_options = list(BROAD_INDICES.keys())
    selected_idx = st.selectbox(
        "大盘深度拆解基准指数",
        options=idx_options,
        format_func=lambda k: f"{BROAD_INDICES[k]['name']} ({BROAD_INDICES[k]['style']})",
        index=0,
    )

    last_sync, _ = load_kv("last_full_sync")
    sync_time = last_sync.get("time", "尚未同步") if isinstance(last_sync, dict) else "尚未同步"
    st.caption(f"最近完整同步：{sync_time}")

    trigger_full_sync = st.button("🔄 一键完整同步真实数据", type="primary", width="stretch")
    trigger_fast_sync = st.button("⚡ 手机极速同步（核心大盘+12板块）", width="stretch")

    st.divider()
    # Auto-detect real LAN IPv4 (skip 198.18.x.x VPN TUN adapter) for mobile access
    lan_ip = "192.168.x.x"
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip.startswith(("192.168.", "10.", "172.")) and not ip.startswith("198.18."):
                lan_ip = ip
                break
    except Exception:
        pass
    st.caption(
        f"📱 **手机同Wi-Fi访问**：`http://{lan_ip}:8501`\n"
        "（首次打不开请右键管理员运行 `D:\\AI\\A\\开启手机访问.bat` 放行 8501 端口）"
    )
    if _get_configured_password() and st.session_state.get("auth_ok"):
        if st.button("🔒 退出登录 / 锁定页面", width="stretch"):
            st.session_state["auth_ok"] = False
            st.rerun()

    st.caption(
        "风险提示：本平台为个人量化数据与历史统计工具，不构成投资建议。"
    )

# Mobile-friendly main-area sync bar (visible even when sidebar is collapsed on phone!)
if sync_time == "尚未同步":
    st.warning("📡 当前云端尚未同步过行情数据（点下方按钮约 15 秒完成并行拉取，手机与电脑共享同步结果）。")
    if st.button("🔄 立即同步真实行情数据（手机推荐）", type="primary"):
        trigger_full_sync = True

if trigger_full_sync or trigger_fast_sync:
    mode_txt = "极速并行" if trigger_fast_sync else "完整并行"
    pbar = st.progress(0.0, text=f"正在{mode_txt}拉取真实数据源（超时自动跳过，不再卡死）...")
    res = sync_all_core_data(
        force=True,
        fast_mode=trigger_fast_sync,
        progress_cb=lambda frac, msg: pbar.progress(frac, text=msg),
    )
    pbar.empty()
    st.cache_data.clear()
    st.success(f"同步完成！大盘 {res['indices']} 个，行业ETF {res['sectors']} 个。")
    if res["errors"]:
        with st.expander("查看部分海外延迟跳过项"):
            st.write(res["errors"])
    st.rerun()

state = _load_core_state(selected_idx, trading_style, sync_time)
render_glossary_expander()

if page.startswith("1."):
    render_overview_page(
        regime=state["regime"],
        indices_matrix=state["indices_matrix"],
        style_summary=state["style_summary"],
        external_macro=state["external_macro"],
        macro_events=state["macro_events"],
        policy_news=state["policy_news"],
        sector_df=state["sector_df"],
        benchmark_df=state["hs300_df"],
        trading_style=trading_style,
        bruce_layers=state["bruce_layers"],
    )
elif page.startswith("2."):
    render_market_page(
        regime=state["regime"],
        indices_matrix=state["indices_matrix"],
        style_summary=state["style_summary"],
        external_macro=state["external_macro"],
        macro_events=state["macro_events"],
        policy_news=state["policy_news"],
        bruce_layers=state["bruce_layers"],
    )
elif page.startswith("3."):
    render_sector_page(
        sector_df=state["sector_df"],
        ths_boards=state["ths_boards"],
        benchmark_df=state["hs300_df"],
    )
elif page.startswith("4."):
    render_portfolio_page(
        benchmark_df=state["hs300_df"],
        ths_boards=state["ths_boards"],
        policy_news=state["policy_news"],
        trading_style=trading_style,
    )
elif page.startswith("5."):
    render_backtest_page()
else:
    render_recommend_page(
        regime=state["regime"],
        macro_events=state["macro_events"],
        sector_df=state["sector_df"],
        benchmark_df=state["hs300_df"],
    )
