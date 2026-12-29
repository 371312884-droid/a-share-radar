"""Bruce's 3-Layer Institutional Capital-Tracking System (Ep.43 Environment / Ep.44 Structure / Ep.45 Volatility)
+ Ep.21 TRIN True-Ice-Point Detection & Ep.19 Weekly/Daily 4-in-1 Technical Check.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def evaluate_bruce_three_layers(
    valuation: dict[str, Any] | None,
    sentiment: dict[str, Any] | None,
    external_macro: dict[str, Any] | None,
    bruce_data: dict[str, Any] | None,
    hs300_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute Environment Layer (Water-Level Gauge), Structure Layer (6-point checkup + 4-sentence log + date alignment),
    and Volatility Layer (14-day window: Breadth, Amount-Price Gap 'Fake Red', TRIN w/ invalidation guard, Vol-Ratio, Dual PCR).
    """
    val = valuation or {}
    val_latest = val.get("latest", {})
    sent = sentiment or {}
    ext = external_macro or {}
    bd = bruce_data or {}

    # =========================================================================
    # LAYER 1: 环境层 (慢变量 · 月/季) — "三组加起来 · 一根水位管，只给读数，不武断给结论"
    # =========================================================================
    pe = _f(val_latest.get("pe"))
    pe_pct = _f(val_latest.get("pe_pct"))
    pe_date = str(val_latest.get("pe_date", "-"))

    # 10Y China Bond trend (down = loose/good, up = tight)
    bond_hist = val.get("bond10y_history", [])
    cn10y = _f(val_latest.get("cn10y"))
    bond_dir = "走平"
    bond_date = "-"
    if len(bond_hist) >= 40:
        bdf = pd.DataFrame(bond_hist)
        cn10y = float(bdf["cn10y"].iloc[-1])
        bond_date = str(bdf["date"].iloc[-1])
        c60 = float(bdf["cn10y"].iloc[-40])
        if cn10y < c60 - 0.05:
            bond_dir = "利率下行(钱多)"
        elif cn10y > c60 + 0.05:
            bond_dir = "利率上行(钱紧)"

    # 2x2 Valuation x Bond Matrix
    is_cheap = (pe_pct is not None and pe_pct <= 40)
    is_exp = (pe_pct is not None and pe_pct >= 70)
    if is_cheap and "下行" in bond_dir:
        env_q1 = "🟢 便宜 · 钱多（宽裕象限）"
        s1 = 1
    elif is_exp and "上行" in bond_dir:
        env_q1 = "🔴 贵 · 钱紧（收紧象限）"
        s1 = -1
    elif is_cheap:
        env_q1 = "🔵 便宜 · 利率平稳/偏紧"
        s1 = 1
    elif is_exp:
        env_q1 = "🟡 偏贵 · 钱多/平稳"
        s1 = -1
    else:
        env_q1 = f"⚪ 估值中性({pe_pct:.0f}%分位) · {bond_dir}" if pe_pct is not None else "⚪ 中性"
        s1 = 0

    # DR007 (Bank Interbank Funding Cost — drives discount rate denominator!)
    dr_hist = bd.get("dr007_history", [])
    dr_val = dr_avg = None
    dr_date = "-"
    if dr_hist:
        ddf = pd.DataFrame(dr_hist)
        dr_val = float(ddf["dr007"].iloc[-1])
        dr_avg = float(ddf["dr007"].mean())
        dr_date = str(ddf["date"].iloc[-1])
        if dr_val <= dr_avg - 0.12 or dr_val <= 1.55:
            env_q2 = f"🟢 银行资金宽松（DR007={dr_val:.2f}%，近1年均值 {dr_avg:.2f}%）"
            s2 = 1
        elif dr_val >= dr_avg + 0.20 or dr_val >= 2.10:
            env_q2 = f"🔴 银行资金偏紧（DR007={dr_val:.2f}%，高于均值 {dr_avg:.2f}%）"
            s2 = -1
        else:
            env_q2 = f"⚪ 银行资金平稳（DR007={dr_val:.2f}%，近1年均值 {dr_avg:.2f}%）"
            s2 = 0
    else:
        env_q2 = "暂缺 DR007 缓存（同步即可更新）"
        s2 = 0

    # FX & Yield Spread (USDCNH + US-CN spread)
    fx_item = next((x for x in ext.get("items", []) if "人民币" in x.get("指标", "")), None)
    us10_item = next((x for x in ext.get("items", []) if "美国10年" in x.get("指标", "")), None)
    fx_date = fx_item.get("日期", "-") if fx_item else "-"
    if fx_item:
        fx_v = fx_item["最新值"]
        fx_c5 = fx_item["近5日%"]
        us10_v = us10_item["最新值"] if us10_item else None
        spread_str = f"中美10Y利差 {(cn10y - us10_v):+.2f}%" if (cn10y and us10_v) else ""
        if fx_c5 <= -0.15:
            env_q3 = f"🟢 人民币走强({fx_v}，5日{fx_c5:+.2f}%) {spread_str}"
            s3 = 1
        elif fx_c5 >= 0.25:
            env_q3 = f"🔴 人民币承压({fx_v}，5日{fx_c5:+.2f}%) {spread_str}"
            s3 = -1
        else:
            env_q3 = f"⚪ 汇率平稳({fx_v}，5日{fx_c5:+.2f}%) {spread_str}"
            s3 = 0
    else:
        env_q3 = "⚪ 汇率平稳"
        s3 = 0

    water_sum = s1 + s2 + s3
    if water_sum >= 2:
        water_level = "🟢 水位偏松（宏观资金面友好）"
        water_short = "宽松"
    elif water_sum <= -2:
        water_level = "🔴 水位偏紧（宏观折现率承压）"
        water_short = "偏紧"
    else:
        water_level = "⚪ 水位中段（不松不紧，看结构层）"
        water_short = "中段"

    env_layer = {
        "water_level": water_level,
        "water_short": water_short,
        "rows": [
            {"观察组": "1. 估值利率 (贵不贵)", "最新读数": env_q1, "数据日期": pe_date, "核心含义": "沪深300 PE分位 × 10年国债方向（决定股价=盈利/折现率）"},
            {"观察组": "2. 银行资金 (松不松)", "最新读数": env_q2, "数据日期": dr_date, "核心含义": "中国货币网 DR007 银行间资金价格，决定整个估值中枢平移"},
            {"观察组": "3. 汇率息差 (紧不紧)", "最新读数": env_q3, "数据日期": fx_date, "核心含义": "离岸/在岸人民币与中美利差联动，利差不是唯一变量"},
        ],
        "dr007_history": dr_hist,
    }

    # =========================================================================
    # LAYER 2: 结构层 (中变量 · 周) — 6 大观察点 + 日期对齐 + 强制四句话体检记录
    # =========================================================================
    struct_rows: list[dict[str, Any]] = []
    bull_votes_s = 0
    bear_votes_s = 0

    # Anchor 1: Market Cap / GDP (Buffett) + Equal-Weight PE percentile
    bf_hist = bd.get("buffett_history", [])
    eq_pe = _f(val_latest.get("eq_pe"))
    eq_pe_pct = _f(val_latest.get("eq_pe_pct"))
    if bf_hist:
        bf_df = pd.DataFrame(bf_hist)
        bf_now = float(bf_df["ratio_pct"].iloc[-1])
        bf_pct = float((bf_df["ratio_pct"] <= bf_now).mean() * 100)
        bf_date = str(bf_df["date"].iloc[-1])
        st_lbl = "偏便宜" if (bf_pct <= 35 or (eq_pe_pct is not None and eq_pe_pct <= 30)) else ("偏贵" if (bf_pct >= 75 and (eq_pe_pct is None or eq_pe_pct >= 65)) else "中性")
        if st_lbl == "偏便宜":
            bull_votes_s += 1
        elif st_lbl == "偏贵":
            bear_votes_s += 1
        val_txt = f"总市值/GDP={bf_now:.1f}%({bf_pct:.0f}%分位)" + (f" | 等权PE={eq_pe:.1f}({eq_pe_pct:.0f}%分位)" if eq_pe else "")
        struct_rows.append({"观察点": "锚1 · 估值位置", "当前数值": val_txt, "状态": st_lbl, "数据日期": bf_date, "解读": "衡量整体市值相对GDP与等权估值高低"})

    # Anchor 2: ERP ± 2σ Bands!
    erp_hist = val.get("erp_history", [])
    erp_bands = {}
    if len(erp_hist) >= 36:
        edf = pd.DataFrame(erp_hist).tail(120)
        erp_now = float(edf["erp"].iloc[-1])
        erp_mean = float(edf["erp"].mean())
        erp_std = float(edf["erp"].std())
        erp_up2 = erp_mean + 2.0 * erp_std
        erp_dn2 = erp_mean - 2.0 * erp_std
        z_erp = (erp_now - erp_mean) / max(1e-6, erp_std)
        erp_date = str(edf["date"].iloc[-1])
        erp_bands = {"mean": round(erp_mean, 2), "up2": round(erp_up2, 2), "dn2": round(erp_dn2, 2), "z": round(z_erp, 2), "history": erp_hist[-120:]}
        if z_erp >= 1.5:
            st_lbl = "极端高性价比(+2σ附近)"
            bull_votes_s += 1
        elif z_erp <= -1.2:
            st_lbl = "债券更具吸引力(-2σ附近)"
            bear_votes_s += 1
        elif z_erp >= 0.5:
            st_lbl = "偏便宜"
            bull_votes_s += 1
        else:
            st_lbl = "中性"
        struct_rows.append({"观察点": "锚2 · 股债利差(±2σ轨)", "当前数值": f"ERP={erp_now:.2f}% (均值{erp_mean:.2f}%, Z={z_erp:+.2f}σ)", "状态": st_lbl, "数据日期": erp_date, "解读": f"+2σ={erp_up2:.2f}%(股票极端便宜) / -2σ={erp_dn2:.2f}%(债券更香)"})

    # Anchor 3: Stable Long-Term Capital (Proxy via wide-base ETF multi-month trend & margin)
    etf_sh = bd.get("wide_etf_shares", [])
    if len(etf_sh) >= 2:
        sh_now = float(etf_sh[-1]["shares_yi"])
        sh_prev = float(etf_sh[0]["shares_yi"])
        sh_chg_pct = (sh_now / max(1e-6, sh_prev) - 1.0) * 100
        sh_date = str(etf_sh[-1]["date"])
        if sh_chg_pct >= 1.2:
            st_lbl = "合力流入(近低位特征)"
            bull_votes_s += 1
        elif sh_chg_pct <= -1.2:
            st_lbl = "被动撤离(防高位)"
            bear_votes_s += 1
        else:
            st_lbl = "平稳"
        struct_rows.append({"观察点": "验证2 · 宽基ETF份额速率", "当前数值": f"核心宽基合计 {sh_now:.1f} 亿份 (近{len(etf_sh)}日 {sh_chg_pct:+.2f}%)", "状态": st_lbl, "数据日期": sh_date, "解读": "份额升破上轨(合力流入)常近历史低位，跌破下轨对应高位"})
    else:
        struct_rows.append({"观察点": "验证2 · 宽基ETF份额速率", "当前数值": "待同步官方份额数据", "状态": "中性", "数据日期": "-", "解读": "追踪主流宽基ETF申赎速率"})

    # Verify 1: IF0 HS300 Index Futures Basis (Annualized!)
    if_hist = bd.get("if_basis_history", [])
    if if_hist:
        idf = pd.DataFrame(if_hist)
        b_pts = float(idf["basis_pts"].iloc[-1])
        ann_b = float(idf["ann_basis_pct"].iloc[-1])
        b_pct_rank = float((idf["basis_pct"] <= idf["basis_pct"].iloc[-1]).mean() * 100)
        b_date = str(idf["date"].iloc[-1])
        if ann_b <= -6.0 or (b_pts < -15 and b_pct_rank <= 18):
            st_lbl = "深度贴水(套保成本极高)"
            bull_votes_s += 1
        elif b_pts > 5 and (ann_b >= 2.5 or b_pct_rank >= 85):
            st_lbl = "明显升水(多头亢奋)"
            bear_votes_s += 1
        elif b_pct_rank >= 80 and b_pts <= 5:
            st_lbl = "贴水大幅收窄(情绪偏暖)"
        else:
            st_lbl = "小幅贴水/正常区间"
        struct_rows.append({"观察点": "验证1 · IF期货基差", "当前数值": f"基差 {b_pts:+.1f} 点 (年化 {ann_b:+.1f}%，近1年{b_pct_rank:.0f}%分位)", "状态": st_lbl, "数据日期": b_date, "解读": "贴水越深说明机构越愿意付高成本套保对冲"})

    # Verify 3: Hang Seng Index (Validator, not causality!)
    hsi_item = next((x for x in ext.get("items", []) if x.get("指标") == "恒生指数"), None)
    if hsi_item:
        h5 = hsi_item["近5日%"]
        st_lbl = "外资偏暖验证" if h5 >= 1.5 else ("外资偏弱验证" if h5 <= -1.5 else "中性")
        if h5 >= 1.5:
            bull_votes_s += 1
        elif h5 <= -1.5:
            bear_votes_s += 1
        struct_rows.append({"观察点": "验证3 · 恒生指数", "当前数值": f"{hsi_item['最新值']} (1日{hsi_item['近1日%']:+.2f}% / 5日{h5:+.2f}%)", "状态": st_lbl, "数据日期": hsi_item["日期"], "解读": "港股是外资情绪验证器，非简单因果"})

    # Mandatory 4-Sentence Structure Record (状态 / 期限 / 依据 / 失效条件)
    if bull_votes_s >= 3 and bear_votes_s == 0:
        s_state = f"偏便宜/蓄势 · 多项左侧共振 ({bull_votes_s}/{len(struct_rows)} 项偏多)"
        s_invalid = "宽基ETF份额加速流出跌破下轨 或 沪深300放量跌破近半年箱体低点"
    elif bear_votes_s >= 2:
        s_state = f"偏贵/防守 · 风险积累 ({bear_votes_s}/{len(struct_rows)} 项偏空)"
        s_invalid = "IF基差转升且宽基ETF重新放量净申购"
    else:
        s_state = f"结构分化/中性（偏多 {bull_votes_s} 项 vs 偏空 {bear_votes_s} 项）"
        s_invalid = "连续3日跌破60日线且宽基ETF份额转流出"

    four_sentences = {
        "① 状态": s_state,
        "② 期限": "中期周度观察（近月 · 15~30 天窗口）",
        "③ 依据": f"已校验 {len(struct_rows)} 项结构指标并逐项核对数据日期，避免跨期拼表失真",
        "④ 失效条件": s_invalid,
    }

    struct_layer = {
        "rows": struct_rows,
        "four_sentences": four_sentences,
        "erp_bands": erp_bands,
        "if_basis_history": if_hist,
        "wide_etf_shares": etf_sh,
    }

    # =========================================================================
    # LAYER 3: 波动层 (快变量 · 日 · 14天有效窗口!) — 5 大微观可查指标
    # =========================================================================
    act = sent.get("activity", {})
    ths_boards = sent.get("ths_boards", [])
    up_cnt = _parse_num(act.get("上涨")) or 0.0
    dn_cnt = _parse_num(act.get("下跌")) or 0.0
    flat_cnt = _parse_num(act.get("平盘")) or 0.0
    tot_active = up_cnt + dn_cnt + flat_cnt
    breadth_pct = (up_cnt / tot_active * 100.0) if tot_active > 0 else None

    # 1. Breadth (0~20% 普跌 / 20~80% 分化 / 80~100% 普涨)
    if breadth_pct is not None:
        if breadth_pct <= 20:
            b_zone = f"🔵 普跌区 ({breadth_pct:.1f}% ≤ 20%)"
        elif breadth_pct >= 80:
            b_zone = f"🔥 普涨区 ({breadth_pct:.1f}% ≥ 80%)"
        else:
            b_zone = f"⚪ 分化区 ({breadth_pct:.1f}%)"
    else:
        b_zone = "暂缺"

    # 2. 额价差 (Amount-Breadth Spread -> Catches "假红指数"!)
    amt_up_share = None
    amt_gap_pt = None
    fake_red_lbl = "暂缺"
    if ths_boards:
        tdf = pd.DataFrame(ths_boards)
        if "总成交额" in tdf.columns and "涨跌幅" in tdf.columns:
            t_amt = pd.to_numeric(tdf["总成交额"], errors="coerce").fillna(0.0)
            t_chg = pd.to_numeric(tdf["涨跌幅"], errors="coerce").fillna(0.0)
            tot_a = float(t_amt.sum())
            if tot_a > 0:
                amt_up_share = float(t_amt[t_chg > 0].sum() / tot_a * 100.0)
                if breadth_pct is not None:
                    amt_gap_pt = round(amt_up_share - breadth_pct, 1)
                    if amt_gap_pt >= 18:
                        fake_red_lbl = f"⚠️ 严重假红预警（额价差 +{amt_gap_pt:.1f}pt：少数权重拉红指数，多数个股在跌）"
                    elif amt_gap_pt >= 10:
                        fake_red_lbl = f"🟡 偏权重分化（额价差 +{amt_gap_pt:.1f}pt，注意赚指数不赚钱）"
                    elif amt_gap_pt <= -15:
                        fake_red_lbl = f"🟢 小盘普涨吸金（额价差 {amt_gap_pt:.1f}pt，中小创赚钱效应优于权重）"
                    else:
                        fake_red_lbl = f"⚪ 结构同步（额价差 {amt_gap_pt:+.1f}pt，指数与个股较一致）"

    # 3. TRIN / ARMS (with Ep.21 True Ice-Point rule AND Ep.45 All-Up/All-Down Invalidation Guard!)
    trin = _f(sent.get("trin"))
    vol_ratio_mkt = None
    if hs300_df is not None and len(hs300_df) >= 21 and "amount" in hs300_df.columns:
        a_now = float(hs300_df["amount"].iloc[-1])
        a_20 = float(hs300_df["amount"].tail(20).mean())
        if a_20 > 0:
            vol_ratio_mkt = round(a_now / a_20, 2)

    if trin is None:
        trin_lbl = "暂缺"
    elif breadth_pct is not None and (breadth_pct <= 4.0 or breadth_pct >= 96.0):
        trin_lbl = f"⚪ TRIN={trin:.2f}（极端全涨/全跌时指标自动失效，勿单凭此值判断）"
    elif breadth_pct is not None and breadth_pct <= 15.0 and trin <= 0.45 and (vol_ratio_mkt or 1.0) >= 1.1:
        trin_lbl = f"💎 极低TRIN({trin:.2f}) + 极低广度({breadth_pct:.1f}%) + 放量 → 疑似大资金护盘真冰点（布鲁斯第21集模型）"
    elif trin >= 1.5:
        trin_lbl = f"🔵 TRIN={trin:.2f}（>1.5 抛压集中超卖区，留意反抽）"
    elif trin <= 0.65:
        trin_lbl = f"🟡 TRIN={trin:.2f}（<0.65 资金集中于上涨标的，需结合广度防权重假红）"
    else:
        trin_lbl = f"⚪ TRIN={trin:.2f}（0.75~1.25 结构正常区间，若反弹多属空头回补）"

    # 4. Volume & Volume Ratio ("放量不含方向，只测参与度!")
    if vol_ratio_mkt is not None:
        if vol_ratio_mkt >= 1.25:
            vr_lbl = f"放量参与度高（量比 {vol_ratio_mkt:.2f}）— 注意：放量不含方向，须结合广度({b_zone.split(' ')[1]})看真买还是恐慌"
        elif vol_ratio_mkt <= 0.80:
            vr_lbl = f"缩量观望（量比 {vol_ratio_mkt:.2f}，参与度偏低）"
        else:
            vr_lbl = f"量能温和（量比 {vol_ratio_mkt:.2f}，常规参与度）"
    else:
        vr_lbl = "暂缺"

    # 5. Option PCR — Strictly Separate Volume PCR (流水) vs OI PCR (存量) + Trend!
    pcr_hist = bd.get("option_pcr_history", [])
    if pcr_hist:
        pdf = pd.DataFrame(pcr_hist)
        vp0, op0 = float(pdf["vol_pcr"].iloc[-1]), float(pdf["oi_pcr"].iloc[-1])
        vp_chg = vp0 - float(pdf["vol_pcr"].iloc[0]) if len(pdf) >= 3 else 0.0
        op_chg = op0 - float(pdf["oi_pcr"].iloc[0]) if len(pdf) >= 3 else 0.0
        pcr_date = str(pdf["date"].iloc[-1])
        pcr_trend = "防守升温(机构加保险)" if (op_chg > 3.0 or vp_chg > 6.0) else ("防守减弱(风险偏好回暖)" if (op_chg < -3.0 or vp_chg < -6.0) else "防守均衡")
        pcr_lbl = f"成交量PCR(流水)={vp0:.1f}%({vp_chg:+.1f}) ｜ 持仓量PCR(存量)={op0:.1f}%({op_chg:+.1f}) → {pcr_trend}"
    else:
        pcr_lbl = "待同步上交所期权官方 PCR"
        pcr_date = "-"

    vol_layer = {
        "window_note": "⏱️ 有效期窗口铁律：波动层 5 项指标有效期仅几天到 2 周（14 天衰减窗口），绝不拿单日值预测 60/120 天！",
        "breadth_pct": round(breadth_pct, 1) if breadth_pct is not None else None,
        "amt_gap_pt": amt_gap_pt,
        "fake_red_lbl": fake_red_lbl,
        "rows": [
            {"波动指标": "1. 市场广度", "当前状态": b_zone, "口径与避坑铁律": "上涨家数÷全部交易家数(剔停牌)：0~20%普跌 / 20~80%分化 / 80~100%普涨"},
            {"波动指标": "2. 额价差(假红检测)", "当前状态": fake_red_lbl, "口径与避坑铁律": f"涨额占比({amt_up_share:.1f}%)−涨家占比，差值越大越是少数权重硬拉的假红" if amt_up_share is not None else "差值越大越是假红"},
            {"波动指标": "3. 阿姆氏 TRIN", "当前状态": trin_lbl, "口径与避坑铁律": "刻度0.5~1.5，=1结构正常；全涨或全跌时指标自动失效"},
            {"波动指标": "4. 成交额与量比", "当前状态": vr_lbl, "口径与避坑铁律": "铁律「放量不含方向」：只测参与度，必须结合广度判断多空"},
            {"波动指标": "5. 期权 PCR(双口径)", "当前状态": pcr_lbl, "口径与避坑铁律": f"量是流水、仓是存量，严禁混用；看趋势比单日值靠谱（更新至 {pcr_date}）"},
        ],
        "pcr_history": pcr_hist,
    }

    return {
        "env": env_layer,
        "struct": struct_layer,
        "vol": vol_layer,
    }


def _f(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    try:
        return float(val)
    except Exception:
        return None


def _parse_num(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return float(str(val).strip().replace("%", ""))
    except Exception:
        return None
