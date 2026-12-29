"""V3 Core Quantitative Indicators:
- Adaptive Volatility-Calibrated Top/Bottom Engine (works for low-vol SSE, mid-vol CSI500, stocks & sectors)
- Hidden Accumulation (暗盘吸筹/下杀震仓) vs Hidden Distribution (明涨暗出) & Main-Force Control Score
- Volume-Price Pattern, MACD(12,26,9), Fibonacci Swing Structure, and Dual-Layer Probability Forecasts
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy().sort_values("date").reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume", "amount", "turnover"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    close = out["close"]
    open_p = out["open"].fillna(close)
    high = out["high"].fillna(close)
    low = out["low"].fillna(close)
    vol = out["volume"].fillna(0.0)
    amt = out["amount"].fillna(close * vol).fillna(0.0)

    # 1. Trend MAs
    for w in (5, 20, 60, 120, 250):
        out[f"ma{w}"] = close.rolling(w, min_periods=max(3, w // 3)).mean()

    out["ma20_slope"] = out["ma20"].pct_change(5) * 100
    out["ma60_slope"] = out["ma60"].pct_change(10) * 100
    out["ma250_slope"] = out["ma250"].pct_change(20) * 100

    out["bias_20"] = (close / out["ma20"] - 1.0) * 100
    out["bias_60"] = (close / out["ma60"] - 1.0) * 100
    out["bias_250"] = (close / out["ma250"] - 1.0) * 100

    # 2. MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["macd_dif"] = ema12 - ema26
    out["macd_dea"] = out["macd_dif"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = (out["macd_dif"] - out["macd_dea"]) * 2.0

    # 3. Bollinger Bands (20, 2)
    std20 = close.rolling(20, min_periods=10).std()
    out["boll_mid"] = out["ma20"]
    out["boll_upper"] = out["boll_mid"] + 2.0 * std20
    out["boll_lower"] = out["boll_mid"] - 2.0 * std20
    band_span = (out["boll_upper"] - out["boll_lower"]).replace(0, np.nan)
    out["boll_width"] = (band_span / out["boll_mid"]) * 100
    out["boll_pct_b"] = (close - out["boll_lower"]) / band_span
    out["boll_width_pct"] = (
        out["boll_width"]
        .rolling(250, min_periods=30)
        .rank(pct=True)
        * 100.0
    )

    # 4. ATR(14) & Intraday Amplitude
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=5).mean()
    out["atr_pct"] = (out["atr"] / close) * 100
    out["intraday_amp_pct"] = ((high - low) / prev_close.replace(0, np.nan)) * 100
    out["amp_20_avg"] = out["intraday_amp_pct"].rolling(20, min_periods=5).mean()

    # 5. ADX(14)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr_smooth = tr.ewm(alpha=1 / 14, adjust=False, min_periods=5).mean().replace(0, np.nan)
    plus_di = 100 * pd.Series(plus_dm, index=out.index).ewm(alpha=1 / 14, adjust=False, min_periods=5).mean() / tr_smooth
    minus_di = 100 * pd.Series(minus_dm, index=out.index).ewm(alpha=1 / 14, adjust=False, min_periods=5).mean() / tr_smooth
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    out["plus_di"] = plus_di
    out["minus_di"] = minus_di
    out["adx"] = dx.ewm(alpha=1 / 14, adjust=False, min_periods=5).mean()

    # 6. Daily pct_chg
    if "pct_chg" not in out.columns or out["pct_chg"].isna().all():
        out["pct_chg"] = close.pct_change() * 100
    else:
        out["pct_chg"] = pd.to_numeric(out["pct_chg"], errors="coerce").fillna(
            close.pct_change() * 100
        )

    # 7. OBV, Volume Ratio & Hidden Smart Money Flow (暗盘吸筹 vs 明涨暗出)
    direction = np.sign(close.diff().fillna(0.0))
    out["obv"] = (direction * vol).cumsum()
    out["obv_ma20"] = out["obv"].rolling(20, min_periods=5).mean()
    out["vol_ma20"] = vol.rolling(20, min_periods=5).mean().replace(0, np.nan)
    out["vol_ratio_20"] = vol / out["vol_ma20"]

    hl_span = (high - low).replace(0, np.nan)
    # Close Location Value in [0, 1]: 1 = closed at high (strong buying/lower shadow), 0 = closed at low (upper shadow/selling)
    clv = ((close - low) / hl_span).fillna(0.5)
    out["clv"] = clv
    mfm = (clv * 2.0) - 1.0  # [-1, +1]

    # Hidden Accumulation Flag: price dropped (pct_chg < 0) YET closed strongly in upper half (clv >= 0.58) or bullish candle (close > open) with volume
    out["hidden_accum"] = (
        ((out["pct_chg"] < 0) & (clv >= 0.58) & (out["vol_ratio_20"] >= 0.85))
        | ((out["pct_chg"] < -0.5) & (close > open_p) & ((close - low) > (high - close) * 1.3))
    )
    # Hidden Distribution Flag: price rose (pct_chg > 0) YET closed weak in lower 40% (long upper shadow / high-open-low-close) on volume
    out["hidden_distrib"] = (
        (out["pct_chg"] > 0.3)
        & (clv <= 0.38)
        & (out["vol_ratio_20"] >= 1.15)
    )

    # Adjusted Smart Money Net Flow: dark-pool buying on down-days counts POSITIVE; dark-pool selling on up-days counts NEGATIVE!
    adj_mfm = mfm.copy()
    adj_mfm = np.where(out["hidden_accum"], np.maximum(adj_mfm, 0.45), adj_mfm)
    adj_mfm = np.where(out["hidden_distrib"], np.minimum(adj_mfm, -0.45), adj_mfm)
    out["smart_flow"] = pd.Series(adj_mfm, index=out.index) * amt
    out["cmf_5"] = out["smart_flow"].rolling(5, min_periods=2).sum() / amt.rolling(5, min_periods=2).sum().replace(0, np.nan) * 100
    out["cmf_20"] = out["smart_flow"].rolling(20, min_periods=5).sum() / amt.rolling(20, min_periods=5).sum().replace(0, np.nan) * 100

    # 8. RSI(6) & RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    for period in (6, 14):
        avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        out[f"rsi{period}"] = 100 - (100 / (1 + rs))

    # 9. Box & Drawdown from 250d/500d High (Crucial for Left-Side Deep Drawdown!)
    out["high_20"] = high.rolling(20, min_periods=5).max()
    out["low_20"] = low.rolling(20, min_periods=5).min()
    out["high_60"] = high.rolling(60, min_periods=10).max()
    out["low_60"] = low.rolling(60, min_periods=10).min()
    out["high_250"] = high.rolling(250, min_periods=30).max()
    out["dd_from_high250"] = (close / out["high_250"] - 1.0) * 100

    # 10. Bruce Ep.19 4-in-1 Indicators: ICHIMOKU(7,22,44) + VW-MACD(12,26,9) + CCI(14)
    # 10a. ICHIMOKU(7, 22, 44) tailored for A-share trading calendar
    out["ichi_tenkan"] = (high.rolling(7, min_periods=4).max() + low.rolling(7, min_periods=4).min()) / 2.0
    out["ichi_kijun"] = (high.rolling(22, min_periods=10).max() + low.rolling(22, min_periods=10).min()) / 2.0
    # Shifted forward by 22 bars for current cloud boundaries (causal at bar t: uses t-22's tenkan/kijun & span_b)
    span_a_raw = (out["ichi_tenkan"] + out["ichi_kijun"]) / 2.0
    span_b_raw = (high.rolling(44, min_periods=20).max() + low.rolling(44, min_periods=20).min()) / 2.0
    out["ichi_span_a"] = span_a_raw.shift(22)
    out["ichi_span_b"] = span_b_raw.shift(22)

    # 10b. VW-MACD(12, 26, 9): Volume-Weighted EMA12 - Volume-Weighted EMA26 (filters low-vol fake crosses!)
    pv = close * vol
    vw_ema12 = pv.ewm(span=12, adjust=False).mean() / vol.ewm(span=12, adjust=False).mean().replace(0, np.nan)
    vw_ema26 = pv.ewm(span=26, adjust=False).mean() / vol.ewm(span=26, adjust=False).mean().replace(0, np.nan)
    out["vwmacd_dif"] = (vw_ema12 - vw_ema26).fillna(out["macd_dif"])
    out["vwmacd_dea"] = out["vwmacd_dif"].ewm(span=9, adjust=False).mean()
    out["vwmacd_hist"] = (out["vwmacd_dif"] - out["vwmacd_dea"]) * 2.0

    # 10c. CCI(14): Commodity Channel Index (fast vectorized NumPy sliding window MAD!)
    tp = (high + low + close) / 3.0
    tp_ma14 = tp.rolling(14, min_periods=7).mean()
    tp_vals = tp.to_numpy(dtype=float)
    md_arr = np.full(len(tp_vals), np.nan, dtype=float)
    if len(tp_vals) >= 14:
        win14 = np.lib.stride_tricks.sliding_window_view(tp_vals, 14)
        md_arr[13:] = np.nanmean(np.abs(win14 - np.nanmean(win14, axis=1, keepdims=True)), axis=1)
    tp_md14 = pd.Series(md_arr, index=tp.index).replace(0, np.nan)
    out["cci14"] = (tp - tp_ma14) / (0.015 * tp_md14)

    return out


def resample_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """Resample daily OHLCV into weekly bars for Bruce Ep.19 Weekly -> Daily top-down check."""
    if df is None or len(df) < 30:
        return pd.DataFrame()
    w = df.copy()
    w["date"] = pd.to_datetime(w["date"])
    w = w.set_index("date").sort_index()
    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    if "amount" in w.columns:
        agg["amount"] = "sum"
    wk = w.resample("W-FRI").agg(agg).dropna(subset=["close"]).reset_index()
    wk["pct_chg"] = wk["close"].pct_change() * 100
    return add_technical_indicators(wk) if len(wk) >= 20 else pd.DataFrame()


def evaluate_bruce_4in1_tech(daily_ind: pd.DataFrame) -> dict[str, Any]:
    """Bruce Ep.19 Multi-Timeframe 4-in-1 Technical Check:
    Weekly -> Daily using ICHIMOKU(7,22,44) + VW-MACD(12,26,9) + BOLL(20) + CCI(14).
    """
    if daily_ind is None or len(daily_ind) < 50:
        return {"ok": False}

    def _eval_one(ind: pd.DataFrame) -> dict[str, Any]:
        last = ind.iloc[-1]
        prev = ind.iloc[-2]
        close = float(last["close"])
        sa, sb = last.get("ichi_span_a"), last.get("ichi_span_b")
        tenkan, kijun = last.get("ichi_tenkan"), last.get("ichi_kijun")

        if pd.notna(sa) and pd.notna(sb):
            cloud_top, cloud_bot = max(float(sa), float(sb)), min(float(sa), float(sb))
            if close > cloud_top:
                ichi_pos = "云层上方(多头)"
                ichi_pts = 1
            elif close < cloud_bot:
                ichi_pos = "云层下方(空头压制)"
                ichi_pts = -1
            else:
                ichi_pos = "云层内部(震荡变盘)"
                ichi_pts = 0
        else:
            ichi_pos = "云层形成中"
            ichi_pts = 0
            cloud_top = cloud_bot = None

        vw_dif = float(last.get("vwmacd_dif") or 0)
        vw_dea = float(last.get("vwmacd_dea") or 0)
        vw_hist = float(last.get("vwmacd_hist") or 0)
        vw_prev_hist = float(prev.get("vwmacd_hist") or 0)
        if vw_dif > vw_dea:
            vw_state = "多头(红柱放大)" if vw_hist >= vw_prev_hist else "多头(红柱缩短·动能放缓)"
            vw_pts = 1
        else:
            vw_state = "空头(绿柱缩短·跌势收敛)" if vw_hist > vw_prev_hist else "空头(绿柱放大·下行风险)"
            vw_pts = -1

        cci = float(last.get("cci14")) if pd.notna(last.get("cci14")) else 0.0
        # CCI peak/trough divergence over recent 25 bars ("CCI把几个高点连起来")
        recent = ind.tail(25)
        half = len(recent) // 2
        cci_div = ""
        if half >= 5 and recent["cci14"].notna().sum() >= 12:
            if recent.iloc[half:]["high"].max() > recent.iloc[:half]["high"].max() * 1.005 and recent.iloc[half:]["cci14"].max() < recent.iloc[:half]["cci14"].max() - 15:
                cci_div = "｜⚠️CCI高点下移(顶背离)"
            elif recent.iloc[half:]["low"].min() < recent.iloc[:half]["low"].min() * 0.995 and recent.iloc[half:]["cci14"].min() > recent.iloc[:half]["cci14"].min() + 15:
                cci_div = "｜💎CCI低点抬高(底背离)"

        if cci >= 150:
            cci_state = f"极度超买({cci:+.0f}≥+150){cci_div}"
            cci_pts = -1
        elif cci <= -150:
            cci_state = f"极度超卖({cci:+.0f}≤-150){cci_div}"
            cci_pts = 1
        elif cci >= 100:
            cci_state = f"偏强/留意见顶({cci:+.0f}){cci_div}"
            cci_pts = 0
        elif cci <= -100:
            cci_state = f"偏弱/留意左侧拐点({cci:+.0f}){cci_div}"
            cci_pts = 1 if "底背离" in cci_div else 0
        else:
            cci_state = f"常态区({cci:+.0f}){cci_div}"
            cci_pts = -1 if "顶背离" in cci_div else (1 if "底背离" in cci_div else 0)

        net = ichi_pts + vw_pts + cci_pts
        dir_lbl = "偏多" if net >= 2 else ("偏空/风险" if net <= -2 else ("震荡偏多" if net == 1 else ("震荡偏弱" if net == -1 else "中性震荡")))
        return {
            "dir": dir_lbl,
            "ichi_pos": ichi_pos,
            "tenkan": round(float(tenkan), 2) if pd.notna(tenkan) else None,
            "kijun": round(float(kijun), 2) if pd.notna(kijun) else None,
            "cloud_range": f"{cloud_bot:.2f}~{cloud_top:.2f}" if (cloud_bot is not None and cloud_top is not None) else "-",
            "vwmacd_state": vw_state,
            "cci": round(cci, 1),
            "cci_state": cci_state,
        }

    daily_res = _eval_one(daily_ind)
    wk_df = resample_weekly(daily_ind)
    weekly_res = _eval_one(wk_df) if (wk_df is not None and len(wk_df) >= 25) else None

    if weekly_res:
        if "空" in weekly_res["dir"] and "空" in daily_res["dir"]:
            verdict = "🔴 周线+日线共振偏空（中线趋势向下，严控仓位防深跌，切勿追高）"
        elif "空" in weekly_res["dir"] and ("多" in daily_res["dir"] or "底背离" in daily_res["cci_state"]):
            verdict = "🟡 周线偏空但日线现超卖/底背离（按短期反抽或左侧小仓试错对待，快进快出）"
        elif "多" in weekly_res["dir"] and "顶背离" in daily_res["cci_state"]:
            verdict = "⚠️ 周线多头但日线 CCI 顶背离/超买（短线有回调风险，先高抛做T等回踩云层）"
        elif "多" in weekly_res["dir"] and "多" in daily_res["dir"]:
            verdict = "🟢 周线+日线四合一共振偏多（站稳一目云层且VW-MACD量价共振，底仓持有）"
        else:
            verdict = f"⚪ 周线{weekly_res['dir']} × 日线{daily_res['dir']}（多空拉锯，按云层上下沿与CCI±150高抛低吸）"
    else:
        verdict = f"日线四合一：{daily_res['dir']}（{daily_res['ichi_pos']} | {daily_res['vwmacd_state']} | {daily_res['cci_state']}）"

    return {
        "ok": True,
        "weekly": weekly_res,
        "daily": daily_res,
        "verdict": verdict,
    }


def compute_adaptive_top_bottom(
    ind: pd.DataFrame,
    val_series: pd.Series | None = None,
    min_gap: int = 15,
) -> pd.DataFrame:
    """Volatility-adaptive Top Risk Score (0~100) & Bottom Opportunity Score (0~100).
    Uses each asset's OWN rolling 250-day percentile so low-vol SSE Composite, mid-vol CSI500,
    high-vol ChiNext/STAR50, sectors, and stocks ALL get accurate swing top/bottom detection!
    """
    if ind is None or len(ind) < 40:
        return ind

    w = ind.copy()

    def _roll_pct(s: pd.Series, win: int = 250) -> pd.Series:
        return s.rolling(win, min_periods=40).rank(pct=True) * 100.0

    bias20_p = _roll_pct(w["bias_20"])
    bias60_p = _roll_pct(w["bias_60"])
    rsi14_p = _roll_pct(w["rsi14"])

    # --- Top Risk Score (0~100) ---
    top_s = pd.Series(0.0, index=w.index)
    top_s += np.where(bias20_p >= 92, 24, np.where(bias20_p >= 85, 14, 0))
    top_s += np.where(bias60_p >= 92, 20, np.where(bias60_p >= 85, 10, 0))
    top_s += np.where((w["rsi14"] >= 70) | (rsi14_p >= 92), 20, np.where((w["rsi14"] >= 64) | (rsi14_p >= 85), 10, 0))
    top_s += np.where(w["boll_pct_b"] >= 0.96, 16, np.where(w["boll_pct_b"] >= 0.88, 8, 0))
    # Volume-price / dark-pool distribution bonus
    top_s += np.where(w["hidden_distrib"], 15, 0)
    top_s += np.where((w["vol_ratio_20"] >= 1.5) & (w["pct_chg"].abs() < 1.2) & (bias20_p >= 75), 12, 0)
    # MACD histogram shrinking while overbought
    top_s += np.where((w["macd_hist"] > 0) & (w["macd_hist"] < w["macd_hist"].shift(1)) & (rsi14_p >= 80), 10, 0)

    # --- Bottom Opportunity Score (0~100) ---
    bot_s = pd.Series(0.0, index=w.index)
    bot_s += np.where(bias20_p <= 8, 24, np.where(bias20_p <= 15, 14, 0))
    bot_s += np.where(bias60_p <= 8, 20, np.where(bias60_p <= 15, 10, 0))
    bot_s += np.where((w["rsi14"] <= 30) | (rsi14_p <= 8), 20, np.where((w["rsi14"] <= 36) | (rsi14_p <= 15), 10, 0))
    bot_s += np.where(w["boll_pct_b"] <= 0.05, 16, np.where(w["boll_pct_b"] <= 0.14, 8, 0))
    # Hidden accumulation (下杀震仓/长下影承接) or dry-up volume at lows
    bot_s += np.where(w["hidden_accum"], 15, 0)
    bot_s += np.where((w["vol_ratio_20"] <= 0.72) & (bias20_p <= 20), 10, 0)
    # MACD green bar shrinking while oversold
    bot_s += np.where((w["macd_hist"] < 0) & (w["macd_hist"] > w["macd_hist"].shift(1)) & (rsi14_p <= 20), 10, 0)

    if val_series is not None and len(val_series) == len(w):
        # val_series is ERP percentile (high = cheap, low = expensive)
        top_s += np.where(val_series <= 22, 12, 0)
        bot_s += np.where(val_series >= 72, 12, 0)

    w["top_score"] = top_s.clip(0, 100)
    w["bottom_score"] = bot_s.clip(0, 100)

    # Debounced peak markers: fire at local peaks >= 60 (spaced >= min_gap bars)
    w["hist_top_mark"] = _debounce_marks(w["top_score"].values, threshold=60.0, min_gap=min_gap)
    w["hist_bottom_mark"] = _debounce_marks(w["bottom_score"].values, threshold=60.0, min_gap=min_gap)
    return w


def _debounce_marks(scores: np.ndarray, threshold: float, min_gap: int) -> np.ndarray:
    marks = np.zeros(len(scores), dtype=bool)
    last_i = -999
    for i in range(len(scores)):
        if scores[i] >= threshold and (i - last_i) >= min_gap:
            marks[i] = True
            last_i = i
    return marks


def analyze_smart_money_control(df: pd.DataFrame, benchmark_df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Distinguish hidden dark-pool accumulation (下杀震仓/暗盘吸筹) vs true outflow vs distribution,
    estimate Main-Force Control Score (0~100), and backtest historical post-streak win rates.
    """
    if df is None or len(df) < 30 or "smart_flow" not in df.columns:
        return {"ok": False, "summary": "资金流数据不足"}

    work = df[["date", "close", "pct_chg", "volume", "vol_ratio_20", "clv", "smart_flow", "cmf_5", "cmf_20", "hidden_accum", "hidden_distrib"]].copy().reset_index(drop=True)
    signs = np.sign(work["smart_flow"].fillna(0.0).values)

    streaks = np.zeros(len(signs), dtype=int)
    for i, s in enumerate(signs):
        if s > 0:
            streaks[i] = (streaks[i - 1] + 1) if (i > 0 and streaks[i - 1] > 0) else 1
        elif s < 0:
            streaks[i] = (streaks[i - 1] - 1) if (i > 0 and streaks[i - 1] < 0) else -1
        else:
            streaks[i] = 0

    work["streak"] = streaks
    work["fwd_5d"] = (work["close"].shift(-5) / work["close"] - 1.0) * 100
    work["fwd_20d"] = (work["close"].shift(-20) / work["close"] - 1.0) * 100

    recent20 = work.tail(20)
    recent5 = work.tail(5)
    curr_streak = int(streaks[-1])
    cmf5 = float(work["cmf_5"].iloc[-1]) if pd.notna(work["cmf_5"].iloc[-1]) else 0.0
    cmf20 = float(work["cmf_20"].iloc[-1]) if pd.notna(work["cmf_20"].iloc[-1]) else 0.0
    inflow_days_20 = int((signs[-20:] > 0).sum())
    accum_days_10 = int(work["hidden_accum"].tail(10).sum())
    distrib_days_10 = int(work["hidden_distrib"].tail(10).sum())

    # Main-Force Control Score (0~100):
    # 1) Up-day volume > Down-day volume (healthy institutional accumulation/lock-in)
    up_vols = recent20.loc[recent20["pct_chg"] > 0, "volume"]
    dn_vols = recent20.loc[recent20["pct_chg"] < 0, "volume"]
    up_dn_vol_ratio = float(up_vols.mean() / max(1e-6, dn_vols.mean())) if (len(up_vols) >= 3 and len(dn_vols) >= 3) else 1.0

    # 2) Relative resilience on market down days
    resilience_bonus = 0
    if benchmark_df is not None and len(benchmark_df) >= 25:
        b = benchmark_df[["date", "pct_chg"]].rename(columns={"pct_chg": "b_pct"}).copy()
        m = pd.merge(recent20[["date", "pct_chg"]], b, on="date", how="inner")
        mkt_dn = m[m["b_pct"] < -0.5]
        if len(mkt_dn) >= 2:
            outperform_dn = float((mkt_dn["pct_chg"] - mkt_dn["b_pct"]).mean())
            if outperform_dn > 0.6:
                resilience_bonus = 14
            elif outperform_dn < -0.8:
                resilience_bonus = -10

    control_score = 45
    if up_dn_vol_ratio >= 1.25:
        control_score += 18
    elif up_dn_vol_ratio <= 0.75:
        control_score -= 12
    control_score += int(np.clip(cmf20 * 1.2, -16, 18))
    control_score += accum_days_10 * 5 - distrib_days_10 * 6
    control_score += resilience_bonus
    control_score = int(np.clip(control_score, 0, 100))

    # Clear human-readable Main-Force Behavior Tag
    if accum_days_10 >= 2 and cmf5 >= -2:
        behavior_tag = "🎯 暗盘吸筹/下杀震仓（跌中有主力承接）"
    elif distrib_days_10 >= 2 and (cmf5 < 0 or float(recent5["pct_chg"].sum()) > 2):
        behavior_tag = "🚨 明涨暗出/拉高派发（防主力诱多见顶）"
    elif control_score >= 68 and cmf20 > 3:
        behavior_tag = "🔒 主力高度控盘锁筹（涨放量跌缩量）"
    elif cmf20 <= -8 and up_dn_vol_ratio < 0.85:
        behavior_tag = "📉 主力真流出（下跌放量/资金撤离）"
    elif cmf5 > 5:
        behavior_tag = "🟢 短期聪明资金净流入"
    else:
        behavior_tag = "💨 筹码中性/散户博弈"

    # Historical streak backtest
    abs_k = max(1, min(abs(curr_streak), 4))
    if curr_streak > 0:
        cond = work["streak"] >= abs_k
        desc = f"暗盘/聪明资金连续净流入 ≥ {abs_k} 天"
        curr_label = f"🟢 暗盘资金连续净流入 {curr_streak} 天"
    elif curr_streak < 0:
        cond = work["streak"] <= -abs_k
        desc = f"暗盘/聪明资金连续净流出 ≥ {abs_k} 天"
        curr_label = f"🔴 资金连续净流出 {abs(curr_streak)} 天"
    else:
        cond = work["streak"] == 0
        desc = "资金均衡"
        curr_label = "⚪ 资金进出均衡"

    idxs = work.index[cond & work["fwd_20d"].notna()].tolist()
    sampled: list[int] = []
    last_i = -999
    for ix in idxs:
        if ix - last_i >= 5:
            sampled.append(ix)
            last_i = ix

    sub = work.loc[sampled]
    n_samples = len(sub)
    win5 = round(float((sub["fwd_5d"] > 0).mean() * 100), 1) if n_samples >= 3 else None
    ret5 = round(float(sub["fwd_5d"].median()), 2) if n_samples >= 3 else None
    win20 = round(float((sub["fwd_20d"] > 0).mean() * 100), 1) if n_samples >= 3 else None
    ret20 = round(float(sub["fwd_20d"].median()), 2) if n_samples >= 3 else None

    if n_samples >= 3:
        hist_text = (
            f"历史上该标的共出现 {n_samples} 次「{desc}」："
            f"随后 5 日上涨概率 **{win5}%**（中位 {ret5:+.2f}%），"
            f"随后 20 日上涨概率 **{win20}%**（中位 {ret20:+.2f}%）。"
        )
    else:
        hist_text = f"历史上「{desc}」样本较少（{n_samples}次），参考 CMF20={cmf20:+.1f}%。"

    return {
        "ok": True,
        "streak_days": curr_streak,
        "curr_label": curr_label,
        "behavior_tag": behavior_tag,
        "control_score": control_score,
        "up_dn_vol_ratio": round(up_dn_vol_ratio, 2),
        "accum_days_10": accum_days_10,
        "distrib_days_10": distrib_days_10,
        "cmf_5": round(cmf5, 1),
        "cmf_20": round(cmf20, 1),
        "inflow_days_20": inflow_days_20,
        "sample_count": n_samples,
        "win_5d": win5,
        "ret_5d": ret5,
        "win_20d": win20,
        "ret_20d": ret20,
        "hist_text": hist_text,
    }


# Keep backward-compatible alias
analyze_smart_money_flow = analyze_smart_money_control


def calc_percentile(series: pd.Series, window: int | None = None) -> float | None:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return None
    if window is not None and len(s) > window:
        s = s.tail(window)
    latest = s.iloc[-1]
    return float((s <= latest).mean() * 100)


def calc_return(df: pd.DataFrame, periods: int) -> float | None:
    if df is None or len(df) <= periods:
        return None
    c_now = df["close"].iloc[-1]
    c_prev = df["close"].iloc[-(periods + 1)]
    if pd.isna(c_now) or pd.isna(c_prev) or c_prev == 0:
        return None
    return float((c_now / c_prev - 1.0) * 100)


def calc_trin(adv_count: float, dec_count: float, adv_vol: float, dec_vol: float) -> float | None:
    if dec_count <= 0 or adv_vol <= 0 or dec_vol <= 0 or adv_count <= 0:
        return None
    ad_ratio = adv_count / dec_count
    vol_ratio = adv_vol / dec_vol
    if vol_ratio <= 0:
        return None
    return float(ad_ratio / vol_ratio)


def detect_rsi_divergence(df: pd.DataFrame, lookback: int = 25) -> str:
    if df is None or len(df) < lookback + 5 or "rsi14" not in df.columns:
        return "无明显背离"
    recent = df.tail(lookback).reset_index(drop=True)
    half = lookback // 2
    first = recent.iloc[:half]
    second = recent.iloc[half:]
    if first["rsi14"].isna().all() or second["rsi14"].isna().all():
        return "无明显背离"
    if (
        second["low"].min() < first["low"].min() * 0.99
        and second["rsi14"].min() > first["rsi14"].min() + 3.0
        and recent["rsi14"].iloc[-1] < 48
    ):
        return "底背离（跌势动能衰减）"
    if (
        second["high"].max() > first["high"].max() * 1.01
        and second["rsi14"].max() < first["rsi14"].max() - 3.0
        and recent["rsi14"].iloc[-1] > 55
    ):
        return "顶背离（涨势动能衰减）"
    return "无明显背离"


def detect_macd_signal(df: pd.DataFrame) -> dict[str, str]:
    if df is None or len(df) < 35 or "macd_dif" not in df.columns:
        return {"state": "数据不足", "detail": "历史长度不足以计算MACD", "is_bullish": "False"}
    r = df.tail(30).reset_index(drop=True)
    dif, dea, hist = r["macd_dif"].iloc[-1], r["macd_dea"].iloc[-1], r["macd_hist"].iloc[-1]
    prev_dif, prev_dea, prev_hist = r["macd_dif"].iloc[-2], r["macd_dea"].iloc[-2], r["macd_hist"].iloc[-2]

    if prev_dif <= prev_dea and dif > dea:
        cross = "今日金叉"
    elif prev_dif >= prev_dea and dif < dea:
        cross = "今日死叉"
    elif dif > dea:
        cross = "零轴上方多头" if dif > 0 else "零轴下方反弹金叉态"
    else:
        cross = "零轴下方空头" if dif < 0 else "零轴上方回调死叉态"

    if hist < 0 and hist > prev_hist:
        inflect = "绿柱缩短(跌势收敛)"
    elif hist > 0 and hist < prev_hist:
        inflect = "红柱缩短(涨势放缓)"
    elif hist > 0 and hist >= prev_hist:
        inflect = "红柱放大(多头加速)"
    else:
        inflect = "绿柱放大(空头加速)"

    half = len(r) // 2
    div = ""
    if r.iloc[half:]["low"].min() < r.iloc[:half]["low"].min() * 0.99 and r.iloc[half:]["macd_dif"].min() > r.iloc[:half]["macd_dif"].min():
        div = "｜疑似MACD底背离"
    elif r.iloc[half:]["high"].max() > r.iloc[:half]["high"].max() * 1.01 and r.iloc[half:]["macd_dif"].max() < r.iloc[:half]["macd_dif"].max():
        div = "｜疑似MACD顶背离"

    return {
        "state": f"{cross}（{inflect}）{div}",
        "detail": f"DIF={dif:.3f} / DEA={dea:.3f} / 柱={hist:+.3f}",
        "is_bullish": str(dif > dea or "底背离" in div),
    }


def detect_volume_price_pattern(df: pd.DataFrame) -> dict[str, str]:
    if df is None or len(df) < 25:
        return {"pattern": "数据不足", "meaning": "行情不足25日"}
    recent = df.tail(20)
    last = recent.iloc[-1]
    pct = float(last["pct_chg"]) if pd.notna(last["pct_chg"]) else 0.0
    vr = float(last["vol_ratio_20"]) if pd.notna(last["vol_ratio_20"]) else 1.0
    v5_ratio = float(recent["volume"].tail(5).mean() / max(1e-9, recent["volume"].mean()))
    ret5 = (recent["close"].iloc[-1] / recent["close"].iloc[-6] - 1.0) * 100 if len(recent) >= 6 else 0.0
    close = float(last["close"])
    h20_prev = float(recent["high"].iloc[:-1].max())
    l20_prev = float(recent["low"].iloc[:-1].min())
    is_hidden_accum = bool(last.get("hidden_accum", False))
    is_hidden_distrib = bool(last.get("hidden_distrib", False))

    if is_hidden_distrib and ret5 > 2.0:
        return {"pattern": "🚨 放量滞涨/明涨暗出（防见顶）", "meaning": f"短期上涨后收上影/高开低走且量比 {vr:.2f}，主力疑似借高派发"}
    if is_hidden_accum and close <= float(last["ma20"] or close) * 1.02:
        return {"pattern": "🎯 下杀震仓/暗盘承接（左侧留意）", "meaning": f"日内下探但收出长下影/低开高走(量比 {vr:.2f})，主力暗盘承接明显"}
    if close >= h20_prev * 0.995 and vr >= 1.35 and pct > 0.8:
        return {"pattern": "🟢 放量突破", "meaning": f"量比 {vr:.2f} 放量创近20日新高，资金主动抢筹"}
    if ret5 > 3.0 and vr >= 1.5 and abs(pct) < 1.0:
        return {"pattern": "🟡 放量滞涨（警惕派发）", "meaning": f"连涨后放出 {vr:.2f} 倍量但股价滞涨，防阶段见顶"}
    if pct < -1.8 and vr >= 1.4 and not is_hidden_accum:
        return {"pattern": "🔴 放量下跌（资金出逃）", "meaning": f"放量(量比 {vr:.2f})无承接下挫 {pct:.1f}%，暂不接飞刀"}
    if ret5 < -1.0 and ret5 > -7.0 and v5_ratio <= 0.80 and close > float(last["ma60"] or 0):
        return {"pattern": "🟢 缩量健康回调（洗盘）", "meaning": f"中期趋势仍在，回落缩量至均量 {v5_ratio:.2f} 倍，筹码锁定较好"}
    if close <= l20_prev * 1.015 and v5_ratio <= 0.72:
        return {"pattern": "🔵 缩量地量（超跌抛压枯竭）", "meaning": f"低位量能萎缩至 {v5_ratio:.2f} 倍，抛压渐尽，具备左侧反弹潜质"}
    if ret5 > 1.5 and v5_ratio >= 1.1:
        return {"pattern": "🟢 价涨量增（良性配合）", "meaning": f"近5日涨 {ret5:+.1f}% 且量能温和放大({v5_ratio:.2f}倍)"}
    if ret5 > 2.5 and v5_ratio <= 0.82:
        return {"pattern": "🟡 价涨量缩（量价背离）", "meaning": f"近5日上涨但缩量({v5_ratio:.2f}倍)，追涨动能不足，防压制回踩"}
    return {"pattern": "⚪ 量价平稳", "meaning": f"当日量比 {vr:.2f}，近5日量能比 {v5_ratio:.2f}，筹码换手正常"}


def detect_obv_divergence(df: pd.DataFrame, lookback: int = 20) -> str:
    if df is None or len(df) < lookback + 2 or "obv" not in df.columns:
        return "数据不足"
    recent = df.tail(lookback)
    price_chg = (recent["close"].iloc[-1] / recent["close"].iloc[0] - 1.0) * 100
    obv_chg = recent["obv"].iloc[-1] - recent["obv"].iloc[0]
    if price_chg > 3.0 and obv_chg < 0:
        return "量价顶背离（价涨量缩/资金分歧）"
    if price_chg < -3.0 and obv_chg > 0:
        return "量价底背离（下跌有资金承接）"
    if price_chg > 1.0 and obv_chg > 0:
        return "量价齐升（资金正向配合）"
    if price_chg < -1.0 and obv_chg < 0:
        return "价跌量撤（资金流出）"
    return "量价平稳"


def calc_swing_structure_fib(df: pd.DataFrame, lookback: int = 60) -> dict[str, Any]:
    if df is None or len(df) < 30:
        return {"structure": "数据不足", "fib_382": None, "fib_500": None, "fib_618": None, "summary": "行情不足"}
    r = df.tail(lookback).reset_index(drop=True)
    swing_high = float(r["high"].max())
    swing_low = float(r["low"].min())
    idx_h = int(r["high"].idxmax())
    idx_l = int(r["low"].idxmin())
    close = float(r["close"].iloc[-1])

    half = len(r) // 2
    h1, h2 = float(r.iloc[:half]["high"].max()), float(r.iloc[half:]["high"].max())
    l1, l2 = float(r.iloc[:half]["low"].min()), float(r.iloc[half:]["low"].min())

    span = max(1e-6, swing_high - swing_low)
    if idx_h > idx_l:
        fib_382 = round(swing_high - 0.382 * span, 3)
        fib_500 = round(swing_high - 0.500 * span, 3)
        fib_618 = round(swing_high - 0.618 * span, 3)
        structure = "📈 上升波段结构（高点抬高、低点抬高）" if (h2 > h1 and l2 > l1) else "📊 震荡偏强结构"
        summary = f"回调黄金支撑：0.382={fib_382}，中轴0.5={fib_500}，强支撑0.618={fib_618}。"
    else:
        fib_382 = round(swing_low + 0.382 * span, 3)
        fib_500 = round(swing_low + 0.500 * span, 3)
        fib_618 = round(swing_low + 0.618 * span, 3)
        structure = "📉 下降波段结构（高点下移、低点下移）" if (h2 < h1 and l2 < l1) else "📊 底部箱体震荡结构"
        summary = f"反弹黄金压力：0.382={fib_382}，中轴0.5={fib_500}，反转压0.618={fib_618}。"

    pos_in_wave = (close - swing_low) / span * 100
    return {
        "structure": structure,
        "swing_high": round(swing_high, 3),
        "swing_low": round(swing_low, 3),
        "pos_pct": round(pos_in_wave, 1),
        "fib_382": fib_382,
        "fib_500": fib_500,
        "fib_618": fib_618,
        "summary": summary,
    }


def forecast_price_intervals(
    df: pd.DataFrame,
    condition_mask: pd.Series | None = None,
    condition_label: str = "相似状态",
) -> list[dict[str, Any]]:
    """Empirical 1D/1W/1M/3M probability intervals; transparently compares conditional win-rate
    against unconditional market base rate so beginners understand WHY raw probabilities are ~50%
    while extreme left-side setups have significantly higher odds!
    """
    if df is None or len(df) < 80:
        return []

    work = df[["close"]].copy().reset_index(drop=True)
    curr_close = float(work["close"].iloc[-1])

    horizons = [
        ("未来 1 天", 1),
        ("未来 1 周 (5交易日)", 5),
        ("未来 1 个月 (20交易日)", 20),
        ("未来 3 个月 (60交易日)", 60),
    ]

    use_cond = (
        condition_mask is not None
        and len(condition_mask) == len(work)
        and int(condition_mask.sum()) >= 18
    )

    rows = []
    for label, h in horizons:
        fwd = (work["close"].shift(-h) / work["close"] - 1.0) * 100
        base_s = fwd.dropna()
        s = fwd[condition_mask].dropna() if use_cond else base_s
        if len(s) < 12:
            s = base_s
            lbl_used = "全历史基准"
        else:
            lbl_used = condition_label if use_cond else "全历史基准"
        if len(s) < 10:
            continue
        win_prob = float((s > 0).mean() * 100)
        base_prob = float((base_s > 0).mean() * 100) if len(base_s) >= 10 else win_prob
        q20, q25, q50, q75, q80 = np.percentile(s, [20, 25, 50, 75, 80])

        def _p(ret_pct: float) -> float:
            return round(curr_close * (1.0 + ret_pct / 100.0), 2 if curr_close >= 20 else 3)

        rows.append(
            {
                "预测周期": label,
                "条件上涨概率": f"{win_prob:.1f}% (基准 {base_prob:.1f}%)",
                "中性预期点位": f"{_p(q50)} ({q50:+.1f}%)",
                "大概率运行区间(25%~75%)": f"{_p(q25)} ~ {_p(q75)}",
                "悲观防守位(20%分位)": f"{_p(q20)} ({q20:+.1f}%)",
                "乐观目标位(80%分位)": f"{_p(q80)} ({q80:+.1f}%)",
                "依据样本": f"{len(s)}日({lbl_used})",
            }
        )
    return rows
