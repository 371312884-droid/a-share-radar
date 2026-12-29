"""Local PC Accelerator: Precompute the 5,500-stock public institutional funnel scan on fast China broadband
and export a 100% non-personal public market snapshot to data/cloud_recommend_snapshot.json for 0-second mobile loading!
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.db import init_db
from data.fetcher import (
    BROAD_INDICES,
    fetch_external_macro,
    fetch_index_kline,
    fetch_macro_event_radar,
    fetch_market_sentiment_breadth,
    fetch_market_valuation,
    fetch_ths_industry_flow_multi,
    load_all_sector_dfs,
)
from engine.market_regime import evaluate_market_regime
from engine.recommender import SNAPSHOT_PATH, scan_recommendations
from engine.sector_radar import build_sector_radar


def main() -> None:
    init_db()
    print("[1/3] Loading benchmark & market regime...")
    hs300_df = fetch_index_kline("sh000300", force=False)
    valuation = fetch_market_valuation("sh000300", force=False)
    sentiment = fetch_market_sentiment_breadth(force=False)
    ext = fetch_external_macro(force=False)
    events = fetch_macro_event_radar(force=False)
    ths_flow = fetch_ths_industry_flow_multi(force=False)
    regime = evaluate_market_regime(
        index_symbol="sh000300",
        index_name=BROAD_INDICES["sh000300"]["name"],
        index_df=hs300_df,
        valuation=valuation,
        sentiment=sentiment,
        external_macro=ext,
        macro_events=events,
        trading_style="left",
    )
    sector_df = build_sector_radar(load_all_sector_dfs(auto_fetch_missing=False), benchmark_df=hs300_df, ths_flow_multi=ths_flow)

    print("[2/3] Running 5,500-stock official/research funnel + 12-thread scan (public pool only, zero private holdings)...")
    res = scan_recommendations(
        regime=regime,
        macro_events=events,
        sector_df=sector_df,
        benchmark_df=hs300_df,
        force_refresh_stocks=True,
        scan_mode="funnel",
        max_funnel_stocks=140,
        include_portfolio=False,  # STRICT PRIVACY: never write user holdings into public snapshot!
        progress_cb=lambda f, m: print(f"  [{int(f*100):3d}%] {m}"),
    )

    export = {k: v for k, v in res.items() if k != "rec_df"}
    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.write_text(json.dumps(export, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[3/3] Done! Saved {len(export.get('recommendations', []))} picks "
        f"(scanned {export.get('scanned_stocks')} stocks + {export.get('scanned_etfs')} ETFs in {export.get('elapsed_sec')}s) "
        f"-> {SNAPSHOT_PATH}",
        flush=True,
    )
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
