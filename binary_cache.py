# binary_cache.py — Automatic binary cache ingestor for fast session retrieval

import os
import joblib
import pandas as pd

from config import CACHE_PATH
from data_loader import get_completed_rounds, get_all_qualifying_data, extract_lap_data
from lap_scorer import score_session

BINARY_CACHE_DIR = os.path.join(CACHE_PATH, "binary")


def _round_cache_path(year: int, rnd: int) -> str:
    return os.path.join(BINARY_CACHE_DIR, f"{year}_r{rnd:02d}.pkl.z")


def sync_and_load_sessions(year: int, up_to_round: int = None, refresh: bool = False):
    """
    Load scored qualifying sessions from compressed binary cache.
    Automatically ingests any newly completed (or missing) rounds.

    Returns:
        (scored_sessions: list[pd.DataFrame], session_meta: dict[int, dict])
    """
    os.makedirs(BINARY_CACHE_DIR, exist_ok=True)
    completed = get_completed_rounds(year)

    target_rounds = []
    meta = {}
    for _, ev in completed.iterrows():
        rnd = int(ev["RoundNumber"])
        if up_to_round is not None and rnd >= up_to_round:
            continue
        target_rounds.append(rnd)
        meta[rnd] = {
            "event_name": str(ev["EventName"]),
            "location":   str(ev["Location"]),
            "country":    str(ev["Country"]),
            "round":      rnd,
        }

    if not target_rounds:
        return [], {}

    cached = {}
    missing = []
    for rnd in target_rounds:
        path = _round_cache_path(year, rnd)
        if not refresh and os.path.exists(path):
            try:
                cached[rnd] = joblib.load(path)
                continue
            except Exception:
                pass
        missing.append(rnd)

    if cached and not missing:
        print(f"  ⚡ [BinaryCache] Loaded all {len(cached)} rounds for {year} in binary format.")
    elif missing:
        print(f"  📥 [BinaryCache] {len(cached)} cached, ingesting {len(missing)} round(s) for {year}...")
        all_sessions = get_all_qualifying_data(year, max_rounds=up_to_round)
        for rnd in missing:
            sd = all_sessions.get(rnd)
            if not sd:
                continue
            lap_df = extract_lap_data(sd)
            if lap_df.empty:
                continue
            scored_df = score_session(lap_df, sd["location"])
            joblib.dump(scored_df, _round_cache_path(year, rnd), compress=3)
            cached[rnd] = scored_df

    scored_sessions = [cached[r] for r in sorted(cached.keys()) if not cached[r].empty]
    return scored_sessions, meta
