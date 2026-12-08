# data_loader.py — FastF1 data fetching & extraction

import os
import json
import datetime
import requests
import fastf1
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from config import CACHE_PATH, YEAR, SESSION_NAME, OPENF1_BASE_URL, OPENF1_API_KEY

# Enable FastF1's built-in disk cache (avoids re-downloading data)
os.makedirs(CACHE_PATH, exist_ok=True)
fastf1.Cache.enable_cache(CACHE_PATH)


def get_schedule(year=YEAR):
    """
    Fetch the full race calendar for a given season.
    Returns a DataFrame of all events (excludes testing).
    """
    schedule = fastf1.get_event_schedule(year, include_testing=False)
    return schedule


def get_completed_rounds(year=YEAR):
    """
    Return only rounds that have already been completed
    (i.e., EventDate is in the past).
    """
    import datetime
    schedule = get_schedule(year)
    today = datetime.datetime.now(datetime.timezone.utc)

    completed = schedule[
        pd.to_datetime(schedule['EventDate'], utc=True) < today
    ].copy()

    return completed


def get_next_round(year=YEAR):
    """
    Return (round_number, event_name, location) for the next upcoming round
    based on the official F1 schedule, or (None, None, None) if season is over.
    """
    schedule = get_schedule(year)
    today = datetime.datetime.now(datetime.timezone.utc)
    upcoming = schedule[pd.to_datetime(schedule['EventDate'], utc=True) >= today]
    if upcoming.empty:
        return None, None, None
    row = upcoming.iloc[0]
    return int(row['RoundNumber']), str(row['EventName']), str(row['Location'])


def load_qualifying_session(year, round_number):
    """
    Load a single qualifying session using FastF1.
    Returns the session object with laps and telemetry loaded,
    or None if the session fails to load.
    """
    try:
        session = fastf1.get_session(year, round_number, SESSION_NAME)
        session.load(telemetry=False, laps=True, weather=False, messages=False)
        return session
    except Exception as e:
        print(f"  ⚠️  Could not load Round {round_number}: {e}")
        return None


def _openf1_get(endpoint: str, params: dict) -> list:
    """Fetch JSON from OpenF1 API with local disk caching and optional API key."""
    key_str = "_".join(f"{k}={v}" for k, v in sorted(params.items()))
    cache_file = os.path.join(CACHE_PATH, f"openf1_{endpoint}_{key_str}.json")
    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    headers = {"Authorization": f"Bearer {OPENF1_API_KEY}"} if OPENF1_API_KEY else {}
    resp = requests.get(f"{OPENF1_BASE_URL}/{endpoint}", params=params, headers=headers, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data


def _get_openf1_qualifying_data(year: int, max_rounds=None) -> dict:
    """Fetch completed qualifying sessions from OpenF1 aligned to the official F1 schedule."""
    sessions_raw = _openf1_get("sessions", {"year": year, "session_name": "Qualifying"})
    if not sessions_raw:
        return {}

    completed = get_completed_rounds(year)
    sessions = {}

    for _, event in completed.iterrows():
        rnd = int(event['RoundNumber'])
        if max_rounds and rnd >= max_rounds:
            break

        ev_date = pd.to_datetime(event['EventDate'], utc=True)
        # Match OpenF1 session within 3 days of the official EventDate
        matched = None
        for s in sessions_raw:
            s_date = pd.to_datetime(s.get("date_start"), utc=True, errors="coerce")
            if pd.notna(s_date) and abs((ev_date - s_date).total_seconds()) <= 3 * 86400:
                matched = s
                break

        if matched is None:
            continue

        loc = str(event['Location'])
        event_name = str(event['EventName'])
        print(f"  📡 [OpenF1] Loading Round {rnd:>2}: {event_name} ({loc})...")
        sessions[rnd] = {
            "openf1_session_key": matched["session_key"],
            "event_name": event_name,
            "location": loc,
            "country": str(event['Country']),
            "round": rnd,
        }

    print(f"\n  ✅ Loaded {len(sessions)} qualifying sessions via OpenF1.\n")
    return sessions


def get_all_qualifying_data(year=YEAR, max_rounds=None):
    """
    Fetch qualifying sessions for all completed rounds of the season.
    Uses OpenF1 directly for 2023+ (where FastF1's unauthenticated endpoint is 401-blocked),
    and FastF1 (with OpenF1 fallback) for older seasons.
    """
    if year >= 2023:
        return _get_openf1_qualifying_data(year, max_rounds=max_rounds)

    completed = get_completed_rounds(year)
    sessions = {}

    for _, event in completed.iterrows():
        rnd = int(event['RoundNumber'])
        if max_rounds and rnd >= max_rounds:
            break  # Stop before the target round

        print(f"  📡 Loading Round {rnd:>2}: {event['EventName']} ({event['Location']})...")
        session = load_qualifying_session(year, rnd)

        if session is not None:
            try:
                _ = session.laps
                has_laps = True
            except Exception:
                has_laps = False
            if has_laps:
                sessions[rnd] = {
                    'session':    session,
                    'event_name': event['EventName'],
                    'location':   event['Location'],
                    'country':    event['Country'],
                    'round':      rnd,
                }

    if not sessions:
        print("  ⚠️  FastF1 timing data unavailable — switching to OpenF1 API...")
        return _get_openf1_qualifying_data(year, max_rounds=max_rounds)

    print(f"\n  ✅ Loaded {len(sessions)} qualifying sessions.\n")
    return sessions


def _extract_openf1_lap_data(session_data: dict) -> pd.DataFrame:
    """Extract best qualifying lap per driver from OpenF1."""
    skey = session_data["openf1_session_key"]
    try:
        laps_raw = _openf1_get("laps", {"session_key": skey})
        drvs_raw = _openf1_get("drivers", {"session_key": skey})
    except Exception:
        return pd.DataFrame()
    if not laps_raw or not drvs_raw:
        return pd.DataFrame()

    drv_map = {
        d["driver_number"]: (d.get("name_acronym") or str(d["driver_number"]), d.get("team_name") or "Unknown")
        for d in drvs_raw if "driver_number" in d
    }

    laps_df = pd.DataFrame(laps_raw)
    needed = ["driver_number", "lap_duration", "duration_sector_1", "duration_sector_2", "duration_sector_3"]
    if not all(c in laps_df.columns for c in needed):
        return pd.DataFrame()

    if "is_pit_out_lap" in laps_df.columns:
        laps_df = laps_df[laps_df["is_pit_out_lap"] != True]

    laps_df = laps_df.dropna(subset=needed)
    laps_df = laps_df[laps_df["lap_duration"] > 0]
    if laps_df.empty:
        return pd.DataFrame()

    best = laps_df.sort_values("lap_duration").groupby("driver_number", as_index=False).first()
    df = pd.DataFrame({
        "Driver":      [drv_map.get(n, (str(n), "Unknown"))[0] for n in best["driver_number"]],
        "Team":        [drv_map.get(n, (str(n), "Unknown"))[1] for n in best["driver_number"]],
        "LapTime":     best["lap_duration"].astype(float).values,
        "Sector1Time": best["duration_sector_1"].astype(float).values,
        "Sector2Time": best["duration_sector_2"].astype(float).values,
        "Sector3Time": best["duration_sector_3"].astype(float).values,
        "Compound":    "SOFT",
        "Q2Time":      0.0,
        "Q3Time":      0.0,
    })
    df["ActualPosition"] = df["LapTime"].rank(method="min").astype(int)
    df["EventName"]      = session_data["event_name"]
    df["Location"]       = session_data["location"]
    df["Round"]          = session_data["round"]
    return df.reset_index(drop=True)


def extract_lap_data(session_data):
    """
    Extract the best qualifying lap per driver from a session,
    along with their specific Q2 and Q3 session times to calculate escalation.
    """
    if "openf1_session_key" in session_data:
        return _extract_openf1_lap_data(session_data)

    session  = session_data['session']
    location = session_data['location']
    event    = session_data['event_name']

    try:
        laps = session.laps.pick_quicklaps()
        if laps.empty:
            laps = session.laps.pick_accurate()
        if laps.empty:
            laps = session.laps
        results = session.results

        # Get each driver's single fastest lap
        best_laps = (
            laps.groupby('Driver', group_keys=False)
            .apply(lambda grp: grp.nsmallest(1, 'LapTime'))
        ).reset_index(drop=True)

        if best_laps.empty:
            print(f"  ⚠️  No valid laps found for {event}")
            return pd.DataFrame()

        def to_sec(col):
            return pd.to_timedelta(best_laps[col], errors='coerce').dt.total_seconds()

        # Extract Q2 and Q3 times from session.results
        q2_times, q3_times = [], []
        for drv in best_laps['Driver'].values:
            if drv in results['Abbreviation'].values:
                drv_res = results[results['Abbreviation'] == drv].iloc[0]
                q2 = drv_res.get('Q2', pd.NaT)
                q3 = drv_res.get('Q3', pd.NaT)
                q2_times.append(q2.total_seconds() if pd.notnull(q2) else 0.0)
                q3_times.append(q3.total_seconds() if pd.notnull(q3) else 0.0)
            else:
                q2_times.append(0.0)
                q3_times.append(0.0)

        df = pd.DataFrame({
            'Driver':      best_laps['Driver'].values,
            'Team':        best_laps['Team'].values,
            'LapTime':     to_sec('LapTime').values,
            'Sector1Time': to_sec('Sector1Time').values,
            'Sector2Time': to_sec('Sector2Time').values,
            'Sector3Time': to_sec('Sector3Time').values,
            'Compound':    best_laps['Compound'].values,
            'Q2Time':      q2_times,
            'Q3Time':      q3_times,
        })

        # Drop rows with missing sector data
        df = df.dropna(subset=['LapTime', 'Sector1Time', 'Sector2Time', 'Sector3Time'])

        # Rank by lap time to get actual qualifying position
        df['ActualPosition'] = df['LapTime'].rank(method='min').astype(int)
        df['EventName']      = event
        df['Location']       = location
        df['Round']          = session_data['round']

        return df.reset_index(drop=True)

    except Exception as e:
        print(f"  ⚠️  Error extracting laps for {event}: {e}")
        return pd.DataFrame()
def get_practice_lap_data(session_data):
    """
    Extracts practice session laps (FP3) for qualifying simulations.
    Picks each driver's fastest clean lap time in seconds.
    """
    try:
        session = session_data['session'].event.get_session('FP3')
        session.load(telemetry=False, laps=True, weather=False, messages=False)
        laps = session.laps.pick_accurate()
        
        if 'Compound' in laps.columns:
            soft_laps = laps[laps['Compound'] == 'SOFT']
            if not soft_laps.empty:
                laps = soft_laps

        best_laps = laps.groupby('Driver', as_index=False)['LapTime'].min()
        best_laps['LapTimeSec'] = best_laps['LapTime'].dt.total_seconds()
        
        return best_laps.set_index('Driver')['LapTimeSec'].to_dict()
    except Exception:
        return {}
