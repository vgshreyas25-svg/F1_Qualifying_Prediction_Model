# prediction_engine.py — Build driver history and predict next qualifying

import pandas as pd
import numpy as np
from config import ROLLING_WINDOW


def build_driver_history(all_scored_sessions):
    """
    Compile a chronological performance history per driver across all
    scored qualifying sessions.

    Args:
        all_scored_sessions : list of DataFrames (output of score_session),
                              ordered chronologically (earliest first)

    Returns:
        dict: {
            driver_code (str): [
                {
                  'NormScore':  float,
                  'EventName':  str,
                  'Round':      int,
                  'Location':   str,
                  'SectorTypes': str,
                  'ActualPosition': int,
                },
                ...
            ]
        }
    """
    history = {}

    for session_df in all_scored_sessions:
        for _, row in session_df.iterrows():
            driver = row['Driver']
            if driver not in history:
                history[driver] = []

            history[driver].append({
                'NormScore':      row['NormScore'],
                'Team':           row.get('Team', 'Unknown'),
                'Q2Time':         row.get('Q2Time', 0.0),
                'Q3Time':         row.get('Q3Time', 0.0),
                'EventName':      row['EventName'],
                'Round':          row.get('Round', 0),
                'Location':       row['Location'],
                'SectorTypes':    row.get('SectorTypes', 'unknown'),
                'ActualPosition': row['ActualPosition'],
            })

    return history


def predict_next_qualifying(driver_history, upset_adjustments=None):
    """
    Predict each driver's performance in the next qualifying session.

    Method:
        1. Take the driver's last ROLLING_WINDOW sessions
        2. Apply exponential weights (most recent session = highest weight)
        3. Compute weighted average NormScore
        4. Apply upset adjustment factor (if provided) to correct for
           systematic over/under-performance vs model
        5. Rank all drivers by final score → predicted grid

    Args:
        driver_history    : dict from build_driver_history()
        upset_adjustments : dict {driver_code: float factor} or None

    Returns:
        DataFrame with columns:
            Driver, PredictedScore, PredictedPosition,
            SessionsUsed, AdjustmentFactor
    """
    predictions = {}

    for driver, records in driver_history.items():
        # Use only last N sessions
        recent = records[-ROLLING_WINDOW:]
        scores = [r['NormScore'] for r in recent]
        n      = len(scores)

        # Exponential weights: e^0 ... e^1, then normalized
        weights = np.exp(np.linspace(0, 1, n))
        weights /= weights.sum()

        weighted_score = float(np.dot(weights, scores))

        # Apply upset adjustment (self-correcting factor)
        adj_factor = 1.0
        if upset_adjustments and driver in upset_adjustments:
            adj_factor = upset_adjustments[driver]
            weighted_score *= adj_factor

        predictions[driver] = {
            'PredictedScore':   round(weighted_score, 3),
            'SessionsUsed':     n,
            'AdjustmentFactor': round(adj_factor, 4),
        }

    # Build DataFrame and rank
    rows = [
        {'Driver': drv, **vals}
        for drv, vals in predictions.items()
    ]
    result = pd.DataFrame(rows)

    result = result.sort_values('PredictedScore', ascending=False).reset_index(drop=True)
    result['PredictedPosition'] = range(1, len(result) + 1)

    return result


def driver_form_summary(driver_history, driver_code):
    """
    Print a driver's qualifying form over their last N sessions.
    Useful for inspecting individual driver trends.

    Args:
        driver_history : dict from build_driver_history()
        driver_code    : str — 3-letter driver code (e.g. "VER", "HAM")
    """
    records = driver_history.get(driver_code)
    if not records:
        print(f"  No history found for driver: {driver_code}")
        return

    recent  = records[-ROLLING_WINDOW:]
    print(f"\n  📊 Form for {driver_code} (last {len(recent)} sessions):")
    print(f"  {'Round':<7} {'Event':<30} {'Score':>7} {'ActualPos':>10} {'Sectors'}")
    print(f"  {'─'*65}")
    for r in recent:
        print(
            f"  {r['Round']:<7}"
            f"{r['EventName'][:29]:<30}"
            f"{r['NormScore']:>7.2f}"
            f"{r['ActualPosition']:>10}"
            f"  {r['SectorTypes']}"
        )
    print()
