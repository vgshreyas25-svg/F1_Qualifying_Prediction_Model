# lap_scorer.py — Score and rate each qualifying lap using weighted sector times

import pandas as pd
import numpy as np
from sector_classifier import get_sector_types, get_sector_weights, describe_track_profile


def score_lap(row, location):
    """
    Compute a raw performance score for a single qualifying lap.

    Method:
        raw_score = w1*(1/S1) + w2*(1/S2) + w3*(1/S3)

    Rationale:
        - Faster sector → smaller time → larger (1/time) value → higher score
        - Sector weight amplifies the contribution of fast/medium/slow sectors
        - This means a fast sector at Monza contributes 1.5× vs a slow sector at Monaco

    Args:
        row      : dict or pandas Series with LapTime, Sector1Time, Sector2Time, Sector3Time
        location : str — track location name

    Returns:
        (raw_score: float, sector_types: tuple)
    """
    s_types      = get_sector_types(location, row)
    w1, w2, w3   = get_sector_weights(s_types)

    s1 = row['Sector1Time']
    s2 = row['Sector2Time']
    s3 = row['Sector3Time']

    # Guard against zero/null times
    if s1 <= 0 or s2 <= 0 or s3 <= 0:
        return 0.0, s_types

    raw_score = (w1 / s1) + (w2 / s2) + (w3 / s3)

    return raw_score, s_types


def score_session(df, location):
    """
    Score every lap using a Weighted Percentage Gap to Pole.
    
    Pole = 100.00. 
    A driver who is 1.5% slower than pole gets a 98.50.
    """
    if df.empty:
        return df

    df = df.copy()
    print(f"  🏎️  Scoring: {location}")

    # 1. Determine one consistent (S1, S2, S3) profile for the entire session
    ref_row = df.loc[df['LapTime'].idxmin()]
    s_types = get_sector_types(location, ref_row)
    w1, w2, w3 = get_sector_weights(s_types)
    sector_label = f"{s_types[0]}/{s_types[1]}/{s_types[2]}"
    weight_label = f"{w1}/{w2}/{w3}"

    raw_scores = []
    weighted_lap_times = []

    for _, row in df.iterrows():
        raw_score = (w1 * (1/row['Sector1Time'])) + (w2 * (1/row['Sector2Time'])) + (w3 * (1/row['Sector3Time']))
        weighted_time = (w1 * row['Sector1Time']) + (w2 * row['Sector2Time']) + (w3 * row['Sector3Time'])
        raw_scores.append(raw_score)
        weighted_lap_times.append(weighted_time)

    df['RawScore'] = raw_scores
    df['WeightedLapTime'] = weighted_lap_times
    df['SectorTypes'] = sector_label
    df['SectorWeights'] = weight_label

    # 2. Calculate Percentage Gap to Pole
    pole_weighted_time = df['WeightedLapTime'].min()
    
    # 3. XGBoost Target (NormScore): 100 - (% Gap to Pole)
    # Higher is better. Pole gets exactly 100.0
    df['NormScore'] = 100.0 - (((df['WeightedLapTime'] - pole_weighted_time) / pole_weighted_time) * 100.0)
    
    # 4. Rank Actual Position
    df['ActualPosition'] = df['LapTime'].rank(method='min').astype(int)

    df['PredictedPosition'] = df['NormScore'].rank(ascending=False, method='min').astype(int)

    return df


def sector_breakdown_report(scored_df, location):
    """
    Print a detailed per-driver sector breakdown for a session.
    Useful for understanding WHY a driver scored the way they did.

    Args:
        scored_df : DataFrame output from score_session()
        location  : str — track name for display
    """
    if scored_df.empty:
        print("  No data to report.")
        return

    print(f"\n{'─'*75}")
    print(f"  SECTOR BREAKDOWN — {location}")
    print(f"{'─'*75}")
    print(f"  {'Pos':<5} {'Driver':<7} {'Team':<17} {'S1':>7} {'S2':>7} {'S3':>7} "
          f"{'Lap':>8} {'Score':>7} {'Sectors'}")
    print(f"  {'─'*72}")

    sorted_df = scored_df.sort_values('PredictedPosition')
    for _, row in sorted_df.iterrows():
        print(
            f"  {row['PredictedPosition']:<5}"
            f"{row['Driver']:<7} "
            f"{str(row['Team'])[:16]:<17}"
            f"{row['Sector1Time']:>7.3f} "
            f"{row['Sector2Time']:>7.3f} "
            f"{row['Sector3Time']:>7.3f} "
            f"{row['LapTime']:>8.3f} "
            f"{row['NormScore']:>7.2f} "
            f"  {row['SectorTypes']}"
        )
    print()
