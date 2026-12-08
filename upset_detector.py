# upset_detector.py — Detect qualifying upsets and build correction factors

import numpy as np
import pandas as pd
from config import UPSET_THRESHOLD


def detect_upsets(scored_df, predicted_df=None):
    """
    Compare each driver's predicted position vs their actual qualifying result.

    If `predicted_df` (with Driver, PredictedPosition) is provided, uses the
    pre-session model prediction; otherwise falls back to `scored_df['PredictedPosition']`.
    """
    if scored_df.empty:
        return pd.DataFrame()

    df = scored_df.copy()
    if predicted_df is not None and not predicted_df.empty and 'PredictedPosition' in predicted_df.columns:
        pred_map = predicted_df.set_index('Driver')['PredictedPosition'].to_dict()
        df['PredictedPosition'] = df['Driver'].map(pred_map).fillna(df['PredictedPosition']).astype(int)

    df['PositionDelta'] = df['ActualPosition'] - df['PredictedPosition']
    df['IsUpset']       = df['PositionDelta'].abs() >= UPSET_THRESHOLD

    upsets = df[df['IsUpset']].copy()

    if upsets.empty:
        return pd.DataFrame()

    upsets['UpsetDirection'] = upsets['PositionDelta'].apply(
        lambda d: "⬆️  OVERPERFORMED" if d < 0 else "⬇️  UNDERPERFORMED"
    )
    upsets['UpsetMagnitude'] = upsets['PositionDelta'].abs()

    cols = [
        'Driver', 'Team', 'EventName',
        'PredictedPosition', 'ActualPosition',
        'PositionDelta', 'UpsetMagnitude', 'UpsetDirection',
    ]
    return upsets[cols].sort_values('UpsetMagnitude', ascending=False).reset_index(drop=True)


def print_upsets(upsets_df, event_name=""):
    """
    Pretty-print an upset report for a single session.
    """
    if upsets_df.empty:
        print(f"  ✅ No upsets (Δ ≥ {UPSET_THRESHOLD}) detected in {event_name}")
        return

    print(f"\n  ⚠️  UPSETS in {event_name} (Δ ≥ {UPSET_THRESHOLD} positions):")
    print(f"  {'Driver':<8} {'Pred':>5} {'Actual':>7} {'Delta':>6}  Direction")
    print(f"  {'─'*50}")
    for _, row in upsets_df.iterrows():
        delta_str = f"{row['PositionDelta']:+d}"
        print(
            f"  {row['Driver']:<8}"
            f"{row['PredictedPosition']:>5}"
            f"{row['ActualPosition']:>7}"
            f"{delta_str:>6}  "
            f"{row['UpsetDirection']}"
        )
    print()


def build_upset_adjustment(all_upset_records):
    """
    Build a per-driver correction factor from accumulated upset history.

    Logic:
        - If a driver consistently qualifies BETTER than predicted
          (negative avg delta) → boost their future score (factor > 1.0)
        - If a driver consistently qualifies WORSE than predicted
          (positive avg delta) → reduce their future score (factor < 1.0)

    Scale:
        ±1 position delta ≈ ±2% adjustment
        Capped at ±15% (factor in [0.85, 1.15]) to avoid over-correction

    Args:
        all_upset_records : list of upset DataFrames from detect_upsets()

    Returns:
        dict {driver_code: float factor}
            factor > 1.0 → consistently overperforms model → boost
            factor < 1.0 → consistently underperforms model → reduce
            factor = 1.0 → model is accurate for this driver
    """
    driver_deltas = {}

    for upset_df in all_upset_records:
        if upset_df.empty:
            continue
        for _, row in upset_df.iterrows():
            driver = row['Driver']
            if driver not in driver_deltas:
                driver_deltas[driver] = []
            driver_deltas[driver].append(row['PositionDelta'])

    adjustments = {}
    for driver, deltas in driver_deltas.items():
        avg_delta = sum(deltas) / len(deltas)

        # Negative avg_delta → overperforms → boost factor above 1.0
        # Positive avg_delta → underperforms → reduce factor below 1.0
        factor = 1.0 - (avg_delta * 0.02)

        # Clamp to ±15% range
        factor = max(0.85, min(1.15, factor))
        adjustments[driver] = round(factor, 4)

    return adjustments


def upset_summary_table(all_upset_records, upset_adjustments):
    """
    Print a summary table of all drivers who have triggered upsets,
    showing their adjustment factor and trend.

    Args:
        all_upset_records  : list of upset DataFrames
        upset_adjustments  : dict from build_upset_adjustment()
    """
    if not upset_adjustments:
        print("  No upset adjustments applied.")
        return

    print(f"\n  📋 UPSET ADJUSTMENT SUMMARY")
    print(f"  {'Driver':<8} {'AvgDelta':>9} {'Factor':>8}  Tendency")
    print(f"  {'─'*40}")

    # Collect avg deltas for display
    driver_deltas = {}
    for upset_df in all_upset_records:
        if upset_df.empty:
            continue
        for _, row in upset_df.iterrows():
            d = row['Driver']
            driver_deltas.setdefault(d, []).append(row['PositionDelta'])

    for driver, factor in sorted(upset_adjustments.items()):
        deltas    = driver_deltas.get(driver, [0])
        avg_delta = sum(deltas) / len(deltas)
        tendency  = "tends to OVERPERFORM" if avg_delta < 0 else "tends to UNDERPERFORM"
        print(
            f"  {driver:<8}"
            f"{avg_delta:>+9.2f}"
            f"{factor:>8.4f}  {tendency}"
        )
    print()

def upset_summary_report(all_upset_records: list) -> pd.DataFrame:
    """
    Returns a DataFrame summary of upset history across all sessions.
    Used by the pipeline and betting report.
    """
    if not all_upset_records:
        return pd.DataFrame()

    driver_data = {}

    for upset_df in all_upset_records:
        if upset_df.empty:
            continue
        for _, row in upset_df.iterrows():
            d = row["Driver"]
            if d not in driver_data:
                driver_data[d] = []
            driver_data[d].append(row["PositionDelta"])

    adjustments = build_upset_adjustment(all_upset_records)
    rows = []

    for driver, deltas in driver_data.items():
        avg = np.mean(deltas)
        direction = "⬆ Tends to OVERPERFORM" if avg < 0 else "⬇ Tends to UNDERPERFORM"
        rows.append({
            "Driver":      driver,
            "TotalUpsets": len(deltas),
            "AvgPosDelta": round(avg, 2),
            "Tendency":    direction,
            "AdjFactor":   adjustments.get(driver, 1.0),
        })

    df = pd.DataFrame(rows).sort_values("TotalUpsets", ascending=False)
    return df.reset_index(drop=True)