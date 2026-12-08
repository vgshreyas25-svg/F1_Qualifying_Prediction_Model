# betting_output.py — Confidence scoring, value bet identification, and report output

import pandas as pd
import numpy as np


def compute_confidence(predictions_df, driver_history, upset_adjustments):
    """
    Augment the predictions DataFrame with betting-relevant metrics.

    Metrics computed per driver:
        Consistency   : 0–100 based on std deviation of past NormScores
                        (lower std = more predictable = higher confidence)
        UpsetRisk     : 0–30% chance of a major positional swing,
                        derived from upset adjustment magnitude
        ValueBet flag : True if Confidence > 70 AND predicted top 5

    Args:
        predictions_df    : DataFrame from predict_next_qualifying()
        driver_history    : dict from build_driver_history()
        upset_adjustments : dict from build_upset_adjustment()

    Returns:
        DataFrame with added columns:
            Consistency, UpsetRisk, ValueBet, FormTrend
    """
    df = predictions_df.copy()

    consistency_scores = []
    upset_risks        = []
    form_trends        = []

    for _, row in df.iterrows():
        driver  = row['Driver']
        records = driver_history.get(driver, [])
        scores  = [r['NormScore'] for r in records]

        # ── Consistency: 100 minus scaled std deviation (NormScore std is ~0.5-2.5) ─
        if len(scores) >= 2:
            std         = float(np.std(scores))
            consistency = max(0.0, 100.0 - std * 12.0)
        elif len(scores) == 1:
            consistency = 50.0   # single data point → neutral confidence
        else:
            consistency = 30.0   # no data → low confidence

        # ── Upset risk: derived from how far the adjustment factor deviates ─
        adj_factor = upset_adjustments.get(driver, 1.0)
        upset_risk = round(abs(1.0 - adj_factor) / 0.15 * 30.0, 1)
        upset_risk = min(30.0, upset_risk)

        # ── Form trend: compare last session score vs rolling average ────────
        if len(scores) >= 2:
            last   = scores[-1]
            avg    = float(np.mean(scores[:-1]))
            diff   = last - avg
            if diff > 3:
                trend = "📈 Rising"
            elif diff < -3:
                trend = "📉 Dropping"
            else:
                trend = "➡️  Stable"
        else:
            trend = "❓ Unknown"

        consistency_scores.append(round(consistency, 1))
        upset_risks.append(upset_risk)
        form_trends.append(trend)

    df['Consistency'] = consistency_scores
    df['UpsetRisk']   = upset_risks
    df['FormTrend']   = form_trends

    # Calibrated softmax pole probability (%)
    scaled = df['PredictedScore'].values / 15.0
    exp_s = np.exp(scaled - np.max(scaled))
    df['WinProb%'] = np.round((exp_s / exp_s.sum()) * 100.0, 1)

    # Value bet: high confidence + strong predicted position
    df['ValueBet'] = (df['Consistency'] > 70) & (df['PredictedPosition'] <= 5)

    return df


def print_betting_report(report_df, next_race_name="Next Race"):
    """
    Print the final formatted betting report to console.

    Columns:
        Pos        — Predicted qualifying position
        Driver     — 3-letter code
        Score      — Weighted predicted score
        Conf%      — Consistency / confidence percentage
        UpsetRisk% — Probability of a major position swing
        Trend      — Form trend vs recent average
        Value?     — Whether this is a flagged value bet

    Args:
        report_df      : DataFrame from compute_confidence()
        next_race_name : str — label for the report header
    """
    bar = "═" * 72

    print(f"\n  {bar}")
    print(f"  {'🏎️  F1 QUALIFYING BETTING REPORT':^70}")
    print(f"  {'Race: ' + next_race_name:^70}")
    print(f"  {bar}")
    print(
        f"  {'Pos':<5} {'Driver':<8} {'Score':>8} "
        f"{'Conf%':>7} {'Upset%':>8}  {'Trend':<15} {'Value?'}"
    )
    print(f"  {'─'*70}")

    for _, row in report_df.iterrows():
        value_flag = "⭐ VALUE BET" if row['ValueBet'] else "—"
        print(
            f"  {row['PredictedPosition']:<5}"
            f"{row['Driver']:<8}"
            f"{row['PredictedScore']:>8.2f}"
            f"{row['Consistency']:>7.1f}"
            f"{row['UpsetRisk']:>8.1f}"
            f"  {row['FormTrend']:<15}"
            f"  {value_flag}"
        )

    # Summary stats
    value_bets = report_df[report_df['ValueBet']]
    print(f"\n  {'─'*70}")
    print(f"  📌 Value Bets flagged : {len(value_bets)}")
    if not value_bets.empty:
        names = ", ".join(value_bets['Driver'].tolist())
        print(f"  📌 Drivers            : {names}")

    avg_conf = report_df['Consistency'].mean()
    print(f"  📌 Avg model confidence : {avg_conf:.1f}%")
    print(f"  {bar}\n")


def export_report_csv(report_df, filepath="f1_betting_report.csv"):
    """
    Export the full betting report to a CSV file for further analysis
    or to feed into an odds comparison spreadsheet.
    """
    report_df.to_csv(filepath, index=False)
    print(f"  💾 Report saved to: {filepath}")
