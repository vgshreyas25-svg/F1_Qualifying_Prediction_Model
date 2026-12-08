# main_xgb.py — XGBoost Ranking pipeline for F1 qualifying prediction
#
# Usage:
#   python main_xgb.py --round 5 --year 2026          # predict Round 5
#   python main_xgb.py --round 5 --year 2026 --export # + export JSON/CSV
#   python main_xgb.py --train-only --year 2025        # train only, no prediction
#   python main_xgb.py --backtest --year 2025          # walk-forward backtest

import argparse
import os
import json
import numpy as np
import pandas as pd

from data_loader        import (get_all_qualifying_data, extract_lap_data, get_schedule, get_next_round)
from binary_cache       import sync_and_load_sessions
from lap_scorer         import score_session
from prediction_engine  import build_driver_history
from upset_detector     import detect_upsets, build_upset_adjustment, upset_summary_report
from betting_output     import compute_confidence, print_betting_report, export_report_csv
from sector_classifier  import describe_track_profile
from feature_engineer   import (build_ranking_training_data,
                                build_prediction_features, FEATURE_COLS)
from ml_model_xgb       import F1XGBRanker, MODEL_PATH
from config             import YEAR


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_race_info(year: int, rnd: int) -> tuple:
    try:
        schedule = get_schedule(year)
        row = schedule[schedule["RoundNumber"] == rnd]
        if not row.empty:
            return row.iloc[0]["EventName"], row.iloc[0]["Location"]
    except Exception:
        pass
    return f"Round {rnd}", "Unknown"


def export_json(report, upset_adjustments, predict_for_round, year=YEAR):
    report_clean = report.copy()
    for col in report_clean.columns:
        try:
            report_clean[col] = report_clean[col].astype(str)
        except Exception:
            pass
    out = {
        "race":        f"Round {predict_for_round} — {year}  [XGBoost Ranker]",
        "predictions": report_clean.to_dict(orient="records"),
        "upsets":      [{"driver": d, "adj": round(f, 4)}
                        for d, f in upset_adjustments.items()],
    }
    with open("f1_dashboard_data.json", "w") as f:
        json.dump(out, f, indent=2)
    print("  📊  Dashboard JSON → f1_dashboard_data.json")


# ── Score + upset helper ──────────────────────────────────────────────────────
def load_and_score_sessions(year: int, up_to_round: int = None, refresh_cache: bool = False):
    """
    Load all qualifying sessions via binary cache (auto-ingesting any new rounds),
    score them, and detect upsets.
    Returns (scored_sessions, all_upset_records, upset_adjustments, all_sessions).
    """
    scored_sessions, all_sessions = sync_and_load_sessions(
        year, up_to_round=up_to_round, refresh=refresh_cache
    )
    if not scored_sessions:
        return [], [], {}, {}

    all_upset_records = []
    for scored_df in scored_sessions:
        rnd      = int(scored_df.iloc[0]["Round"])
        location = str(scored_df.iloc[0]["Location"])
        name     = str(scored_df.iloc[0]["EventName"])

        print(f"\n  📊  Round {rnd:>2}: {name}")
        print(f"       {describe_track_profile(location)}")

        upsets = detect_upsets(scored_df)
        if not upsets.empty:
            print(f"       ⚠️  {len(upsets)} upset(s):")
            for _, u in upsets.iterrows():
                print(f"         {u['Driver']:>4}  P{u['PredictedPosition']} → "
                      f"P{u['ActualPosition']}  {u['UpsetDirection']}")
            all_upset_records.append(upsets)

    upset_adjustments = build_upset_adjustment(all_upset_records)
    return scored_sessions, all_upset_records, upset_adjustments, all_sessions


# ── Main XGBoost pipeline ─────────────────────────────────────────────────────
def run_xgb_pipeline(
    year:               int  = YEAR,
    predict_for_round:  int  = None,
    export:             bool = False,
    train_only:         bool = False,
):
    """
    Full XGBoost ranking pipeline:
      1.  Load and score all qualifying sessions
      2.  Build upset adjustments
      3.  Build walk-forward ranking training data (no leakage)
      4.  Retrain XGBoost ranker on all historical data
      5.  Predict next qualifying grid
      6.  Compute confidence and print betting report
    """
    print(f"\n{'═'*60}")
    print(f"  🏎️   F1 XGBoost Ranker  ·  {year} Season")
    print(f"{'═'*60}\n")

    # ── 1–2. Load, score, upsets ──────────────────────────────────────────────
    scored_sessions, all_upset_records, upset_adjustments, all_sessions = \
        load_and_score_sessions(year, up_to_round=predict_for_round)

    if not scored_sessions:
        print("❌  No sessions scored.")
        return None

    if upset_adjustments:
        print(f"\n🔧  Upset adjustments ({len(upset_adjustments)} drivers):")
        for drv, factor in sorted(upset_adjustments.items(), key=lambda x: x[1]):
            arrow = "⬆" if factor > 1 else "⬇"
            print(f"     {drv:<5}  {factor:.4f}  {arrow}")

    # ── 3. Build ranking training data ────────────────────────────────────────
    print(f"\n🧮  Building ranking training data (walk-forward)...")
    X_sessions, y_sessions, session_groups = build_ranking_training_data(
        scored_sessions, upset_adjustments
    )

    total_samples = sum(len(X) for X in X_sessions)
    print(f"     Sessions : {len(session_groups)}")
    print(f"     Samples  : {total_samples}")
    print(f"     Features : {len(FEATURE_COLS)}")

    # ── 4. Load / retrain XGBoost model ───────────────────────────────────────
    model = F1XGBRanker.load_or_create(MODEL_PATH)

    if X_sessions:
        print(f"\n🌳  Training XGBoost Ranker (rank:pairwise)...")
        ndcg = model.retrain(X_sessions, y_sessions, session_groups)
        print(f"     NDCG@10 on training data: {ndcg:.4f}")
        model.print_performance()
        model.print_feature_importance()
        model.save(MODEL_PATH)
    else:
        print("  ⚠️  Not enough data to train — need 3+ scored sessions.")

    if train_only:
        print("✅  Training complete (--train-only mode).\n")
        return None

    # ── 5. Predict next qualifying ────────────────────────────────────────────
   # ── 5. Predict next qualifying ──────────────────────────────────────────
    driver_history = build_driver_history(scored_sessions)

    if predict_for_round:
        race_name, race_location = get_race_info(year, predict_for_round)
    else:
        next_rnd, next_name, next_loc = get_next_round(year)
        if next_rnd is not None:
            predict_for_round = next_rnd
            race_name, race_location = next_name, next_loc
        else:
            last_rnd      = max(all_sessions.keys())
            race_name     = f"Next race after Round {last_rnd}"
            race_location = "Unknown"

    print(f"\n🔮  Predicting: Round {predict_for_round} — {race_name}  ({race_location})\n")

    # Get predictions strictly from XGBoost Ensemble
    predictions = model.predict_grid(driver_history, upset_adjustments, race_location)

    if predictions.empty:
        print("  ⚠️  Falling back to weighted scoring (not enough ML data).")
        from prediction_engine import predict_next_qualifying
        predictions = predict_next_qualifying(driver_history, upset_adjustments)

    # ── 6. Confidence + report ────────────────────────────────────────────────
    report = compute_confidence(predictions, driver_history, upset_adjustments)
    print_betting_report(report, race_name)

    if all_upset_records:
        summary = upset_summary_report(all_upset_records)
        if not summary.empty:
            print(f"⚠️   Upset history ({len(summary)} drivers):")
            print("    " + summary.to_string(index=False).replace("\n", "\n    "))

    # ── 7. Export ─────────────────────────────────────────────────────────────
    if export:
        os.makedirs("reports", exist_ok=True)
        csv_path = f"reports/xgb_report_{year}_r{predict_for_round or 'next'}.csv"
        export_report_csv(report, csv_path)
        export_json(report, upset_adjustments, predict_for_round, year)

    print("\n✅  XGBoost pipeline complete.\n")
    return report


# ── Walk-forward backtest ─────────────────────────────────────────────────────
def run_xgb_backtest(year: int = 2024):
    """
    Walk-forward backtest of the XGBoost ranker.
    For each round N: train on 1..N-1, predict N, compare to actual.
    Reports NDCG@10, top-1/3/5 accuracy per round.
    """
    print(f"\n{'═'*60}")
    print(f"  🔁  XGBoost Backtest — {year} Season")
    print(f"{'═'*60}\n")

    scored_sessions, _, _, all_sessions = \
        load_and_score_sessions(year)

    if len(scored_sessions) < 4:
        print("❌  Need at least 4 rounds for backtest.")
        return

    results     = []
    history     = {}     # cumulative driver history
    past_upsets = []     # cumulative upset records (no future leakage)

    for i, target_sess in enumerate(scored_sessions):
        training_sessions = scored_sessions[:i]

        if len(training_sessions) < 3:
            # Accumulate history and upsets without testing
            up = detect_upsets(target_sess)
            if not up.empty:
                past_upsets.append(up)
            for _, row in target_sess.iterrows():
                history.setdefault(row["Driver"], []).append({
                    "NormScore": float(row["NormScore"]),
                    "Team":      row.get("Team", "Unknown"),
                    "Q2Time":    float(row.get("Q2Time", 0.0)),
                    "Q3Time":    float(row.get("Q3Time", 0.0)),
                    "Round":     row["Round"],
                    "Location":  target_sess.iloc[0]["Location"],
                })
            continue

        location   = target_sess.iloc[0]["Location"]
        event_name = target_sess.iloc[0]["EventName"]
        rnd        = target_sess.iloc[0]["Round"]

        # Build upset adjustments strictly from prior rounds
        upset_adjustments = build_upset_adjustment(past_upsets)

        # Build ranking training data from prior sessions only
        X_sessions, y_sessions, grps = build_ranking_training_data(
            training_sessions, upset_adjustments
        )

        if not X_sessions:
            continue

        # Retrain model on prior sessions
        model = F1XGBRanker()
        model.retrain(X_sessions, y_sessions, grps, num_rounds=200)

        # Build features for target session using prior history + FP data
        feat_df = build_prediction_features(history, upset_adjustments, location)
        if feat_df.empty:
            continue

        target_map  = target_sess.set_index("Driver")["NormScore"].to_dict()
        common      = [d for d in feat_df["Driver"] if d in target_map]
        if len(common) < 5:
            continue

        sub    = feat_df[feat_df["Driver"].isin(common)]
        X_test = sub[FEATURE_COLS].values.astype(np.float32)
        y_test = np.array([target_map[d] for d in sub["Driver"]], dtype=np.float32)

        metrics = model.evaluate_session(X_test, y_test)

        # Top-K driver accuracy
        import xgboost as xgb
        d = xgb.DMatrix(X_test, feature_names=FEATURE_COLS)
        
        # Get blended predictions for backtest accuracy tracking
        rank_scores = model.booster_rank.predict(d)
        reg_scores = model.booster_reg.predict(d)
        rank_norm = (rank_scores - rank_scores.min()) / (rank_scores.max() - rank_scores.min() + 1e-9)
        reg_norm = (reg_scores - reg_scores.min()) / (reg_scores.max() - reg_scores.min() + 1e-9)
        preds = (rank_norm * 0.60) + (reg_norm * 0.40)

        pred_top3  = set(sub["Driver"].values[np.argsort(preds)[::-1][:3]])
        pred_top5  = set(sub["Driver"].values[np.argsort(preds)[::-1][:5]])
        pred_top10 = set(sub["Driver"].values[np.argsort(preds)[::-1][:10]])
        act_top3   = set(sub["Driver"].values[np.argsort(y_test)[::-1][:3]])
        act_top5   = set(sub["Driver"].values[np.argsort(y_test)[::-1][:5]])
        act_top10  = set(sub["Driver"].values[np.argsort(y_test)[::-1][:10]])

        hit3  = len(pred_top3  & act_top3)
        hit5  = len(pred_top5  & act_top5)
        hit10 = len(pred_top10 & act_top10)
        pole_status = "✅" if metrics.get("top1_ok") else "❌"
        print(f"  Round {rnd:>2}  {event_name:<28}  "
              f"NDCG@10:{metrics.get('ndcg10',0):.3f}  "
              f"ρ:{metrics.get('spearman',0):.3f}  "
              f"MAE:{metrics.get('pos_mae',0):.2f}  "
              f"Pole:{pole_status}  "
              f"Top3:{hit3}/3  Top5:{hit5}/5  Top10:{hit10}/10")

        results.append({
            "Round":    rnd,
            "Event":    event_name,
            "ndcg10":   metrics.get("ndcg10", 0),
            "Spearman": metrics.get("spearman", 0),
            "PosMAE":   metrics.get("pos_mae", 0),
            "PoleHit":  metrics.get("top1_ok", 0),
            "Top3":     hit3, "Top5": hit5, "Top10": hit10,
        })

        # Add this session to cumulative history and upset records (using pre-session prediction)
        pred_pos_order = np.argsort(preds)[::-1]
        pred_pos = np.empty_like(pred_pos_order)
        pred_pos[pred_pos_order] = np.arange(1, len(pred_pos_order) + 1)
        pred_df = pd.DataFrame({"Driver": sub["Driver"].values, "PredictedPosition": pred_pos})
        up = detect_upsets(target_sess, predicted_df=pred_df)
        if not up.empty:
            past_upsets.append(up)
        for _, row in target_sess.iterrows():
            history.setdefault(row["Driver"], []).append({
                "NormScore": float(row["NormScore"]),
                "Team":      row.get("Team", "Unknown"),
                "Q2Time":    float(row.get("Q2Time", 0.0)),
                "Q3Time":    float(row.get("Q3Time", 0.0)),
                "Round":     rnd,
                "Location":  location,
            })

    if not results:
        print("❌  Not enough sessions to backtest.")
        return

    df = pd.DataFrame(results)
    print(f"\n{'═'*60}")
    print(f"  📊  XGBoost Backtest Summary — {year}  ({len(df)} rounds)")
    print(f"{'═'*60}")
    print(f"  Avg NDCG@10          : {df['ndcg10'].mean():.4f}")
    print(f"  Avg Spearman rho     : {df['Spearman'].mean():.4f}")
    print(f"  Avg Position MAE     : {df['PosMAE'].mean():.2f}")
    print(f"  Pole accuracy        : {df['PoleHit'].mean()*100:.1f}%")
    print(f"  Top 3 accuracy       : {df['Top3'].mean()/3*100:.1f}%")
    print(f"  Top 5 accuracy       : {df['Top5'].mean()/5*100:.1f}%")
    print(f"  Top 10 accuracy      : {df['Top10'].mean()/10*100:.1f}%")
    best  = df.loc[df["Top5"].idxmax()]
    worst = df.loc[df["Top5"].idxmin()]
    print(f"  Best round           : Round {int(best['Round'])} {best['Event']}")
    print(f"  Worst round          : Round {int(worst['Round'])} {worst['Event']}")
    print(f"{'═'*60}\n")

    os.makedirs("reports", exist_ok=True)
    out = f"reports/xgb_backtest_{year}.csv"
    df.to_csv(out, index=False)
    print(f"  📄  Results → {out}\n")
    return df


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="F1 XGBoost Ranking Betting Tool")
    parser.add_argument("--year",       type=int, default=YEAR)
    parser.add_argument("--round",      type=int, default=None,
                        help="Predict for this round (uses all prior rounds)")
    parser.add_argument("--export",     action="store_true",
                        help="Export CSV + JSON for dashboard")
    parser.add_argument("--train-only", action="store_true",
                        help="Train model only, skip prediction")
    parser.add_argument("--backtest",      action="store_true",
                        help="Run walk-forward backtest on full season")
    parser.add_argument("--refresh-cache", action="store_true",
                        help="Force re-ingestion of binary cache")
    args = parser.parse_args()

    if args.refresh_cache:
        sync_and_load_sessions(year=args.year, refresh=True)
    if args.backtest:
        run_xgb_backtest(year=args.year)
    else:
        run_xgb_pipeline(
            year              = args.year,
            predict_for_round = args.round,
            export            = args.export,
            train_only        = args.train_only,
        )
