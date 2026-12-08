# feature_engineer.py — Extracts ML features from driver history for the F1 model
import numpy as np
import pandas as pd
from config import ROLLING_WINDOW, TRACK_SECTOR_MAP
from sector_classifier import normalize_location

# 19-Feature Team-Anchored Set (prioritizes car/constructor pace + driver delta)
FEATURE_COLS = [
    'team_rolling_avg', 'team_best_score', 'team_archetype_avg', 'team_trend', 'team_consistency',
    'rolling_avg', 'rolling_std', 'rolling_min', 'rolling_max',
    'trend', 'archetype_avg', 'track_fast_ratio', 'adj_factor',
    'is_high_downforce', 'is_low_drag', 'is_medium_flowing', 'is_street',
    'teammate_delta', 'q3_boost_factor'
]

TRACK_ARCHETYPES = {
    "is_high_downforce": ["Monaco", "Monte Carlo", "Hungaroring", "Budapest", "Zandvoort", "Singapore", "Marina Bay"],
    "is_low_drag":       ["Monza", "Baku", "Las Vegas", "Spa", "Le Castellet"],
    "is_medium_flowing": ["Suzuka", "Silverstone", "Austin", "Qatar", "Lusail", "Barcelona", "Spielberg", "Shanghai", "Bahrain", "Sakhir", "Imola", "Mexico", "Sao Paulo", "Abu Dhabi", "Yas Island", "Yas Marina", "Kuala Lumpur"],
    "is_street":         ["Canada", "Montreal", "Miami", "Melbourne", "Jeddah", "Madrid"]
}


def get_archetype_flags(location):
    """Returns a one-hot encoded list of track archetype flags."""
    flags = [0.0, 0.0, 0.0, 0.0]
    loc_norm = normalize_location(location)
    if not loc_norm:
        return flags

    keys = ["is_high_downforce", "is_low_drag", "is_medium_flowing", "is_street"]

    for i, key in enumerate(keys):
        if any(normalize_location(t) in loc_norm for t in TRACK_ARCHETYPES[key]):
            flags[i] = 1.0
            break

    return flags


def compute_track_fast_ratio(location: str) -> float:
    """Encode a track's overall speed profile as a single float."""
    weight_map = {"fast": 1.5, "medium": 1.0, "slow": 0.75}
    min_total = 3 * 0.75
    max_total = 3 * 1.50
    loc_norm = normalize_location(location)

    for track_name, sector_types in TRACK_SECTOR_MAP.items():
        if normalize_location(track_name) in loc_norm:
            total = sum(weight_map[t] for t in sector_types)
            return (total - min_total) / (max_total - min_total)

    return 0.5


def extract_driver_features(driver, history, location, upset_adjustments):
    """Compute the 15-feature vector for a single driver."""
    records = history.get(driver, [])
    if not records:
        return None

    recent = records[-ROLLING_WINDOW:]
    scores = [r['NormScore'] for r in recent]
    n = len(scores)

    if n == 0:
        return None

    weights = np.exp(np.linspace(0, 1, n))
    weights /= weights.sum()
    weighted_score = float(np.dot(weights, scores))

    current_team = recent[-1].get('Team', 'Unknown')
    flags = get_archetype_flags(location)

    # Aggregate constructor-level (car) pace per round across all drivers on current_team
    team_round_scores = {}
    team_arch_scores = []
    for drv_recs in history.values():
        for r in drv_recs:
            if r.get('Team', 'Unknown') == current_team:
                rnd_id = r.get('Round', 0)
                team_round_scores.setdefault(rnd_id, []).append(r['NormScore'])
                if get_archetype_flags(r.get('Location', '')) == flags:
                    team_arch_scores.append(r['NormScore'])

    sorted_rnds = sorted(team_round_scores.keys())[-ROLLING_WINDOW:]
    if sorted_rnds:
        t_avgs = [float(np.mean(team_round_scores[r])) for r in sorted_rnds]
        t_bests = [float(np.max(team_round_scores[r])) for r in sorted_rnds]
        t_w = np.exp(np.linspace(0, 1, len(t_avgs)))
        t_w /= t_w.sum()
        team_rolling_avg = float(np.dot(t_w, t_avgs))
        team_best_score  = float(np.dot(t_w, t_bests))
        team_trend       = float(t_avgs[-1] - team_rolling_avg)
        team_consistency = float(np.std(t_avgs)) if len(t_avgs) > 1 else 0.0
    else:
        team_rolling_avg = weighted_score
        team_best_score  = weighted_score
        team_trend       = 0.0
        team_consistency = 0.0

    team_archetype_avg = float(np.mean(team_arch_scores)) if team_arch_scores else team_rolling_avg
    teammate_delta = weighted_score - team_rolling_avg

    # Q2-to-Q3 Escalation Factor
    q2_q3_deltas = []
    for r in recent:
        q2 = float(r.get('Q2Time', 0.0))
        q3 = float(r.get('Q3Time', 0.0))
        if q2 > 0 and q3 > 0:
            q2_q3_deltas.append(((q2 - q3) / q2) * 100.0)

    q3_boost_factor = float(np.mean(q2_q3_deltas)) if q2_q3_deltas else 0.0

    adj_factor = upset_adjustments.get(driver, 1.0) if upset_adjustments else 1.0

    # Track-archetype-specific historical average (falls back to rolling_avg)
    arch_scores = [
        r['NormScore'] for r in records
        if get_archetype_flags(r.get('Location', '')) == flags
    ]
    archetype_avg = float(np.mean(arch_scores)) if arch_scores else weighted_score

    return {
        'team_rolling_avg':  team_rolling_avg,
        'team_best_score':   team_best_score,
        'team_archetype_avg': team_archetype_avg,
        'team_trend':        team_trend,
        'team_consistency':  team_consistency,
        'rolling_avg':       weighted_score,
        'rolling_std':       float(np.std(scores)) if n > 1 else 0.0,
        'rolling_min':       float(np.min(scores)),
        'rolling_max':       float(np.max(scores)),
        'trend':             float(recent[-1]['NormScore'] - weighted_score),
        'archetype_avg':     archetype_avg,
        'sessions_count':    float(n),
        'track_fast_ratio':  float(compute_track_fast_ratio(location)),
        'adj_factor':        float(adj_factor),
        'is_high_downforce': flags[0],
        'is_low_drag':       flags[1],
        'is_medium_flowing': flags[2],
        'is_street':         flags[3],
        'teammate_delta':    float(teammate_delta),
        'q3_boost_factor':   float(q3_boost_factor)
    }


def build_prediction_features(driver_history, upset_adjustments, next_location, active_only=True):
    """Build feature matrix for active drivers for the upcoming race."""
    max_round = max(
        (r.get('Round', 0) for recs in driver_history.values() for r in recs),
        default=0,
    )
    rows = []
    for driver, recs in driver_history.items():
        if active_only and max_round >= 2:
            last_rnd = max((r.get('Round', 0) for r in recs), default=0)
            if last_rnd < max_round - 1:
                continue
        feats = extract_driver_features(driver, driver_history, next_location, upset_adjustments)
        if feats:
            row = {"Driver": driver}
            row.update(feats)
            rows.append(row)

    if not rows:
        return pd.DataFrame()

    cols = ["Driver"] + FEATURE_COLS + ["sessions_count"]
    return pd.DataFrame(rows)[cols].reset_index(drop=True)


def build_ranking_training_data(scored_sessions, upset_adjustments):
    """Build ranking training data structured for XGBoost rank:pairwise using walk-forward validation."""
    X_sessions = []
    y_sessions = []
    groups = []

    cumulative_history = {}

    for i, session_df in enumerate(scored_sessions):
        location = session_df.iloc[0]["Location"] if not session_df.empty else "Unknown"

        if i >= 1:
            feat_df = build_prediction_features(cumulative_history, upset_adjustments, location)

            if not feat_df.empty:
                target_map = session_df.set_index("Driver")["NormScore"].to_dict()

                valid_drivers = [
                    d for d in feat_df["Driver"]
                    if d in target_map
                    and feat_df.loc[feat_df["Driver"] == d, "sessions_count"].values[0] >= 1
                ]

                if len(valid_drivers) >= 5:
                    sub = feat_df[feat_df["Driver"].isin(valid_drivers)]
                    X_sess = sub[FEATURE_COLS].values.astype(np.float32)
                    y_sess = np.array([target_map[d] for d in sub["Driver"]], dtype=np.float32)

                    X_sessions.append(X_sess)
                    y_sessions.append(y_sess)
                    groups.append(len(valid_drivers))

        # Add current session to cumulative history AFTER feature extraction (includes Team metadata)
        for _, row in session_df.iterrows():
            d = row["Driver"]
            if d not in cumulative_history:
                cumulative_history[d] = []
            cumulative_history[d].append({
                "NormScore": float(row["NormScore"]),
                "Team":      row.get("Team", "Unknown"),
                "Q2Time":    float(row.get("Q2Time", 0.0)),
                "Q3Time":    float(row.get("Q3Time", 0.0)),
                "Round":     row["Round"],
                "Location":  location,
            })

    return X_sessions, y_sessions, groups