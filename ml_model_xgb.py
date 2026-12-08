# ml_model_xgb.py — XGBoost Ranker for F1 qualifying prediction
#
# Uses XGBoost's rank:pairwise objective, which directly optimises the order
# of drivers within each qualifying session rather than predicting raw scores.
#
# Why this beats SGDRegressor:
#   1. rank:pairwise treats qualifying as a ranking problem, not regression
#   2. Decision trees capture non-linear feature interactions automatically
#      (e.g. rolling_avg × track_fast_ratio behaves differently at Monaco vs Monza)
#   3. Works extremely well with ~400 training samples — no overfitting
#   4. Retrains from scratch after each race in <1 second

import os
import numpy as np
import pandas as pd
import joblib
import xgboost as xgb

from feature_engineer import FEATURE_COLS, build_prediction_features

MODEL_PATH = "f1_xgb_model.joblib"


class F1XGBRanker:
    """
    XGBoost ranking model for F1 qualifying grid prediction.

    Architecture:
        XGBRanker (rank:pairwise, gradient boosted trees)

    Each qualifying session is one "query". Within a query, XGBoost
    learns to rank drivers by their relevance (NormScore). At prediction
    time it produces an unbounded ranking score — higher = better.

    Training strategy: retrain from scratch on ALL historical sessions
    after each new race. With ~400 samples this takes <1 second and gives
    better results than incremental updates because the full dataset is
    always used to set the optimal tree structure.
    """

    def __init__(self):
        # 1. Ranking Parameters (Orders the grid)
        self.rank_params = {
            "objective":        "rank:pairwise",
            "eval_metric":      "ndcg@10",
            "learning_rate":    0.05,
            "max_depth":        4,
            "min_child_weight": 4,
            "reg_lambda":       2.0,
            "subsample":        0.8,
            "colsample_bytree": 0.7,
            "seed":             42,
            "verbosity":        0,
        }
        # 2. Regression Parameters (Predicts exact Gap to Pole)
        self.reg_params = {
            "objective":        "reg:squarederror",
            "learning_rate":    0.05,
            "max_depth":        4,
            "min_child_weight": 4,
            "reg_lambda":       2.0,
            "subsample":        0.8,
            "colsample_bytree": 0.7,
            "seed":             42,
            "verbosity":        0,
        }
        self.booster_rank       = None
        self.booster_reg        = None
        self.is_trained         = False
        self.races_trained      = 0
        self.history_ndcg       = []
        self.feature_importance_= {}

    # ── Load or create ────────────────────────────────────────────────────────
    @classmethod
    def load_or_create(cls, path: str = MODEL_PATH) -> "F1XGBRanker":
        if os.path.exists(path):
            try:
                saved               = joblib.load(path)
                inst                = cls()
                inst.booster_rank   = saved.get("booster_rank")
                inst.booster_reg    = saved.get("booster_reg")
                inst.is_trained     = saved.get("is_trained",   True)
                inst.races_trained  = saved.get("races_trained", 0)
                inst.history_ndcg   = saved.get("history_ndcg",  [])
                inst.feature_importance_ = saved.get("feature_importance_", {})
                ndcg = inst.history_ndcg[-1] if inst.history_ndcg else "—"
                print(f"  🌳  XGB Ensemble loaded "
                      f"({inst.races_trained} races, latest NDCG@10: {ndcg})")
                return inst
            except Exception as e:
                print(f"  ⚠️   Could not load XGB model ({e}) — starting fresh.")
        print("  🆕  Creating new XGBoost Ensemble.")
        return cls()


    # ── Training ──────────────────────────────────────────────────────────────
    def retrain(
        self,
        X_sessions: list,
        y_sessions: list,
        groups:     list,
        num_rounds: int = 300,
    ) -> float:
        """Retrain both Ranker and Regressor on all historical session data."""
        if not X_sessions:
            print("  ⚠️  No training data available.")
            return 0.0

        X = np.vstack(X_sessions).astype(np.float32)
        y = np.concatenate(y_sessions).astype(np.float32)
        g_list = [int(g) for g in groups]

        import math
        # 1. Weights for Ranker (One weight per session group)
        rank_weights = []
        num_sessions = len(groups)
        decay_rate = 0.05 
        for i in range(num_sessions):
            rank_weights.append(math.exp(-decay_rate * ((num_sessions - 1) - i)))
        rank_weights = np.array(rank_weights, dtype=np.float32)

        # 2. Weights for Regressor (One weight per driver row)
        reg_weights = []
        for i, g_size in enumerate(groups):
            w = math.exp(-decay_rate * ((num_sessions - 1) - i))
            reg_weights.extend([w] * g_size)
        reg_weights = np.array(reg_weights, dtype=np.float32)

        # Train Ranker
        dtrain_rank = xgb.DMatrix(X, label=y, weight=rank_weights, feature_names=FEATURE_COLS)
        dtrain_rank.set_group(g_list)
        self.booster_rank = xgb.train(self.rank_params, dtrain_rank, num_boost_round=num_rounds, verbose_eval=False)

        # Train Regressor
        dtrain_reg = xgb.DMatrix(X, label=y, weight=reg_weights, feature_names=FEATURE_COLS)
        self.booster_reg = xgb.train(self.reg_params, dtrain_reg, num_boost_round=num_rounds, verbose_eval=False)

        self.is_trained = True
        self.races_trained = len(groups)

        # Evaluate blended NDCG@10 on training data
        rank_scores = self.booster_rank.predict(dtrain_rank)
        reg_scores = self.booster_reg.predict(dtrain_reg)
        preds = np.zeros_like(rank_scores)
        start = 0
        for n in g_list:
            end = start + n
            r1 = rank_scores[start:end]
            r2 = reg_scores[start:end]
            r1_n = (r1 - r1.min()) / (r1.max() - r1.min() + 1e-9)
            r2_n = (r2 - r2.min()) / (r2.max() - r2.min() + 1e-9)
            preds[start:end] = (r1_n * 0.60) + (r2_n * 0.40)
            start = end
        ndcg_val = self._ndcg_all_sessions(y, preds, g_list, k=10)
        self.history_ndcg.append(round(ndcg_val, 4))

        try:
            self.feature_importance_ = self.booster_rank.get_score(importance_type="gain")
        except Exception:
            self.feature_importance_ = {}

        return ndcg_val


    # ── NDCG evaluation ───────────────────────────────────────────────────────
    @staticmethod
    def _ndcg_one_session(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
        """
        NDCG@k for a single qualifying session using rank-based relevance.

        Converts raw NormScores into integer relevance (N for P1 down to 1 for PN)
        so NDCG@k reflects true ordering quality rather than compressed score magnitudes.
        """
        n = len(y_true)
        if n == 0:
            return 0.0
        k = min(k, n)
        true_ranks = np.argsort(np.argsort(-y_true))  # 0 for P1, n-1 for PN
        rel = (n - true_ranks).astype(float)

        ranked_idx = np.argsort(y_pred)[::-1][:k]
        ideal_idx  = np.argsort(rel)[::-1][:k]

        dcg  = sum(rel[i] / np.log2(j + 2) for j, i in enumerate(ranked_idx))
        idcg = sum(rel[i] / np.log2(j + 2) for j, i in enumerate(ideal_idx))

        return dcg / idcg if idcg > 0 else 0.0

    def _ndcg_all_sessions(
        self,
        y_true:  np.ndarray,
        y_pred:  np.ndarray,
        groups:  list,
        k:       int = 10,
    ) -> float:
        """Average NDCG@k across all qualifying sessions."""
        ndcgs, start = [], 0
        for n in groups:
            end   = start + n
            ndcgs.append(self._ndcg_one_session(y_true[start:end], y_pred[start:end], k))
            start = end
        return float(np.mean(ndcgs)) if ndcgs else 0.0

    def evaluate_session(
        self,
        X:      np.ndarray,
        y_true: np.ndarray,
    ) -> dict:
        """
        Evaluate predictions for a single session.
        Returns NDCG@5, NDCG@10, and top-1/3/5 accuracy.
        """
        if not self.is_trained or len(X) == 0:
            return {}

        d = xgb.DMatrix(X, feature_names=FEATURE_COLS)
        
        # Get blended predictions
        rank_scores = self.booster_rank.predict(d)
        reg_scores = self.booster_reg.predict(d)
        
        rank_norm = (rank_scores - rank_scores.min()) / (rank_scores.max() - rank_scores.min() + 1e-9)
        reg_norm = (reg_scores - reg_scores.min()) / (reg_scores.max() - reg_scores.min() + 1e-9)
        preds = (rank_norm * 0.60) + (reg_norm * 0.40)

        pred_order = np.argsort(preds)[::-1]
        true_order = np.argsort(y_true)[::-1]

        pred_pos = np.empty_like(pred_order)
        pred_pos[pred_order] = np.arange(1, len(pred_order) + 1)
        true_pos = np.empty_like(true_order)
        true_pos[true_order] = np.arange(1, len(true_order) + 1)

        pos_mae = float(np.mean(np.abs(true_pos - pred_pos)))
        spearman = float(np.corrcoef(true_pos, pred_pos)[0, 1]) if len(true_pos) > 1 else 0.0

        return {
            "ndcg5":    round(self._ndcg_one_session(y_true, preds, k=5),  4),
            "ndcg10":   round(self._ndcg_one_session(y_true, preds, k=10), 4),
            "spearman": round(spearman, 4),
            "pos_mae":  round(pos_mae, 2),
            "top1_ok":  int(pred_order[0] == true_order[0]),
            "top3_ok":  int(pred_order[0] in true_order[:3]),
            "top5_ok":  int(pred_order[0] in true_order[:5]),
        }


    # ── Prediction ────────────────────────────────────────────────────────────
    def predict_grid(
        self,
        driver_history:    dict,
        upset_adjustments: dict,
        next_location:     str,
    ) -> pd.DataFrame:
        if not self.is_trained:
            print("  ⚠️  XGB model not trained yet — run retrain() first.")
            return pd.DataFrame()

        feat_df = build_prediction_features(driver_history, upset_adjustments, next_location)
        if feat_df.empty:
            return pd.DataFrame()

        X = feat_df[FEATURE_COLS].values.astype(np.float32)
        dtest = xgb.DMatrix(X, feature_names=FEATURE_COLS)
        
        # Get predictions from both models
        rank_scores = self.booster_rank.predict(dtest)
        reg_scores = self.booster_reg.predict(dtest)
        
        # Min-Max normalize both score arrays so they are on the same 0-1 scale
        rank_norm = (rank_scores - rank_scores.min()) / (rank_scores.max() - rank_scores.min() + 1e-9)
        reg_norm = (reg_scores - reg_scores.min()) / (reg_scores.max() - reg_scores.min() + 1e-9)
        
        # BLEND: 60% Ranker (for order stability), 40% Regressor (for pole precision)
        blended_scores = (rank_norm * 0.60) + (reg_norm * 0.40)

        result = pd.DataFrame({
            "Driver":           feat_df["Driver"].tolist(),
            "PredictedScore":   np.round(blended_scores * 100, 4), # Scale up for readability
            "Sessions":         feat_df["sessions_count"].astype(int).tolist(),
            "AdjustmentFactor": feat_df["adj_factor"].round(4).tolist(),
        })

        result.sort_values("PredictedScore", ascending=False, inplace=True)
        result.reset_index(drop=True, inplace=True)
        result["PredictedPosition"] = range(1, len(result) + 1)
        result["UnadjustedScore"]   = result["PredictedScore"]

        return result

    def print_feature_importance(self):
        if not self.feature_importance_:
            return
        print(f"\n  📊  Feature importance (by gain):")
        total = sum(self.feature_importance_.values()) or 1
        ranked = sorted(self.feature_importance_.items(),
                        key=lambda x: x[1], reverse=True)
        for feat, gain in ranked:
            pct = gain / total * 100
            bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
            print(f"     {feat:<22} {bar}  {pct:.1f}%")
        print()

    # ── Persistence ───────────────────────────────────────────────────────────
    def save(self, path: str = MODEL_PATH):
        joblib.dump({
            "booster_rank":        self.booster_rank,
            "booster_reg":         self.booster_reg,
            "is_trained":          self.is_trained,
            "races_trained":       self.races_trained,
            "history_ndcg":        self.history_ndcg,
            "feature_importance_": self.feature_importance_,
        }, path)
        print(f"  💾  XGB Ensemble saved → {path}")

    # ── Reports ───────────────────────────────────────────────────────────────
    def print_performance(self):
        if not self.history_ndcg:
            print("  ℹ️   No training history yet.")
            return

        arr = np.array(self.history_ndcg)
        print(f"\n{'─'*55}")
        print(f"  🌳  XGBoost Ensemble — Performance Summary")
        print(f"{'─'*55}")
        print(f"  Races trained     : {self.races_trained}")
        print(f"  Latest NDCG@10    : {arr[-1]:.4f}  (1.000 = perfect order)")
        print(f"  Best   NDCG@10    : {arr.max():.4f}")
        print(f"  Average NDCG@10   : {arr.mean():.4f}")

        if len(arr) >= 3:
            mid         = len(arr) // 2
            first_half  = arr[:mid].mean()
            second_half = arr[mid:].mean()
            delta       = second_half - first_half
            direction   = (f"improving by {delta:.4f}"
                           if delta > 0 else f"stable ({delta:+.4f})")
            print(f"  Trend             : {direction}")

        # NDCG sparkline
        print(f"  NDCG history      : ", end="")
        bar = "▁▂▃▄▅▆▇█"
        for v in arr[-10:]:
            idx = min(int(v * 8), 7)
            print(bar[idx], end="")
        print()
