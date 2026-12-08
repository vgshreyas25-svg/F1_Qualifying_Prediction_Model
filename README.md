# Formula 1 Qualifying & Race Outcome Predictor

A machine learning pipeline that predicts Formula 1 qualifying and race outcomes using multi-season telemetry, sector splits, driver/team form, and track characteristics, benchmarking model probabilities against betting-market baselines.

---

## Project Structure

```text
f1_betting_tool/
├── main_xgb.py             # Main entry point to run the training, backtesting, and prediction pipeline
├── config.py               # Configuration parameters, track metadata, and model hyperparameters
├── data_loader.py          # Data ingestion and caching pipeline using FastF1 / historical F1 APIs
├── feature_engineer.py     # Feature extraction (sector deltas, track evolution, rolling team/driver form)
├── lap_scorer.py           # Lap normalization and single-lap pace scoring logic
├── sector_classifier.py    # Circuit archetype classification (high-downforce vs. high-speed tracks)
├── ml_model_xgb.py         # XGBoost ranking/classification model training and walk-forward validation
├── prediction_engine.py    # Inference engine generating grid predictions and win/podium probabilities
├── upset_detector.py       # Identifies high-variance drivers/sessions and statistical anomalies
├── betting_output.py       # Converts model predictions into implied probabilities and compares against odds
└── reports/                # Generated backtest results and evaluation outputs (2023–2026)
```

---

## Key Features

* **Granular Telemetry Processing (`data_loader.py`, `lap_scorer.py`):** Extracts session lap times, sector splits, tire compound data, and weather traces while filtering out high-fuel practice noise.
* **Circuit-Aware Feature Engineering (`feature_engineer.py`, `sector_classifier.py`):** Normalizes lap times against track evolution and groups circuits by aerodynamic demand to capture track-specific car performance.
* **Walk-Forward Validation (`ml_model_xgb.py`):** Prevents data leakage and accounts for intra-season car upgrades by sequentially training on past races to predict upcoming events.
* **Market Calibration & Value Detection (`betting_output.py`, `upset_detector.py`):** Evaluates predicted probability distributions against vig-adjusted betting odds to identify mispriced edges and upset candidates.

---

## Getting Started

### Prerequisites
* Python 3.10+
* Recommended libraries: `fastf1`, `xgboost`, `pandas`, `numpy`, `scikit-learn`

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/f1_betting_tool.git
   cd f1_betting_tool
   ```

2. **Install dependencies:**
   ```bash
   pip install fastf1 xgboost pandas numpy scikit-learn
   ```

3. **Run the pipeline:**
   ```bash
   python main_xgb.py
   ```
   *(Note: On the first run, `data_loader.py` will create a local `f1_cache/` directory to store downloaded FastF1 telemetry.)*

---

## Disclaimer
This project is built for educational, data science, and sports analytics research purposes only.