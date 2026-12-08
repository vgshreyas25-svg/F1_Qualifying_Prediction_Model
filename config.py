# config.py — Central configuration for F1 Betting Tool
import os

CACHE_PATH = "./f1_cache"
YEAR = 2026  # Change to current season year

# ─── OpenF1 API (optional key for live/authenticated access; historical is free) ─
OPENF1_BASE_URL = "https://api.openf1.org/v1"
OPENF1_API_KEY  = os.getenv("OPENF1_API_KEY", "")  # Paste key here or set OPENF1_API_KEY in .env

# ─── Sector type weights for scoring ───────────────────────────────────────────
SECTOR_WEIGHTS = {
    "fast":   1.5,   # Aero/engine dominant — biggest car differentiator
    "medium": 1.0,   # Balanced contribution
    "slow":   0.75,  # Driver-dependent, smaller car gap
}

# ─── Sector speed thresholds (km/h average speed) ──────────────────────────────
SECTOR_SPEED_THRESHOLDS = {
    "fast":   220,   # avg speed > 220 kph → Fast sector
    "medium": 170,   # avg speed 170–220   → Medium sector
    # below 170 → Slow sector
}

# ─── Manual sector classification per track ────────────────────────────────────
# Format: "Location keyword": (S1_type, S2_type, S3_type)
TRACK_SECTOR_MAP = {
    "Bahrain":      ("medium", "slow",   "medium"),
    "Sakhir":       ("medium", "slow",   "medium"),
    "Jeddah":       ("fast",   "medium", "fast"),
    "Melbourne":    ("medium", "medium", "slow"),
    "Suzuka":       ("fast",   "medium", "fast"),
    "Shanghai":     ("medium", "fast",   "medium"),
    "Miami":        ("medium", "fast",   "medium"),
    "Imola":        ("slow",   "fast",   "medium"),
    "Monaco":       ("slow",   "slow",   "slow"),
    "Monte Carlo":  ("slow",   "slow",   "slow"),
    "Montreal":     ("medium", "fast",   "slow"),
    "Barcelona":    ("fast",   "medium", "medium"),
    "Madrid":       ("medium", "fast",   "medium"),
    "Spielberg":    ("fast",   "medium", "fast"),
    "Silverstone":  ("fast",   "medium", "medium"),
    "Le Castellet": ("fast",   "fast",   "medium"),
    "Budapest":     ("slow",   "medium", "slow"),
    "Spa":          ("fast",   "fast",   "medium"),
    "Zandvoort":    ("medium", "fast",   "medium"),
    "Monza":        ("fast",   "fast",   "fast"),
    "Baku":         ("fast",   "slow",   "medium"),
    "Singapore":    ("slow",   "slow",   "slow"),
    "Marina Bay":   ("slow",   "slow",   "slow"),
    "Kuala Lumpur": ("medium", "fast",   "medium"),
    "Austin":       ("medium", "fast",   "medium"),
    "Mexico":       ("fast",   "medium", "slow"),
    "Sao Paulo":    ("medium", "medium", "slow"),
    "Las Vegas":    ("fast",   "fast",   "medium"),
    "Lusail":       ("fast",   "fast",   "medium"),
    "Abu Dhabi":    ("medium", "fast",   "medium"),
    "Yas Island":   ("medium", "fast",   "medium"),
    "Yas Marina":   ("medium", "fast",   "medium"),
}

# ─── Upset detection ───────────────────────────────────────────────────────────
UPSET_THRESHOLD = 3          # Position delta that counts as an upset

# ─── Prediction engine ────────────────────────────────────────────────────────
ROLLING_WINDOW = 5           # Number of past qualifying sessions to use

# ─── FastF1 session name ──────────────────────────────────────────────────────
SESSION_NAME = "Q"           # "Q" = Qualifying, could also use "SQ" for Sprint Qualifying
