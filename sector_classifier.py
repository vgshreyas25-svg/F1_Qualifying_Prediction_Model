# sector_classifier.py — Classify sectors as Fast / Medium / Slow

import unicodedata
from config import TRACK_SECTOR_MAP, SECTOR_WEIGHTS


def normalize_location(location: str) -> str:
    """Strip Unicode accents and lowercase for consistent track matching."""
    if not location:
        return ""
    nfkd = unicodedata.normalize("NFKD", str(location))
    return "".join(c for c in nfkd if not unicodedata.combining(c)).lower()


def classify_sectors_for_track(location):
    """
    Look up the manual sector classification for a given track location.

    Performs a case-insensitive, accent-normalized substring match against TRACK_SECTOR_MAP keys.
    Returns (S1_type, S2_type, S3_type) or None if not found.

    Example:
        classify_sectors_for_track("Monza") → ("fast", "fast", "fast")
        classify_sectors_for_track("Monaco") → ("slow", "slow", "slow")
    """
    loc_norm = normalize_location(location)
    if not loc_norm:
        return None

    for track_name, types in TRACK_SECTOR_MAP.items():
        if normalize_location(track_name) in loc_norm:
            return types

    return None  # Will trigger auto-classification fallback


def auto_classify_sector(sector_time, lap_time):
    """
    Automatically classify a sector based on its proportion of the total lap time.

    Logic:
      - A sector that takes < 28% of the lap is short/fast (high-speed flowing)
      - A sector that takes 28–38% is medium (mixed corners + straights)
      - A sector that takes > 38% is slow (tight corners, chicanes, hairpins)

    Args:
        sector_time : float — sector time in seconds
        lap_time    : float — full lap time in seconds

    Returns:
        str — "fast", "medium", or "slow"
    """
    if lap_time <= 0 or sector_time <= 0:
        return "medium"  # safe default

    ratio = sector_time / lap_time

    if ratio < 0.28:
        return "fast"
    elif ratio < 0.38:
        return "medium"
    else:
        return "slow"


def get_sector_types(location, lap_row):
    """
    Get the (S1_type, S2_type, S3_type) tuple for a given lap.

    Priority:
        1. Manual track map (most accurate — expert-encoded)
        2. Auto-classification based on sector time proportions

    Args:
        location : str — track location name (e.g. "Monza", "Monaco")
        lap_row  : pandas Series or dict with 'LapTime', 'Sector1Time', etc.

    Returns:
        tuple of 3 strings, each "fast", "medium", or "slow"
    """
    # Try manual classification first
    manual = classify_sectors_for_track(location)
    if manual:
        return manual

    # Fallback: auto-classify from timing ratios
    lap_time = lap_row['LapTime']
    s1 = auto_classify_sector(lap_row['Sector1Time'], lap_time)
    s2 = auto_classify_sector(lap_row['Sector2Time'], lap_time)
    s3 = auto_classify_sector(lap_row['Sector3Time'], lap_time)

    return (s1, s2, s3)


def get_sector_weights(sector_types):
    """
    Return the numerical weights for a given (S1_type, S2_type, S3_type) tuple.

    Uses SECTOR_WEIGHTS from config:
        fast   → 1.5  (separates car performance most)
        medium → 1.0  (balanced contribution)
        slow   → 0.75 (driver-dominated, less car gap)

    Returns:
        tuple of 3 floats — (w1, w2, w3)
    """
    return tuple(SECTOR_WEIGHTS[t] for t in sector_types)


def describe_track_profile(location):
    """
    Human-readable description of a track's sector profile.
    Useful for reports and debugging.

    Example output:
        "Monza — S1: FAST (1.5×) | S2: FAST (1.5×) | S3: FAST (1.5×)"
    """
    types = classify_sectors_for_track(location)
    if not types:
        types = ("medium", "medium", "medium")  # unknown track default
        note = " [auto-estimated]"
    else:
        note = ""

    weights = get_sector_weights(types)
    parts = [
        f"S{i+1}: {t.upper()} ({w}×)"
        for i, (t, w) in enumerate(zip(types, weights))
    ]
    return f"{location}{note} — " + " | ".join(parts)
