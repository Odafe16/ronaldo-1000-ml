# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 08:44:19 2026

@author: JONATHAN
"""

import pandas as pd


BIRTH_DATE = pd.Timestamp("1985-02-05")

COMPETITION_METADATA = {
    "Pro League": ("domestic_league", 0.78),
    "King's Cup": ("domestic_or_other_cup", 0.72),
    "Saudi Super Cup": ("domestic_or_other_cup", 0.82),
    "AFC Champions League Elite": ("continental_club", 0.84),
    "AFC Champions League Two": ("continental_club", 0.84),
    "AFC Champions League": ("continental_club", 0.84),
    "World Cup": ("international", 1.00),
    "Euro Championship": ("international", 0.95),
    "UEFA Nations League": ("international", 0.82),
    "Euros Qualifier": ("international", 0.76),
    "World Cup - Qualification Europe": ("international", 0.76),
    "International Friendly": ("international", 0.35),
}


def calculate_season_progress(date, season):
    start_year = int(season.split("/")[0])

    start = pd.Timestamp(
        year=start_year, month=8, day=1
    )

    end = pd.Timestamp(
        year=start_year + 1, month=7, day=31
    )

    progress = (date - start).days / (end - start).days

    return round(min(max(progress, 0.0), 1.0), 4)


def build_static_features(
    fixture,
    static_cache,
    season="2026/27",
):
    date = pd.Timestamp(fixture["date"])
    team = fixture["team"]
    opponent = fixture["opponent"]
    competition = fixture["competition"]

    # Recover frozen historical features.
    candidates = [
        features
        for features in static_cache.values()
        if features["team"] == team
        and features["opponent"] == opponent
        and features["season"] == season
    ]

    if not candidates:
        raise ValueError(
            f"No cached historical features for "
            f"{team} vs {opponent} in {season}"
        )

    # Copy to avoid modifying the original cache.
    features = candidates[0].copy()

    # Recover original competition metadata.
    if competition not in COMPETITION_METADATA:
        raise ValueError(
            f"Unknown competition: {competition}"
        )

    competition_type, importance = (
        COMPETITION_METADATA[competition]
    )

    if fixture["competition_type"] != competition_type:
        raise ValueError(
            f"Competition type mismatch: {competition}"
        )

    progress = calculate_season_progress(date, season)

    # Refresh fixture-dependent features.
    features.update({
        "season": season,
        "team": team,
        "opponent": opponent,
        "competition": competition,
        "competition_type": competition_type,
        "venue": fixture["venue"],
        "is_national_team": int(team == "Portugal"),
        "competition_importance": importance,
        "age_years": round(
            (date - BIRTH_DATE).days / 365.2425,
            4,
        ),
        "month": int(date.month),
        "day_of_week": date.day_name(),
        "season_progress_pct": progress,
        "is_season_opening_phase": int(progress <= 0.20),
        "is_season_run_in": int(progress >= 0.80),
        "is_dec_jan_congestion": int(date.month in [12, 1]),
    })

    return features