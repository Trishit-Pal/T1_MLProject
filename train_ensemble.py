"""Leak-free feature rebuild and F1 ensemble for the concert-ticket model.

Reads train.csv, test.csv, and music_app.json. Does not modify artifacts/.
Writes Submissions/submission_v3_ensemble.csv and caches intermediate files in cache/.
"""

import argparse
import hashlib
import json
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
CACHE = ROOT / "cache"
SUBMISSIONS = ROOT / "Submissions"
FEATURE_VERSION = "enriched-v1"

SNAP = pd.Timestamp("2026-10-01", tz="UTC")
SALE_OPEN = pd.Timestamp("2026-09-28", tz="UTC")
N_FOLDS = 5
MAX_TREES = 1000
ES_ROUNDS = 80
RANDOM_STATE = 0

CAT_COLS = [
    "concert_id",
    "home_city",
    "stated_favourite_genre",
    "education",
    "app_status",
]
ID_COLS = ["row_id", "user_id"]
REQUIRED_NUM = [
    "age",
    "spending_capacity_band",
    "past_purchase_count",
    "discount_pct",
    "ticket_price",
    "net_price",
    "typical_ticket_spend",
    "price_vs_typical",
    "price_diff",
    "price_tier_ratio",
    "net_price_vs_band",
    "spend_missing",
    "days_to_concert",
    "usual_booking_lead_days",
    "lead_gap",
    "dist_km",
    "same_city",
    "has_travel",
    "travel_match",
    "arrival_gap_days",
    "abs_arrival_gap_days",
    "travel_match_on_time",
    "travel_match_wrong_date",
    "wishlisted",
    "event_page_visits_7d",
    "visits_missing",
    "listening_observed",
    "genre_match_yes",
    "genre_match_unknown",
    "art_plays",
    "art_plays_3d",
    "art_plays_7d",
    "art_plays_14d",
    "art_plays_30d",
    "art_play_share",
    "art_play_share_7d",
    "art_play_share_30d",
    "art_ms_total",
    "art_ms_share",
    "art_saved",
    "art_save_rate",
    "art_search",
    "art_search_share",
    "art_completion_mean",
    "art_full_listen_rate",
    "art_skip_rate",
    "art_recency_days",
    "art_exp_decay_7d",
    "art_exp_decay_30d",
    "art_momentum_7d_30d",
    "art_n_sessions",
    "art_active_days",
    "art_unique_tracks",
    "art_span_days",
    "user_total_plays",
    "user_n_sessions",
    "user_active_days",
    "user_recency_days",
    "user_unique_artists",
    "user_unique_genres",
    "user_search_share",
    "user_save_rate",
    "user_ms_total",
    "user_plays_3d",
    "user_plays_7d",
    "user_plays_14d",
    "user_plays_30d",
    "genre_share",
]
USER_LISTEN_COLS = [
    "user_total_plays",
    "user_n_sessions",
    "user_active_days",
    "user_recency_days",
    "user_unique_artists",
    "user_unique_genres",
    "user_search_share",
    "user_save_rate",
    "user_ms_total",
    "user_plays_3d",
    "user_plays_7d",
    "user_plays_14d",
    "user_plays_30d",
]
ART_ZERO_COLS = [
    "art_plays",
    "art_plays_3d",
    "art_plays_7d",
    "art_plays_14d",
    "art_plays_30d",
    "art_ms_total",
    "art_saved",
    "art_search",
    "art_exp_decay_7d",
    "art_exp_decay_30d",
    "art_n_sessions",
    "art_active_days",
    "art_unique_tracks",
    "art_span_days",
    "art_completion_mean",
    "art_full_listen_rate",
    "art_skip_rate",
]
USER_ZERO_COLS = [
    "user_total_plays",
    "user_n_sessions",
    "user_active_days",
    "user_unique_artists",
    "user_unique_genres",
    "user_ms_total",
    "user_plays_3d",
    "user_plays_7d",
    "user_plays_14d",
    "user_plays_30d",
    "user_search_share",
    "user_save_rate",
]
WITHIN = [
    ("art_plays", True),
    ("art_plays_7d", True),
    ("art_play_share", True),
    ("genre_share", True),
    ("event_page_visits_7d", True),
    ("wishlisted", True),
    ("net_price", False),
    ("dist_km", False),
    ("travel_match", True),
]
SHARE_CLIP_COLS = [
    "art_play_share",
    "art_play_share_7d",
    "art_play_share_30d",
    "art_ms_share",
    "art_save_rate",
    "art_search_share",
    "art_momentum_7d_30d",
    "genre_share",
    "user_search_share",
    "user_save_rate",
]
LGBM_GRID = [
    {
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 40,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
    },
    {
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 60,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
    },
    {
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 80,
        "subsample": 0.9,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
    },
]
XGB_GRID = [
    {
        "learning_rate": 0.05,
        "max_depth": 4,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
    },
    {
        "learning_rate": 0.05,
        "max_depth": 6,
        "min_child_weight": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_alpha": 0.1,
        "reg_lambda": 1.5,
    },
    {
        "learning_rate": 0.03,
        "max_depth": 4,
        "min_child_weight": 10,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_alpha": 0.5,
        "reg_lambda": 5.0,
    },
]
HGB_GRID = [
    {
        "learning_rate": 0.06,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 30,
        "l2_regularization": 0.0,
    },
    {
        "learning_rate": 0.05,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 50,
        "l2_regularization": 1.0,
    },
    {
        "learning_rate": 0.08,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 80,
        "l2_regularization": 0.1,
    },
]
CAT_GRID = [
    {
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 3.0,
        "max_ctr_complexity": 1,
        "rsm": 0.8,
    },
    {
        "learning_rate": 0.05,
        "depth": 8,
        "l2_leaf_reg": 8.0,
        "max_ctr_complexity": 2,
        "rsm": 0.7,
    },
]
LR_C_VALUES = [0.05, 0.5, 5.0]
GATE_PARAMS = {
    "learning_rate": 0.06,
    "max_leaf_nodes": 63,
    "min_samples_leaf": 20,
    "l2_regularization": 0.0,
    "max_iter": 250,
    "random_state": RANDOM_STATE,
}


def log(message):
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "run.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def clean_id(series):
    text = series.astype("string").str.strip()
    return text.mask(text.isna() | text.isin(["", "<NA>", "nan", "None", "NaN"]))


def safe_div(num, den):
    num_v = np.asarray(num, dtype=float)
    den_v = np.asarray(den, dtype=float)
    if num_v.shape != den_v.shape:
        raise ValueError(f"safe_div shape mismatch {num_v.shape} vs {den_v.shape}")
    out = np.full(num_v.shape, np.nan, dtype=float)
    finite = np.isfinite(num_v) & np.isfinite(den_v)
    ok = finite & (den_v > 0)
    zero = finite & (den_v == 0)
    out[ok] = num_v[ok] / den_v[ok]
    out[zero] = 0.0
    return out


def parse_arrival(series):
    """Train stores arrivals as DD-MM-YYYY. Test stores them as YYYY-MM-DD."""
    text = series.astype("string").str.strip()
    iso = text.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)
    day_month = text.str.match(r"^\d{2}-\d{2}-\d{4}$", na=False)
    unexpected = text.notna() & ~iso & ~day_month
    if unexpected.any():
        samples = text.loc[unexpected].unique()[:8].tolist()
        raise RuntimeError(f"unexpected travel_search_arrival format: {samples}")
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if iso.any():
        parsed.loc[iso] = pd.to_datetime(text.loc[iso], format="%Y-%m-%d")
    if day_month.any():
        parsed.loc[day_month] = pd.to_datetime(text.loc[day_month], format="%d-%m-%Y")
    return parsed.dt.tz_localize("UTC")


def haversine_km(lat1, lon1, lat2, lon2):
    earth_radius_km = 6371.0
    phi1 = np.radians(np.asarray(lat1, dtype=float))
    phi2 = np.radians(np.asarray(lat2, dtype=float))
    dphi = np.radians(np.asarray(lat2, dtype=float) - np.asarray(lat1, dtype=float))
    dlambda = np.radians(np.asarray(lon2, dtype=float) - np.asarray(lon1, dtype=float))
    h = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * earth_radius_km * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def sanitize(columns):
    cleaned = []
    for name in columns:
        text = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(name))
        cleaned.append(text)
    if len(cleaned) != len(set(cleaned)):
        raise RuntimeError(f"sanitized column names collide: {cleaned}")
    return cleaned


def load_listening(path):
    log("loading music_app.json")
    with path.open(encoding="utf-8") as handle:
        music = json.load(handle)
    accounts_raw = music["accounts"]
    log(
        f"history_ends_before={music.get('history_ends_before')} "
        f"accounts={len(accounts_raw)}"
    )

    acc_id, acc_status, acc_sessions = [], [], []
    user, artist, genre, played, played_ms, track_ms = [], [], [], [], [], []
    source, saved, session_id, track_id = [], [], [], []
    for account in accounts_raw:
        aid = account["music_app_user_id"]
        sessions = account.get("sessions") or []
        acc_id.append(aid)
        acc_status.append(account.get("activity_status"))
        acc_sessions.append(len(sessions))
        for sess in sessions:
            sid = sess.get("session_id")
            for track in sess.get("tracks") or []:
                user.append(aid)
                artist.append(track["artist_id"])
                genre.append(track["genre"])
                played.append(track["played_at"])
                played_ms.append(track["played_ms"])
                track_ms.append(track["track_ms"])
                source.append(track["source"])
                saved.append(bool(track["saved"]))
                session_id.append(sid)
                track_id.append(track["track_id"])
    del music

    events = pd.DataFrame(
        {
            "music_app_user_id": user,
            "artist_id": artist,
            "genre": genre,
            "played_at": played,
            "played_ms": played_ms,
            "track_ms": track_ms,
            "source": source,
            "saved": saved,
            "session_id": session_id,
            "track_id": track_id,
        }
    )
    events["played_at"] = pd.to_datetime(events["played_at"], utc=True)
    events["music_app_user_id"] = clean_id(events["music_app_user_id"])
    events["artist_id"] = clean_id(events["artist_id"])
    future = events["played_at"] >= SNAP
    log(
        f"plays={len(events)} newest={events['played_at'].max()} "
        f"oldest={events['played_at'].min()} dropped_future={int(future.sum())}"
    )
    events = events.loc[~future].copy()
    if events["played_at"].max() >= SNAP:
        raise RuntimeError("listening history reaches the prediction snapshot")

    never_recency = (SNAP - events["played_at"].min()).total_seconds() / 86400.0 + 1.0
    days_ago = (SNAP - events["played_at"]).dt.total_seconds().to_numpy() / 86400.0
    track_length = events["track_ms"].to_numpy(dtype=float)
    heard = events["played_ms"].to_numpy(dtype=float)
    completion = np.divide(
        heard,
        track_length,
        out=np.full(len(events), np.nan),
        where=track_length > 0,
    )
    events["completion"] = completion
    events["is_full"] = np.where(np.isnan(completion), np.nan, completion >= 0.8)
    events["is_skip"] = np.where(np.isnan(completion), np.nan, completion < 0.3)
    events["is_search"] = (events["source"] == "search").astype(np.int8)
    events["is_saved"] = events["saved"].astype(bool).astype(np.int8)
    events["is_3d"] = (events["played_at"] >= SALE_OPEN).astype(np.int8)
    events["is_7d"] = (events["played_at"] >= SNAP - pd.Timedelta(days=7)).astype(np.int8)
    events["is_14d"] = (events["played_at"] >= SNAP - pd.Timedelta(days=14)).astype(np.int8)
    events["is_30d"] = (events["played_at"] >= SNAP - pd.Timedelta(days=30)).astype(np.int8)
    events["decay7"] = np.exp(-days_ago / 7.0)
    events["decay30"] = np.exp(-days_ago / 30.0)
    events["play_day"] = events["played_at"].dt.floor("D")

    artist = events.groupby(["music_app_user_id", "artist_id"], as_index=False).agg(
        art_plays=("track_id", "size"),
        art_plays_3d=("is_3d", "sum"),
        art_plays_7d=("is_7d", "sum"),
        art_plays_14d=("is_14d", "sum"),
        art_plays_30d=("is_30d", "sum"),
        art_ms_total=("played_ms", "sum"),
        art_saved=("is_saved", "sum"),
        art_search=("is_search", "sum"),
        art_completion_mean=("completion", "mean"),
        art_full_listen_rate=("is_full", "mean"),
        art_skip_rate=("is_skip", "mean"),
        art_exp_decay_7d=("decay7", "sum"),
        art_exp_decay_30d=("decay30", "sum"),
        art_n_sessions=("session_id", "nunique"),
        art_active_days=("play_day", "nunique"),
        art_unique_tracks=("track_id", "nunique"),
        first_played=("played_at", "min"),
        last_played=("played_at", "max"),
    )
    artist["art_span_days"] = (
        artist["last_played"] - artist["first_played"]
    ).dt.total_seconds() / 86400.0
    artist["art_recency_days"] = (SNAP - artist["last_played"]).dt.total_seconds() / 86400.0
    artist = artist.drop(columns=["first_played", "last_played"])

    user = events.groupby("music_app_user_id", as_index=False).agg(
        user_total_plays=("track_id", "size"),
        user_search_plays=("is_search", "sum"),
        user_saved_plays=("is_saved", "sum"),
        user_ms_total=("played_ms", "sum"),
        user_active_days=("play_day", "nunique"),
        user_unique_artists=("artist_id", "nunique"),
        user_unique_genres=("genre", "nunique"),
        user_plays_3d=("is_3d", "sum"),
        user_plays_7d=("is_7d", "sum"),
        user_plays_14d=("is_14d", "sum"),
        user_plays_30d=("is_30d", "sum"),
        user_last_played=("played_at", "max"),
    )
    user["user_search_share"] = safe_div(user["user_search_plays"], user["user_total_plays"])
    user["user_save_rate"] = safe_div(user["user_saved_plays"], user["user_total_plays"])
    user["user_recency_days"] = (SNAP - user["user_last_played"]).dt.total_seconds() / 86400.0
    user = user.drop(columns=["user_search_plays", "user_saved_plays", "user_last_played"])

    genre_plays = (
        events.groupby(["music_app_user_id", "genre"], as_index=False)
        .size()
        .rename(columns={"size": "genre_plays"})
    )
    genre_plays["genre"] = genre_plays["genre"].astype("string").str.strip()

    accounts = pd.DataFrame(
        {
            "music_app_user_id": acc_id,
            "activity_status": acc_status,
            "user_n_sessions": acc_sessions,
        }
    )
    accounts["music_app_user_id"] = clean_id(accounts["music_app_user_id"])
    if accounts["music_app_user_id"].duplicated().any():
        raise RuntimeError("duplicate music_app_user_id in listening accounts")

    pivot = artist.pivot(index="music_app_user_id", columns="artist_id", values="art_plays")
    totals = user.set_index("music_app_user_id")["user_total_plays"]
    share = pivot.div(totals, axis=0).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0.0, 1.0)
    share.columns = [f"user_share_{column}" for column in share.columns]
    share = share.reset_index()
    log(
        f"listening users={user['music_app_user_id'].nunique()} "
        f"artists_in_share={share.shape[1] - 1} never_recency_days={never_recency:.2f}"
    )
    del events
    return {
        "accounts": accounts,
        "artist": artist,
        "user": user,
        "genre_plays": genre_plays,
        "share": share,
        "never_recency": float(never_recency),
    }


def base_ticket_prices(train):
    prices = {}
    for concert_id, group in train.groupby("concert_id"):
        unique = np.sort(group["ticket_price"].astype(float).unique())
        prices[concert_id] = float(unique[len(unique) // 2])
    return prices


def add_genre_share(work, genre_plays):
    rows = work[["row_id", "music_app_user_id", "genres"]].copy()
    rows["genre"] = rows["genres"].astype("string").str.split("|")
    rows = rows.explode("genre")
    rows["genre"] = rows["genre"].astype("string").str.strip()
    rows = rows.drop_duplicates(["row_id", "genre"])
    rows = rows.merge(genre_plays, on=["music_app_user_id", "genre"], how="left")
    rows["genre_plays"] = rows["genre_plays"].fillna(0.0)
    genre_total = rows.groupby("row_id")["genre_plays"].sum()
    user_plays = work.set_index("row_id")["user_total_plays"]
    share = work["row_id"].map(genre_total / user_plays.replace(0, np.nan)).astype(float)
    active = work["listening_observed"].eq(1)
    share.loc[active & share.isna()] = 0.0
    share.loc[~active] = np.nan
    return share.to_numpy()


def add_within_user(work):
    for column, higher_is_better in WITHIN:
        grouped = work.groupby("user_id", sort=False)[column]
        total = grouped.sum(min_count=1)
        mean = grouped.mean()
        maximum = grouped.max()
        work[f"{column}_user_sum"] = work["user_id"].map(total)
        work[f"{column}_user_share"] = safe_div(work[column], work[f"{column}_user_sum"])
        work[f"{column}_rank"] = grouped.rank(
            ascending=not higher_is_better,
            method="average",
        )
        work[f"{column}_minus_mean"] = work[column] - work["user_id"].map(mean)
        work[f"{column}_minus_max"] = work[column] - work["user_id"].map(maximum)


def assemble(raw, lookups, price_base):
    work = raw.copy().reset_index(drop=True)
    work["music_app_user_id"] = clean_id(work["music_app_user_id"])
    work["artist_id"] = clean_id(work["artist_id"])
    if work["artist_id"].isna().any():
        raise RuntimeError("concert row is missing artist_id")

    before = len(work)
    work = work.merge(lookups["accounts"], on="music_app_user_id", how="left", validate="m:1")
    work = work.merge(lookups["user"], on="music_app_user_id", how="left", validate="m:1")
    work = work.merge(
        lookups["artist"],
        on=["music_app_user_id", "artist_id"],
        how="left",
        validate="m:1",
    )
    if len(work) != before:
        raise RuntimeError("listening merge changed the row count")

    work["app_status"] = work["activity_status"].fillna("unlinked").astype("string")
    has_plays = work["user_total_plays"].fillna(0).gt(0)
    mismatched = has_plays & work["app_status"].ne("active")
    if mismatched.any():
        log(f"non-active accounts with plays={int(mismatched.sum())}; treating them as active")
        work.loc[has_plays, "app_status"] = "active"
    work["listening_observed"] = work["app_status"].eq("active").astype(np.int8)
    active = work["listening_observed"].eq(1)

    for column in ART_ZERO_COLS:
        work.loc[active & work[column].isna(), column] = 0.0
    work.loc[active & work["art_recency_days"].isna(), "art_recency_days"] = lookups["never_recency"]
    for column in USER_ZERO_COLS:
        work.loc[active & work[column].isna(), column] = 0.0
    work.loc[active & work["user_recency_days"].isna(), "user_recency_days"] = lookups["never_recency"]

    work["art_play_share"] = safe_div(work["art_plays"], work["user_total_plays"])
    work["art_play_share_7d"] = safe_div(work["art_plays_7d"], work["user_plays_7d"])
    work["art_play_share_30d"] = safe_div(work["art_plays_30d"], work["user_plays_30d"])
    work["art_ms_share"] = safe_div(work["art_ms_total"], work["user_ms_total"])
    work["art_save_rate"] = safe_div(work["art_saved"], work["art_plays"])
    work["art_search_share"] = safe_div(work["art_search"], work["art_plays"])
    work["art_momentum_7d_30d"] = safe_div(work["art_plays_7d"], work["art_plays_30d"])
    work["genre_share"] = add_genre_share(work, lookups["genre_plays"])

    work = work.merge(lookups["share"], on="music_app_user_id", how="left", validate="m:1")
    if len(work) != before:
        raise RuntimeError("artist-share merge changed the row count")

    inactive = ~active
    blank_cols = [
        column
        for column in work.columns
        if column.startswith("art_") or column.startswith("user_share_") or column in USER_LISTEN_COLS
        or column == "genre_share"
    ]
    work.loc[inactive, blank_cols] = np.nan

    work["net_price"] = (
        work["ticket_price"] * (1.0 - work["discount_pct"] / 100.0) + work["booking_fee"]
    )
    work["spend_missing"] = work["typical_ticket_spend"].isna().astype(np.int8)
    work["price_vs_typical"] = safe_div(work["net_price"], work["typical_ticket_spend"])
    work["price_diff"] = work["net_price"] - work["typical_ticket_spend"]
    work["price_tier_ratio"] = work["ticket_price"] / work["concert_id"].map(price_base)
    work["net_price_vs_band"] = safe_div(work["net_price"], work["spending_capacity_band"])

    prediction_at = pd.to_datetime(work["prediction_at"], utc=True)
    concert_at = pd.to_datetime(work["concert_at"], utc=True)
    work["days_to_concert"] = (concert_at - prediction_at).dt.total_seconds() / 86400.0
    work["lead_gap"] = work["days_to_concert"] - work["usual_booking_lead_days"]
    work["dist_km"] = haversine_km(
        work["home_lat"], work["home_lon"], work["venue_lat"], work["venue_lon"]
    )
    work["same_city"] = work["home_city"].eq(work["venue_city"]).astype(np.int8)

    travel_city = clean_id(work["travel_search_city"])
    work["has_travel"] = travel_city.notna().astype(np.int8)
    work["travel_match"] = (travel_city.notna() & travel_city.eq(work["venue_city"])).astype(np.int8)
    arrival = parse_arrival(work["travel_search_arrival"])
    gap = (arrival - concert_at).dt.total_seconds() / 86400.0
    work["arrival_gap_days"] = gap
    work["abs_arrival_gap_days"] = gap.abs()
    on_time = work["travel_match"].eq(1) & gap.gt(-5) & gap.le(0)
    wrong_date = work["travel_match"].eq(1) & gap.notna() & ~on_time
    work["travel_match_on_time"] = on_time.astype(np.int8)
    work["travel_match_wrong_date"] = wrong_date.astype(np.int8)

    work["visits_missing"] = work["event_page_visits_7d"].isna().astype(np.int8)
    work["event_page_visits_7d"] = work["event_page_visits_7d"].fillna(0.0)
    work["wishlisted"] = work["wishlisted"].fillna(0).astype(np.int8)

    stated = work["stated_favourite_genre"].astype("string").str.strip()
    unknown_genre = stated.isna() | stated.isin(["", "nan", "None", "<NA>", "NaN"])
    work["genre_match_unknown"] = unknown_genre.astype(np.int8)
    genre_lists = work["genres"].astype("string").str.split("|")
    matches = []
    for value, genres, is_unknown in zip(stated.tolist(), genre_lists.tolist(), unknown_genre.tolist()):
        if is_unknown or not isinstance(genres, list):
            matches.append(0)
        else:
            cleaned = [part.strip() for part in genres]
            matches.append(int(value in cleaned))
    work["genre_match_yes"] = matches
    work["stated_favourite_genre"] = stated.mask(unknown_genre, "unknown").astype(str)
    work["education"] = work["education"].astype("string").fillna("unknown").astype(str)
    work["home_city"] = work["home_city"].astype("string").fillna("unknown").astype(str)
    work["concert_id"] = work["concert_id"].astype(str)
    work["app_status"] = work["app_status"].astype(str)

    for column in SHARE_CLIP_COLS:
        values = work[column].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if len(finite) and float(finite.max()) > 1.01:
            raise RuntimeError(f"{column} exceeds 1: max={float(finite.max())}")
        work[column] = np.clip(values, 0.0, 1.0)

    add_within_user(work)

    share_cols = sorted(column for column in work.columns if column.startswith("user_share_"))
    within_cols = []
    for column, _higher in WITHIN:
        for suffix in ("_user_sum", "_user_share", "_rank", "_minus_mean", "_minus_max"):
            within_cols.append(column + suffix)
    columns = ID_COLS + REQUIRED_NUM + share_cols + within_cols + CAT_COLS
    if len(columns) != len(set(columns)):
        raise RuntimeError("duplicate feature name in the final table")
    missing = [column for column in columns if column not in work.columns]
    if missing:
        raise RuntimeError(f"missing feature columns: {missing}")
    if "buy" in raw.columns:
        work["buy"] = raw["buy"].to_numpy()
        columns = columns + ["buy"]
    final = work[columns].copy()
    numeric_cols = [column for column in final.columns if column not in ID_COLS + CAT_COLS + ["buy"]]
    final[numeric_cols] = final[numeric_cols].apply(pd.to_numeric, errors="raise").astype(float)
    final[numeric_cols] = final[numeric_cols].replace([np.inf, -np.inf], np.nan)
    return final


def assert_feature_quality(train_feat, test_feat):
    if train_feat.shape[0] != 30000 or test_feat.shape[0] != 20000:
        raise RuntimeError(f"unexpected shapes {train_feat.shape} {test_feat.shape}")
    if train_feat["row_id"].duplicated().any() or test_feat["row_id"].duplicated().any():
        raise RuntimeError("duplicate row_id")
    if set(train_feat["user_id"]).intersection(test_feat["user_id"]):
        raise RuntimeError("train and test share users")
    if not train_feat.groupby("user_id").size().eq(5).all():
        raise RuntimeError("train user does not have 5 concerts")
    if not test_feat.groupby("user_id").size().eq(5).all():
        raise RuntimeError("test user does not have 5 concerts")
    feature_cols = [column for column in train_feat.columns if column != "buy"]
    if feature_cols != list(test_feat.columns):
        raise RuntimeError("train and test feature columns differ")
    if train_feat["dist_km"].isna().any() or train_feat["net_price"].isna().any():
        raise RuntimeError("distance or net price is missing")
    if test_feat["price_tier_ratio"].isna().any() or test_feat["days_to_concert"].isna().any():
        raise RuntimeError("test price tier or concert timing is missing")
    ratios = train_feat["price_tier_ratio"].to_numpy(dtype=float)
    if not np.all(np.min(np.abs(ratios.reshape(-1, 1) - np.array([0.8, 1.0, 1.25])), axis=1) < 1e-6):
        raise RuntimeError(f"unexpected price tiers: {sorted(set(np.round(ratios, 4)))}")
    gap_missing = float(train_feat["arrival_gap_days"].isna().mean())
    if not 0.70 <= gap_missing <= 0.80:
        raise RuntimeError(f"arrival gap missing rate {gap_missing:.3f} is outside 0.70-0.80")
    on_time = train_feat["travel_match_on_time"].eq(1)
    on_time_rate = float(train_feat.loc[on_time, "buy"].mean())
    log(
        f"travel_match_on_time rows={int(on_time.sum())} buy_rate={on_time_rate:.3f} "
        f"arrival_gap_missing={gap_missing:.3f}"
    )
    if on_time.sum() < 100 or on_time_rate < 0.60:
        raise RuntimeError("on-time travel search does not separate buyers")
    active = train_feat["listening_observed"].eq(1)
    for earlier, later in (
        ("art_plays_3d", "art_plays_7d"),
        ("art_plays_7d", "art_plays_14d"),
        ("art_plays_14d", "art_plays_30d"),
        ("art_plays_30d", "art_plays"),
    ):
        ok = train_feat.loc[active, earlier] <= train_feat.loc[active, later] + 1e-6
        if not ok.all():
            raise RuntimeError(f"{earlier} exceeds {later}")
    ranked = train_feat.loc[train_feat["art_plays_rank"].notna(), ["art_plays_rank", "buy"]]
    low = ranked.loc[ranked["art_plays_rank"] <= 1.5, "buy"]
    high = ranked.loc[ranked["art_plays_rank"] >= 4.5, "buy"]
    log(
        f"play rank<=1.5 n={len(low)} buy={low.mean():.3f}; "
        f"rank>=4.5 n={len(high)} buy={high.mean():.3f}"
    )
    if len(low) < 100 or len(high) < 100 or float(low.mean()) < float(high.mean()) + 0.20:
        raise RuntimeError("artist play rank does not separate buyers")
    log(
        f"features train={train_feat.shape} test={test_feat.shape} "
        f"numeric_nulls={int(train_feat.drop(columns=CAT_COLS + ID_COLS).isna().sum().sum())}"
    )


def build_features():
    train = pd.read_csv(ROOT / "train.csv")
    test = pd.read_csv(ROOT / "test.csv")
    if "buy" not in train.columns or "buy" in test.columns:
        raise RuntimeError("unexpected buy column placement")
    lookups = load_listening(ROOT / "music_app.json")
    price_base = base_ticket_prices(train)
    log(f"concert base prices={price_base}")
    train_feat = assemble(train, lookups, price_base)
    test_feat = assemble(test, lookups, price_base)
    del lookups
    assert_feature_quality(train_feat, test_feat)
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "features.pkl").open("wb") as handle:
        pickle.dump({"version": FEATURE_VERSION, "train": train_feat, "test": test_feat}, handle)
    log(f"saved cache/features.pkl ({(CACHE / 'features.pkl').stat().st_size / 1e6:.1f} MB)")
    return train_feat, test_feat


def load_or_build_features(rebuild):
    path = CACHE / "features.pkl"
    if path.exists() and not rebuild:
        with path.open("rb") as handle:
            bundle = pickle.load(handle)
        if bundle.get("version") == FEATURE_VERSION:
            log("reusing cache/features.pkl")
            train_feat = bundle["train"]
            test_feat = bundle["test"]
            assert_feature_quality(train_feat, test_feat)
            return train_feat, test_feat
        log("cached features are a different version; rebuilding")
    return build_features()


def make_folds(y, groups):
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_id = np.full(len(y), -1, dtype=int)
    dummy = np.zeros(len(y))
    for fold, (_, validation) in enumerate(splitter.split(dummy, y, groups)):
        fold_id[validation] = fold
    if (fold_id < 0).any():
        raise RuntimeError("a row was not assigned to a fold")
    per_user = pd.Series(fold_id).groupby(pd.Series(groups)).nunique()
    if not per_user.eq(1).all():
        raise RuntimeError("a user was split across folds")
    for fold in range(N_FOLDS):
        mask = fold_id == fold
        log(
            f"fold {fold}: rows={int(mask.sum())} users={pd.Series(groups[mask]).nunique()} "
            f"buy_rate={y[mask].mean():.4f}"
        )
    return fold_id


def best_threshold(y, probabilities):
    y = np.asarray(y).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)
    if len(y) == 0 or np.unique(y).size < 2:
        return 0.5, 0.0
    best_t = 0.5
    best_f = -1.0
    for threshold in np.linspace(0.05, 0.95, 91):
        score = f1_score(y, probabilities >= threshold, zero_division=0)
        if score > best_f:
            best_f = float(score)
            best_t = float(threshold)
    return best_t, best_f


def nested_f1(y, probabilities, fold_id, concert, mode):
    y = np.asarray(y).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)
    concert = np.asarray(concert)
    prediction = np.zeros(len(y), dtype=int)
    for fold in range(int(fold_id.max()) + 1):
        train_mask = fold_id != fold
        valid_mask = fold_id == fold
        global_t, _ = best_threshold(y[train_mask], probabilities[train_mask])
        if mode == "global":
            prediction[valid_mask] = probabilities[valid_mask] >= global_t
            continue
        per_concert = {}
        for concert_id in pd.unique(concert[train_mask]):
            mask = train_mask & (concert == concert_id)
            per_concert[concert_id], _ = best_threshold(y[mask], probabilities[mask])
        valid_concert = concert[valid_mask]
        valid_p = probabilities[valid_mask]
        piece = valid_p >= global_t
        for concert_id, threshold in per_concert.items():
            selected = valid_concert == concert_id
            piece[selected] = valid_p[selected] >= threshold
        prediction[valid_mask] = piece
    return float(f1_score(y, prediction, zero_division=0)), prediction


def classification_report(name, y, probabilities, prediction):
    matrix = confusion_matrix(y, prediction)
    report = {
        "name": name,
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "accuracy": float(accuracy_score(y, prediction)),
        "positive_rate": float(np.mean(prediction)),
        "confusion_matrix": matrix.tolist(),
    }
    log(
        f"{name}: AUC={report['roc_auc']:.4f} F1={report['f1']:.4f} "
        f"P={report['precision']:.4f} R={report['recall']:.4f} "
        f"Acc={report['accuracy']:.4f} pred_rate={report['positive_rate']:.4f} "
        f"cm={report['confusion_matrix']}"
    )
    return report


def univariate_aucs(frame, y, limit=20):
    scores = []
    y = np.asarray(y).astype(int)
    numeric = frame.drop(columns=[column for column in ID_COLS + CAT_COLS + ["buy"] if column in frame.columns])
    for column in numeric.columns:
        values = numeric[column].to_numpy(dtype=float)
        finite = np.isfinite(values)
        if finite.sum() < 200 or np.nanstd(values) == 0:
            continue
        auc = roc_auc_score(y[finite], values[finite])
        scores.append((max(auc, 1.0 - auc), auc, column))
    scores.sort(reverse=True)
    log("top univariate AUCs on non-null rows (direction-invariant):")
    for strength, raw_auc, column in scores[:limit]:
        log(f"  {column}: {strength:.4f} (raw {raw_auc:.4f})")
    return [{"feature": column, "auc": strength, "raw_auc": raw_auc} for strength, raw_auc, column in scores[:limit]]


def fit_hgb_oof(X, y, fold_id, params):
    matrix = np.asarray(X, dtype=np.float64)
    oof = np.zeros(len(y), dtype=float)
    for fold in range(N_FOLDS):
        train_mask = fold_id != fold
        valid_mask = fold_id == fold
        model = HistGradientBoostingClassifier(**params)
        model.fit(matrix[train_mask], y[train_mask])
        oof[valid_mask] = model.predict_proba(matrix[valid_mask])[:, 1]
        log(
            f"gate HGB fold {fold} AUC="
            f"{roc_auc_score(y[valid_mask], oof[valid_mask]):.4f}"
        )
    return oof


def run_baseline(train_feat, y, fold_id, concert):
    log("benchmarking artifact features against enriched features")
    baseline = pd.read_csv(ART / "train_features.csv").set_index("row_id").loc[train_feat["row_id"]].reset_index()
    if baseline["row_id"].tolist() != train_feat["row_id"].tolist():
        raise RuntimeError("could not align artifact features to the enriched table")
    X_base = baseline.drop(columns=["row_id", "user_id", "buy"]).astype(np.float64)
    num_cols = [column for column in train_feat.columns if column not in ID_COLS + CAT_COLS + ["buy"]]
    X_enriched, _ = one_hot_frames(train_feat, train_feat, num_cols, CAT_COLS)
    base_oof = fit_hgb_oof(X_base, y, fold_id, GATE_PARAMS)
    enriched_oof = fit_hgb_oof(X_enriched, y, fold_id, GATE_PARAMS)
    base_f1, base_pred = nested_f1(y, base_oof, fold_id, concert, "global")
    enriched_f1, enriched_pred = nested_f1(y, enriched_oof, fold_id, concert, "global")
    base_auc = float(roc_auc_score(y, base_oof))
    enriched_auc = float(roc_auc_score(y, enriched_oof))
    log(
        f"GATE baseline AUC={base_auc:.4f} nestedF1={base_f1:.4f} | "
        f"enriched AUC={enriched_auc:.4f} nestedF1={enriched_f1:.4f}"
    )
    classification_report("baseline_hgb_nested", y, base_oof, base_pred)
    classification_report("enriched_hgb_nested", y, enriched_oof, enriched_pred)
    if base_auc - enriched_auc > 0.005 and base_f1 - enriched_f1 > 0.005:
        raise RuntimeError(
            "enriched features are worse than artifacts/train_features.csv "
            f"by AUC {base_auc - enriched_auc:.4f} and F1 {base_f1 - enriched_f1:.4f}"
        )
    log("GATE OK: enriched features are not worse than the artifact baseline")
    return {
        "baseline_auc": base_auc,
        "baseline_nested_f1": base_f1,
        "enriched_gate_auc": enriched_auc,
        "enriched_gate_nested_f1": enriched_f1,
    }


def inner_split(groups, y, seed):
    frame = pd.DataFrame({"user_id": groups, "y": y})
    summary = frame.groupby("user_id", sort=False)["y"].sum().astype(int)
    labels = summary.clip(0, 5)
    counts = labels.value_counts()
    if (counts < 2).any():
        labels = (summary > 0).astype(int)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    indices = np.arange(len(summary))
    fit_users, es_users = next(splitter.split(indices, labels))
    es_ids = set(summary.index[es_users])
    es_mask = np.fromiter((user in es_ids for user in groups), dtype=bool, count=len(groups))
    if es_mask.all() or not es_mask.any():
        raise RuntimeError("inner early-stopping split is empty")
    return np.where(~es_mask)[0], np.where(es_mask)[0]


def fold_positions(groups, y, fold_id, fold, seed):
    train_idx = np.where(fold_id != fold)[0]
    valid_idx = np.where(fold_id == fold)[0]
    fit_rel, es_rel = inner_split(groups[train_idx], y[train_idx], seed=seed)
    return train_idx, valid_idx, train_idx[fit_rel], train_idx[es_rel]


def chosen_trees(best_iteration):
    return int(np.clip(int(best_iteration), 40, MAX_TREES))


def with_categories(reference, others, cat_cols):
    reference = reference.copy()
    others = [frame.copy() for frame in others]
    for column in cat_cols:
        ref_values = reference[column].astype("string").fillna("unknown")
        levels = pd.Index(sorted(set(ref_values.tolist()) | {"unknown"}))
        reference[column] = pd.Categorical(ref_values, categories=levels)
        level_set = set(levels.tolist())
        for frame in others:
            values = frame[column].astype("string").fillna("unknown")
            values = values.where(values.isin(level_set), "unknown")
            frame[column] = pd.Categorical(values, categories=levels)
    return reference, others


def one_hot_frames(train, test, num_cols, cat_cols):
    train_cat = train[cat_cols].astype("string").fillna("unknown")
    test_cat = test[cat_cols].astype("string").fillna("unknown")
    train_dummy = pd.get_dummies(train_cat, dtype=float)
    test_dummy = pd.get_dummies(test_cat, dtype=float).reindex(columns=train_dummy.columns, fill_value=0.0)
    train_x = pd.concat(
        [train[num_cols].reset_index(drop=True).astype(float), train_dummy.reset_index(drop=True)],
        axis=1,
    )
    test_x = pd.concat(
        [test[num_cols].reset_index(drop=True).astype(float), test_dummy.reset_index(drop=True)],
        axis=1,
    )
    columns = sanitize(list(train_x.columns))
    train_x.columns = columns
    test_x.columns = columns
    train_x = train_x.replace([np.inf, -np.inf], np.nan)
    test_x = test_x.replace([np.inf, -np.inf], np.nan)
    return train_x, test_x


def model_frames(train_feat, test_feat):
    num_cols = [column for column in train_feat.columns if column not in ID_COLS + CAT_COLS + ["buy"]]

    def plain_frame(frame):
        stacked = pd.concat(
            [
                frame[num_cols].astype(float).reset_index(drop=True),
                frame[CAT_COLS].astype("string").fillna("unknown").reset_index(drop=True),
            ],
            axis=1,
        )
        return stacked.replace([np.inf, -np.inf], np.nan)

    lgbm_train = plain_frame(train_feat)
    lgbm_test = plain_frame(test_feat)
    onehot_train, onehot_test = one_hot_frames(train_feat, test_feat, num_cols, CAT_COLS)
    cat_train = lgbm_train.copy()
    cat_test = lgbm_test.copy()
    for frame in (cat_train, cat_test):
        for column in CAT_COLS:
            frame[column] = frame[column].astype(str)
    log(
        f"model matrices lgbm={lgbm_train.shape} onehot={onehot_train.shape} "
        f"categoricals={CAT_COLS}"
    )
    return {
        "lgbm_train": lgbm_train,
        "lgbm_test": lgbm_test,
        "cat_train": cat_train,
        "cat_test": cat_test,
        "onehot_train": onehot_train,
        "onehot_test": onehot_test,
        "cat_cols": CAT_COLS,
    }


def fit_lgbm(X, X_test, y, groups, fold_id, params, cat_cols):
    def make_lgbm(n_estimators):
        return LGBMClassifier(
            n_estimators=n_estimators,
            objective="binary",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
            subsample_freq=1,
            force_col_wise=True,
            **params,
        )

    oof = np.zeros(len(y), dtype=float)
    test = np.zeros(len(X_test), dtype=float)
    gain = pd.Series(0.0, index=X.columns, dtype=float)
    for fold in range(N_FOLDS):
        train_idx, valid_idx, fit_idx, es_idx = fold_positions(
            groups, y, fold_id, fold, seed=100 + fold
        )
        X_fit, (X_es,) = with_categories(X.iloc[fit_idx], [X.iloc[es_idx]], cat_cols)
        search = make_lgbm(MAX_TREES)
        search.fit(
            X_fit,
            y[fit_idx],
            eval_set=[(X_es, y[es_idx])],
            eval_metric="auc",
            categorical_feature=cat_cols,
            callbacks=[early_stopping(ES_ROUNDS, verbose=False), log_evaluation(period=0)],
        )
        n_trees = chosen_trees(search.best_iteration_ or MAX_TREES)
        X_tr, (X_va, X_te) = with_categories(X.iloc[train_idx], [X.iloc[valid_idx], X_test], cat_cols)
        model = make_lgbm(n_trees)
        model.fit(X_tr, y[train_idx], categorical_feature=cat_cols)
        oof[valid_idx] = model.predict_proba(X_va)[:, 1]
        test += model.predict_proba(X_te)[:, 1] / N_FOLDS
        gain += pd.Series(
            model.booster_.feature_importance(importance_type="gain"),
            index=X.columns,
            dtype=float,
        )
        log(
            f"lgbm fold {fold} trees={n_trees} "
            f"AUC={roc_auc_score(y[valid_idx], oof[valid_idx]):.4f}"
        )
    return oof, test, (gain / N_FOLDS).sort_values(ascending=False)


def fit_xgb(X, X_test, y, groups, fold_id, params):
    oof = np.zeros(len(y), dtype=float)
    test = np.zeros(len(X_test), dtype=float)
    for fold in range(N_FOLDS):
        train_idx, valid_idx, fit_idx, es_idx = fold_positions(
            groups, y, fold_id, fold, seed=200 + fold
        )
        search = XGBClassifier(
            n_estimators=MAX_TREES,
            tree_method="hist",
            objective="binary:logistic",
            eval_metric="auc",
            early_stopping_rounds=ES_ROUNDS,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
            **params,
        )
        search.fit(
            X.iloc[fit_idx],
            y[fit_idx],
            eval_set=[(X.iloc[es_idx], y[es_idx])],
            verbose=False,
        )
        n_trees = chosen_trees(int(search.best_iteration) + 1)
        model = XGBClassifier(
            n_estimators=n_trees,
            tree_method="hist",
            objective="binary:logistic",
            eval_metric="auc",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
            **params,
        )
        model.fit(X.iloc[train_idx], y[train_idx], verbose=False)
        oof[valid_idx] = model.predict_proba(X.iloc[valid_idx])[:, 1]
        test += model.predict_proba(X_test)[:, 1] / N_FOLDS
        log(
            f"xgb fold {fold} trees={n_trees} "
            f"AUC={roc_auc_score(y[valid_idx], oof[valid_idx]):.4f}"
        )
    return oof, test


def fit_hgb(X, X_test, y, groups, fold_id, params):
    matrix = np.asarray(X, dtype=np.float64)
    test_matrix = np.asarray(X_test, dtype=np.float64)
    oof = np.zeros(len(y), dtype=float)
    test = np.zeros(len(X_test), dtype=float)
    for fold in range(N_FOLDS):
        train_idx, valid_idx, fit_idx, es_idx = fold_positions(
            groups, y, fold_id, fold, seed=400 + fold
        )
        search = HistGradientBoostingClassifier(
            max_iter=500,
            early_stopping=True,
            scoring="roc_auc",
            n_iter_no_change=25,
            random_state=RANDOM_STATE,
            **params,
        )
        search.fit(matrix[fit_idx], y[fit_idx], X_val=matrix[es_idx], y_val=y[es_idx])
        n_iter = chosen_trees(search.n_iter_)
        model = HistGradientBoostingClassifier(
            max_iter=n_iter,
            early_stopping=False,
            random_state=RANDOM_STATE,
            **params,
        )
        model.fit(matrix[train_idx], y[train_idx])
        oof[valid_idx] = model.predict_proba(matrix[valid_idx])[:, 1]
        test += model.predict_proba(test_matrix)[:, 1] / N_FOLDS
        log(
            f"hgb fold {fold} trees={n_iter} "
            f"AUC={roc_auc_score(y[valid_idx], oof[valid_idx]):.4f}"
        )
    return oof, test


def fit_catboost(X, X_test, y, groups, fold_id, params, cat_cols):
    cat_idx = [X.columns.get_loc(column) for column in cat_cols]
    oof = np.zeros(len(y), dtype=float)
    test = np.zeros(len(X_test), dtype=float)
    for fold in range(N_FOLDS):
        train_idx, valid_idx, fit_idx, es_idx = fold_positions(
            groups, y, fold_id, fold, seed=300 + fold
        )
        log(f"catboost fold {fold} search")
        search = CatBoostClassifier(
            iterations=MAX_TREES,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=RANDOM_STATE,
            thread_count=-1,
            verbose=200,
            allow_writing_files=False,
            od_type="Iter",
            od_wait=ES_ROUNDS,
            bootstrap_type="Bernoulli",
            subsample=0.8,
            **params,
        )
        search.fit(
            Pool(X.iloc[fit_idx], y[fit_idx], cat_features=cat_idx),
            eval_set=Pool(X.iloc[es_idx], y[es_idx], cat_features=cat_idx),
            use_best_model=True,
        )
        best = search.get_best_iteration()
        n_trees = chosen_trees(0 if best is None or best < 0 else best + 1)
        log(f"catboost fold {fold} refit trees={n_trees}")
        model = CatBoostClassifier(
            iterations=n_trees,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=RANDOM_STATE,
            thread_count=-1,
            verbose=False,
            allow_writing_files=False,
            bootstrap_type="Bernoulli",
            subsample=0.8,
            **params,
        )
        model.fit(Pool(X.iloc[train_idx], y[train_idx], cat_features=cat_idx), verbose=False)
        oof[valid_idx] = model.predict_proba(X.iloc[valid_idx])[:, 1]
        test += model.predict_proba(X_test)[:, 1] / N_FOLDS
        log(
            f"catboost fold {fold} trees={n_trees} "
            f"AUC={roc_auc_score(y[valid_idx], oof[valid_idx]):.4f}"
        )
    return oof, test


def fit_logistic(X, X_test, y, fold_id, C):
    oof = np.zeros(len(y), dtype=float)
    test = np.zeros(len(X_test), dtype=float)
    matrix = np.asarray(X, dtype=np.float64)
    test_matrix = np.asarray(X_test, dtype=np.float64)
    for fold in range(N_FOLDS):
        train_mask = fold_id != fold
        valid_mask = fold_id == fold
        model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=C,
                        max_iter=1000,
                        solver="lbfgs",
                    ),
                ),
            ]
        )
        model.fit(matrix[train_mask], y[train_mask])
        oof[valid_mask] = model.predict_proba(matrix[valid_mask])[:, 1]
        test += model.predict_proba(test_matrix)[:, 1] / N_FOLDS
    return oof, test


def select_config(name, grid, runner, y, fold_id, concert):
    best = None
    for index, params in enumerate(grid, start=1):
        started = time.time()
        log(f"{name} config {index}/{len(grid)} {params}")
        result = runner(params)
        oof = result[0]
        auc = float(roc_auc_score(y, oof))
        f1, _ = nested_f1(y, oof, fold_id, concert, "global")
        log(f"{name} config {index} AUC={auc:.4f} nestedF1={f1:.4f} elapsed={time.time() - started:.0f}s")
        if best is None or auc > best["auc"]:
            best = {
                "params": params,
                "auc": auc,
                "nested_f1": f1,
                "oof": oof,
                "test": result[1],
                "extra": result[2] if len(result) > 2 else None,
            }
    log(f"{name} best AUC={best['auc']:.4f} nestedF1={best['nested_f1']:.4f} params={best['params']}")
    return best


def optimal_weights(probabilities, y):
    k = probabilities.shape[1]
    y = np.asarray(y).astype(int)

    def objective(raw):
        shifted = raw - np.max(raw)
        weights = np.exp(shifted)
        weights = weights / weights.sum()
        blended = np.clip(probabilities @ weights, 1e-6, 1.0 - 1e-6)
        return log_loss(y, blended)

    result = minimize(objective, np.zeros(k), method="Nelder-Mead")
    raw = result.x if result.success else np.zeros(k)
    shifted = raw - np.max(raw)
    weights = np.exp(shifted)
    weights = weights / weights.sum()
    equal = np.ones(k) / k
    if objective(np.log(weights)) > log_loss(y, np.clip(probabilities @ equal, 1e-6, 1 - 1e-6)):
        return equal
    return weights


def blend_oof(probabilities, y, fold_id, how):
    oof = np.zeros(len(y), dtype=float)
    k = probabilities.shape[1]
    used = []
    for fold in range(N_FOLDS):
        train_mask = fold_id != fold
        valid_mask = fold_id == fold
        if how == "equal":
            weights = np.ones(k) / k
        else:
            weights = optimal_weights(probabilities[train_mask], y[train_mask])
        used.append(weights)
        oof[valid_mask] = probabilities[valid_mask] @ weights
    return oof, used


def fit_meta_predictor(kind, X_fit, y_fit):
    if kind == "lr":
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")),
            ]
        )
        model.fit(X_fit, y_fit)

        def predict(X):
            return model.predict_proba(X)[:, 1]

        return predict
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=1.0)),
        ]
    )
    model.fit(X_fit, y_fit)
    fitted = model.predict(X_fit)
    sign = -1.0 if roc_auc_score(y_fit, fitted) < 0.5 else 1.0

    def predict(X):
        return sign * model.predict(X)

    return predict


def user_context(user_id, probabilities):
    frame = pd.DataFrame({"user_id": np.asarray(user_id), "p": np.asarray(probabilities, dtype=float)})
    grouped = frame.groupby("user_id", sort=False)["p"]
    total = grouped.transform("sum").to_numpy()
    maximum = grouped.transform("max").to_numpy()
    mean = grouped.transform("mean").to_numpy()
    rank = grouped.rank(ascending=False, method="average").to_numpy()
    centered = frame["p"].to_numpy() - mean
    return np.column_stack([total, maximum, rank, centered])


def meta_matrix(base_probabilities, user_id):
    average = base_probabilities.mean(axis=1)
    return np.column_stack([base_probabilities, user_context(user_id, average)])


def meta_eval(kind, X, X_test, y, fold_id, concert):
    oof = np.zeros(len(y), dtype=float)
    test = np.zeros(X_test.shape[0], dtype=float)
    predictions = {mode: np.zeros(len(y), dtype=int) for mode in ("global", "per_concert")}
    for fold in range(N_FOLDS):
        train_mask = fold_id != fold
        valid_mask = fold_id == fold
        inner = np.full(len(y), np.nan, dtype=float)
        for other in range(N_FOLDS):
            if other == fold:
                continue
            fit_mask = (fold_id != fold) & (fold_id != other)
            predict = fit_meta_predictor(kind, X[fit_mask], y[fit_mask])
            inner[fold_id == other] = predict(X[fold_id == other])
        global_t, _ = best_threshold(y[train_mask], inner[train_mask])
        per_concert = {}
        for concert_id in pd.unique(concert[train_mask]):
            mask = train_mask & (concert == concert_id)
            per_concert[concert_id], _ = best_threshold(y[mask], inner[mask])
        predict = fit_meta_predictor(kind, X[train_mask], y[train_mask])
        valid_scores = predict(X[valid_mask])
        oof[valid_mask] = valid_scores
        test += predict(X_test) / N_FOLDS
        predictions["global"][valid_mask] = valid_scores >= global_t
        valid_concert = concert[valid_mask]
        piece = valid_scores >= global_t
        for concert_id, threshold in per_concert.items():
            selected = valid_concert == concert_id
            piece[selected] = valid_scores[selected] >= threshold
        predictions["per_concert"][valid_mask] = piece
    scores = {}
    for mode, prediction in predictions.items():
        scores[mode] = float(f1_score(y, prediction, zero_division=0))
        log(f"meta {kind} {mode} nestedF1={scores[mode]:.4f}")
    return {"oof": oof, "test": test, "f1": scores}


def fit_submission_threshold(y, probabilities, concert, mode):
    global_t, _ = best_threshold(y, probabilities)
    per_concert = {}
    if mode == "per_concert":
        for concert_id in pd.unique(concert):
            mask = concert == concert_id
            per_concert[concert_id], _ = best_threshold(y[mask], probabilities[mask])
    return {"global": global_t, "per_concert": per_concert}


def apply_threshold(probabilities, concert, thresholds, mode):
    probabilities = np.asarray(probabilities, dtype=float)
    concert = np.asarray(concert)
    if mode == "global":
        return (probabilities >= thresholds["global"]).astype(int)
    prediction = (probabilities >= thresholds["global"]).astype(int)
    for concert_id, threshold in thresholds["per_concert"].items():
        mask = concert == concert_id
        prediction[mask] = (probabilities[mask] >= threshold).astype(int)
    return prediction


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, pd.Series):
        return json_ready(value.to_dict())
    return value


def feature_signature(train_feat):
    payload = f"{FEATURE_VERSION}|{train_feat.shape}|{list(train_feat.columns)}"
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def validate_submission(path, test_probabilities):
    submission = pd.read_csv(path)
    sample = pd.read_csv(SUBMISSIONS / "sample_submission.csv")
    if submission.shape != (20000, 2):
        raise RuntimeError(f"submission shape {submission.shape}")
    if list(submission.columns) != ["row_id", "buy"]:
        raise RuntimeError(f"submission columns {list(submission.columns)}")
    if submission["row_id"].tolist() != sample["row_id"].tolist():
        raise RuntimeError("submission row_id order does not match the sample")
    if submission["buy"].isna().any():
        raise RuntimeError("submission contains missing predictions")
    values = set(submission["buy"].astype(int).unique().tolist())
    if not values.issubset({0, 1}):
        raise RuntimeError(f"submission labels are not binary: {values}")
    rate = float(submission["buy"].mean())
    if not 0.20 <= rate <= 0.50:
        raise RuntimeError(f"submission positive rate {rate:.3f} is outside 0.20-0.50")
    log(f"submission rows={len(submission)} positive_rate={rate:.4f}")
    sample_ids = sample["row_id"]
    for other in sorted(SUBMISSIONS.glob("*.csv")):
        if other.name == path.name:
            continue
        frame = pd.read_csv(other)
        if "row_id" not in frame.columns or "buy" not in frame.columns:
            continue
        aligned = frame.set_index("row_id").reindex(sample_ids)
        if aligned["buy"].isna().any():
            log(f"agreement skip {other.name}: row_id mismatch")
            continue
        left = submission["buy"].to_numpy(dtype=int)
        right = aligned["buy"].to_numpy(dtype=int)
        match = float((left == right).mean())
        denom = left.sum() + right.sum()
        agree_f1 = float(2 * ((left == 1) & (right == 1)).sum() / denom) if denom else 0.0
        log(
            f"agreement vs {other.name}: match={match:.4f} "
            f"F1={agree_f1:.4f} other_rate={float(right.mean()):.4f}"
        )
    if len(test_probabilities) != len(submission):
        raise RuntimeError("test probability length does not match the submission")


def train_models(train_feat, test_feat, y, groups, fold_id, concert, resume):
    signature = feature_signature(train_feat)
    state_path = CACHE / "model_state.pkl"
    if resume and state_path.exists():
        with state_path.open("rb") as handle:
            state = pickle.load(handle)
        if state.get("sig") != signature:
            log("cached model predictions do not match these features; retraining")
            state = {"sig": signature, "models": {}}
        else:
            log(f"resuming completed models: {sorted(state['models'])}")
    else:
        state = {"sig": signature, "models": {}}

    frames = model_frames(train_feat, test_feat)

    def remember(name, payload):
        state["models"][name] = payload
        with state_path.open("wb") as handle:
            pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
        log(f"cached predictions for {name}")

    def prediction_record(best, params=None):
        return {
            "params": best["params"] if params is None else params,
            "auc": best["auc"],
            "nested_f1": best["nested_f1"],
            "oof": best["oof"],
            "test": best["test"],
        }

    if "lgbm" not in state["models"]:
        best = select_config(
            "lgbm",
            LGBM_GRID,
            lambda params: fit_lgbm(
                frames["lgbm_train"],
                frames["lgbm_test"],
                y,
                groups,
                fold_id,
                params,
                frames["cat_cols"],
            ),
            y,
            fold_id,
            concert,
        )
        record = prediction_record(best)
        record["importance"] = best["extra"].head(25).to_dict()
        remember("lgbm", record)
    for name, grid, trainer in (
        ("xgb", XGB_GRID, fit_xgb),
        ("hgb", HGB_GRID, fit_hgb),
    ):
        if name in state["models"]:
            continue

        def run_onehot(params, trainer=trainer):
            return trainer(
                frames["onehot_train"],
                frames["onehot_test"],
                y,
                groups,
                fold_id,
                params,
            )

        best = select_config(name, grid, run_onehot, y, fold_id, concert)
        remember(name, prediction_record(best))
    if "lr" not in state["models"]:
        best = select_config(
            "lr",
            LR_C_VALUES,
            lambda C: fit_logistic(
                frames["onehot_train"],
                frames["onehot_test"],
                y,
                fold_id,
                C,
            ),
            y,
            fold_id,
            concert,
        )
        remember("lr", prediction_record(best, {"C": best["params"]}))
    if "catboost" not in state["models"]:
        best = select_config(
            "catboost",
            CAT_GRID,
            lambda params: fit_catboost(
                frames["cat_train"],
                frames["cat_test"],
                y,
                groups,
                fold_id,
                params,
                frames["cat_cols"],
            ),
            y,
            fold_id,
            concert,
        )
        remember("catboost", prediction_record(best))
    return state["models"]


def ensemble_and_submit(models, y, fold_id, concert, test_concert, train_users, test_users, gate, univariate):
    order = [name for name in ("lgbm", "xgb", "hgb", "catboost", "lr") if name in models]
    base = np.column_stack([models[name]["oof"] for name in order])
    base_test = np.column_stack([models[name]["test"] for name in order])
    corr = pd.DataFrame(base, columns=order).corr()
    log("OOF probability correlations:")
    log(corr.round(4).to_string())

    candidates = []
    for name in order:
        for mode in ("global", "per_concert"):
            score, _ = nested_f1(y, models[name]["oof"], fold_id, concert, mode)
            simplicity = 0 if mode == "global" else 1
            if name != "lgbm":
                simplicity += 0.1
            candidates.append(
                {
                    "name": f"{name}_{mode}",
                    "family": "single",
                    "model": name,
                    "mode": mode,
                    "f1": score,
                    "simplicity": simplicity,
                    "oof": models[name]["oof"],
                    "test": models[name]["test"],
                }
            )
            log(f"candidate {name} {mode} nestedF1={score:.4f}")

    full_weights = optimal_weights(base, y)
    equal_weights = np.ones(len(order)) / len(order)
    for how, weights in (("equal", equal_weights), ("optimized", full_weights)):
        nested_p, _ = blend_oof(base, y, fold_id, how)
        submit_p = base @ weights
        submit_test = base_test @ weights
        for mode in ("global", "per_concert"):
            score, _ = nested_f1(y, nested_p, fold_id, concert, mode)
            simplicity = 2 if how == "equal" else 3
            if mode == "per_concert":
                simplicity += 0.1
            candidates.append(
                {
                    "name": f"blend_{how}_{mode}",
                    "family": "blend",
                    "mode": mode,
                    "how": how,
                    "weights": weights,
                    "f1": score,
                    "simplicity": simplicity,
                    "oof": submit_p,
                    "test": submit_test,
                }
            )
            log(f"candidate blend {how} {mode} nestedF1={score:.4f}")
    log(f"full-data blend weights={dict(zip(order, np.round(full_weights, 4)))}")

    meta_train = meta_matrix(base, train_users)
    meta_test = meta_matrix(base_test, test_users)
    for kind in ("lr", "ridge"):
        evaluated = meta_eval(kind, meta_train, meta_test, y, fold_id, concert)
        for mode, score in evaluated["f1"].items():
            simplicity = 4 if kind == "lr" else 5
            if mode == "per_concert":
                simplicity += 0.1
            candidates.append(
                {
                    "name": f"meta_{kind}_{mode}",
                    "family": "meta",
                    "mode": mode,
                    "f1": score,
                    "simplicity": simplicity,
                    "oof": evaluated["oof"],
                    "test": evaluated["test"],
                }
            )

    chosen = sorted(candidates, key=lambda item: (item["f1"], -item["simplicity"]), reverse=True)[0]
    best_single = max(item["f1"] for item in candidates if item["family"] == "single")
    best_blend = max(item["f1"] for item in candidates if item["family"] == "blend")
    best_meta = max(item["f1"] for item in candidates if item["family"] == "meta")
    log(
        f"nested F1 summary single={best_single:.4f} blend={best_blend:.4f} "
        f"meta={best_meta:.4f}"
    )
    log(
        f"selected {chosen['name']} nestedF1={chosen['f1']:.4f} "
        f"because it has the highest nested F1"
    )
    thresholds = fit_submission_threshold(y, chosen["oof"], concert, chosen["mode"])
    optimistic = apply_threshold(chosen["oof"], concert, thresholds, chosen["mode"])
    optimistic_report = classification_report(
        f"submission_threshold_on_oof:{chosen['name']}",
        y,
        chosen["oof"],
        optimistic,
    )
    nested_auc = float(roc_auc_score(y, chosen["oof"]))
    test_labels = apply_threshold(chosen["test"], test_concert, thresholds, chosen["mode"])
    sample = pd.read_csv(SUBMISSIONS / "sample_submission.csv")
    # Test probabilities were built in feature-file order. Map by the feature row_id.
    return_payload = {
        "chosen": chosen,
        "thresholds": thresholds,
        "test_labels": test_labels,
        "order": order,
        "weights": full_weights,
        "optimistic": optimistic_report,
        "nested_auc": nested_auc,
        "best_single": best_single,
        "best_blend": best_blend,
        "best_meta": best_meta,
        "gate": gate,
        "univariate": univariate,
        "models": {
            name: {
                "auc": models[name]["auc"],
                "nested_f1": models[name]["nested_f1"],
                "params": models[name]["params"],
                "importance": models[name].get("importance"),
            }
            for name in order
        },
        "sample_ids": sample["row_id"].tolist(),
    }
    return return_payload


def write_submission(test_feat, payload):
    labels = pd.Series(payload["test_labels"], index=test_feat["row_id"].tolist(), dtype=int)
    sample_ids = payload["sample_ids"]
    buy = pd.Series(sample_ids).map(labels)
    if buy.isna().any():
        raise RuntimeError("sample row_id missing from test predictions")
    submission = pd.DataFrame({"row_id": sample_ids, "buy": buy.astype(int)})
    path = SUBMISSIONS / "submission_v3_ensemble.csv"
    submission.to_csv(path, index=False)
    validate_submission(path, payload["chosen"]["test"])
    metrics = {
        "submission": str(path),
        "selected": payload["chosen"]["name"],
        "nested_f1": payload["chosen"]["f1"],
        "nested_auc": payload["nested_auc"],
        "optimistic_oof": payload["optimistic"],
        "threshold_mode": payload["chosen"]["mode"],
        "thresholds": payload["thresholds"],
        "model_order": payload["order"],
        "full_data_blend_weights": dict(zip(payload["order"], payload["weights"].tolist())),
        "best_single_nested_f1": payload["best_single"],
        "best_blend_nested_f1": payload["best_blend"],
        "best_meta_nested_f1": payload["best_meta"],
        "gate": payload["gate"],
        "univariate_auc": payload["univariate"],
        "models": payload["models"],
        "test_positive_rate": float(submission["buy"].mean()),
    }
    with (CACHE / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(json_ready(metrics), handle, indent=2)
    log(f"wrote {path}")
    log(
        f"FINAL selected={payload['chosen']['name']} nestedF1={payload['chosen']['f1']:.4f} "
        f"nestedAUC={payload['nested_auc']:.4f} "
        f"optimisticF1={payload['optimistic']['f1']:.4f} "
        f"test_rate={float(submission['buy'].mean()):.4f}"
    )
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "features", "baseline", "train"], default="all")
    parser.add_argument("--rebuild-features", action="store_true")
    parser.add_argument("--resume-preds", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    CACHE.mkdir(parents=True, exist_ok=True)
    if not args.resume_preds:
        (CACHE / "run.log").write_text("", encoding="utf-8")
    started = time.time()
    log(f"stage={args.stage} version={FEATURE_VERSION}")
    train_feat, test_feat = load_or_build_features(rebuild=args.rebuild_features or args.stage == "features")
    if args.stage == "features":
        log(f"feature stage done in {time.time() - started:.0f}s")
        return
    y = train_feat["buy"].to_numpy(dtype=int)
    groups = train_feat["user_id"].to_numpy()
    concert = train_feat["concert_id"].to_numpy()
    fold_id = make_folds(y, groups)
    univariate = univariate_aucs(train_feat, y)
    gate = run_baseline(train_feat, y, fold_id, concert)
    if args.stage == "baseline":
        log(f"baseline stage done in {time.time() - started:.0f}s")
        return
    models = train_models(train_feat, test_feat, y, groups, fold_id, concert, resume=args.resume_preds)
    payload = ensemble_and_submit(
        models,
        y,
        fold_id,
        concert,
        test_feat["concert_id"].to_numpy(),
        train_feat["user_id"].to_numpy(),
        test_feat["user_id"].to_numpy(),
        gate,
        univariate,
    )
    write_submission(test_feat, payload)
    log(f"all stages done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
