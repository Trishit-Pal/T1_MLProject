"""Test whether the saved-track features of concert_pipeline.ipynb improve the v4 model.

  python -B save_features.py check    # build the 10 columns and check them (about 30 s)
  python -B save_features.py screen   # v4 LightGBM with and without them, 5 fold shuffles

Reads cache/features.pkl (from train_ensemble.py --stage features); writes nothing to cache/.
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from train_ensemble import SNAP, clean_id, nested_f1

ROOT = Path(__file__).resolve().parent
KEY = ["music_app_user_id", "artist_id"]
NEW = ["a_sv_share_user", "a_svw14_share", "a_sv7", "a_sv30", "a_svw14",
       "a_sv_rec", "a_sv_search", "a_compl_sv", "u_saved_n", "u_svw14"]
CAT_COLS = ["concert_id", "home_city", "stated_favourite_genre", "education", "app_status"]
LGB_PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0,
                  n_jobs=-1, verbose=-1)        # concert_pipeline_v4.ipynb, cell 4
PASS_GAIN, PASS_RUNS = 0.0015, 4                # rule fixed before the first run


def saved_tables(music):
    """Saved plays per (user, artist) and per user, as in concert_pipeline.ipynb section 3."""
    rows = [(a["music_app_user_id"], t["artist_id"], t["played_at"], t["played_ms"],
             t["track_ms"], t["source"] == "search")
            for a in music["accounts"] for s in a.get("sessions") or []
            for t in s.get("tracks") or [] if t["saved"]]
    e = pd.DataFrame(rows, columns=KEY + ["at", "ms", "len", "search"])
    for c in KEY:
        e[c] = clean_id(e[c])
    e["age"] = (SNAP - pd.to_datetime(e["at"], utc=True)).dt.total_seconds() / 86400
    e = e[e["age"] > 0]
    e = e.assign(w=0.5 ** (e["age"] / 14), d7=e["age"] <= 7, d30=e["age"] <= 30,
                 compl=e["ms"] / e["len"].where(e["len"] > 0))
    ua = e.groupby(KEY, as_index=False).agg(
        a_n=("age", "size"), a_sv7=("d7", "sum"), a_sv30=("d30", "sum"), a_svw14=("w", "sum"),
        a_sv_rec=("age", "min"), a_sv_search=("search", "sum"), a_compl_sv=("compl", "mean"))
    uu = e.groupby(KEY[0], as_index=False).agg(u_saved_n=("age", "size"), u_svw14=("w", "sum"))
    return ua, uu


def add_saves(feat, ids, ua, uu):
    """Append the NEW columns to feat (row order kept). ids maps row_id to KEY."""
    ids = ids[["row_id"] + KEY].copy()
    for c in KEY:
        ids[c] = clean_id(ids[c])
    m = (ids.merge(ua, on=KEY, how="left", validate="m:1")
            .merge(uu, on=KEY[0], how="left", validate="m:1")
            .set_index("row_id").loc[feat["row_id"]].reset_index(drop=True))
    active = feat["listening_observed"].eq(1).to_numpy()
    counts = ["a_n", "a_sv7", "a_sv30", "a_svw14", "a_sv_search", "u_saved_n", "u_svw14"]
    m[counts] = m[counts].astype(float)
    m.loc[active, counts] = m.loc[active, counts].fillna(0.0)
    m["a_sv_share_user"] = m["a_n"] / m["u_saved_n"].where(m["u_saved_n"] > 0)
    m["a_svw14_share"] = m["a_svw14"] / m["u_svw14"].where(m["u_svw14"] > 0)
    m.loc[~active, NEW] = np.nan
    return pd.concat([feat.reset_index(drop=True), m[NEW].astype(float)], axis=1)


def load():
    # Safe: cache/features.pkl is written locally by train_ensemble.py and never downloaded.
    with open(ROOT / "cache" / "features.pkl", "rb") as fh:
        bundle = pickle.load(fh)
    with open(ROOT / "music_app.json", encoding="utf-8") as fh:
        tables = saved_tables(json.load(fh))
    out = []
    for name in ("train", "test"):
        ids = pd.read_csv(ROOT / f"{name}.csv", usecols=["row_id"] + KEY)
        out.append(add_saves(bundle[name], ids, *tables))
    return bundle["train"], bundle["test"], out[0], out[1]


def check(base, new):
    """Real-data checks: the new columns agree with what train_ensemble.py already has."""
    assert len(new) == len(base) and new["row_id"].tolist() == base["row_id"].tolist()
    on = new["listening_observed"].eq(1)
    a, b = new[on], base[on]
    assert new.loc[~on, NEW].isna().all().all(), "inactive rows must stay blank"
    assert np.allclose(a["u_saved_n"], b["user_save_rate"] * b["user_total_plays"])
    saved = (a["a_sv_share_user"] * a["u_saved_n"]).fillna(0)
    assert np.allclose(saved, b["art_saved"]), "save count differs from art_saved"
    assert (a["a_sv7"] <= a["a_sv30"]).all() and (a["a_sv30"] <= b["art_saved"]).all()
    assert (a["a_sv_search"] <= b["art_saved"]).all()
    for c in ("a_sv_share_user", "a_svw14_share"):
        assert a[c].dropna().between(0, 1 + 1e-9).all(), c
    print("check passed:", {c: round(float(new[c].mean()), 3) for c in NEW[:3]})


def lgb_table(df, levels):
    cols = [c for c in df.columns if c not in ("row_id", "user_id", "buy")]
    X = df[cols].copy()
    for c in CAT_COLS:
        X[c] = pd.Categorical(X[c].astype(str), categories=levels[c])
    return X


def oof(X, y, folds):
    """Out-of-fold chance of buying: v4's LightGBM, average of seeds 0-2."""
    import lightgbm as lgb
    p = np.zeros(len(y))
    for tr, va in folds:
        for seed in (0, 1, 2):
            m = lgb.LGBMClassifier(random_state=seed, **LGB_PARAMS).fit(X.iloc[tr], y[tr])
            p[va] += m.predict_proba(X.iloc[va])[:, 1] / 3
    return p


def user_bootstrap(y, users, pairs, n=2000):
    """95% interval of the mean F1 gain, resampling people (all five rows together)."""
    rows = np.argsort(users, kind="stable").reshape(-1, 5)
    f1 = lambda t, p: 2 * (t & p).sum() / (t.sum() + p.sum())
    rng, gains = np.random.default_rng(0), []
    for _ in range(n):
        r = rows[rng.integers(len(rows), size=len(rows))].ravel()
        gains.append(np.mean([f1(y[r], new[r]) - f1(y[r], old[r]) for old, new in pairs]))
    return np.percentile(gains, [2.5, 97.5]).round(4).tolist()


def screen(base, new, test):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    y, users, concert = base["buy"].to_numpy(), base["user_id"].to_numpy(), base["concert_id"].to_numpy()
    assert (pd.Series(users).value_counts() == 5).all()
    levels = {c: sorted(set(new[c].astype(str)) | set(test[c].astype(str))) for c in CAT_COLS}
    X_old, X_new = lgb_table(base, levels), lgb_table(new, levels)
    runs, pairs = [], []
    for run in range(5):   # run 0 = v4's own folds; runs 1-4 = shuffled people
        kf = GroupKFold(5) if run == 0 else GroupKFold(5, shuffle=True, random_state=run)
        folds = list(kf.split(X_old, y, users))
        fold_id = np.empty(len(y), dtype=int)
        for k, (_, va) in enumerate(folds):
            fold_id[va] = k
        p_old, p_new = oof(X_old, y, folds), oof(X_new, y, folds)
        if run == 0:
            auc = roc_auc_score(y, p_old)
            assert abs(auc - 0.9594) < 0.0005, f"does not reproduce v4 LightGBM AUC 0.9594: {auc:.4f}"
        (f_old, pr_old), (f_new, pr_new) = (nested_f1(y, p, fold_id, concert, "global") for p in (p_old, p_new))
        pairs.append((pr_old, pr_new))
        runs.append({"run": run, "f1_old": round(f_old, 4), "f1_new": round(f_new, 4),
                     "gain": round(f_new - f_old, 4), "auc_old": round(roc_auc_score(y, p_old), 4),
                     "auc_new": round(roc_auc_score(y, p_new), 4)})
        print(runs[-1], flush=True)
    gains = np.array([r["gain"] for r in runs])
    passed = bool(gains.mean() >= PASS_GAIN and (gains > 0).sum() >= PASS_RUNS)
    result = {"runs": runs, "mean_gain": round(float(gains.mean()), 4),
              "runs_positive": int((gains > 0).sum()), "ci95": user_bootstrap(y, users, pairs),
              "rule": f"mean gain >= {PASS_GAIN} and >= {PASS_RUNS} of 5 runs positive",
              "verdict": "PASS" if passed else "NO GAIN"}
    (ROOT / "save_features_screen.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode not in ("check", "screen"):
        sys.exit("usage: python -B save_features.py check|screen")
    base_train, _, new_train, new_test = load()
    check(base_train, new_train)
    if mode == "screen":
        screen(base_train, new_train, new_test)
