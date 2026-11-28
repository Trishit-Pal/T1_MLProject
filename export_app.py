"""Train the app's model with v4's LightGBM recipe and save what app/streamlit_app.py needs.

  python -B export_app.py               # v4 features
  python -B export_app.py --with-saves  # plus the saved-track columns (only if the screen passed)

Writes app/model.txt, app/test_rows.parquet, app/meta.json.
"""

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from save_features import CAT_COLS, LGB_PARAMS, lgb_table, load, oof

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app"


def v4_threshold(y, p):
    """Middle of the best F1 zone, smoothed over 5 neighbours (concert_pipeline_v4.ipynb, cell 6)."""
    cuts = np.round(np.arange(0.30, 0.56, 0.01), 2)
    f1 = np.array([f1_score(y, p >= c) for c in cuts])
    smooth = np.convolve(f1, np.ones(5) / 5, mode="same")
    return float(cuts[np.argmax(smooth[2:-2]) + 2])


def main(with_saves):
    base_train, base_test, new_train, new_test = load()
    train, test = (new_train, new_test) if with_saves else (base_train, base_test)
    levels = {c: sorted(set(train[c].astype(str)) | set(test[c].astype(str))) for c in CAT_COLS}
    X, X_test = lgb_table(train, levels), lgb_table(test, levels)
    y, users = train["buy"].to_numpy(), train["user_id"].to_numpy()

    p = oof(X, y, list(GroupKFold(5).split(X, y, users)))       # v4's folds
    cut = v4_threshold(y, p)
    meta = {"threshold": cut, "val_f1": round(f1_score(y, p >= cut), 4),
            "val_auc": round(roc_auc_score(y, p), 4), "val_people": int(len(set(users))),
            "with_saves": with_saves, "features": list(X.columns)}
    print({k: v for k, v in meta.items() if k != "features"})

    model = lgb.LGBMClassifier(random_state=0, **LGB_PARAMS).fit(X, y)
    sample = pd.read_csv(ROOT / "Submissions" / "sample_submission.csv")["row_id"]
    assert test["row_id"].tolist() == sample.tolist(), "test rows are not in the sample file's order"
    names = pd.read_csv(ROOT / "test.csv", usecols=["row_id", "artist_name", "venue_city"])
    rows = test[["row_id", "user_id"]].merge(names, on="row_id", how="left", validate="1:1")
    rows = pd.concat([rows, X_test.reset_index(drop=True)], axis=1)

    APP.mkdir(exist_ok=True)
    model.booster_.save_model(str(APP / "model.txt"))
    rows.to_parquet(APP / "test_rows.parquet", index=False)
    (APP / "meta.json").write_text(json.dumps(meta, indent=2))

    reloaded = lgb.Booster(model_file=str(APP / "model.txt"))
    back = pd.read_parquet(APP / "test_rows.parquet")
    gap = np.abs(reloaded.predict(back[meta["features"]]) - model.predict_proba(X_test)[:, 1]).max()
    assert gap < 1e-9, f"reloaded model differs by {gap}"
    print(f"reloaded model matches (largest difference {gap:.1e}); "
          f"predicted buy share {(reloaded.predict(back[meta['features']]) >= cut).mean():.4f}")


if __name__ == "__main__":
    main("--with-saves" in sys.argv)
