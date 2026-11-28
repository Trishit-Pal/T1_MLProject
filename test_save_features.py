"""Hand-checked example for save_features.add_saves. Run: python -B test_save_features.py"""

import numpy as np
import pandas as pd

from save_features import add_saves, saved_tables


def track(day, artist, saved, source="autoplay", played_ms=50, track_ms=100):
    return {"played_at": f"2026-09-{day:02d}T00:00:00Z", "artist_id": artist, "genre": "pop",
            "track_id": f"{artist}_1", "played_ms": played_ms, "track_ms": track_ms,
            "source": source, "saved": saved}


# M1 saves A01 twice (1 and 20 days before 1 October) and A02 once (30 days before).
# M2 listens but never saves.
MUSIC = {"accounts": [
    {"music_app_user_id": "M1", "activity_status": "active", "sessions": [{"session_id": "S1", "tracks": [
        track(30, "A01", True, source="search", played_ms=100),   # 1 day before
        track(11, "A01", True, played_ms=50),                     # 20 days before
        track(29, "A01", False),
        track(1, "A02", True),                                    # 30 days before
    ]}]},
    {"music_app_user_id": "M2", "activity_status": "active", "sessions": [{"session_id": "S1", "tracks": [
        track(29, "A01", False)]}]},
]}
IDS = pd.DataFrame({"row_id": ["R1", "R2", "R3", "R4", "R5"],
                    "music_app_user_id": ["M1", "M1", "M1", "M2", None],
                    "artist_id": ["A01", "A02", "A03", "A01", "A01"]})
FEAT = pd.DataFrame({"row_id": ["R5", "R4", "R3", "R2", "R1"],          # deliberately other order
                     "listening_observed": [0, 1, 1, 1, 1]})


def test_add_saves():
    out = add_saves(FEAT, IDS, *saved_tables(MUSIC)).set_index("row_id")
    w = lambda days: 0.5 ** (days / 14)

    r1 = out.loc["R1"]
    assert r1.a_sv7 == 1 and r1.a_sv30 == 2 and r1.a_sv_search == 1 and r1.u_saved_n == 3
    assert np.isclose(r1.a_svw14, w(1) + w(20))
    assert np.isclose(r1.u_svw14, w(1) + w(20) + w(30))
    assert np.isclose(r1.a_sv_share_user, 2 / 3)
    assert np.isclose(r1.a_svw14_share, (w(1) + w(20)) / (w(1) + w(20) + w(30)))
    assert np.isclose(r1.a_sv_rec, 1) and np.isclose(r1.a_compl_sv, 0.75)

    r3 = out.loc["R3"]                      # active, never saved this artist
    assert r3.a_sv30 == 0 and r3.a_sv_share_user == 0 and np.isnan(r3.a_sv_rec)

    r4 = out.loc["R4"]                      # active, saves nothing at all
    assert r4.u_saved_n == 0 and np.isnan(r4.a_sv_share_user) and np.isnan(r4.a_svw14_share)

    new_cols = [c for c in out.columns if c != "listening_observed"]
    assert out.loc["R5", new_cols].isna().all()   # no listening history: all blank
    assert list(out.index) == list(FEAT["row_id"])  # row order kept


if __name__ == "__main__":
    test_add_saves()
    print("test_add_saves passed")
