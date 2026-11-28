"""Concert ticket predictor: pick a person, see their chance of buying each concert and why."""

import json
import random
from pathlib import Path

import altair as alt
import lightgbm as lgb
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
TOP_REASONS = 6
LABELS = {  # plain names for the columns that most often drive a prediction
    "art_saved": "Saved tracks by this artist",
    "art_save_rate": "Share of this artist's plays that were saved",
    "art_play_share": "Share of their listening on this artist",
    "art_ms_share": "Share of their listening time on this artist",
    "art_plays": "Plays of this artist",
    "art_plays_14d": "Plays of this artist, last 14 days",
    "art_plays_30d": "Plays of this artist, last 30 days",
    "art_recency_days": "Days since they last played this artist",
    "art_play_share_30d": "Share of last month's listening on this artist",
    "a_sv_share_user": "Share of their saved tracks that are by this artist",
    "a_svw14_share": "Same, with recent saves counting more",
    "price_vs_typical": "Ticket price compared with what they usually pay",
    "price_diff": "Ticket price minus what they usually pay",
    "typical_ticket_spend": "What they usually pay for a ticket",
    "travel_match": "Searched travel to the concert city",
    "travel_match_on_time": "Searched travel arriving in time for the show",
    "travel_match_wrong_date": "Searched travel to the city, on other dates",
    "abs_arrival_gap_days": "Days between their travel arrival and the show",
    "arrival_gap_days": "Travel arrival compared with the show date",
    "lead_gap": "Days to the show compared with how early they usually book",
    "dist_km": "Distance from home to the venue",
    "same_city": "Lives in the concert city",
    "wishlisted": "Concert is on their wishlist",
    "event_page_visits_7d": "Visits to the concert page, last 7 days",
    "concert_id": "Which concert it is",
    "listening_observed": "Has music listening history",
    "spending_capacity_band": "Spending band",
}


@st.cache_resource
def load_model():
    return lgb.Booster(model_file=str(HERE / "model.txt"))


@st.cache_data
def load_rows():
    meta = json.loads((HERE / "meta.json").read_text())
    rows = pd.read_parquet(HERE / "test_rows.parquet")
    rows["chance"] = load_model().predict(rows[meta["features"]])
    flags = {c for c in meta["features"]                       # yes/no columns, shown as yes/no
             if pd.api.types.is_numeric_dtype(rows[c]) and rows[c].dropna().isin([0, 1]).all()}
    return meta, rows, flags


def describe(column, value, is_flag):
    """Reason label with this person's own value, so a bar never reads as a false fact."""
    name = LABELS.get(column, column.replace("_", " "))
    if isinstance(value, str):
        shown = value
    elif pd.isna(value):
        shown = "unknown"
    elif is_flag:
        shown = "yes" if value == 1 else "no"
    else:
        shown = f"{value:,.0f}" if abs(value) >= 100 else f"{value:.2g}"
    return f"{name}: {shown}"


def pick_random_person(people):
    st.session_state.person = random.choice(people)


def reasons_chart(row, features, flags, dark):
    effect = load_model().predict(row[features], pred_contrib=True)[0][:-1]  # last value = baseline
    top = pd.DataFrame({"column": features, "effect": effect})
    top = top.reindex(top["effect"].abs().sort_values(ascending=False).index).head(TOP_REASONS)
    top["Reason"] = [describe(c, row[c].iloc[0], c in flags) for c in top["column"]]
    top["Direction"] = ["Raises the chance" if e > 0 else "Lowers the chance" for e in top["effect"]]
    colors = ["#338ced", "#eb6263"] if dark else ["#257de0", "#ec4647"]   # checked for colour blindness
    return alt.Chart(top).mark_bar(cornerRadiusEnd=4, height=18).encode(
        # pred_contrib is on the model's internal (log-odds) scale, so no number is shown
        x=alt.X("effect:Q", title="Strength of the push (not a percentage)", axis=alt.Axis(labels=False)),
        y=alt.Y("Reason:N", sort=None, title=None, axis=alt.Axis(labelLimit=360)),
        color=alt.Color("Direction:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Raises the chance", "Lowers the chance"], range=colors)),
        tooltip=["Reason", "Direction"],
    ).properties(height=alt.Step(36))   # fixed band per reason, so every label shows


def main():
    st.set_page_config(page_title="Concert ticket predictor")
    st.title("Concert ticket predictor")
    meta, rows, flags = load_rows()
    people = sorted(rows["user_id"].unique())
    st.session_state.setdefault("person", people[0])

    st.button("Random person", on_click=pick_random_person, args=(people,))
    person = st.selectbox("Person", people, key="person")
    cut = st.slider("Cut-off: a chance at or above this counts as 'buys'", 0.0, 1.0, meta["threshold"], 0.01)

    mine = rows[rows["user_id"] == person].sort_values("chance", ascending=False)
    table = pd.DataFrame({
        "Concert": mine["artist_name"] + ", " + mine["venue_city"],
        "Chance": mine["chance"].round(2),
        "Prediction": ["Buys" if c >= cut else "Does not buy" for c in mine["chance"]],
    })
    st.dataframe(table, hide_index=True, width="stretch")

    concert = st.selectbox("Why? Pick a concert", table["Concert"].tolist())
    row = mine.iloc[[table["Concert"].tolist().index(concert)]]
    dark = getattr(getattr(st.context, "theme", None), "type", None) == "dark"
    st.altair_chart(reasons_chart(row, meta["features"], flags, dark), width="stretch")

    st.caption(f"Checked on {meta['val_people']:,} people the model had not seen: "
               f"F1 {meta['val_f1']:.2f}, at the suggested cut-off {meta['threshold']:.2f}. "
               "The people you can pick are the 4,000 in the Kaggle test set.")


if __name__ == "__main__":   # streamlit runs this file as __main__; importing it (tests) does not
    main()
