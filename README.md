# Predicting concert ticket sales

This is our project for the Foundations of Machine Learning course (ESSEC & CentraleSupélec, DSBA). It was a Kaggle competition: given a person and a concert, predict whether that person buys a ticket.

Our final model is a blend of LightGBM and CatBoost. It scored **0.84819** (F1) on Kaggle, our best result. For comparison, simply saying "buy" for everyone scores 0.503.

## The problem

Each row of the data is one person and one concert. The answer we predict, `buy`, is 1 if the person bought a ticket in the seven days starting 1 October 2026, and 0 if not.

There are five concerts, each with one artist: Kendrick Lamar in Paris, Olivia Rodrigo in Lyon, Taylor Swift in Bordeaux, Tame Impala in Lille and SZA in Nantes. Every person is offered all five, so every person has five rows.

Kaggle scores the predictions with F1. In plain words, F1 rewards finding the real buyers, but punishes predicting "buy" for people who didn't buy. It goes from 0 to 1.

## The data

| File | What it holds |
|---|---|
| `train.csv` | 30,000 rows (6,000 people), with the answer. About a third of rows (33.6%) are purchases. |
| `test.csv` | 20,000 rows for 4,000 other people. Kaggle keeps their answers. |
| `music_app.json` | The listening history of a music app: 9,432 accounts and 551,901 songs played between 3 July and 30 September 2026. |

The music history stops before 1 October, so using it doesn't leak the future. For each play we know the artist, the genre, how much of the song was heard, whether it came from a search, and whether the person saved the song.

The data had a few traps we had to deal with:

- Many blanks mean "unknown", not zero. The travel search is blank on 75% of rows, favourite genre on 15%. We added a yes/no column for "this value is missing" so the model can tell the two apart.
- First-time buyers (27.5% of rows) have no usual spend and no usual booking time. We left those blank instead of inventing a value.
- Travel dates are written day-month-year in the train file and year-month-day in the test file. We read each format on purpose.
- Some people have no music account, and some have an account that is empty or missing. We kept these as separate cases. They actually buy more often than the rest (about 50% against 31%).
- The booking fee moves exactly with the ticket price, so on its own it tells the model nothing new. We combined price, discount and fee into one final price.

## What we built

Most of the work went into the columns (features), not the models. In the end each row has about 130 columns, built the same way for train and test, and none of them uses the answer.

**Listening history.** For each person and the concert's artist we counted plays, saved songs, plays that came from a search, how much of each song was heard, and how many days ago they last played the artist. We also counted plays over the last 3, 7, 14 and 30 days, because interest last week says more about a purchase next week than interest in July. A person with no history gets blanks here, not zeros, because having no data isn't the same as never listening.

**Ticket and user.** The final price compared with what the person usually pays, the days left before the show compared with how early they usually book, the distance from home to the venue, whether they searched for travel to that city and when they'd arrive, the wishlist, and visits to the concert's page.

**Comparing the five offers.** Since everyone sees all five concerts, we also ranked each concert against the person's other four (which artist they play most, which is cheapest, which is closest). The idea was to let the model spot each person's favourite.

The strongest signal by far was saved songs. Among people with listening history, the buy rate is 8% when they saved no song of the artist, 38% with one, 61% with two and 98% with eight or more. The concert a person plays the most gets bought 70% of the time.

For models we went from simple to more powerful: Logistic Regression, Random Forest and Extra Trees, then gradient boosting (HistGradientBoosting, LightGBM, CatBoost, XGBoost). Boosting won. The final recipe averages LightGBM (400 small trees, learning rate 0.03) and CatBoost (700 trees, depth 6) 50/50.

Two things mattered for honest scores:

- **Keeping each person together.** If we split rows at random, the same person could land in both training and validation, and the score would look better than it really is. We used GroupKFold with the person as the group, so every row is checked by a model that never saw that person.
- **Choosing the cut-off.** The models give a probability, and we have to turn it into yes or no. With F1, 0.5 isn't automatically the best cut-off. We tried every cut-off from 0.30 to 0.55, smoothed the results so we wouldn't pick a lucky spike, and landed on 0.42.

## How the score improved

"Held-out F1" is our own score on people the model didn't train on. The Kaggle score is on the test people.

| Version | What changed | Held-out F1 | Kaggle F1 |
|---|---|---|---|
| Baseline | Say "buy" for everyone | 0.503 | |
| v1 | 32 columns, Random Forest | 0.789 | |
| v2 | Same columns, gradient boosting | 0.803 | |
| v3 notebook | About 130 columns with saved songs, LightGBM | 0.845 | 0.84348 |
| v3 script | Five models stacked together | 0.8465 | 0.84751 |
| v4 (final) | LightGBM + CatBoost blend | 0.846 | **0.84819** |

Our earliest Kaggle submissions (Logistic Regression 0.581, Random Forest 0.600, Gradient Boosting 0.625, CatBoost 0.807, a simpler LightGBM 0.836) came before we kept proper records, so we don't know exactly which columns they used.

## What we learned

The columns mattered far more than the model. With the same LightGBM, going from ticket columns only to everything raised held-out F1 from 0.586 to 0.845, and saved songs alone added almost 0.05. Switching from a random forest to boosting on the same columns added about 0.014. Tuning and blending added around 0.001 each.

That last point surprised us a bit. We spent a while on the five-model ensemble in v3, and it only beat a single LightGBM by about 0.001. The score also moves by about 0.003 just depending on which people end up in the validation part, so a lot of the small gains we chased were noise. That's why v4 is deliberately simpler: two models, averaged.

Not everything worked. Comparing the five offers added nothing (0.8461 to 0.8453), though we kept those columns since they didn't hurt. Near the end we tested 10 extra saved-song columns on the final model; over five different splits of people the average change was -0.0005, so we left v4 as it was.

If we had more time, we'd work on people with no listening history. They're 12.7% of rows and the model is clearly weaker on them (F1 about 0.79 against 0.86 for everyone else).

## What's in this repo

| File | What it is |
|---|---|
| `concert_pipeline_v4.ipynb` | **The final pipeline.** Builds features, validates, picks the cut-off and writes `submission_v4.csv`. |
| `train_ensemble.py` | The feature code (and the v3 five-model ensemble). The v4 notebook calls it to build `cache/features.pkl`. |
| `concert_pipeline.ipynb` | v3 notebook: the column-group and model comparisons quoted above. |
| `feature_engineering.ipynb`, `modelling.ipynb`, `model_search.ipynb` | Earlier work (v1 and v2). |
| `save_features.py`, `test_save_features.py`, `save_features_screen.json` | The extra saved-song test and its result (no gain). |
| `submission_v4.csv` | Our final Kaggle submission. Older submissions are kept next to it. |
| `artifacts/` | Saved files from the early feature work. |
| `app/`, `export_app.py`, `test_app.py` | A small web app for exploring the model (see below). |
| `interview_prep.md` | Our notes for explaining the project. |

We also wrote a short report (a Word document) that goes into more detail. It isn't stored in this repo.

## Running it

You need Python 3.11 and the data files (`train.csv`, `test.csv`, `music_app.json`, `sample_submission.csv`) in the project folder.

```
pip install numpy pandas scipy scikit-learn lightgbm catboost xgboost jupyter
jupyter notebook concert_pipeline_v4.ipynb
```

Run the notebook top to bottom. The feature step takes about 10 seconds, and the whole thing ends by writing `submission_v4.csv`.

## The app

We also made a small Streamlit app on top of the final LightGBM model. You pick a person from the test set and it shows their chance of buying each of the five concerts, plus a chart of the main reasons behind each prediction (for example "Saved tracks by this artist: 12"). You can move the cut-off and watch the predictions change.

```
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

The model files the app needs are already in `app/`. If you change the model, `python export_app.py` rebuilds them, and `python -B test_app.py` checks the app still works.

## A note on the scores

Our held-out F1 is probably a little optimistic, because we picked the 0.42 cut-off using the same predictions we scored. Kaggle's 0.848 on people we never saw is close to our 0.846, so we think the optimism is small.
