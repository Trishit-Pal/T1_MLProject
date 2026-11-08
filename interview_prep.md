# Interview guide: concert ticket feature table

This note follows `feature_engineering.ipynb`. That notebook builds the table that later models use. It does not fit a model. It does not write a Kaggle submission. `modelling.ipynb` scores three models and writes `submission.csv`. `model_search.ipynb` scores six models and writes `submission_v2.csv`. The feature notebook saves `artifacts/train_features.csv` and `artifacts/test_features.csv`. It also saves the fitted scaler and the PCA.

Read the note in order. Each step says what we saw, what we did, and why.

---

## 1. The task in one minute

A ticketing company wants to know who will buy a concert ticket in a short window.

- One row is one person and one concert.
- `buy` is 1 if that person bought a ticket in the seven days that start at midnight on 1 October 2026. Otherwise `buy` is 0.
- The decision time is the same for every row: `prediction_at` = 1 October 2026, 00:00 UTC.
- Ticket sales opened on 28 September 2026. That date is also the same on every row.
- We may use anything known at that midnight. We may not use the purchase itself. We may not use anything that happens after it.

Train has 30,000 rows: 6,000 people, and each person has all five concerts. Test has 20,000 rows: 4,000 other people, again five concerts each. No person is in both files. No `row_id` is in both files.

In train, 10,086 rows are buys and 19,914 are not. The buy rate is 33.62%. A guess of "no" on every row is right on 66.38% of rows. That is the bar a model has to beat if the score is plain accuracy.

The feature notebook ends with a numeric table:

- Train: 30,000 rows and 35 columns (`row_id`, `user_id`, 32 features, `buy`).
- Test: 20,000 rows and 34 columns (the same columns, without `buy`).

`row_id` and `user_id` are labels for joining and for splitting. They are not inputs. The id itself does not say whether someone buys.

---

## 2. What data we had

Three files.

### Concert tables: `train.csv` and `test.csv`

Test has the same columns as train, except it has no `buy`.

Each row carries four kinds of facts.

**Who the person is**

| Column | What it is |
| --- | --- |
| `row_id` | Id of this person-concert row |
| `user_id` | The person. Same person on five rows |
| `music_app_user_id` | Their music-app account, when we have it |
| `age` | Age in years, from 18 to 65 |
| `education` | `secondary`, `undergraduate`, or `postgraduate` |
| `spending_capacity_band` | A 1-to-5 band. 5 means they can spend more |
| `home_city`, `home_lat`, `home_lon` | Where they live |
| `stated_favourite_genre` | The genre they said they like. Sometimes blank |
| `past_purchase_count` | How many tickets they bought before |
| `first_timer` | 1 if they never bought before |
| `typical_ticket_spend` | What they usually pay. Blank for first-timers |
| `usual_booking_lead_days` | How many days before a show they usually book. Blank for first-timers |

**Which concert**

| Column | What it is |
| --- | --- |
| `concert_id`, `artist_id`, `artist_name` | The show |
| `genres` | The artist's genres, joined with `\|`, for example `pop\|alternative` |
| `venue_city`, `venue_lat`, `venue_lon` | Where the show is |
| `concert_at` | When the show starts |
| `sale_opened_at` | When tickets went on sale. Always 28 September 2026 |
| `prediction_at` | The prediction time. Always 1 October 2026 |
| `ticket_price`, `booking_fee`, `discount_pct` | Price, fee, and a discount of 0, 10, or 20 percent |

There are only five shows. Each one has 6,000 training rows and one artist in one city.

| Concert | Artist | City | Show time |
| --- | --- | --- | --- |
| C01 | Kendrick Lamar | Paris | 25 October 2026, 20:00 |
| C02 | Olivia Rodrigo | Lyon | 10 November 2026, 20:00 |
| C03 | Taylor Swift | Bordeaux | 26 November 2026, 20:00 |
| C04 | Tame Impala | Lille | 12 December 2026, 20:00 |
| C05 | SZA | Nantes | 28 December 2026, 20:00 |

Home cities are wider than venue cities. People live in Bordeaux, Lille, Lyon, Nantes, Paris, Rennes, Strasbourg, or Toulouse. Shows are only in the first five of those. Someone in Rennes, Strasbourg, or Toulouse always has to travel.

**What they did on the ticket site, before the prediction time**

| Column | What it is |
| --- | --- |
| `event_page_visits_7d` | How many times they opened this event page in a recent 7-day window. Sometimes blank |
| `wishlisted` | 1 if this show is on their wishlist |
| `travel_search_city` | A city they searched for travel to. Blank on most rows |
| `travel_search_arrival` | The arrival date in that search. Blank on the same rows |

### Listening history: `music_app.json`

This file is the music app, not the ticket site.

- `history_ends_before` is 1 October 2026, 00:00 UTC. The newest play in the file is 30 September 2026, 22:12 UTC. The oldest is 3 July 2026. So the listening history stops before the week we predict.
- The catalog has 11 genres and 16 artists. Only five of those artists have a concert in this project. The other plays still matter. They tell us what else the person listens to.
- There are 9,432 accounts: 8,746 `active`, 379 `empty`, 307 `missing`.
- An `active` account has sessions and plays. An `empty` account and a `missing` account both have zero sessions. The app still uses two different labels, so we kept them as two different flags.
- There are 551,901 plays. About 36% are saved. Sources are only `search` (377,320) and `autoplay` (174,581). No track has length 0.
- Each play has a time, an artist, a genre, milliseconds heard, track length, source, and a saved flag.

On the training rows, the music-app link looks like this:

| Situation | Training rows |
| --- | --- |
| Active account, listening we can use | 26,180 |
| Id is blank, so the person is unlinked | 1,695 |
| Account exists and is labelled empty | 1,190 |
| Account exists and is labelled missing | 935 |

Every non-blank music-app id in train is in the JSON. The blank ids are the unlinked people. Train has 5,661 distinct music-app ids, and all of them match.

---

## 3. What we understood before building columns

These checks use train only. Test has no `buy`, so a chart of "who buys" cannot be drawn on test. The charts are a check. They are not features.

**Buying is common enough to matter, and uneven.**

About one row in three is a buy. The five shows are not equal:

| Artist | Buy rate |
| --- | --- |
| Tame Impala | 28.2% |
| Olivia Rodrigo | 31.7% |
| Kendrick Lamar | 32.9% |
| SZA | 36.5% |
| Taylor Swift | 38.8% |

The show itself is a real signal. That is why the concert id becomes its own columns later.

**Money capacity lines up with buying.**

| Spending band | Buy rate |
| --- | --- |
| 1 | 24.9% |
| 2 | 30.8% |
| 3 | 34.6% |
| 4 | 37.8% |
| 5 | 40.6% |

A higher band goes with a higher buy rate, in a clean step. We kept the band as a number.

**Interest on the site lines up with buying.**

- Wishlisted rows buy 42.7% of the time. Other rows buy 31.9% of the time.
- Same-city rows are 15.0% of train. They buy 41.2% of the time. Other-city rows buy 32.3% of the time.
- A larger discount goes with a slightly higher buy rate: 32.5% at 0%, 35.0% at 10%, 37.3% at 20%.

**Page visits line up with buying, until the counts get tiny.**

| Visits in the window | Rows | Buy rate |
| --- | --- | --- |
| blank | 863 | 30.8% |
| 0 | 16,128 | 29.3% |
| 1 | 9,305 | 37.0% |
| 2 | 2,908 | 43.8% |
| 3 | 654 | 49.1% |
| 4 | 120 | 45.8% |
| 5 | 21 | 66.7% |
| 6 | 1 | 100% |

From 0 to 3 visits, the buy rate rises. At 4 it dips a little. At 5 and 6 the groups are too small to trust. One person with 6 visits bought a ticket. That is an anecdote, not a rule.

A blank visit rate (30.8%) is close to the zero-visit rate (29.3%). It is still a different situation. We kept a flag so the model can tell them apart. We then filled the blank count with 0 so the column is numeric.

**Some fields barely move the buy rate.**

- Education changes the buy rate by 0.92 points (secondary 33.2%, undergraduate 33.7%, postgraduate 34.1%).
- Age and `buy` have correlation 0.0068. That is almost no straight-line link.
- Past purchase count and `buy` have correlation about -0.03. The count still stays in the table. "How many times they bought" is a different fact from age. First-timers (count 0) buy a bit more often (36.7%) than people who bought before (32.5%).

**Some fields are copies of each other.**

- `first_timer` is 1 on exactly the rows where `past_purchase_count` is 0. There are 8,240 of those rows.
- On those same rows, `typical_ticket_spend` and `usual_booking_lead_days` are blank. We checked this. The blank-spend rows and the first-timer rows are the same rows. The blank-lead rows are the same rows again.
- `ticket_price` and `booking_fee` have correlation 1.0. The fee is a fixed fraction of the listed price. Two columns would tell the model the same fact twice.
- Among people with listening history, raw search-plays of an artist correlate 0.964 with total plays of that artist. Session count correlates 0.966 with the user's total plays.

---

## 4. Problems in the data, and what we did about each one

Work through these in this order. Each one is a question an interviewer can ask.

### 4.1 A blank is its own fact

Travel city and travel arrival are blank on 75.0% of train rows (74.8% of test). Page visits are blank on 2.9% of train (3.2% of test). Favourite genre is blank on 15.4% of train (13.9% of test). The music-app id is blank on 5.7% of train (5.7% of test).

A fill of every blank with 0 would say "they did not do it." Sometimes the truth is "we do not know."

What we did:

- Visits: `visits_missing` = 1 when the count is blank, then the count is filled with 0.
- Favourite genre: `genre_match_unknown` = 1 when it is blank. `genre_match_yes` = 1 only when the stated genre is one of the concert's genres.
- Travel: `has_travel` = 1 when a city was searched. If there is no search, the arrival gap is filled with 0 later, and `has_travel` still says there was no search.
- Music app: a blank id becomes status `unlinked`.

### 4.2 First-timers have no spending history

27.5% of train rows are first-timers. They have no typical ticket spend and no usual booking lead. Those two blanks are the same rows.

We still want a price feature and a timing feature for everyone else. For first-timers, a division by typical spend is impossible. A subtraction of a usual lead is also impossible.

What we did:

- `spend_missing` = 1 on those rows.
- `price_vs_typical` and `lead_gap` are filled later with the **training** median, so every row is numeric.
- We also built `lead_missing`. It was identical to `spend_missing` on train and on test, so we did not save it. One flag carries that fact.

`past_purchase_count` stays. It is 0 for first-timers and a real count for everyone else. `first_timer` itself is not in the final table. It is the same as "past purchases = 0", and `spend_missing` already marks those rows.

### 4.3 Three ways to have no listening history

A person can be unlinked (no id), empty, or missing. Empty and missing both have zero sessions. The labels still differ, so we did not merge them.

What we did:

- `listening_observed` = 1 only for `active`.
- `status_empty` and `status_missing` are two 0/1 columns.
- Unlinked is the remaining case: both status flags are 0, and `listening_observed` is 0. We did not add a third flag. Two flags already identify the third case. A third flag would copy "the other two are off" among people with no listening.

### 4.4 Ids had to be cleaned before the join

A blank id is not an account. The text `"nan"`, `"None"`, `"<NA>"`, or an empty string is not a real music-app id. A join on the raw text can fail to match. It can also match the wrong way.

`clean_id` strips spaces and turns those placeholders into a real blank. We ran it on the concert tables and on the listening tables before the merge.

### 4.5 Price was stored twice

Listed price and booking fee move together perfectly. A discount of 0, 10, or 20 percent changes what the person actually pays.

What we did: one net price,

`net price = ticket price × (1 − discount/100) + booking fee`.

Then `price_vs_typical = net price / typical ticket spend`. A ratio says whether this show is expensive **for this person**. A raw price of 90 is cheap for someone who usually spends 200. It is expensive for someone who usually spends 40.

`discount_pct` is still saved on its own. The ratio already uses the discount. The discount percent is also a small separate signal. The buy rate rises a little as the discount rises.

### 4.6 Age and education did not help

We left both out of the saved table. The charts showed almost no change in the buy rate. Extra columns that do not move the target make some models noisier. Distance-based models such as k-nearest neighbours are the clearest case.

### 4.7 Some listening counts were copies

We built raw search counts and session counts, measured them, and left the copies out of the final table.

- Artist search count vs artist play count: correlation 0.964. We kept `art_search_share` (search plays divided by plays of that artist) instead of the raw search count. The share says *how* they found the artist. The play count already says *how much* they listened.
- Session count vs total plays: correlation 0.966. We kept total plays. Sessions were almost the same story.

### 4.8 Five concert flags would add up to 1

Every row is exactly one of C01–C05. Five flags in a linear model add to 1 on every row. The model then cannot separate "which show" from a constant. We left C01 out. C01 is Kendrick Lamar in Paris, the soonest show. The other four flags are 0 on a C01 row, so C01 is the comparison case. The buy-rate gaps above are why the show is encoded at all.

### 4.9 "Never played this artist" is different from "no app data"

For an **active** user who never played this concert's artist, a blank play count means zero plays. We filled those counts with 0. Days since the last play cannot be computed. We set that value to one day older than the oldest play in the whole file (`never_recency_days`). "Never" is then older than every real play, which is what we want.

For a user who is **not** active, we set the listening fields back to blank. A zero there would pretend we watched them listen and saw nothing.

### 4.10 Listening scores of 0 needed a marker

PCA (principal component analysis) packs many columns into a few scores. After scaling, 0 means "the average active listener." People with no history are not average listeners. Their six PCA scores are still set to 0 so the column is numeric. `listening_observed` stays beside the scores. The model can then learn that this 0 means "no history."

### 4.11 A zero-length track would break completion

Completion is milliseconds heard divided by track length. A length of 0 would make that division fail. The code replaces a 0 length with a blank before dividing. In this file no track has length 0 (551,901 tracks checked). The guard is there so a later file cannot crash the same step.

### 4.12 The clock must be frozen

We fixed three timestamps and used them everywhere:

- Snapshot: 1 October 2026, 00:00 UTC. This is the prediction time.
- Last 7 days: plays on or after 24 September 2026.
- Last 30 days: plays on or after 1 September 2026.

Recency is days from the last play of that artist to the snapshot. Recent plays can matter more than plays from July. We checked that the newest play is before the snapshot. These windows do not include the outcome week.

---

## 5. What we did, step by step

Every step from here runs on train and on test in the same way. `buy` is never used to build a column. If a number is learned (a median, a mean, a scale, a PCA direction), it is learned on train and then applied to test.

### Step 1. Load the concert tables

We read `train.csv` and `test.csv`.

We saw 30,000 × 32 and 20,000 × 31, and a buy rate of 0.3362.

We did this first so every later check has a known starting size. If a merge multiplies rows, we will notice.

### Step 2. Look at train before any new column

We plotted four pictures:

1. How many rows are buys and non-buys.
2. Buy rate by artist.
3. Buy rate by page-visit count, with blank as its own bar.
4. The share of blanks in the music-app id, favourite genre, typical spend, page visits, and travel city.

We printed two checks. Travel city is blank on 75% of rows. Typical spend is blank on the same rows as `first_timer` = 1.

Why: decide which blanks are structural, and see that the five shows differ, before writing feature code.

### Step 3. Turn the music JSON into flat tables

The JSON is nested: account, then sessions, then tracks. Models need rows and columns.

For each account we stored:

- the id
- `activity_status`
- `user_n_sessions`, the number of sessions

For each track we stored artist, genre, time, milliseconds heard, track length, source, and saved.

Then we added simple 0/1 fields we can sum:

- `is_search`: source is `search`
- `is_saved`: the track was saved
- `is_7d`: played on or after 24 September 2026
- `is_30d`: played on or after 1 September 2026
- `completion`: fraction of the track that was heard

Why flags: "sum of a 0/1 column" is a count. That is easier to check than a filter inside every aggregation.

### Step 4. Summarise plays by user and artist

For each music-app id and artist id we computed:

| Column | Meaning |
| --- | --- |
| `art_plays` | How many times they played this artist |
| `art_search` | How many of those plays came from search |
| `art_saved` | How many of those plays were saved |
| `art_completion` | Average fraction of the track heard |
| `art_plays_7d` | Plays of this artist in the last 7 days |
| `art_plays_30d` | Plays of this artist in the last 30 days |
| `art_recency_days` | Days from their last play of this artist to 1 October 2026 |

Why this grain: the concert row is "this user, this artist." The useful listening fact is how this person treats **this** artist. It is not only how much they listen in general.

### Step 5. Summarise the whole user, and plays by genre

Per user, over all artists:

- `user_total_plays`
- `user_search_share` = search plays / all plays
- `user_save_rate` = saved plays / all plays

These are joined onto the account table, which also has status and session count.

Per user and genre we counted `genre_plays`. This table is not a concert row. It is a lookup. A concert has several genres, so we need the genre counts separate until we attach them.

Why shares: 10 search plays out of 10 is one kind of listener. 10 search plays out of 1,000 is another. The raw count hides that.

### Step 6. Clean ids and check the clock

We cleaned ids on the listening tables and on the artist id.

We computed `never_recency_days` as the age of the oldest play, plus one day.

We printed the newest play time and checked that it is before 1 October 2026.

Why: a play after the prediction time would leak the future into the features. The file's own `history_ends_before` says the history stops at the prediction time. The maximum time checks that the history stops before the prediction time.

### Step 7. Check which raw columns are worth keeping

Four more train-only pictures:

1. Ticket price against booking fee. The points sit on a straight line. Fee follows price.
2. Buy rate by spending band. It rises with the band.
3. Buy rate by education. The bars barely move.
4. Buy rate for wishlisted vs not, and same city vs other city. Both splits move the rate.

We printed the education spread (0.0092) and the age correlation (0.0068). We then left age and education out of the table.

Why do this before the big build: a dropped column is easier to explain if the picture comes first.

### Step 8. Start the feature tables, and attach listening

We copied train and test. From this cell downward, a re-run should start again here. Otherwise we stack columns twice.

We cleaned `music_app_user_id` and `artist_id` on both copies.

We left-joined account stats on the music-app id. We then left-joined artist stats on the music-app id and the artist id.

Why a left join: every concert row must survive. If someone has no listening row, the listening columns become blank. An inner join would delete those people.

Why the row count must stay 30,000 and 20,000: each person-artist pair should match at most one summary row. A jump in row count would mean the summary was not unique.

### Step 9. Mark listening status, and build genre share

`app_status` is the account status, or `unlinked` when that status is blank.

`listening_observed` is 1 only when status is `active`.

`genre_share` is built like this:

1. Split the concert genre string on `|`.
2. One row per genre on that concert. If the same genre appeared twice, keep it once.
3. Look up how many times this user played that genre.
4. Add those genre counts for the concert.
5. Divide by the user's total plays.

Example: the concert is `pop|alternative`. The user has 50 plays, of which 20 are pop and 10 are alternative. Genre share is 30/50 = 0.6.

A single play has one genre, so adding the concert's genres does not count the same play twice.

Why: "I listen to this artist's genres" can be true even when they rarely play this exact artist. Artist plays and genre share answer two different questions.

### Step 10. Fill listening columns in two different ways

If the user is active and a count is blank, the count becomes 0. That blank means "this active user has no row for this artist," which means zero plays. The same rule sets completion to 0 and genre share to 0. It sets recency to `never_recency_days`.

`art_search_share` is search plays divided by artist plays, and only when artist plays are above 0. An active user with zero plays of this artist gets share 0.

If the user is not active, every listening column is set back to blank. The zeros from a failed join must not look like real zeros.

Columns treated this way:

- artist plays, search count, saves
- 7-day plays, 30-day plays, search share
- completion, recency, genre share
- total plays, the user's search share, save rate, and session count

### Step 11. Price and timing

For every row:

- `net_price` as in section 4.5.
- `spend_missing` = 1 when typical spend is blank.
- `price_vs_typical` = net price / typical spend. This is blank for first-timers until the later fill.
- Days until the show = concert time minus prediction time, in days. C01 is about 25 days away. C05 is about 89 days away. The show dates differ, so this number differs by concert. The prediction date does not.
- `lead_gap` = those days minus the user's usual booking lead. A positive gap means the show is farther away than they usually book. A negative gap means it is closer than they usually book.
- `lead_missing` was computed here and dropped after the check in step 15.

Why a gap, rather than the raw lead: "they usually book 10 days ahead" means something only next to this show's distance. The raw lead has no show to compare with.

### Step 12. Distance and travel

`dist_km` is the straight-line distance on a sphere between home and venue (the haversine formula, Earth radius 6,371 km). Latitude and longitude stay out of the final table. The distance is the fact we wanted from them.

`same_city` is 1 when home city equals venue city. Distance and same-city are both kept. A few kilometres inside a city, and a trip from another city, are different decisions. Same-city already showed a higher buy rate (41% vs 33%).

Travel becomes three fields:

- `has_travel`: they searched a city.
- `travel_match`: that city is the venue city.
- `arrival_gap_days`: arrival date minus concert date, in days. Near 0 means they looked at arriving around the show.

Why both `has_travel` and `travel_match`: a search for some city is not the same as a search for the city of this show.

### Step 13. Visits, wishlist, and ranks inside the user

We set `visits_missing` before filling blank visits with 0. Order matters. If we filled first, we could no longer see which zeros were original blanks.

`wishlisted` is stored as 0/1.

Then, inside each `user_id`:

- `play_rank`: rank of `art_plays`, highest plays gets rank 1.
- `price_rank`: rank of `net_price`, cheapest gets rank 1.
- `genre_share_rank`: rank of `genre_share`, highest share gets rank 1.

Ties use the average rank.

Why ranks: every person has exactly five rows, one per show. The model can use "this is the artist they play most, among the five shows" as well as the raw count. A person who plays every artist a lot looks one way in the rank. A person who plays only one artist looks different. We still keep the listening scores.

### Step 14. Yes/no flags

- `status_empty`, `status_missing` as in section 4.3.
- `genre_match_yes`, `genre_match_unknown` as in section 4.1.
- `concert_C02`, `concert_C03`, `concert_C04`, `concert_C05`. C01 is the case with all four equal to 0.

Why 0/1 columns: artist name and city are text. The models for this table need numbers. Those models are logistic regression, k-nearest neighbours, and a random forest. With only five shows, one flag per show is simple and complete. We do not need a separate city flag. Each show has one city. City, artist, and concert id are the same split.

### Step 15. Measure the copies, then leave them out

On active training rows we printed:

- artist search count vs artist plays: correlation 0.9644
- session count vs total plays: correlation 0.9664
- `lead_missing` equals `spend_missing` on train and on test: true

Those columns were built so we could test them. They are not in the saved feature list.

Also left out of the saved table, with the reason:

| Left out | Why |
| --- | --- |
| `buy` on the test file | Test has no labels |
| `age`, `education` | Almost no link to buying |
| `first_timer` | Same rows as past purchases = 0, and `spend_missing` marks them |
| `ticket_price`, `booking_fee`, `net_price` | Fee copies price. The kept signal is `price_vs_typical`, plus `discount_pct` |
| Raw lat/lon and city names | Replaced by `dist_km` and `same_city` |
| Artist name, genre text, concert id text | Replaced by genre share, genre match, and the four concert flags |
| `sale_opened_at`, `prediction_at` | Same value on every row, so they cannot separate buyers from non-buyers |
| Raw listening counts | Replaced by six PCA scores, except the `listening_observed` flag |
| `art_search`, `user_n_sessions`, `lead_missing` | Copies of columns we kept |
| `row_id`, `user_id` as predictors | Kept in the file for joins and for grouped splits, not as model inputs |

### Step 16. Scale the listening columns and make six scores

Eleven listening fields go into the compression, and only on rows with `listening_observed` = 1:

- `art_plays`, `art_plays_7d`, `art_search_share`, `art_saved`
- `art_plays_30d`, `art_completion`, `art_recency_days`, `genre_share`
- `user_total_plays`, `user_search_share`, `user_save_rate`

Large counts go through `log1p` first (the log of 1 + the count): plays, 7-day plays, saves, 30-day plays, and total plays. A few very heavy listeners would otherwise dominate the scale. Shares, completion, and recency are already on a limited scale, so they are not logged.

Then:

1. The notebook fits `StandardScaler` on train active rows only. Each column becomes "how many training standard deviations from the training mean."
2. The notebook fits PCA on those scaled training rows only, with 6 components. Six was chosen in earlier exploration. This notebook checks how much variance those six keep.
3. The same scaler and the same PCA are applied to test. Test does not change the means, the scales, or the directions.

The saved PCA variance shares are:

| Score | Share of scaled variance |
| --- | --- |
| pc1 | 44.3% |
| pc2 | 13.7% |
| pc3 | 9.5% |
| pc4 | 8.0% |
| pc5 | 6.8% |
| pc6 | 5.5% |
| **Total** | **87.8%** |

Why PCA here: the eleven fields move together. Plays, recent plays, and saves all rise for a keen fan. PCA builds six new scores. Those scores do not repeat each other. They still keep most of the information. Fewer columns are easier for logistic regression. They also stop the same habit being counted many times.

Why scale before PCA: PCA looks at variance. A column of play counts has a much larger spread than a share between 0 and 1. Without scaling, play counts would dominate every score.

Rows with no listening stay at score 0. After scaling, 0 is the average active listener. `listening_observed` records that these rows had no history.

The notebook saves the scaler and the PCA as `artifacts/listening_scaler.joblib` and `artifacts/listening_pca.joblib`. A later notebook can apply the same transform. It can also explain the same six scores.

### Step 17. Fill the remaining blanks with train numbers

Learned on train, applied to train and test:

| Column | Fill | Why this number |
| --- | --- | --- |
| `price_vs_typical` | Training median | A typical price ratio, for first-timers who have no usual spend. `spend_missing` still marks them |
| `lead_gap` | Training median | Same reason for the booking-lead gap |
| `arrival_gap_days` | 0 | No travel search. `has_travel` separates this from a real arrival on the concert day |
| `play_rank` | 3 | The middle rank of five shows, when plays are blank |
| `genre_share_rank` | 3 | The middle rank of five shows, when genre share is blank |

`price_rank` does not need a fill. Net price exists on every row.

The training median on test is deliberate. A new median on test would let the test file define the feature. The feature would then shift when the test set changed.

### Step 18. Save the table

Saved columns, in order:

`row_id`, `user_id`, then:

1. `pc1` to `pc6`: listening scores
2. `listening_observed`
3. `spending_capacity_band`
4. `past_purchase_count`
5. `discount_pct`
6. `price_vs_typical`
7. `spend_missing`
8. `lead_gap`
9. `dist_km`
10. `same_city`
11. `has_travel`
12. `travel_match`
13. `arrival_gap_days`
14. `wishlisted`
15. `event_page_visits_7d`
16. `visits_missing`
17. `play_rank`
18. `price_rank`
19. `genre_share_rank`
20. `status_empty`
21. `status_missing`
22. `genre_match_yes`
23. `genre_match_unknown`
24. `concert_C02`
25. `concert_C03`
26. `concert_C04`
27. `concert_C05`

Train also has `buy`. That is 6 scores + 26 other features = 32 features, plus the two ids, plus `buy` on train.

We checked the saved shapes: train 30,000 × 35, test 20,000 × 34.

---

## 6. How this work was evaluated

The feature notebook checked the data and the features. `modelling.ipynb` then scored three models on that table. `model_search.ipynb` scores six models on the same table. Section 7 has both scorecards.

### Checks we already ran

| Check | Result | What it told us |
| --- | --- | --- |
| Shapes | 30,000 and 20,000 rows, five rows per person | The join did not duplicate people |
| No shared users or row ids | Overlap is 0 | Train and test are different people |
| Blank rates | Travel ~75%, spend and lead ~27%, genre ~15%, music id ~6%, visits ~3% | Where a flag is needed |
| Spend blank vs first-timer | Same rows | One blank flag is enough |
| Lead blank vs spend blank | Identical on train and test | Drop `lead_missing` |
| Price vs fee | Correlation 1.0 | One price story, not two columns |
| Age, education | Correlation 0.0068, education spread 0.9 points | Leave them out |
| Search count, session count | Correlations 0.96 and 0.97 with plays | Leave the copies out |
| Newest play | Before 1 October 2026 | Listening does not include the outcome week |
| Group buy rates | Band, artist, wishlist, same city, visits, discount | Which fields are worth encoding |
| PCA | 6 scores keep 87.8% of scaled listening variance | Six is enough to carry most of that block |

The pictures compare the **average buy rate** in a group. They are not proof that a field causes a purchase. They are a reason to keep or drop a column.

### Rules the model notebook followed

The feature table is the input. These are the rules `modelling.ipynb` followed.

**Split by person, not by row.** Each person has five rows. Those rows share an age band, a home city, spending, and listening. A random split could put four of someone's shows in training and one in the held-out fold. The model would already have seen that person. The notebook uses `GroupKFold` with 5 folds on `user_id`. `GroupKFold` holds out whole people, not single rows. The test set already follows the same rule. Its 4,000 people are new.

**Fit the model scaler inside the training fold.** Logistic regression and k-nearest neighbours have a scaler inside the pipeline. Each fold fits that scaler on the training people of that fold only. The feature notebook fit the listening PCA once, on all of train. It also fit the fill-in medians once, on all of train. They do not use `buy`. The model notebook does not fit them again inside every fold.

**Do not build features with `buy`.** The notebook does not. The concert flags say which show it is. They do not contain the buy rate.

**Report the scores the notebook printed.** The notebook reports F1, ROC-AUC, precision, recall, and a confusion matrix. F1 balances precision and recall on the yes/no answers. ROC-AUC asks whether a buyer gets a higher probability than a non-buyer. The search uses ROC-AUC, so the cutoff is not silently 0.5. The cutoff is the probability above which the model says "buy." It is chosen afterwards, on the held-out probabilities, for the best F1. A guess of "no" on every row scores 66.4% accuracy and finds zero buyers. Its F1 is 0.

**Compare with one baseline.** The baseline that ran is "always say buy." Its F1 is 0.503.

**Which models ran.**

- Logistic regression. The concert flags leave C01 out. The pipeline scales the columns inside each fold. The coefficients are on those scaled columns.
- k-nearest neighbours. Kilometres, 0/1 flags, and ranks are scaled first. Distance would be meaningless if they shared one raw scale. The notebook chooses k on the grouped held-out folds, not on the test file.
- Random forest. It splits on one column at a time, so it is not scaled. It uses 300 trees.
- LDA was not run in `modelling.ipynb`. `model_search.ipynb` does run it. That notebook also runs extra trees and histogram gradient boosting.

**A leakage example you should be able to say out loud.** Suppose we ranked artists by their train buy rate. Suppose we stored that rate as a feature, using all 30,000 rows. Suppose we also scored the model on those same rows. The feature would contain the answer. A play from 5 October is the same mistake if it predicts a purchase on 2 October. We froze the clock at 1 October. The maximum time checks that the history stops before the prediction time.

---

## 7. How the models were built and scored

`modelling.ipynb` reads the saved feature tables. It does not rebuild features. The score we submit on is F1. The last step turns a probability into a yes or a no.

### Why the folds keep a person together

Each person has five rows. Those rows share a home, a spending band, and a listening history. A random split could fit on four of someone's shows and score the fifth. The model would already know that person. `GroupKFold` with 5 folds holds out whole people: 1,200 people per fold, all five of their rows. The 4,000 test people are already new.

### Why the search uses ROC-AUC, and F1 comes after

ROC-AUC only asks whether a buyer gets a higher probability than a non-buyer. It does not depend on a cutoff. F1 does. If the search had optimised F1, sklearn would have used a cutoff of 0.5 without saying so. We searched on ROC-AUC. We then swept the cutoff from 0.05 to 0.95 on the held-out probabilities.

The grids were small:

- Logistic regression, after a scaler: `C` in {0.01, 0.1, 1, 10}. Best was `C` = 10, ROC-AUC 0.894.
- k-nearest neighbours, after a scaler: 15, 31, 51, or 101 neighbours, uniform or distance weights. Best was 51 neighbours with distance weights, ROC-AUC 0.887.
- Random forest, no scaler: at least 10, 20, or 50 rows in a leaf, and either `sqrt` or half of the columns at each split. 300 trees. Best was a leaf of at least 10 rows and half the columns, ROC-AUC 0.923.

A forest looks at one column at a time. Kilometres and 0/1 flags can share the table. Logistic regression and k-nearest neighbours compare columns by size. They get a `StandardScaler` in the pipeline. The six listening scores were already centred. Scaling them again does no harm.

### The scorecard

Held-out probabilities come first. The cutoff with the best F1 comes second. "Always say buy" is the F1 bar. "Always say no" scores 0, because it finds no buyers.

| Model | ROC-AUC | Cutoff | F1 | F1 at 0.5 | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| Random forest | 0.923 | 0.43 | 0.789 | 0.780 | 0.764 | 0.815 |
| Logistic regression | 0.894 | 0.40 | 0.752 | 0.731 | 0.715 | 0.792 |
| k-nearest neighbours | 0.887 | 0.36 | 0.733 | 0.690 | 0.664 | 0.816 |
| Always say buy | 0.500 |  | 0.503 |  | 0.336 | 1.000 |

Every cutoff is below 0.5. Buyers are 33.6% of rows, and F1 rewards finding them. The best cutoff trades a few false alarms for more true buyers. At 0.5 the forest F1 drops from 0.789 to 0.780. For logistic regression the drop is larger, from 0.752 to 0.731.

The forest leads by 0.037 F1. The rule was: if two models are within 0.005, keep the simpler one. They are not that close, so the submission is the forest. On the held-out rows, at cutoff 0.43:

|  | Predicted no | Predicted buy |
| --- | --- | --- |
| Truly no | 17,379 | 2,535 |
| Truly buy | 1,871 | 8,215 |

The search already refit the chosen model on all 6,000 people. Apply the cutoff 0.43 to the test probabilities and write `submission.csv`. The file has 20,000 rows, in the same `row_id` order as the sample file. It predicts a buy on 35.6% of test rows. Train is 33.6%. Those two rates being close is a sanity check, not a score.

### What the models are using

`pc1` is the first listening score. Its largest weights are plays of this artist and plays in the last 30 days. They also include how recent those plays are, saves, and how much of the song was heard. A high `pc1` means "this person is a fan of this artist." Logistic regression gives it +1.94, the biggest coefficient. The forest gives it 42% of total importance.

`play_rank` is 1 when this artist is the one they play most, out of the five shows. Those rows buy 75% of the time. Rank 5 buys 7% of the time. It is the forest's second column (importance 0.10).

`price_vs_typical` has coefficient −0.71. A show that costs more than this person usually pays is less likely to be bought. The correlation with `buy` is −0.14.

`listening_observed` has coefficient −0.43. That sign looks backwards until you remember the fill-in. People with no history get PCA scores of 0. After scaling, 0 means "average active listener." The flag is 0 for them and 1 for a real listener. With the scores held fixed, flag 1 means a real average listener. Flag 0 means a blank history. The fan signal is in `pc1`. The flag stops the model from reading a filled-in zero as a fan.

### Two limits to say out loud

The notebook chose the cutoff and the model settings on these same five folds. A truly untouched fold would be a bit more honest. The F1 could come down slightly. We did not add that extra fold. The grids were already small. The fold scores barely moved. The forest's held-out ROC-AUC, 0.923, matches its search score.

The Kaggle score is on 4,000 new people. It can differ from 0.789. We do not tune on the test file.

### The six-model search

`model_search.ipynb` uses the same five person folds. F1 still picks the model. The notebook writes `submission_v2.csv`. It does not replace `submission.csv`.

The search still scores ROC-AUC. The cutoff is still chosen on the held-out probabilities. If two models are within 0.005 F1, the simpler one wins. The order is logistic regression, LDA, k-nearest neighbours, extra trees, random forest, then boosting.

The grids and the best search scores are:

- Logistic regression tries L1 and L2, with `C` in {0.1, 1, 10, 30}. Best is L1 and `C` = 0.1. Search ROC-AUC is 0.8937.
- LDA uses solver `lsqr`. Shrinkage is none, auto, 0.1, or 0.5. Best is no shrinkage. Search ROC-AUC is 0.8919.
- k-nearest neighbours tries 51, 71, or 91 neighbours. It tries uniform or distance weights, and Manhattan or Euclidean distance. Best is 71 neighbours, distance weights, and Manhattan distance. Search ROC-AUC is 0.8903.
- Extra trees uses 300 trees. Best is a leaf of at least 5 rows and all columns. Search ROC-AUC is 0.9229.
- The random forest uses 300 trees. Best is a leaf of at least 8 rows and all columns. Search ROC-AUC is 0.9249.
- Histogram gradient boosting fits each tree to the residual of the trees before it. Best is learning rate 0.1, 31 leaves, at least 50 rows in a leaf, and no L2 penalty. Search ROC-AUC is 0.9359.

Held-out scorecard:

| Model | ROC-AUC | Cutoff | F1 | F1 at 0.5 | Accuracy | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Histogram gradient boosting | 0.9358 | 0.37 | 0.8025 | 0.7965 | 0.8597 | 0.7615 | 0.8482 |
| Random forest | 0.9248 | 0.41 | 0.7914 | 0.7822 | 0.8528 | 0.7557 | 0.8306 |
| Extra trees | 0.9228 | 0.42 | 0.7900 | 0.7811 | 0.8533 | 0.7617 | 0.8203 |
| Logistic regression | 0.8936 | 0.40 | 0.7512 | 0.7308 | 0.8237 | 0.7145 | 0.7919 |
| LDA | 0.8918 | 0.40 | 0.7459 | 0.7238 | 0.8210 | 0.7134 | 0.7815 |
| k-nearest neighbours | 0.8902 | 0.41 | 0.7366 | 0.6989 | 0.8166 | 0.7122 | 0.7626 |

The printed scores, before this rounding, are F1 0.8025 and accuracy 0.8597 for boosting. The forest in this search scores F1 0.7914 and accuracy 0.8528. Boosting leads by 0.011 F1, so the 0.005 rule does not fire.

On the held-out rows, at cutoff 0.37:

|  | Predicted no | Predicted buy |
| --- | --- | --- |
| Truly no | 17,235 | 2,679 |
| Truly buy | 1,531 | 8,555 |

Against the three-model forest, F1 rises from 0.789 to 0.8025. Accuracy rises from 0.853 to 0.8597. The test file predicts a buy on 37.15% of rows. Train is 33.6%.

Permutation importance shuffles one column and records the drop in ROC-AUC. The largest drops are `pc1` 0.2745, `price_vs_typical` 0.0583, `travel_match` 0.0519, and `arrival_gap_days` 0.0358.

---

## 8. Interview questions

Answer in a few sentences. Use one number. Then stop, unless they ask for the next step.

### The setup

**What are you predicting?**

Whether this person buys a ticket to this concert in the seven days that start on 1 October 2026. `buy` is 1 or 0. In train, 33.6% of rows are buys.

**What is one row?**

One person and one of five concerts. Train is 6,000 people times 5 shows, so 30,000 rows. Test is 4,000 new people times 5 shows, so 20,000 rows. Nobody is in both files.

**What did you have, besides the concert table?**

A music-app history that ends before the prediction time. It has 9,432 accounts and 551,901 plays, from 3 July to 30 September 2026. Each play records the artist, the genre, the time, and how much of the song was heard. It also records whether the play came from search, and whether it was saved.

**Did the notebook fit the model?**

The feature notebook does not. It builds the tables and saves the scaler and the PCA. `modelling.ipynb` fits three models. `model_search.ipynb` fits six. The one we would submit from the wider search is histogram gradient boosting. Its held-out F1 is 0.8025 at a cutoff of 0.37.

### Data problems

**What was messy?**

Blanks that mean "we do not know," not "zero." Travel is blank on 75% of rows. First-timers are 27.5% of train. They have no usual spend and no usual booking lead, and those are the same rows. Favourite genre is blank on 15%. The music-app id is blank on 6%. Page visits are blank on 3%. Ticket price and booking fee are the same fact twice (correlation 1.0).

**Why not fill every blank with zero?**

Zero would mean we saw the action and it did not happen. A blank music-app id means we have no app account to watch. A blank typical spend means they never bought, so there is no average. I keep a 0/1 flag for the important blanks. I fill the numeric column only after that flag exists.

**What is the difference between empty, missing, and unlinked?**

Unlinked means no music-app id on the concert row (1,695 train rows). Empty and missing mean the account is in the JSON. Both have zero sessions, but the app uses two labels (1,190 empty rows, 935 missing rows). Only `active` (26,180 train rows) has listening we can summarise. I kept two flags. Unlinked is the case where both flags are 0 and `listening_observed` is 0.

**Why is C01 not in the feature file?**

It is the comparison show. Every row is exactly one concert. Four flags (C02 to C05) encode five shows. On a C01 row all four flags are 0. Five flags in a linear model add to 1 on every row.

**Why drop age and education?**

Age correlates 0.0068 with `buy`. Education moves the buy rate by less than 1 point. I would rather give the model the spending band, the show, distance, wishlist, visits, and listening.

**Why one price column?**

The booking fee is perfectly tied to the listed price. I compute what they actually pay: the price after the 0, 10, or 20 percent discount, plus the fee. I then divide by what they usually spend. Ninety euros is a different decision for different people. First-timers have no usual spend. `spend_missing` marks them, and the ratio is filled with the training median.

**The chart says 6 page visits means a 100% buy rate. Will you tell the model that?**

No. That bar is one row. Five visits is 21 rows. I keep the visit count and `visits_missing`. I do not add a special rule for 6. A rate on one row will not repeat.

### What the features mean

**Why listening at all?**

The show is one artist, with a known set of genres. A ticket is easier to imagine if this person already plays that artist. The same is true if they play those genres, or if they played them in the last week. The history stops at the prediction midnight, so it is legal to use.

**What went into the six scores?**

Eleven fields go in, and only for active listeners. The fields are plays of this artist, plays in the last 7 days, and plays in the last 30 days. They also include the search share of those plays, saves, how much of the song they finish, and days since the last play. They also include the share of listening in the concert's genres, total plays, the user's search share, and the user's save rate. Counts are logged. The notebook scales the fields on train. PCA then keeps six scores and 87.8% of that scaled variance.

**Why PCA, in plain words?**

Those eleven numbers describe one habit in several ways. PCA repacks them into six scores that do not repeat each other. We can say how much information we kept. I scale first. Otherwise "number of plays" would drown a share that only runs from 0 to 1.

**Why are the six scores 0 when there is no listening?**

After scaling, 0 means "average active listener." People with no history are not that person, so I also keep `listening_observed`. The model can treat "score 0 and flag 0" as "no data." It can treat "score 0 and flag 1" as "an average listener."

**What does `lead_gap` mean?**

It is the days from the prediction date to the show, minus how far ahead this person usually books. The soonest show is Kendrick Lamar on 25 October. The latest is SZA on 28 December. The same person can be "too soon" for one show and "too far" for another.

**Why rank inside the user?**

Each person is offered all five shows. Rank says which of the five they play most. It also says which is cheapest for them, and which matches their genres best. The raw level and the rank answer different questions.

**Why both distance and same city?**

Same-city rows buy 41% of the time. Other rows buy 32%. Some homes (Rennes, Strasbourg, Toulouse) have no show at all. Kilometres measure the trip. Same-city marks "I do not have to travel."

### Evaluation and leakage

**How did you check the features before any model?**

By checks that can fail. I checked blank rates. I checked whether two columns were the same rows. I checked correlations of suspected copies (0.96 and 0.97), and we dropped those copies. I checked group buy rates, to see whether a field moves. I checked the clock, so listening stays before 1 October. I checked PCA variance, so six scores are enough (87.8%). The model scores came after that, in a separate notebook.

**What would data leakage look like here?**

One form is using `buy` to build a column, and then scoring the model on those same rows. Another is fitting the scaler or the medians on train and test together. Another is using a play from after 1 October. Another is a split of random rows. Four concerts of the same person then fit the model. The fifth concert looks held-out, but the model has already seen that person.

**How did you score the models on held-out people?**

Five folds grouped by `user_id`, so a person's five concerts stay in one fold. The test people are already new. Each fold fits the scaler again for logistic regression and for k-nearest neighbours. The feature notebook fit the listening PCA once, on all of train. That PCA does not use `buy`.

**Why ROC-AUC for the search, and F1 afterwards?**

The number we submit on is F1, and F1 depends on a cutoff. ROC-AUC does not. A search on F1 would have locked the cutoff at 0.5. We tuned the models on ROC-AUC. We then picked the cutoff with the best F1 on the held-out probabilities. Every chosen cutoff landed below 0.5. The baseline forest uses 0.43. The boosting model uses 0.37.

**What did the three models score?**

"Always say buy" scores F1 0.503. In the three-model notebook, logistic regression scored 0.752, k-nearest neighbours 0.733, and the forest 0.789. In the six-model notebook, boosting scored 0.8025, the forest 0.7914, and extra trees 0.7900. LDA scored 0.7459. All of these scores are on held-out people.

**What is the model actually using?**

`pc1` is a fan score: more plays of this artist, more recent plays, and more of the song heard. It has the largest logistic coefficient, +1.94. It also has 42% of the forest's importance. Rank 1 among the five shows buys 75% of the time. Rank 5 buys 7%. A higher price than the person usually pays lowers the chance of a buy (coefficient −0.71).

**Why is the listening flag negative?**

People with no history get scores of 0, and 0 means "average listener." The flag tells the model those zeros are a blank history. The negative coefficient (−0.43) is that correction. The fan signal is in `pc1`, not in the flag.

**What would you not overclaim?**

The notebook chose the cutoff on the same folds used to compare models. So 0.802 may be slightly optimistic. The Kaggle score is on new people and can differ. A higher buy rate in a group is a sign, not a cause.

**A field has a higher buy rate. Does that mean it causes the purchase?**

No. Wishlisted people buy more often. They may already have decided. The wishlist is a sign of that decision, not the cause. For prediction, a sign is useful. I will describe it as a sign.

**Did you tune on the test set?**

No. The notebooks chose the model and the cutoff on the training people. The test file is only used for predictions. `modelling.ipynb` writes `submission.csv`, with a predicted buy rate of 35.6%. `model_search.ipynb` writes `submission_v2.csv`, with a predicted buy rate of 37.15%. Travel is blank on about 75% of rows in both files. Spend blank is 27% in train and 29% in test. The music id is blank on about 6%. The train buy rate is 33.6%.

**Why add LDA, extra trees, and boosting?**

LDA is the linear comparison with logistic regression. Extra trees is a bagged forest that also randomises the cut on each column. Histogram gradient boosting fits each new tree to the residual of the earlier trees. Boosting won, with held-out F1 0.8025. LDA did not win. Its F1 is 0.7459.

**Why try an L1 penalty and Manhattan distance?**

L1 can set a weak coefficient to zero. The search picked L1 with `C` = 0.1. Its held-out F1 is 0.7512, almost the same as the earlier logistic F1 of 0.7517. Manhattan distance treats a 0/1 flag and a kilometre column more evenly than Euclidean distance. k-nearest neighbours then scored F1 0.7366, up from 0.7326.

**How did you pick the final model?**

F1 on held-out people picks the model. Accuracy is reported at that same cutoff. It does not pick the model. Boosting leads the forest in this search by 0.0111 F1, so the 0.005 simplicity rule does not fire. The file to upload from this search is `submission_v2.csv`. `submission.csv` stays as the three-model baseline.

---

## 9. A short script if you have two minutes

We predict whether a person buys a ticket to one of five concerts in the week of 1 October 2026. Train is 6,000 people, five shows each, and 33.6% of rows are buys. Test is 4,000 new people.

The raw files mix a concert table with a music-app history. That history stops before the prediction week. The messy parts are blanks and first-timers with no price history. A fee copies the ticket price. Listening counts copy each other.

We turned listening into an artist summary, a user summary, and a genre summary. We marked who has an active account. We built the price relative to the person's usual spend. We built the gap between the show date and their usual booking lead. We built distance, a same-city flag, travel search, visits, and wishlist. We built ranks among the five shows. We measured age, education, and the duplicate columns, and then we dropped them. We scaled eleven listening fields on train only. PCA then keeps six scores and 87.8% of that variance. People with no history get a score of 0. A flag says the history is blank.

`modelling.ipynb` fits logistic regression, k-nearest neighbours, and a random forest. The folds hold out whole people. The search uses ROC-AUC. The yes/no cutoff is chosen afterwards for F1. "Always say buy" scores F1 0.503. That forest scores 0.789 at a cutoff of 0.43.

`model_search.ipynb` adds LDA, extra trees, and histogram gradient boosting. Boosting scores held-out F1 0.8025 at a cutoff of 0.37. Accuracy at that cutoff is 0.8597. That file is `submission_v2.csv`. The three-model file stays `submission.csv`.
