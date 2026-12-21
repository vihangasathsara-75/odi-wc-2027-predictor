"""ODI Elo ratings, used as the baseline for the 2027 World Cup predictor.

Walks through the cleaned matches in date order. Before each match it saves both
teams' ratings and the predicted chance that team1 wins. After the match it moves
the ratings using the result.

Run from the project folder:
    python src/elo.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data" / "processed"

# the 10 Full Members in 2015 start at 1500. Afghanistan and Ireland only became
# Full Members in 2017, so like the other Associates they start at 1250.
FULL_MEMBERS_2015 = ["Australia", "Bangladesh", "England", "India", "New Zealand",
                     "Pakistan", "South Africa", "Sri Lanka", "West Indies", "Zimbabwe"]
START_FULL = 1500
START_ASSOCIATE = 1250

# England also plays home games in Cardiff, and West Indies grounds are already
# labelled "West Indies" in host_country.
HOME_COUNTRIES = {"England": ["England", "Wales"]}

# chosen by tuning on 2016-2018 matches
K_BASE = 30
K_WC = 60
HOME_BONUS = 70


def expected_score(r1, r2):
    """Chance that team 1 wins, from the two ratings."""
    return 1 / (1 + 10 ** ((r2 - r1) / 400))


def is_home(team, host_country):
    return host_country in HOME_COUNTRIES.get(team, [team])


def start_rating(team):
    return START_FULL if team in FULL_MEMBERS_2015 else START_ASSOCIATE


def add_world_cup_flag(df):
    """Mark the 2015, 2019 and 2023 World Cup matches.

    Cricsheet calls the 2019 World Cup just "World Cup". The Afghanistan matches
    from Statsguru have no event name, so those are picked by date and venue.
    """
    df = df.copy()
    labelled = df["event"].isin(["ICC Cricket World Cup", "World Cup"])
    afg = df["source"] == "espncricinfo_statsguru"
    afg_wc = afg & (
        df["date"].between("2015-02-14", "2015-03-29")
        | (df["date"].between("2019-05-30", "2019-07-14") & df["host_country"].isin(["England", "Wales"]))
        | (df["date"].between("2023-10-05", "2023-11-19") & (df["host_country"] == "India"))
    )
    df["world_cup"] = labelled | afg_wc
    df["wc_year"] = np.where(df["world_cup"], df["year"], 0)
    return df


def run_elo(df, k_base=K_BASE, k_wc=K_WC, home_bonus=HOME_BONUS):
    """Run Elo through all matches in date order.

    Returns the matches with pre-match Elo columns, and the final ratings table.
    """
    df = df.sort_values(["date", "match_id"]).reset_index(drop=True)
    if "world_cup" not in df.columns:
        df = add_world_cup_flag(df)

    ratings = {}
    elo1, elo2, p1 = [], [], []
    home1, home2 = [], []

    for row in df.itertuples():
        r1 = ratings.get(row.team1, start_rating(row.team1))
        r2 = ratings.get(row.team2, start_rating(row.team2))

        # the home bonus only changes the prediction, not the stored rating
        h1 = is_home(row.team1, row.host_country)
        h2 = is_home(row.team2, row.host_country)
        adj1 = r1 + (home_bonus if h1 else 0)
        adj2 = r2 + (home_bonus if h2 else 0)
        p = expected_score(adj1, adj2)

        elo1.append(r1)
        elo2.append(r2)
        p1.append(p)
        home1.append(h1)
        home2.append(h2)

        k = k_wc if row.world_cup else k_base
        change = k * (row.team1_outcome - p)
        ratings[row.team1] = r1 + change
        ratings[row.team2] = r2 - change

    df["elo1"] = elo1
    df["elo2"] = elo2
    df["home1"] = home1
    df["home2"] = home2
    df["elo_diff"] = df["elo1"] - df["elo2"]
    df["pred_p1"] = p1

    table = pd.DataFrame({"team": list(ratings), "elo": list(ratings.values())})
    played = pd.concat([df["team1"], df["team2"]]).value_counts()
    table["matches"] = table["team"].map(played)
    table = table.sort_values("elo", ascending=False).reset_index(drop=True)
    table["elo"] = table["elo"].round(1)
    return df, table


def score_preds(y_true, p_pred):
    """Brier score, log loss and accuracy.

    Ties count as 0.5 in the Brier score. Log loss and accuracy only use matches
    with a winner, because a tie is neither a win nor a loss.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(p_pred, dtype=float)
    brier = np.mean((p - y) ** 2)

    decided = y != 0.5
    yd, pd_ = y[decided], np.clip(p[decided], 1e-12, 1 - 1e-12)
    log_loss = -np.mean(yd * np.log(pd_) + (1 - yd) * np.log(1 - pd_))
    correct = ((pd_ > 0.5) & (yd == 1)) | ((pd_ < 0.5) & (yd == 0))
    # a prediction of exactly 0.5 counts as half right
    half = pd_ == 0.5
    accuracy = (correct.sum() + 0.5 * half.sum()) / len(yd)
    return {"matches": len(y), "ties": int((~decided).sum()),
            "brier": brier, "log_loss": log_loss, "accuracy": accuracy}


def main():
    df = pd.read_csv(DATA / "odi_clean.csv", dtype={"match_id": str})
    df = add_world_cup_flag(df)
    out, table = run_elo(df)
    out.to_csv(DATA / "odi_with_elo.csv", index=False)
    table.to_csv(DATA / "elo_ratings_2026.csv", index=False)
    print("matches:", len(out))
    print("world cup matches by year:")
    print(out[out.world_cup].groupby("wc_year").size().to_string())
    print("saved odi_with_elo.csv and elo_ratings_2026.csv")
    print(table.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
