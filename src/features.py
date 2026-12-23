"""Pre-match features for the match win probability model.

Goes through the matches in date order. For each match it works out the features
using only matches played on earlier days, then adds that match to the history.
Matches on the same day never use each other.

Features (all team1 minus team2, so swapping the teams just flips the sign):
    elo_diff     Elo rating difference before the match (from src/elo.py)
    home_diff    +1 if team1 is at home, -1 if team2 is at home, 0 if neutral
    form_diff    win rate in the last 10 ODIs
    h2h_diff     team1 win rate against team2 in earlier matches, minus 0.5
    sa_win_diff  win rate in South Africa, Zimbabwe and Namibia
    rr_diff      net run rate in the last 10 ODIs that have scores

Run from the project folder:
    python src/features.py
"""
from collections import defaultdict
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data" / "processed"

SOUTH_AFRICA_HOSTS = ["South Africa", "Zimbabwe", "Namibia"]
LAST_N = 10

FEATURES = ["elo_diff", "home_diff", "form_diff", "h2h_diff", "sa_win_diff", "rr_diff"]


def win_rate(results):
    """Win rate with a small prior, so (wins + 1.5) / (games + 3).

    A team with no games gets 0.5, and teams with only a few games stay close to 0.5.
    A tie counts as half a win.
    """
    return (sum(results) + 1.5) / (len(results) + 3)


def h2h_rate(results):
    """Head to head win rate with a prior, (wins + 1) / (games + 2). No meetings gives 0.5."""
    return (sum(results) + 1) / (len(results) + 2)


def overs_for_rate(balls, wickets, dl):
    """Overs used for run rate.

    Like the official net run rate, a team that is all out is counted as having
    used its full 50 overs. In D/L games the overs can be cut, and I don't have
    the revised overs, so there I just use the balls bowled.
    """
    if wickets >= 10 and not dl:
        return 50.0
    return max(balls, 1) / 6


def match_net_rr(row):
    """Net run rate for both teams in one match, or None if there are no scores.

    The Afghanistan matches from Statsguru have no scores, so they return None
    and are not used for the run rate feature.
    """
    if pd.isna(row.innings1_runs) or pd.isna(row.innings2_runs):
        return None
    dl = row.method == "D/L"
    o1 = overs_for_rate(row.innings1_balls, row.innings1_wickets, dl)
    o2 = overs_for_rate(row.innings2_balls, row.innings2_wickets, dl)
    rr1 = row.innings1_runs / o1
    rr2 = row.innings2_runs / o2
    if row.innings1_team == row.team1:
        bat1, bat2 = rr1, rr2
    else:
        bat1, bat2 = rr2, rr1
    return bat1 - bat2, bat2 - bat1


def rolling_rr(values):
    # no matches with scores yet, so use 0 (same net run rate as the other side)
    if len(values) == 0:
        return 0.0
    last = values[-LAST_N:]
    return sum(last) / len(last)


def add_features(df):
    """Add the pre-match features to the matches. Also returns each team's history at the end."""
    df = df.sort_values(["date", "match_id"]).reset_index(drop=True)

    results = defaultdict(list)     # team -> result of each earlier match
    sa_results = defaultdict(list)  # team -> results in Southern Africa
    h2h = defaultdict(list)         # (team, opponent) -> results for team
    net_rr = defaultdict(list)      # team -> net run rate in earlier matches with scores

    rows = []
    for date, day in df.groupby("date", sort=True):
        # features first, using only earlier days
        for i, row in day.iterrows():
            t1, t2 = row.team1, row.team2
            rows.append({
                "index": i,
                "form1": win_rate(results[t1][-LAST_N:]),
                "form2": win_rate(results[t2][-LAST_N:]),
                "h2h1": h2h_rate(h2h[(t1, t2)]),
                "sa1": win_rate(sa_results[t1]),
                "sa2": win_rate(sa_results[t2]),
                "rr1": rolling_rr(net_rr[t1]),
                "rr2": rolling_rr(net_rr[t2]),
                "rr1_games": min(len(net_rr[t1]), LAST_N),
                "rr2_games": min(len(net_rr[t2]), LAST_N),
            })

        # then add this day's matches to the history
        for i, row in day.iterrows():
            t1, t2 = row.team1, row.team2
            o1 = row.team1_outcome
            o2 = 1 - o1
            results[t1].append(o1)
            results[t2].append(o2)
            h2h[(t1, t2)].append(o1)
            h2h[(t2, t1)].append(o2)
            if row.host_country in SOUTH_AFRICA_HOSTS:
                sa_results[t1].append(o1)
                sa_results[t2].append(o2)
            nrr = match_net_rr(row)
            if nrr is not None:
                net_rr[t1].append(nrr[0])
                net_rr[t2].append(nrr[1])

    feats = pd.DataFrame(rows).set_index("index").sort_index()
    df = df.join(feats)
    df["home_diff"] = df["home1"].astype(int) - df["home2"].astype(int)
    df["form_diff"] = df["form1"] - df["form2"]
    df["h2h_diff"] = df["h2h1"] - 0.5
    df["sa_win_diff"] = df["sa1"] - df["sa2"]
    df["rr_diff"] = df["rr1"] - df["rr2"]

    history = {"results": results, "sa_results": sa_results, "h2h": h2h, "net_rr": net_rr}
    return df, history


def team_table(df, history):
    """Each team's numbers after the last match in the data, for the 2027 simulator."""
    elo = pd.read_csv(DATA / "elo_ratings_2026.csv")
    last_played = {}
    for row in df.itertuples():
        last_played[row.team1] = row.date
        last_played[row.team2] = row.date

    teams = sorted(set(df.team1) | set(df.team2))
    out = []
    for t in teams:
        res = history["results"][t]
        sa = history["sa_results"][t]
        rr = history["net_rr"][t]
        out.append({
            "team": t,
            "matches": len(res),
            "form_last10": round(win_rate(res[-LAST_N:]), 3),
            "sa_matches": len(sa),
            "sa_win_rate": round(win_rate(sa), 3),
            "rr_matches": len(rr),
            "rr_last10": round(rolling_rr(rr), 3),
            "last_match": last_played[t],
        })
    table = pd.DataFrame(out).merge(elo[["team", "elo"]], on="team", how="left")
    cols = ["team", "elo", "matches", "form_last10", "sa_matches", "sa_win_rate",
            "rr_matches", "rr_last10", "last_match"]
    return table[cols].sort_values("elo", ascending=False).reset_index(drop=True)


def main():
    df = pd.read_csv(DATA / "odi_with_elo.csv", dtype={"match_id": str})
    df, history = add_features(df)
    df.to_csv(DATA / "odi_features.csv", index=False)

    table = team_table(df, history)
    table.to_csv(DATA / "team_features_2026.csv", index=False)

    print("matches:", len(df))
    print("missing feature values:")
    print(df[FEATURES].isna().sum().to_string())
    no_scores = df["source"] == "espncricinfo_statsguru"
    print("matches without scores (Afghanistan, Statsguru):", no_scores.sum())
    print("rows where team1 has no earlier match with scores:", (df.rr1_games == 0).sum())
    print("rows where team2 has no earlier match with scores:", (df.rr2_games == 0).sum())
    print()
    print(df[FEATURES].describe().round(3).to_string())
    print()
    print(table.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
