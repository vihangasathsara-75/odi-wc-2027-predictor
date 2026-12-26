"""Monte Carlo simulation of the 2027 ODI World Cup.

Uses the Elo ratings from Stage 2 (K 30, World Cup K 60, home bonus 70). Every run
starts from the end-of-2026 ratings, plays the World Cup Qualifier, the Super Series
and the World Cup, and updates the ratings after each simulated match.

All simulations are run at the same time, so the ratings are stored in one array
with a row for each simulation and a column for each team.

Run from the project folder:
    python src/simulate_wc.py
"""
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import elo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data" / "processed"

N_SIMS = 50000
SEED = 2027

K = elo.K_BASE
K_WC = elo.K_WC
HOME_BONUS = elo.HOME_BONUS

# names in the Elo table -> shorter names for the tables and charts
SHORT_NAMES = {"United States of America": "USA", "United Arab Emirates": "UAE"}

# ten teams already in the World Cup groups (hosts South Africa and Zimbabwe, plus
# the top 8 on the ODI rankings at 30 Sep 2026)
GROUP_A = ["India", "Australia", "Pakistan", "Afghanistan", "Zimbabwe"]
GROUP_B = ["New Zealand", "South Africa", "Sri Lanka", "England", "Bangladesh"]

# the 10 teams in the Qualifier (Feb-Mar 2027)
QUALIFIER_TEAMS = ["West Indies", "Ireland", "Scotland", "Netherlands", "USA",
                   "Oman", "Nepal", "UAE", "Namibia", "Jersey"]

TEAMS = GROUP_A + GROUP_B + QUALIFIER_TEAMS
IDX = {t: i for i, t in enumerate(TEAMS)}

# Super 7 slots given in advance by the ICC. A seeded team keeps its slot, and a
# team that is not seeded takes the slot of the seeded team it knocks out.
SEEDS = {"A1": "India", "A2": "Australia", "A3": "Pakistan", "AB4": "England",
         "B1": "New Zealand", "B2": "South Africa", "B3": "Sri Lanka"}

# the ICC fixture list gives the city, so I map it to the country
ZIM_CITIES = ["Harare", "Bulawayo", "Victoria Falls"]


def country_of(city):
    if city in ZIM_CITIES:
        return "Zimbabwe"
    if city == "Windhoek":
        return "Namibia"
    return "South Africa"


# group matches from the ICC fixture list (1 Oct 2026). QA and QB are the
# Qualifier A and Qualifier B places.
GROUP_FIXTURES = [
    ("India", "Australia", "Cape Town"),
    ("Pakistan", "Afghanistan", "Tshwane"),
    ("England", "Bangladesh", "Windhoek"),
    ("Zimbabwe", "QA", "Bulawayo"),
    ("South Africa", "New Zealand", "Cape Town"),
    ("India", "Pakistan", "Johannesburg"),
    ("Sri Lanka", "QB", "Windhoek"),
    ("Zimbabwe", "Afghanistan", "Bulawayo"),
    ("Australia", "QA", "Paarl"),
    ("New Zealand", "Bangladesh", "KuGompo City"),
    ("England", "Sri Lanka", "Windhoek"),
    ("South Africa", "QB", "Paarl"),
    ("India", "Afghanistan", "Tshwane"),
    ("Pakistan", "QA", "Bloemfontein"),
    ("Zimbabwe", "Australia", "Harare"),
    ("Sri Lanka", "Bangladesh", "Durban"),
    ("South Africa", "England", "Gqeberha"),
    ("India", "QA", "Bloemfontein"),
    ("New Zealand", "QB", "Harare"),
    ("Australia", "Afghanistan", "KuGompo City"),
    ("Zimbabwe", "Pakistan", "Harare"),
    ("South Africa", "Bangladesh", "Durban"),
    ("New Zealand", "Sri Lanka", "Johannesburg"),
    ("England", "QB", "Harare"),
    ("Afghanistan", "QA", "KuGompo City"),
    ("Australia", "Pakistan", "Paarl"),
    ("South Africa", "Sri Lanka", "Johannesburg"),
    ("England", "New Zealand", "Gqeberha"),
    ("Bangladesh", "QB", "Tshwane"),
    ("Zimbabwe", "India", "Victoria Falls"),
]

# Super 7 matches by slot, from the same ICC fixture list
SUPER7_FIXTURES = [
    ("A2", "B3", "Johannesburg"),
    ("B1", "A3", "Gqeberha"),
    ("B2", "AB4", "Tshwane"),
    ("A1", "A2", "Victoria Falls"),
    ("B1", "B3", "KuGompo City"),
    ("A3", "AB4", "Victoria Falls"),
    ("B2", "A1", "Johannesburg"),
    ("A2", "B1", "Victoria Falls"),
    ("B3", "AB4", "Cape Town"),
    ("B2", "A3", "Durban"),
    ("A1", "B1", "Paarl"),
    ("A2", "AB4", "Durban"),
    ("B2", "B3", "Bloemfontein"),
    ("A1", "A3", "Cape Town"),
    ("B1", "AB4", "Durban"),
    ("B2", "A2", "Gqeberha"),
    ("A3", "B3", "Bloemfontein"),
    ("A1", "AB4", "Gqeberha"),
    ("B2", "B1", "Cape Town"),
    ("A2", "A3", "Bloemfontein"),
    ("A1", "B3", "Durban"),
]


def load_ratings():
    table = pd.read_csv(DATA / "elo_ratings_2026.csv")
    table["team"] = table["team"].replace(SHORT_NAMES)
    start = dict(zip(table["team"], table["elo"]))
    return np.array([start[t] for t in TEAMS], dtype=float)


def make_state(n_sims, seed, update):
    rng = np.random.default_rng(seed)
    ratings = np.tile(load_ratings(), (n_sims, 1))
    return {"n": n_sims, "rng": rng, "ratings": ratings, "update": update,
            "rows": np.arange(n_sims)}


def col(s, team):
    """Column numbers for a team name, or the array itself if it is already columns."""
    if isinstance(team, str):
        return np.full(s["n"], IDX[team])
    return team


def team_names(cols):
    return np.array(TEAMS)[cols]


def play(s, t1, t2, home, k):
    """Play one match in every simulation.

    home is the country the match is in, or an array with the country for each
    simulation. A host gets the home bonus only when it plays in its own country.
    Returns the winner column, the loser column and True where team 1 won.
    """
    c1, c2 = col(s, t1), col(s, t2)
    r = s["ratings"]
    rows = s["rows"]
    r1 = r[rows, c1]
    r2 = r[rows, c2]
    h1 = team_names(c1) == home
    h2 = team_names(c2) == home
    p1 = elo.expected_score(r1 + HOME_BONUS * h1, r2 + HOME_BONUS * h2)

    t1_wins = s["rng"].random(s["n"]) < p1
    if s["update"]:
        change = k * (t1_wins - p1)
        r[rows, c1] = r1 + change
        r[rows, c2] = r2 - change
    winner = np.where(t1_wins, c1, c2)
    loser = np.where(t1_wins, c2, c1)
    return winner, loser, t1_wins


def rank_teams(s, cols, wins):
    """Order teams by wins, best first. Teams level on wins are ordered at random.

    I don't simulate net run rate, so a tie on wins is broken randomly.
    """
    score = wins + s["rng"].random(wins.shape) * 0.5
    order = np.argsort(-score, axis=1)
    return np.take_along_axis(cols, order, axis=1), np.take_along_axis(wins, order, axis=1)


def add_wins(cols, wins, team_col, won):
    """Add a win to team_col in the wins table of a group."""
    wins += (cols == team_col[:, None]) * won[:, None]


def simulate_qualifier(s):
    """World Cup Qualifier: two groups of five, then semi-finals and final.

    Returns the Qualifier winner (goes straight to Group A) and the other three
    semi-finalists (they play the Super Series).
    """
    q_cols = np.array([IDX[t] for t in QUALIFIER_TEAMS])
    # the groups haven't been drawn yet, so I shuffle the 10 teams in every run
    draw = q_cols[np.argsort(s["rng"].random((s["n"], len(q_cols))), axis=1)]
    groups = [draw[:, :5], draw[:, 5:]]

    # one group plays in Windhoek and the other in South Africa, but it isn't
    # known which, so I pick at random
    first_in_windhoek = s["rng"].random(s["n"]) < 0.5

    top2 = []
    for g, cols in enumerate(groups):
        in_windhoek = first_in_windhoek if g == 0 else ~first_in_windhoek
        country = np.where(in_windhoek, "Namibia", "South Africa")
        wins = np.zeros(cols.shape)
        for i, j in combinations(range(5), 2):
            _, _, i_wins = play(s, cols[:, i], cols[:, j], country, K)
            add_wins(cols, wins, cols[:, i], i_wins)
            add_wins(cols, wins, cols[:, j], ~i_wins)
        ranked, _ = rank_teams(s, cols, wins)
        top2.append(ranked[:, :2])

    # semi-finals: winner of one group v runner-up of the other. The knockout
    # venues aren't known, so I treat them as neutral.
    sf1_winner, sf1_loser, _ = play(s, top2[0][:, 0], top2[1][:, 1], "neutral", K)
    sf2_winner, sf2_loser, _ = play(s, top2[1][:, 0], top2[0][:, 1], "neutral", K)
    final_winner, final_loser, _ = play(s, sf1_winner, sf2_winner, "neutral", K)

    super_series = np.stack([final_loser, sf1_loser, sf2_loser], axis=1)
    return final_winner, super_series


def super7_slots(s, q7, from_a, fourth):
    """Give each Super 7 team a slot, following the ICC pre-seeding.

    q7 is (sims, 7) team columns, from_a says if the team came from Group A, and
    fourth is the best fourth-placed team.
    """
    slot_names = list(SEEDS)
    slots = np.full((s["n"], 7), -1)
    used = np.zeros((s["n"], 7), dtype=bool)

    # seeded teams keep their own slot
    for j, name in enumerate(slot_names):
        has = (q7 == IDX[SEEDS[name]]).any(axis=1)
        slots[has, j] = IDX[SEEDS[name]]
        used[has, j] = True

    def put(mask, team, order):
        """Put team into the first free slot in order, where mask is True."""
        left = mask.copy()
        for name in order:
            j = slot_names.index(name)
            take = left & ~used[:, j]
            slots[take, j] = team[take]
            used[take, j] = True
            left &= ~take

    # the best fourth-placed team goes in AB4 if it isn't already placed
    placed = (slots == fourth[:, None]).any(axis=1)
    put(~placed, fourth, ["AB4", "A1", "A2", "A3", "B1", "B2", "B3"])

    # other unseeded teams take a free slot from their own group first
    order_a = ["A1", "A2", "A3", "AB4", "B1", "B2", "B3"]
    order_b = ["B1", "B2", "B3", "AB4", "A1", "A2", "A3"]
    for k in range(7):
        team = q7[:, k]
        placed = (slots == team[:, None]).any(axis=1)
        put(~placed & from_a[:, k], team, order_a)
        put(~placed & ~from_a[:, k], team, order_b)

    return {name: slots[:, j] for j, name in enumerate(slot_names)}


def simulate(n_sims=N_SIMS, seed=SEED, update=True):
    s = make_state(n_sims, seed, update)
    n_teams = len(TEAMS)
    counts = {k: np.zeros(n_teams) for k in
              ["qualifier_top4", "super_series", "group_stage", "super7", "semi", "final", "winner"]}

    def add(name, cols):
        counts[name] += np.bincount(cols.ravel(), minlength=n_teams)

    # Qualifier
    qa, ss_teams = simulate_qualifier(s)
    add("qualifier_top4", np.concatenate([qa[:, None], ss_teams], axis=1))
    add("super_series", ss_teams)

    # Super Series in Windhoek, round robin, top team goes to Group B
    ss_wins = np.zeros(ss_teams.shape)
    for i, j in combinations(range(3), 2):
        _, _, i_wins = play(s, ss_teams[:, i], ss_teams[:, j], "Namibia", K_WC)
        add_wins(ss_teams, ss_wins, ss_teams[:, i], i_wins)
        add_wins(ss_teams, ss_wins, ss_teams[:, j], ~i_wins)
    ss_ranked, _ = rank_teams(s, ss_teams, ss_wins)
    qb = ss_ranked[:, 0]

    # group stage
    cols_a = np.stack([np.full(s["n"], IDX[t]) for t in GROUP_A] + [qa], axis=1)
    cols_b = np.stack([np.full(s["n"], IDX[t]) for t in GROUP_B] + [qb], axis=1)
    add("group_stage", np.concatenate([cols_a, cols_b], axis=1))
    wins_a = np.zeros(cols_a.shape)
    wins_b = np.zeros(cols_b.shape)

    def find(team):
        if team == "QA":
            return qa, cols_a, wins_a
        if team == "QB":
            return qb, cols_b, wins_b
        c = np.full(s["n"], IDX[team])
        if team in GROUP_A:
            return c, cols_a, wins_a
        return c, cols_b, wins_b

    for t1, t2, city in GROUP_FIXTURES:
        c1, cols, wins = find(t1)
        c2 = find(t2)[0]
        _, _, w1 = play(s, c1, c2, country_of(city), K_WC)
        add_wins(cols, wins, c1, w1)
        add_wins(cols, wins, c2, ~w1)

    rank_a, rw_a = rank_teams(s, cols_a, wins_a)
    rank_b, rw_b = rank_teams(s, cols_b, wins_b)

    # best fourth-placed team: more wins, then random
    a_fourth_better = rw_a[:, 3] > rw_b[:, 3]
    tie = rw_a[:, 3] == rw_b[:, 3]
    a_fourth_better |= tie & (s["rng"].random(s["n"]) < 0.5)
    fourth = np.where(a_fourth_better, rank_a[:, 3], rank_b[:, 3])

    q7 = np.concatenate([rank_a[:, :3], rank_b[:, :3], fourth[:, None]], axis=1)
    from_a = np.zeros(q7.shape, dtype=bool)
    from_a[:, :3] = True
    from_a[:, 6] = a_fourth_better
    add("super7", q7)

    # Super 7
    slots = super7_slots(s, q7, from_a, fourth)
    s7_wins = np.zeros(q7.shape)
    for s1, s2, city in SUPER7_FIXTURES:
        c1, c2 = slots[s1], slots[s2]
        _, _, w1 = play(s, c1, c2, country_of(city), K_WC)
        add_wins(q7, s7_wins, c1, w1)
        add_wins(q7, s7_wins, c2, ~w1)
    s7_ranked, _ = rank_teams(s, q7, s7_wins)
    top4 = s7_ranked[:, :4]
    add("semi", top4)

    # knockouts: 1 v 4 and 2 v 3, all in South Africa
    sf1, _, _ = play(s, top4[:, 0], top4[:, 3], "South Africa", K_WC)
    sf2, _, _ = play(s, top4[:, 1], top4[:, 2], "South Africa", K_WC)
    add("final", np.stack([sf1, sf2], axis=1))
    champ, _, _ = play(s, sf1, sf2, "South Africa", K_WC)
    add("winner", champ)

    out = pd.DataFrame({"team": TEAMS})
    out["qualifier_team"] = out["team"].isin(QUALIFIER_TEAMS)
    out["qualifier_top4_pct"] = counts["qualifier_top4"] / n_sims * 100
    out["super_series_pct"] = counts["super_series"] / n_sims * 100
    out["group_stage_pct"] = counts["group_stage"] / n_sims * 100
    out["super7_pct"] = counts["super7"] / n_sims * 100
    out["semi_pct"] = counts["semi"] / n_sims * 100
    out["final_pct"] = counts["final"] / n_sims * 100
    out["winner_pct"] = counts["winner"] / n_sims * 100
    out = out.sort_values(["winner_pct", "semi_pct"], ascending=False).reset_index(drop=True)
    return out.round(2)


def main():
    t0 = time.time()
    results = simulate()
    results.to_csv(DATA / "wc2027_sim_results.csv", index=False)
    print(f"{N_SIMS} simulations in {time.time() - t0:.1f} seconds")
    print(results.to_string(index=False))
    print("saved wc2027_sim_results.csv")


if __name__ == "__main__":
    main()
