"""Streamlit dashboard for the 2027 ODI World Cup predictor.

Two parts: a match predictor that uses the end-of-2026 Elo ratings, and the
tournament simulator from src/simulate_wc.py, which runs live when the button
is pressed.

Run from the project folder:
    streamlit run app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))
import elo
import simulate_wc as sim

HOSTS = ["South Africa", "Zimbabwe", "Namibia"]
VENUES = ["Neutral"] + HOSTS


@st.cache_data
def get_ratings():
    """End-of-2026 Elo ratings, with the short names used in the simulator."""
    table = pd.read_csv(ROOT / "data" / "processed" / "elo_ratings_2026.csv")
    table["team"] = table["team"].replace(sim.SHORT_NAMES)
    return dict(zip(table["team"], table["elo"]))


def match_chance(team1, team2, venue, ratings):
    """Chance that team1 wins. A host gets +70 only in its own country."""
    r1 = ratings[team1] + (sim.HOME_BONUS if team1 == venue else 0)
    r2 = ratings[team2] + (sim.HOME_BONUS if team2 == venue else 0)
    return elo.expected_score(r1, r2)


@st.cache_data(show_spinner="Running the simulations...")
def run_sims(n_sims, seed):
    return sim.simulate(n_sims=n_sims, seed=seed, update=True)


def match_tab(ratings):
    st.write("Pick two teams and where they play. The chances come from the Elo "
             "ratings at the end of 2026.")
    teams = sorted(sim.TEAMS)
    c1, c2, c3 = st.columns(3)
    team1 = c1.selectbox("Team 1", teams, index=teams.index("India"))
    team2 = c2.selectbox("Team 2", teams, index=teams.index("South Africa"))
    venue = c3.selectbox("Played in", VENUES)

    if team1 == team2:
        st.warning("Pick two different teams.")
        return

    p1 = match_chance(team1, team2, venue, ratings)
    left, right = st.columns(2)
    left.metric(f"{team1} win chance", f"{p1 * 100:.1f}%")
    right.metric(f"{team2} win chance", f"{(1 - p1) * 100:.1f}%")
    st.progress(float(p1))

    table = pd.DataFrame({
        "Team": [team1, team2],
        "Elo rating": [ratings[team1], ratings[team2]],
        "Home bonus": [sim.HOME_BONUS if team1 == venue else 0,
                       sim.HOME_BONUS if team2 == venue else 0],
    })
    st.dataframe(table, hide_index=True)
    if venue != "Neutral" and venue not in (team1, team2):
        st.caption(f"Neither team is {venue}, so the match is neutral.")


def tournament_tab():
    st.write("Runs the Qualifier, the Super Series and the World Cup many times "
             "and counts how often each team gets to each stage.")
    c1, c2 = st.columns(2)
    n_sims = c1.slider("Number of simulations", 1000, 50000, 10000, step=1000)
    seed = c2.number_input("Seed", min_value=0, value=sim.SEED, step=1)

    if st.button("Run simulation"):
        st.session_state["sim_results"] = run_sims(n_sims, int(seed))
        st.session_state["sim_settings"] = (n_sims, int(seed))

    if "sim_results" not in st.session_state:
        st.info("Press Run simulation to see the chances.")
        return

    results = st.session_state["sim_results"]
    done_sims, done_seed = st.session_state["sim_settings"]
    st.caption(f"{done_sims:,} simulations, seed {done_seed}")

    table = results[["team", "group_stage_pct", "super7_pct", "semi_pct",
                     "final_pct", "winner_pct"]].copy()
    table.columns = ["Team", "World Cup %", "Super 7 %", "Semi-final %", "Final %", "Winner %"]
    st.dataframe(table, hide_index=True, height="content")

    st.write("Chance of winning the World Cup (%)")
    chart = results[["team", "winner_pct"]]
    chart = chart[chart["winner_pct"] > 0]
    st.bar_chart(chart, x="team", y="winner_pct", horizontal=True, sort="-winner_pct",
                       x_label="", y_label="Winner %")

    st.subheader("Qualifier teams")
    st.write("The 10 Qualifier teams and their chance of reaching the World Cup groups.")
    q = results[results["qualifier_team"]]
    q = q[["team", "qualifier_top4_pct", "super_series_pct", "group_stage_pct"]]
    q = q.sort_values("group_stage_pct", ascending=False)
    q.columns = ["Team", "Qualifier top 4 %", "Super Series %", "World Cup %"]
    st.dataframe(q, hide_index=True, height="content")


def how_tab():
    st.write(f"Both parts use the Elo ratings from the end of 2026. Elo uses K {sim.K} "
             f"for normal ODIs, K {sim.K_WC} for World Cup matches and a home bonus of "
             f"+{sim.HOME_BONUS}. On the 2019 and 2023 World Cups, Elo scored a Brier "
             "score of 0.184, and none of the Stage 3 models clearly beat it, so the "
             "simulator uses Elo.")
    st.write("In every simulated run:")
    st.markdown(
        "- The Qualifier and the Super Series are simulated too, because the Qualifier "
        "is in Feb-Mar 2027 and hasn't been played yet.\n"
        "- Ratings change after every simulated match, so a team on a winning run gets "
        "stronger during that run. Every run starts again from the end-of-2026 ratings.\n"
        f"- South Africa, Zimbabwe and Namibia get +{sim.HOME_BONUS} only when they play "
        "in their own country. All other matches are neutral.\n"
        "- The Qualifier groups haven't been drawn, so the 10 teams are shuffled into two "
        "groups of five in every run. One group plays in Windhoek and one in South Africa, "
        "picked at random. The Qualifier semi-finals and final are treated as neutral.\n"
        "- Sporting News says the Qualifier winner goes to Group A and the Super Series "
        "winner to Group B. I didn't find this on an ICC page.\n"
        "- Runs aren't simulated, so teams level on wins are ordered at random instead of "
        "by net run rate.\n"
        "- Washouts and ties are ignored, so every match has a winner.\n"
        "- ODIs between now and the Qualifier are not included."
    )
    st.write("With fewer simulations the percentages move around a bit from seed to seed. "
             "The README has the results from 50,000 simulations.")


st.set_page_config(page_title="2027 ODI World Cup Predictor")
st.title("2027 ODI World Cup Predictor")
st.write("Match win chances and simulated tournament chances for the 2027 Men's "
         "Cricket World Cup in South Africa, Zimbabwe and Namibia.")

ratings = get_ratings()
tab1, tab2, tab3 = st.tabs(["Match predictor", "Tournament simulator", "How it works"])
with tab1:
    match_tab(ratings)
with tab2:
    tournament_tab()
with tab3:
    how_tab()

st.divider()
st.caption("Data: Cricsheet men's ODI data, with Afghanistan ODIs from ESPNcricinfo "
           "Statsguru. The 2027 format and fixtures come from the ICC. Ratings are "
           "from the end of 2026.")
