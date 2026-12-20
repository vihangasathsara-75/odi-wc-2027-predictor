# 2027 ODI World Cup Predictor

This is a portfolio project where I build a match win-probability model and a Monte Carlo tournament simulator for the 2027 ICC Men's Cricket World Cup (hosted in South Africa, Zimbabwe and Namibia in Oct-Nov 2027).

Instead of guessing a single winner, the model estimates `P(Team A wins)` for any matchup and venue, and then simulates the tournament 10,000+ times to get each team's probability of reaching the Super Six, semi-finals, final and winning the title. It is designed to be re-run as new ODIs are played during 2027.

I'm a 2nd-year BSc (Hons) AI & Data Science student at RGU/IIT, so this is a learning project using only real public data (sources credited below).

## Status

Just getting started — repo and plan are set up. Stage 1 (data collection and EDA) is next.

## Plan

**Stage 1 - Data collection and EDA**
- [ ] Download Cricsheet men's ODI match and ball-by-ball data
- [ ] Clean team names, venues, host countries, and DLS / no-result matches
- [ ] Explore ODI scoring trends (era inflation, chasing vs defending, Southern African pitch patterns)

**Stage 2 - Baseline model (Elo)**
- [ ] Build a simple time-decayed ODI Elo rating system
- [ ] Evaluate on the 2019 and 2023 World Cups using Brier score and log loss

**Stage 3 - Match win-probability model**
- [ ] Engineer team and venue features (batting/bowling strength relative to era & venue par, recent form, Southern African conditions, home advantage)
- [ ] Train calibrated Logistic Regression and gradient-boosted tree models with strict time-based splits
- [ ] Compare honestly against the Elo baseline

**Stage 4 - 2027 World Cup simulator**
- [ ] Set up the 2027 World Cup format (14 teams, groups, Super Six, knockouts)
- [ ] Run 10,000+ Monte Carlo simulations for stage and title probabilities

**Stage 5 - Dashboard (Streamlit)**
- [ ] Head-to-head matchup + venue win-probability explorer
- [ ] Interactive 2027 tournament odds and simulation view

## Data sources

- [Cricsheet](https://cricsheet.org/) - men's ODI match and ball-by-ball data (licensed under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1.0/)).
