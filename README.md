# 2027 ODI World Cup Predictor

I'm building a model that gives the chance of each team winning a match at the 2027 ICC Men's Cricket World Cup, which is in South Africa, Zimbabwe and Namibia in Oct-Nov 2027. Then I use those chances to simulate the whole tournament many times, so I can see how often each team reaches the Super 7, the semi-finals, the final and wins the cup.

The model gives a probability, like "South Africa 58% vs England 42%", not just one winner. I can re-run it when new ODIs are played in 2027.

I'm a 2nd-year BSc (Hons) AI & Data Science student at RGU/IIT. I only use real public data, and the sources are listed at the bottom.

## Status

Stage 1 (data and EDA) is done. Next is Stage 2, the Elo baseline.

## Plan

**Stage 1 - Data and EDA**
- [x] Download Cricsheet men's ODI data, and add Afghanistan ODIs from ESPNcricinfo Statsguru
- [x] Clean venues, fill missing cities, add host countries, handle no-results, ties and D/L games
- [x] EDA notebook: matches per year, 1st innings scores, chasing vs batting first, team win % in Southern Africa

**Stage 2 - Baseline model (Elo)**
- [ ] Build a simple ODI Elo rating
- [ ] Check it on the 2019 and 2023 World Cups with Brier score and log loss

**Stage 3 - Match win probability model**
- [ ] Make team and venue features (recent form, results in Southern Africa, home advantage)
- [ ] Train logistic regression and a tree boosting model, splitting train and test by date
- [ ] See if they beat Elo

**Stage 4 - 2027 World Cup simulator**
- [ ] Set up the 2027 format (14 teams, two groups of 6, Super 7, semi-finals, final)
- [ ] Simulate the tournament 10,000+ times and get each team's chances

**Stage 5 - Dashboard (Streamlit)**
- [ ] Pick two teams and a venue and see the win chance
- [ ] Show the simulated 2027 tournament chances

## Decisions

Stage 1 choices I made:

- **Afghanistan data:** Cricsheet does not include Afghanistan men's ODIs, and Afghanistan has qualified for 2027. I added their 2015-2026 results from the ESPNcricinfo Statsguru match results page. That page has no scores, so innings runs, toss and D/L are empty for those matches.
- **Start year:** 2015. That gives 1503 matches.
- **Associate teams:** kept all ODIs, including ones with Associate teams.
- **Ties and D/L:** a tie counts as 0.5 for each team. D/L games are kept as normal wins.

Smaller things I did:

- No-result and abandoned matches are kept in `odi_2015_2026.csv` but dropped from `odi_clean.csv`.
- Grounds that changed name are grouped by the Cricsheet `venue_id`. For Afghanistan matches I matched the Statsguru ground to the same Cricsheet `venue_id` where I could.
- Missing cities are filled from other matches at the same ground, or from the end of the venue name.

## Files

- `src/download_data.py` - downloads the Cricsheet men's ODI zip to data/raw/
- `src/parse_odis.py` - reads the zip and saves data/processed/odi_matches.csv
- `src/get_afg_odis.py` - gets Afghanistan ODI results from Statsguru and saves data/processed/afg_odis.csv
- `src/clean_data.py` - joins and cleans the matches, saves odi_2015_2026.csv and odi_clean.csv
- `notebooks/01_eda.ipynb` - EDA charts

To rebuild the data:

```
python src/download_data.py
python src/parse_odis.py
python src/get_afg_odis.py
python src/clean_data.py
```

## Data sources

- [Cricsheet](https://cricsheet.org/) - men's ODI match and ball-by-ball data (licensed under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1.0/)).
- [ESPNcricinfo Statsguru - Afghanistan ODI match results](https://stats.espncricinfo.com/ci/engine/records/team/match_results.html?class=2&id=40&type=team) - Afghanistan men's ODI results, used because Cricsheet leaves them out.
