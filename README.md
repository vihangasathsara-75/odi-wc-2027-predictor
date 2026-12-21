# 2027 ODI World Cup Predictor

I'm building a model that gives the chance of each team winning a match at the 2027 ICC Men's Cricket World Cup, which is in South Africa, Zimbabwe and Namibia in Oct-Nov 2027. Then I use those chances to simulate the whole tournament many times, so I can see how often each team reaches the Super 7, the semi-finals, the final and wins the cup.

The model gives a probability, like "South Africa 58% vs England 42%", not just one winner. I can re-run it when new ODIs are played in 2027.

I'm a 2nd-year BSc (Hons) AI & Data Science student at RGU/IIT. I only use real public data, and the sources are listed at the bottom.

## Status

Stage 1 (data and EDA) and Stage 2 (Elo baseline) are done. Next is Stage 3, the match win probability model.

## Plan

**Stage 1 - Data and EDA**
- [x] Download Cricsheet men's ODI data, and add Afghanistan ODIs from ESPNcricinfo Statsguru
- [x] Clean venues, fill missing cities, add host countries, handle no-results, ties and D/L games
- [x] EDA notebook: matches per year, 1st innings scores, chasing vs batting first, team win % in Southern Africa

**Stage 2 - Baseline model (Elo)**
- [x] Build a simple ODI Elo rating
- [x] Check it on the 2019 and 2023 World Cups with Brier score and log loss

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

Stage 2 choices I made:

- **Home advantage:** a team playing in its own country gets a bonus added to its rating when working out the win chance. England also counts Wales (Cardiff) as home, and every West Indies ground counts as home for West Indies. A host playing at a World Cup is treated as home too.
- **K:** picked by trying different values on 2016-2018 matches only. 2015 is a warm-up so the ratings settle. World Cup matches use a bigger K.
- **Start ratings:** the 10 Full Members in 2015 start at 1500. Afghanistan and Ireland only became Full Members in 2017, so they start at 1250 like the other Associates.

After tuning, K is 30, the World Cup K is 60 and the home bonus is 70. The World Cup K didn't change the 2016-2018 scores much, because the only World Cup before 2019 is in 2015.

## Baseline results

Elo checked on the World Cups, which were not used for tuning:

| matches | n | Brier score | log loss | accuracy |
| --- | --- | --- | --- | --- |
| 2019 World Cup | 44 | 0.186 | 0.572 | 74.4% |
| 2023 World Cup | 48 | 0.182 | 0.549 | 70.8% |
| both | 92 | 0.184 | 0.560 | 72.5% |
| 50/50 guess | | 0.250 | 0.693 | 50% |

The 2019 World Cup had 48 matches, but 4 were washed out, so 44 are in the data. The 2019 final was a tie. It counts as 0.5 in the Brier score and is left out of log loss and accuracy.

## Files

- `src/download_data.py` - downloads the Cricsheet men's ODI zip to data/raw/
- `src/parse_odis.py` - reads the zip and saves data/processed/odi_matches.csv
- `src/get_afg_odis.py` - gets Afghanistan ODI results from Statsguru and saves data/processed/afg_odis.csv
- `src/clean_data.py` - joins and cleans the matches, saves odi_2015_2026.csv and odi_clean.csv
- `src/elo.py` - runs Elo through the matches, saves odi_with_elo.csv and elo_ratings_2026.csv
- `notebooks/01_eda.ipynb` - EDA charts
- `notebooks/02_elo_baseline.ipynb` - Elo tuning, World Cup scores and Elo charts

To rebuild the data:

```
python src/download_data.py
python src/parse_odis.py
python src/get_afg_odis.py
python src/clean_data.py
python src/elo.py
```

## Data sources

- [Cricsheet](https://cricsheet.org/) - men's ODI match and ball-by-ball data (licensed under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1.0/)).
- [ESPNcricinfo Statsguru - Afghanistan ODI match results](https://stats.espncricinfo.com/ci/engine/records/team/match_results.html?class=2&id=40&type=team) - Afghanistan men's ODI results, used because Cricsheet leaves them out.
