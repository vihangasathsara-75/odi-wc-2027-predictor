# 2027 ODI World Cup Predictor

I'm building a model that gives the chance of each team winning a match at the 2027 ICC Men's Cricket World Cup, which is in South Africa, Zimbabwe and Namibia in Oct-Nov 2027. Then I use those chances to simulate the whole tournament many times, so I can see how often each team reaches the Super 7, the semi-finals, the final and wins the cup.

The model gives a probability, like "South Africa 58% vs England 42%", not just one winner. I can re-run it when new ODIs are played in 2027.

I'm a 2nd-year BSc (Hons) AI & Data Science student at RGU/IIT. I only use real public data, and the sources are listed at the bottom.

## Status

All five stages are done: Stage 1 (data and EDA), Stage 2 (Elo baseline), Stage 3 (match win probability model), Stage 4 (2027 World Cup simulator) and Stage 5 (Streamlit dashboard).

## Plan

**Stage 1 - Data and EDA**
- [x] Download Cricsheet men's ODI data, and add Afghanistan ODIs from ESPNcricinfo Statsguru
- [x] Clean venues, fill missing cities, add host countries, handle no-results, ties and D/L games
- [x] EDA notebook: matches per year, 1st innings scores, chasing vs batting first, team win % in Southern Africa

**Stage 2 - Baseline model (Elo)**
- [x] Build a simple ODI Elo rating
- [x] Check it on the 2019 and 2023 World Cups with Brier score and log loss

**Stage 3 - Match win probability model**
- [x] Make team and venue features (recent form, head to head, results in Southern Africa, run rate, home advantage)
- [x] Train logistic regression, random forest and gradient boosting, splitting train and test by date
- [x] See if they beat Elo

**Stage 4 - 2027 World Cup simulator**
- [x] Set up the 2027 format (14 teams, two groups of 6, Super 7, semi-finals, final)
- [x] Simulate the tournament 10,000+ times and get each team's chances

**Stage 5 - Dashboard (Streamlit)**
- [x] Pick two teams and a venue and see the win chance
- [x] Show the simulated 2027 tournament chances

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

Stage 3 choices I made:

- **Features:** Elo difference, home advantage, win rate in the last 10 ODIs, head to head, win rate in South Africa, Zimbabwe and Namibia, and net run rate in the last 10 matches with scores. All of them only use earlier matches. Win rates use a small prior so teams with few games stay near 0.5.
- **Afghanistan run rate:** the Statsguru rows have no scores, so Afghanistan has no run rate and I set it to 0.
- **Models:** logistic regression (with scaling), random forest and gradient boosting. I also tried logistic regression with only Elo and home advantage.
- **Settings:** picked using matches before the 2019 World Cup only.
- **Test:** same as Stage 2, train on matches before each World Cup and predict the 2019 and 2023 World Cups.
- **Swapping teams:** team1 and team2 are just the order in the data, so I train on each match twice, once with the teams swapped, and average the predictions. Then swapping the teams gives 1 - p.

## Baseline results

Elo checked on the World Cups, which were not used for tuning:

| matches | n | Brier score | log loss | accuracy |
| --- | --- | --- | --- | --- |
| 2019 World Cup | 44 | 0.186 | 0.572 | 74.4% |
| 2023 World Cup | 48 | 0.182 | 0.549 | 70.8% |
| both | 92 | 0.184 | 0.560 | 72.5% |
| 50/50 guess | | 0.250 | 0.693 | 50% |

The 2019 World Cup had 48 matches, but 4 were washed out, so 44 are in the data. The 2019 final was a tie. It counts as 0.5 in the Brier score and is left out of log loss and accuracy.

## Model comparison

Both World Cups, 92 matches:

| model | 2019 Brier | 2019 log loss | 2019 accuracy | 2023 Brier | 2023 log loss | 2023 accuracy | both Brier | both log loss | both accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Elo | 0.186 | 0.572 | 74.4% | 0.182 | 0.549 | 70.8% | 0.184 | 0.560 | 72.5% |
| Logistic regression (Elo + home) | 0.186 | 0.572 | 74.4% | 0.182 | 0.548 | 70.8% | 0.184 | 0.559 | 72.5% |
| Logistic regression (all features) | 0.190 | 0.576 | 74.4% | 0.180 | 0.543 | 77.1% | 0.185 | 0.559 | 75.8% |
| Random forest | 0.194 | 0.586 | 76.7% | 0.185 | 0.557 | 77.1% | 0.189 | 0.571 | 76.9% |
| Gradient boosting | 0.184 | 0.563 | 74.4% | 0.184 | 0.552 | 77.1% | 0.184 | 0.557 | 75.8% |

None of the models clearly beats Elo. Gradient boosting has the same Brier score and a slightly lower log loss, but with only 92 matches that difference could be chance. Elo difference is still the feature that matters most.

## Stage 4 simulation

I use Elo for the simulator, because none of the Stage 3 models clearly beat it.

Stage 4 choices I made:

- **Qualifier and Super Series:** both are simulated with Elo in every run, because the Qualifier is in Feb-Mar 2027 and hasn't been played yet.
- **Rating updates:** ratings change after every simulated match, so a team on a winning run gets stronger during that run. The Qualifier uses K 30, and the Super Series and World Cup use K 60. Every run starts again from the end-of-2026 ratings.
- **Home advantage:** South Africa, Zimbabwe and Namibia get +70 only when they play in their own country. All other matches are neutral.
- **Runs:** 50,000 simulations with seed 2027.

Some parts of the format aren't published yet, so I made these assumptions:

- The Qualifier groups haven't been drawn, so I shuffle the 10 teams into two groups of five in every run. One group plays in Windhoek and the other in South Africa, and I pick which one at random. The Qualifier semi-final and final venues aren't known, so those are neutral.
- Sporting News says the Qualifier winner goes into Group A (Qualifier A) and the Super Series winner into Group B (Qualifier B). I didn't find this on an ICC page.
- I don't simulate runs, so teams level on wins are ordered at random instead of by net run rate. The same goes for the two fourth-placed teams.
- The ICC gave seven teams fixed Super 7 slots for the fixtures. If more than one seeded team goes out, the ICC doesn't say exactly which slot each new team takes, so I use a simple rule: the best fourth-placed team takes AB4 if it has no slot, and other teams take a free slot from their own group first.
- Washouts and ties are ignored, so every simulated match has a winner.
- ODIs between now and the Qualifier are not included.

50,000 simulations:

| team | group stage % | Super 7 % | semi-final % | final % | winner % |
| --- | --- | --- | --- | --- | --- |
| India | 100 | 89.6 | 69.9 | 42.2 | 24.0 |
| South Africa | 100 | 89.2 | 69.3 | 41.2 | 23.3 |
| New Zealand | 100 | 78.7 | 50.4 | 25.1 | 12.1 |
| Australia | 100 | 74.4 | 44.1 | 21.2 | 10.1 |
| Pakistan | 100 | 72.1 | 41.2 | 18.8 | 8.8 |
| Afghanistan | 100 | 68.9 | 37.5 | 16.8 | 7.4 |
| England | 100 | 66.9 | 34.7 | 15.5 | 6.9 |
| Sri Lanka | 100 | 58.7 | 27.3 | 11.1 | 4.6 |
| West Indies | 53.0 | 21.7 | 8.1 | 2.9 | 1.2 |
| Bangladesh | 100 | 29.8 | 8.1 | 2.6 | 0.9 |
| Scotland | 30.4 | 8.7 | 2.4 | 0.8 | 0.3 |
| USA | 24.5 | 6.1 | 1.5 | 0.4 | 0.1 |
| Nepal | 19.8 | 4.5 | 1.1 | 0.4 | 0.1 |
| Zimbabwe | 100 | 16.8 | 2.0 | 0.4 | 0.1 |
| Netherlands | 19.9 | 4.6 | 1.0 | 0.3 | 0.1 |
| Namibia | 23.5 | 4.9 | 0.9 | 0.3 | 0.1 |
| Ireland | 13.9 | 2.7 | 0.5 | 0.1 | 0.1 |
| Jersey | 7.1 | 0.9 | 0.1 | 0.0 | 0.0 |
| UAE | 5.6 | 0.6 | 0.1 | 0.0 | 0.0 |
| Oman | 2.3 | 0.2 | 0.0 | 0.0 | 0.0 |

India and South Africa are the favourites. South Africa is close to India even though its Elo is lower, because it plays most of its matches at home. For the Qualifier teams, "group stage %" is the chance of getting through the Qualifier and the Super Series.

The Qualifier teams' chances of finishing in the top 4 of the Qualifier: West Indies 71.9%, Scotland 54.3%, USA 48.2%, Namibia 46.4%, Netherlands 43.4%, Nepal 43.4%, Ireland 35.6%, Jersey 24.0%, UAE 20.5%, Oman 12.3%.

I also ran it with the ratings kept fixed. Then India wins about 29.6% and South Africa about 28.7%, so updating the ratings lowers the favourites' chances. With K 60 one loss costs a lot, and over a long tournament the strong teams get pulled back a bit.

## Stage 5 dashboard

The dashboard is a Streamlit app in `app.py`. It has three tabs: a match predictor, the tournament simulator and a short "How it works" page with the assumptions.

Live app: (link to be added after deploying)

Stage 5 choices I made:

- **Match predictor:** uses the end-of-2026 Elo ratings. A host gets +70 only when the match is in its own country, the same as in the simulator. The venue can be South Africa, Zimbabwe, Namibia or neutral.
- **Teams:** the match predictor lists the 20 teams that can play in the 2027 World Cup or the Qualifier.
- **Live simulation:** the app runs `simulate_wc.py` when I press the button, instead of showing saved results. The slider goes from 1,000 to 50,000 simulations, and the default is 10,000 so it loads quickly.
- **Seed:** there is a seed box, set to 2027 by default, so the same settings give the same results.

To run the app from the project folder:

```
pip install -r requirements.txt
streamlit run app.py
```

## Files

- `src/download_data.py` - downloads the Cricsheet men's ODI zip to data/raw/
- `src/parse_odis.py` - reads the zip and saves data/processed/odi_matches.csv
- `src/get_afg_odis.py` - gets Afghanistan ODI results from Statsguru and saves data/processed/afg_odis.csv
- `src/clean_data.py` - joins and cleans the matches, saves odi_2015_2026.csv and odi_clean.csv
- `src/elo.py` - runs Elo through the matches, saves odi_with_elo.csv and elo_ratings_2026.csv
- `src/features.py` - makes the pre-match features, saves odi_features.csv and team_features_2026.csv
- `src/train_model.py` - trains and checks the models on the World Cups, saves model_comparison.csv, model_settings_check.csv, wc_model_preds.csv and match_models.joblib
- `notebooks/01_eda.ipynb` - EDA charts
- `notebooks/02_elo_baseline.ipynb` - Elo tuning, World Cup scores and Elo charts
- `src/simulate_wc.py` - simulates the Qualifier, Super Series and World Cup, saves wc2027_sim_results.csv
- `notebooks/03_match_model.ipynb` - features, model comparison and charts
- `notebooks/04_wc_simulator.ipynb` - 2027 format, assumptions, simulation results and charts
- `app.py` - Streamlit dashboard with the match predictor and the tournament simulator
- `requirements.txt` - packages needed to run the dashboard

To rebuild the data:

```
python src/download_data.py
python src/parse_odis.py
python src/get_afg_odis.py
python src/clean_data.py
python src/elo.py
python src/features.py
python src/train_model.py
python src/simulate_wc.py
```

## Data sources

- [Cricsheet](https://cricsheet.org/) - men's ODI match and ball-by-ball data (licensed under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1.0/)).
- [ESPNcricinfo Statsguru - Afghanistan ODI match results](https://stats.espncricinfo.com/ci/engine/records/team/match_results.html?class=2&id=40&type=team) - Afghanistan men's ODI results, used because Cricsheet leaves them out.

## Format sources

- [ICC - Fixture schedule announced for ICC Men's Cricket World Cup 2027](https://www.icc-cricket.com/media-releases/fixture-schedule-announced-for-icc-men-s-cricket-world-cup-2027) - groups, fixtures and venues, Super Series, Super 7 and semi-finals.
- [ICC - Path to 2027 World Cup: Qualifier format confirmed](https://www.icc-cricket.com/news/path-to-2027-world-cup-qualifier-format-confirmed) - Qualifier format.
- [ICC - Final four CWC27 Global Qualifier berths decided in Nepal](https://www.icc-cricket.com/tournaments/icc-cricket-world-cup-2027/news/final-four-cwc27-global-qualifier-berths-decided-in-nepal) - the 10 Qualifier teams.
- [The Namibian - Final spots for Cricket World Cup Qualifier confirmed](https://namibian.com.na/final-spots-for-cricket-world-cup-qualifier-confirmed/) - one Qualifier group in Windhoek and one in South Africa.
- [Sporting News - Namibia's road to 2027 Cricket World Cup](https://www.cricketnews.com/en/cricket/news/namibias-road-2027-cricket-world-cup-qualification-pathway-fixtures/17cf5318c0c830297ccc86b1) - Qualifier winner to Group A, Super Series winner to Group B.

