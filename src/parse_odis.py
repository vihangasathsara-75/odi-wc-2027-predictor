"""Read the Cricsheet ODI zip and save one row per match to data/processed/odi_matches.csv."""
import json
import zipfile
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZIP_FILE = PROJECT_ROOT / "data" / "raw" / "odis_male_json.zip"
OUT_FILE = PROJECT_ROOT / "data" / "processed" / "odi_matches.csv"


def innings_totals(inn):
    # runs, wickets and balls for one innings
    runs = 0
    wickets = 0
    balls = 0
    for over in inn["overs"]:
        for ball in over["deliveries"]:
            runs += ball["runs"]["total"]
            extras = ball.get("extras", {})
            # wides and no balls don't count as a ball bowled
            if "wides" not in extras and "noballs" not in extras:
                balls += 1
            for w in ball.get("wickets", []):
                # retired hurt is not out, so it isn't a wicket
                if w["kind"] != "retired hurt":
                    wickets += 1
    # penalty runs are stored separately from the ball by ball runs
    for p in inn.get("penalty_runs", {}).values():
        runs += p
    return runs, wickets, balls


def parse_match(match_id, match):
    info = match["info"]
    outcome = info.get("outcome", {})

    row = {}
    row["match_id"] = match_id
    row["date"] = info["dates"][0]  # first day if the match went over to another day
    row["year"] = int(info["dates"][0][:4])
    row["event"] = info.get("event", {}).get("name", "")
    row["team1"] = info["teams"][0]
    row["team2"] = info["teams"][1]
    row["winner"] = outcome.get("winner", "")

    if outcome.get("result") == "no result":
        row["result_type"] = "no result"
    elif outcome.get("result") == "tie":
        row["result_type"] = "tie"
    else:
        row["result_type"] = "normal"

    row["method"] = outcome.get("method", "")
    row["win_by_runs"] = outcome.get("by", {}).get("runs", "")
    row["win_by_wickets"] = outcome.get("by", {}).get("wickets", "")
    row["toss_winner"] = info["toss"]["winner"]
    row["toss_decision"] = info["toss"]["decision"]
    row["venue"] = info["venue"]
    row["city"] = info.get("city", "")
    # Cricsheet gives every ground an id, which stays the same when the ground is renamed
    venues = info.get("registry", {}).get("venues", {})
    row["venue_id"] = list(venues.values())[0] if venues else ""

    # skip super overs, keep only the two main innings
    innings = [i for i in match.get("innings", []) if not i.get("super_over")]
    for num in [1, 2]:
        if len(innings) >= num:
            inn = innings[num - 1]
            runs, wickets, balls = innings_totals(inn)
            row[f"innings{num}_team"] = inn["team"]
            row[f"innings{num}_runs"] = runs
            row[f"innings{num}_wickets"] = wickets
            row[f"innings{num}_balls"] = balls
        else:
            row[f"innings{num}_team"] = ""
            row[f"innings{num}_runs"] = ""
            row[f"innings{num}_wickets"] = ""
            row[f"innings{num}_balls"] = ""
    return row


def main():
    rows = []
    with zipfile.ZipFile(ZIP_FILE) as z:
        for name in z.namelist():
            if not name.endswith(".json"):
                continue
            match = json.loads(z.read(name))
            rows.append(parse_match(name.replace(".json", ""), match))

    df = pd.DataFrame(rows)
    df = df.sort_values(["date", "match_id"]).reset_index(drop=True)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False)
    print("Saved", len(df), "matches to", OUT_FILE)


if __name__ == "__main__":
    main()
