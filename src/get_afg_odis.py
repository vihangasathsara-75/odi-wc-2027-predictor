"""Get Afghanistan men's ODI results from the ESPNcricinfo Statsguru match results table.

Cricsheet leaves out Afghanistan men's ODIs, so I take them from Statsguru instead.
The table only has teams, winner, margin, ground and date, so innings scores, toss
and D/L are left empty.
"""
import re
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parent.parent
URL = "https://stats.espncricinfo.com/ci/engine/records/team/match_results.html?class=2&id=40&type=team"
# copy of the table saved earlier, used if the site does not answer
CACHED_FILE = PROJECT_ROOT / "data" / "raw" / "afg_statsguru_all.csv"
CRICSHEET_FILE = PROJECT_ROOT / "data" / "processed" / "odi_matches.csv"
OUT_FILE = PROJECT_ROOT / "data" / "processed" / "afg_odis.csv"

START_YEAR = 2015

TEAM_NAMES = {"U.A.E.": "United Arab Emirates"}

# Statsguru only gives the city or short ground name. These are the full ground names
# and cities, checked against the Cricsheet venue list where the ground is in it.
GROUNDS = {
    "481147": ("ICC Academy, Dubai", "Dubai"),
    "392627": ("Dubai International Cricket Stadium", "Dubai"),
    "59396": ("Sheikh Zayed Stadium, Abu Dhabi", "Abu Dhabi"),
    "56370": ("Manuka Oval, Canberra", "Canberra"),
    "58827": ("University Oval, Dunedin", "Dunedin"),
    "56490": ("WACA, Perth", "Perth"),
    "58857": ("McLean Park, Napier", "Napier"),
    "56544": ("Sydney Cricket Ground", "Sydney"),
    "59537": ("Queens Sports Club, Bulawayo", "Bulawayo"),
    "59534": ("Bulawayo Athletic Club", "Bulawayo"),
    "59392": ("Sharjah Cricket Stadium", "Sharjah"),
    "59269": ("Grange Cricket Club Ground, Raeburn Place, Edinburgh", "Edinburgh"),
    "58588": ("Civil Service Cricket Club, Stormont, Belfast", "Belfast"),
    "236761": ("Shere Bangla National Stadium, Mirpur", "Mirpur"),
    "59545": ("Harare Sports Club", "Harare"),
    "59547": ("Old Hararians, Harare", "Harare"),
    "942501": ("Greater Noida Sports Complex Ground", "Greater Noida"),
    "59518": ("Darren Sammy National Cricket Stadium, Gros Islet, St Lucia", "Gros Islet"),
    "1145946": ("Rajiv Gandhi International Cricket Stadium, Dehradun", "Dehradun"),
    "56831": ("County Ground, Bristol", "Bristol"),
    "56874": ("Sophia Gardens, Cardiff", "Cardiff"),
    "57351": ("The County Ground, Taunton", "Taunton"),
    "57160": ("Old Trafford, Manchester", "Manchester"),
    "57312": ("The Rose Bowl, Southampton", "Southampton"),
    "57092": ("Headingley, Leeds", "Leeds"),
    "1070094": ("Ekana Cricket Stadium, Lucknow", "Lucknow"),
    "698949": ("West End Park International Cricket Stadium, Doha", "Doha"),
    "56658": ("Zahur Ahmed Chowdhury Stadium, Chattogram", "Chattogram"),
    "434211": ("Pallekele International Cricket Stadium", "Kandy"),
    "434210": ("Mahinda Rajapaksa International Cricket Stadium, Hambantota", "Hambantota"),
    "59306": ("R Premadasa Stadium, Colombo", "Colombo"),
    "58967": ("Gaddafi Stadium, Lahore", "Lahore"),
    "58056": ("Himachal Pradesh Cricket Association Stadium, Dharamsala", "Dharamsala"),
    "58040": ("Arun Jaitley Stadium, Delhi", "Delhi"),
    "58008": ("MA Chidambaram Stadium, Chennai", "Chennai"),
    "545380": ("Maharashtra Cricket Association Stadium, Pune", "Pune"),
    "58324": ("Wankhede Stadium, Mumbai", "Mumbai"),
    "57851": ("Narendra Modi Stadium, Ahmedabad", "Ahmedabad"),
    "58956": ("National Stadium, Karachi", "Karachi"),
    "58650": ("Bready Cricket Club, Magheramason", "Bready"),
}


def download_table(url, tries=3):
    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, headers=headers, timeout=60)
            r.raise_for_status()
            if "Match results" in r.text:
                return r.text
            print("Page came back without the results table")
        except requests.RequestException as e:
            print("Download failed:", e)
        time.sleep(5 * attempt)
    return None


def parse_table(html):
    soup = BeautifulSoup(html, "html.parser")
    table = None
    for t in soup.find_all("table"):
        cap = t.find("caption")
        if cap and cap.get_text(strip=True) == "Match results":
            table = t
            break
    if table is None:
        raise ValueError("Could not find the match results table")

    rows = []
    for tr in table.find("tbody").find_all("tr"):
        cells = tr.find_all("td")
        text = [c.get_text(strip=True) for c in cells]
        # ties, no results and abandoned games have no margin, so that cell is missing
        if len(cells) == 6:
            text.insert(3, "")
            cells.insert(3, None)
        if len(cells) != 7:
            continue
        match_link = cells[6].find("a") if cells[6] else None
        ground_link = cells[4].find("a") if cells[4] else None
        rows.append({
            "team1": text[0],
            "team2": text[1],
            "winner": text[2],
            "margin": text[3],
            "ground": text[4],
            "date_text": text[5],
            "scorecard": text[6],
            "match_id": re.search(r"match/(\d+)", match_link["href"]).group(1) if match_link else "",
            "ground_id": re.search(r"ground/(\d+)", ground_link["href"]).group(1) if ground_link else "",
        })
    return pd.DataFrame(rows)


def load_results():
    html = download_table(URL)
    if html is not None:
        df = parse_table(html)
        CACHED_FILE.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(CACHED_FILE, index=False)
        print("Downloaded", len(df), "Afghanistan ODIs from Statsguru")
        return df
    print("Using the saved copy:", CACHED_FILE)
    return pd.read_csv(CACHED_FILE, dtype=str)


def margin_number(margin, word):
    # "89 runs" -> 89 when word is "run", otherwise empty
    if isinstance(margin, str) and word in margin:
        return int(margin.split()[0])
    return None


def make_rows(df):
    df = df.copy()
    # a few games went into a second day, like "Jul 3-4, 2012", so keep the first day
    first_day = df["date_text"].str.replace(r"(\d+)-\d+,", r"\1,", regex=True)
    df["date"] = pd.to_datetime(first_day, format="%b %d, %Y")
    df["year"] = df["date"].dt.year
    df = df[df["year"] >= START_YEAR]

    out = pd.DataFrame()
    out["match_id"] = df["match_id"]
    out["date"] = df["date"].dt.strftime("%Y-%m-%d")
    out["year"] = df["year"]
    out["event"] = ""
    out["team1"] = df["team1"].replace(TEAM_NAMES)
    out["team2"] = df["team2"].replace(TEAM_NAMES)

    winner = df["winner"].replace(TEAM_NAMES)
    # abandoned and no result are both matches without a result
    no_result = winner.isin(["no result", "abandoned"])
    tie = winner == "tied"
    out["winner"] = winner.where(~no_result & ~tie, "")
    out["result_type"] = "normal"
    out.loc[no_result, "result_type"] = "no result"
    out.loc[tie, "result_type"] = "tie"

    # Statsguru does not say if a match was decided by D/L, so method stays empty
    out["method"] = ""
    out["win_by_runs"] = df["margin"].apply(lambda m: margin_number(m, "run"))
    out["win_by_wickets"] = df["margin"].apply(lambda m: margin_number(m, "wicket"))
    out["toss_winner"] = ""
    out["toss_decision"] = ""

    missing = set(df["ground_id"]) - set(GROUNDS)
    if missing:
        raise ValueError("Ground ids not in GROUNDS: " + str(missing))
    out["venue"] = df["ground_id"].map(lambda g: GROUNDS[g][0])
    out["city"] = df["ground_id"].map(lambda g: GROUNDS[g][1])
    # keep the Statsguru ground id, it is the same when a ground changes name
    out["venue_id"] = df["ground_id"]

    for col in ["innings1_team", "innings1_runs", "innings1_wickets", "innings1_balls",
                "innings2_team", "innings2_runs", "innings2_wickets", "innings2_balls"]:
        out[col] = ""
    return out.reset_index(drop=True)


def check_overlap(afg):
    # no Afghanistan match should already be in the Cricsheet file
    cs = pd.read_csv(CRICSHEET_FILE, dtype=str)
    cs_afg = cs[(cs.team1 == "Afghanistan") | (cs.team2 == "Afghanistan")]
    print("Afghanistan matches already in Cricsheet:", len(cs_afg))

    def key(d):
        return d["date"] + " " + d[["team1", "team2"]].apply(lambda r: " v ".join(sorted(r)), axis=1)

    same = set(key(afg)) & set(key(cs))
    print("Same date and teams in both files:", len(same))
    return len(cs_afg), len(same)


def main():
    raw = load_results()
    afg = make_rows(raw)
    check_overlap(afg)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    afg.to_csv(OUT_FILE, index=False)
    print("Saved", len(afg), "matches to", OUT_FILE)
    print(afg.result_type.value_counts().to_string())


if __name__ == "__main__":
    main()
