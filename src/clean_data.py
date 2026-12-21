"""Clean the ODI match list for 2015-2026.

Joins the Cricsheet matches with the Afghanistan matches from Statsguru, fills in
missing cities, adds the host country and a ground key, and saves two files:
odi_2015_2026.csv with every match, and odi_clean.csv without no-results.
"""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data" / "processed"
START_YEAR = 2015

# host country for every Cricsheet ground (by venue_id)
COUNTRY_BY_VENUE_ID = {
    # South Africa
    "05ceed33": "South Africa", "132928e2": "South Africa", "25b64fb5": "South Africa",
    "3dc422fc": "South Africa", "405a8927": "South Africa", "72923025": "South Africa",
    "72c91202": "South Africa", "80fc5774": "South Africa", "a899c2b7": "South Africa",
    "c3e37c1f": "South Africa", "e8345861": "South Africa", "fcc90eb2": "South Africa",
    # Zimbabwe
    "1b07faf3": "Zimbabwe", "3d9c33b7": "Zimbabwe", "586b8dfc": "Zimbabwe",
    "6bfc6938": "Zimbabwe", "81137e75": "Zimbabwe",
    # Namibia
    "0b786e7b": "Namibia", "2895d86a": "Namibia", "467bfb75": "Namibia",
    "7e666178": "Namibia", "8e7cb417": "Namibia",
    # Australia
    "1fdf4def": "Australia", "241ce892": "Australia", "2489737f": "Australia",
    "291a7a33": "Australia", "3198489d": "Australia", "477f1ae2": "Australia",
    "5e7136c5": "Australia", "76b33ab4": "Australia", "783a2b83": "Australia",
    "8357eaa5": "Australia", "89068030": "Australia", "ba1305a8": "Australia",
    "ca92c7ab": "Australia",
    # New Zealand
    "189d0732": "New Zealand", "23d8819f": "New Zealand", "2592a1a2": "New Zealand",
    "63714fc3": "New Zealand", "7152cefb": "New Zealand", "993ce27b": "New Zealand",
    "a0891586": "New Zealand", "a1d67071": "New Zealand", "b4715b8e": "New Zealand",
    "be2a1b44": "New Zealand", "d5289528": "New Zealand", "d9627581": "New Zealand",
    "f2b98fd6": "New Zealand", "f380dc0d": "New Zealand",
    # England
    "0443d94f": "England", "2a20f4bc": "England", "4f19260e": "England",
    "50039b09": "England", "6b2f7c19": "England", "7e0fa9a4": "England",
    "93304ba7": "England", "afed0e37": "England", "b97da5c8": "England",
    "c6e9ea3f": "England", "cc221190": "England", "cc767911": "England",
    # Wales (World Cup 2019 games in Cardiff)
    "9eecb9ce": "Wales",
    # Scotland
    "035dc474": "Scotland", "044780b6": "Scotland", "a09dc076": "Scotland",
    "cce804bb": "Scotland", "e542d88c": "Scotland",
    # Ireland (Stormont and Bready are in Northern Ireland)
    "67e29339": "Ireland", "6ab3b11e": "Ireland", "a656b2cd": "Ireland",
    "c4f77dc5": "Ireland",
    # India
    "05b1646a": "India", "1b74c7ea": "India", "351ac0b1": "India", "354f95b9": "India",
    "3b6df8ab": "India", "5094a793": "India", "5a985b66": "India", "5bbd83c0": "India",
    "5d785c7e": "India", "60ce0fe1": "India", "61e72dcd": "India", "62097f9d": "India",
    "672f066b": "India", "6b0a6071": "India", "6cbe6b49": "India", "6f9052c3": "India",
    "7fc5a5e5": "India", "829f2233": "India", "833af9c5": "India", "8d1d7db9": "India",
    "92dc91a4": "India", "97ce693c": "India", "98010cd2": "India", "9dd68e5f": "India",
    "9e236baa": "India", "a0fc5764": "India", "a5199fe6": "India", "a682fc55": "India",
    "cc5717a5": "India", "db68cea3": "India", "dea6641b": "India", "deae8c56": "India",
    "dfed09f0": "India", "ed4e4230": "India", "eef26f35": "India", "f4fe4119": "India",
    "5057d88a": "India",
    # Pakistan
    "3562399b": "Pakistan", "4666efc5": "Pakistan", "64e8f8d7": "Pakistan",
    "70795294": "Pakistan", "b2797cc7": "Pakistan", "c3607be2": "Pakistan",
    "dab94618": "Pakistan", "e3543cd1": "Pakistan",
    # Sri Lanka
    "146a8a08": "Sri Lanka", "163af78d": "Sri Lanka", "2e3b883d": "Sri Lanka",
    "4bacac99": "Sri Lanka", "58512cad": "Sri Lanka", "b7eee9e3": "Sri Lanka",
    "eadbad25": "Sri Lanka",
    # Bangladesh
    "044842ae": "Bangladesh", "425055d2": "Bangladesh", "5c9da760": "Bangladesh",
    "6a2a3465": "Bangladesh", "73bb627b": "Bangladesh", "a167b335": "Bangladesh",
    "b1f9d65d": "Bangladesh", "f5913055": "Bangladesh",
    # West Indies
    "01a4fdb1": "West Indies", "024d9dc3": "West Indies", "4414dcff": "West Indies",
    "441641a6": "West Indies", "59c5568b": "West Indies", "9a7cfff8": "West Indies",
    "a1af6c3f": "West Indies", "a2a2eb9b": "West Indies", "ada144d6": "West Indies",
    "b46ed39f": "West Indies", "d2a4ff70": "West Indies", "d2fdb0fb": "West Indies",
    # United Arab Emirates
    "12c104c1": "United Arab Emirates", "2fa1bb17": "United Arab Emirates",
    "a48e1e3a": "United Arab Emirates", "abca06f8": "United Arab Emirates",
    # others
    "0c1f648d": "United States of America", "aeb7f2e0": "United States of America",
    "df84525d": "United States of America",
    "6802a4ed": "Canada", "8732bcd1": "Canada",
    "27885932": "Netherlands", "2c7e2200": "Netherlands", "35d10c8a": "Netherlands",
    "9d8bd95b": "Netherlands", "aee522f9": "Netherlands",
    "13328e0d": "Nepal", "6056f871": "Nepal",
    "7d0ce327": "Oman", "fcb438b3": "Oman",
    "8243d26f": "Kenya", "9a0e6fdf": "Kenya", "a44b2e74": "Kenya", "bd7cf747": "Kenya",
    "7ec079d9": "Hong Kong",
    "8755e10d": "Malaysia", "bf040d61": "Malaysia", "e74170c2": "Malaysia",
    "aa30d19d": "Papua New Guinea",
    "c132f7e3": "Qatar",
}

# Afghanistan rows have the Statsguru ground id instead of the Cricsheet venue_id.
# Map it to the Cricsheet venue_id so the same ground gets the same ground_key.
AFG_GROUND_TO_VENUE_ID = {
    "481147": "abca06f8", "392627": "a48e1e3a", "59396": "12c104c1", "56370": "241ce892",
    "58827": "d9627581", "56490": "1fdf4def", "58857": "189d0732", "56544": "3198489d",
    "59537": "81137e75", "59534": "1b07faf3", "59392": "2fa1bb17", "59269": "044780b6",
    "58588": "67e29339", "236761": "a167b335", "59545": "586b8dfc", "59547": "6bfc6938",
    "59518": "441641a6", "56831": "afed0e37", "56874": "9eecb9ce", "57351": "cc221190",
    "57160": "2a20f4bc", "57312": "0443d94f", "57092": "7e0fa9a4", "1070094": "ed4e4230",
    "56658": "425055d2", "434211": "b7eee9e3", "434210": "58512cad", "59306": "146a8a08",
    "58967": "4666efc5", "58056": "a682fc55", "58040": "eef26f35", "58008": "6b0a6071",
    "545380": "6f9052c3", "58324": "9e236baa", "57851": "dea6641b", "58956": "70795294",
    "58650": "c4f77dc5",
}

# grounds that are only in the Afghanistan data
AFG_ONLY_GROUNDS = {
    "942501": ("greater noida sports complex ground", "India"),
    "1145946": ("rajiv gandhi international cricket stadium dehradun", "India"),
    "698949": ("west end park international cricket stadium doha", "Qatar"),
}


def fill_city(df):
    df = df.copy()
    df["city"] = df["city"].replace("", pd.NA)
    # use the city from other matches at the same ground first
    known = df.dropna(subset=["city"]).groupby("venue_id")["city"].first()
    df["city"] = df["city"].fillna(df["venue_id"].map(known))
    # if the city is still missing and the venue name ends with it, take that part
    still_missing = df["city"].isna()
    df.loc[still_missing, "city"] = df.loc[still_missing, "venue"].apply(
        lambda v: v.split(", ")[-1] if ", " in v else pd.NA)
    # Galle International Stadium has no city in Cricsheet and no comma in the name
    df.loc[df["city"].isna() & df["venue"].str.startswith("Galle"), "city"] = "Galle"
    return df


def add_ground_key(df):
    df = df.copy()
    df["ground_key"] = df["venue_id"]
    afg = df["source"] == "espncricinfo_statsguru"
    mapped = df.loc[afg, "venue_id"].map(AFG_GROUND_TO_VENUE_ID)
    only_afg = df.loc[afg, "venue_id"].map(lambda g: AFG_ONLY_GROUNDS.get(g, (None,))[0])
    df.loc[afg, "ground_key"] = mapped.fillna(only_afg)
    return df


def add_host_country(df):
    df = df.copy()
    df["host_country"] = df["ground_key"].map(COUNTRY_BY_VENUE_ID)
    for key, country in AFG_ONLY_GROUNDS.values():
        df.loc[df["ground_key"] == key, "host_country"] = country
    return df


def pair_key(df):
    return df["date"] + " " + df[["team1", "team2"]].apply(lambda r: " v ".join(sorted(r)), axis=1)


def main():
    cs = pd.read_csv(DATA / "odi_matches.csv", dtype={"match_id": str, "venue_id": str})
    afg = pd.read_csv(DATA / "afg_odis.csv", dtype={"match_id": str, "venue_id": str})
    cs = cs[cs["year"] >= START_YEAR].copy()
    cs["source"] = "cricsheet"
    afg["source"] = "espncricinfo_statsguru"
    print("Cricsheet matches from", START_YEAR, ":", len(cs))
    print("Afghanistan matches from Statsguru:", len(afg))

    df = pd.concat([cs, afg], ignore_index=True)
    df = df.sort_values(["date", "match_id"]).reset_index(drop=True)

    before = len(df)
    df = df[~pair_key(df).duplicated()].reset_index(drop=True)
    print("Duplicates removed:", before - len(df))

    df = fill_city(df)
    df = add_ground_key(df)
    df = add_host_country(df)

    print("Missing city:", df["city"].isna().sum())
    print("Missing ground_key:", df["ground_key"].isna().sum())
    print("Missing host_country:", df["host_country"].isna().sum())
    if df["host_country"].isna().any():
        print(df[df["host_country"].isna()][["venue", "venue_id"]].drop_duplicates())

    df.to_csv(DATA / "odi_2015_2026.csv", index=False)

    clean = df[df["result_type"] != "no result"].copy()
    # 1 if team1 won, 0 if team2 won, 0.5 for a tie
    clean["team1_outcome"] = (clean["winner"] == clean["team1"]).astype(float)
    clean.loc[clean["result_type"] == "tie", "team1_outcome"] = 0.5
    clean.to_csv(DATA / "odi_clean.csv", index=False)

    print()
    print("odi_2015_2026.csv:", len(df), "matches")
    print(df["source"].value_counts().to_string())
    print(df["result_type"].value_counts().to_string())
    print("D/L matches:", (df["method"] == "D/L").sum())
    print("odi_clean.csv:", len(clean), "matches")
    print(clean["team1_outcome"].value_counts().to_string())
    print("D/L matches in clean:", (clean["method"] == "D/L").sum())
    print()
    print("matches by host country (all 2015-2026)")
    print(df["host_country"].value_counts().to_string())
    sa = df["host_country"].isin(["South Africa", "Zimbabwe", "Namibia"])
    print("in South Africa, Zimbabwe or Namibia:", sa.sum())


if __name__ == "__main__":
    main()
