"""Download the Cricsheet men's ODI JSON archive into data/raw/."""
import time
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
URL = "https://cricsheet.org/downloads/odis_male_json.zip"
OUT_FILE = PROJECT_ROOT / "data" / "raw" / "odis_male_json.zip"


def download(url, out_file, tries=3):
    if out_file.exists() and out_file.stat().st_size > 0:
        print("Already downloaded:", out_file.name)
        return out_file

    out_file.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, tries + 1):
        try:
            print(f"Downloading {url} (try {attempt}) ...")
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            # write to a temp file first so a broken download is not kept as the real one
            tmp = out_file.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.replace(out_file)
            print(f"Saved {out_file.name} ({out_file.stat().st_size / 1e6:.1f} MB)")
            return out_file
        except requests.RequestException as e:
            print("Download failed:", e)
            time.sleep(5 * attempt)
    raise RuntimeError("Could not download " + url)


if __name__ == "__main__":
    download(URL, OUT_FILE)
