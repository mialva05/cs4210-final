#@@ plots.helpers
import json, os, re, sys, time
from common import load_data, OUT

ARTICLES = r"(The|A|An|La|Le|Les|Il|Das|Der|Die|El|L')"

def year_of(title):
    m = re.search(r"\((\d{4})\)\s*$", title)
    return m.group(1) if m else None

def clean_title(title):
    """'Bug's Life, A (1998)' -> "A Bug's Life"; drops year and foreign alt titles."""
    t = re.sub(r"\s*\(\d{4}\)\s*$", "", title)             # remove the year
    while re.search(r"\s*\([^()]*\)\s*$", t):               # remove (alt title) groups
        t = re.sub(r"\s*\([^()]*\)\s*$", "", t)
    m = re.match(r"^(.*), " + ARTICLES + r"$", t)           # move trailing article
    if m:
        art = m.group(2)
        t = art + m.group(1) if art.endswith("'") else art + " " + m.group(1)
    return t.strip()

#@@ plots.fetch
def fetch_all(api_key, session=None, path=OUT + "plots.json"):
    """Look every movie up on TMDB and cache its plot overview (resumable)."""
    import requests
    session = session or requests.Session()
    d = load_data()
    cache = json.load(open(path)) if os.path.exists(path) else {}
    for n, row in d.m.iterrows():
        key = str(row.i)
        if key in cache:                                    # already fetched
            continue
        overview = ""
        for q in (clean_title(row.title), ):                # main title only
            params = dict(api_key=api_key, query=q)
            y = year_of(row.title)
            if y: params["year"] = y
            for attempt in range(4):                        # retry on rate limit
                resp = session.get("https://api.themoviedb.org/3/search/movie",
                                   params=params, timeout=20)
                if resp.status_code == 429:
                    time.sleep(2 + attempt * 2); continue
                break
            if resp.ok and resp.json().get("results"):
                overview = resp.json()["results"][0].get("overview", "") or ""
        cache[key] = overview
        if n % 200 == 0:                                    # save progress
            json.dump(cache, open(path, "w"))
            print(f"{n}/{len(d.m)} movies done", flush=True)
        time.sleep(0.03)                                    # stay under rate limit
    json.dump(cache, open(path, "w"))
    have = sum(1 for v in cache.values() if v)
    print(f"plots found for {have} of {len(cache)} movies")

if __name__ == "__main__":
    fetch_all(os.environ["TMDB_API_KEY"])                   # key read from environment
