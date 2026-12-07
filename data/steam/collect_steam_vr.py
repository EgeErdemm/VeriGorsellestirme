#!/usr/bin/env python3
"""Collect a reproducible, resumable sample of the Steam VR game catalog."""

import argparse
import csv
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
from html import unescape
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import urlencode

HERE = Path(__file__).resolve().parent
STORE = "https://store.steampowered.com"
SPY = "https://steamspy.com/api.php"
BROWSE = "https://api.steampowered.com/IStoreBrowseService/GetItems/v1/"
COLUMNS = (
    "appid title developer publisher release_date release_year genres vr_support price_usd "
    "initial_price_usd discount_pct is_free positive negative total_reviews positive_ratio "
    "review_score_desc owners_low owners_high owners_mid ccu avg_playtime_min median_playtime_min "
    "screenshot_count movie_count desc_chars language_count dlc_count metacritic has_website source collected_at"
).split()
GENRES = {
    1: "Action", 2: "Strategy", 3: "RPG", 4: "Casual", 9: "Racing",
    18: "Sports", 23: "Indie", 25: "Adventure", 28: "Simulation",
    29: "Massively Multiplayer", 37: "Free To Play", 50: "Accounting",
    51: "Animation & Modeling", 52: "Audio Production", 53: "Design & Illustration",
    54: "Education", 55: "Photo Editing", 56: "Software Training", 57: "Utilities",
    58: "Video Production", 59: "Web Publishing", 60: "Game Development",
    70: "Early Access", 71: "Violent", 72: "Gore", 73: "Nudity",
    74: "Sexual Content", 80: "Movie",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def url(base, **query):
    return f"{base}?{urlencode(query)}"


def integer(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class Cache:
    """Keep validated responses and resume after an interrupted append."""

    def __init__(self, file):
        self.file = file
        self.entries = {}
        file.seek(0)
        for line in file:
            try:
                entry = json.loads(line)
                self.entries[entry["key"]] = entry
            except (ValueError, KeyError):
                continue
        file.seek(0, 2)
        if file.tell():
            file.seek(file.tell() - 1)
            if file.read(1) != b"\n":
                file.write(b"\n")
                file.flush()

    def get(self, key, default=None):
        return self.entries.get(key, {}).get("data", default)

    def put(self, key, data):
        entry = {"key": key, "collected_at": utc_now(), "data": data}
        self.file.write((json.dumps(entry, ensure_ascii=False) + "\n").encode())
        self.file.flush()
        self.entries[key] = entry


class Client:
    """Use one global request cadence and honor Retry-After on HTTP 429."""

    def __init__(self):
        self.next_request = 0.0
        self.last_status = None

    def request(self, address, attempts=3):
        for attempt in range(attempts):
            time.sleep(max(0, self.next_request - time.monotonic()))
            try:
                response = subprocess.run(
                    ["curl", "-sS", "--compressed", "--max-time", "20", "-w",
                     "\n%{http_code}\t%header{cf-mitigated}\t%header{retry-after}", address],
                    check=True, capture_output=True,
                )
                body, metadata = response.stdout.rsplit(b"\n", 1)
                code, challenge, retry_after = metadata.decode().split("\t")
                code = int(code)
            except (subprocess.CalledProcessError, ValueError) as exc:
                print(f"Request failed: {exc}", flush=True)
                code, body, challenge, retry_after = 0, b"", "", ""
            self.next_request = time.monotonic() + 1.5
            if code == 429:
                delay = integer(retry_after)
                if delay is None and retry_after:
                    try:
                        delay = parsedate_to_datetime(retry_after).timestamp() - time.time()
                    except (TypeError, ValueError, OverflowError):
                        pass
                delay = max(60 * 2**attempt, delay or 0)
                self.next_request += delay
                print(f"HTTP 429: waiting {delay:.0f} seconds", flush=True)
            elif code == 0 or 500 <= code <= 599:
                self.next_request += 3 * 2**attempt
            else:
                return code, challenge, body
        return code, challenge, body

    def json(self, address):
        code, _, body = self.request(address)
        self.last_status = code
        if code == 200:
            try:
                return json.loads(body)
            except ValueError:
                pass
        print(f"No JSON (HTTP {code}): {address[:160]}", flush=True)
        return None


class SearchApps(HTMLParser):
    """Read singleton app links only. Steam also displays bundles and packages."""

    def __init__(self, markup):
        super().__init__()
        self.apps = []
        self.feed(markup)

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        fields = dict(attrs)
        appid = integer(fields.get("data-ds-appid"))
        if appid and fields.get("data-ds-itemkey") == f"App_{appid}":
            self.apps.append(appid)


def steamspy_data(cache):
    apps = {}
    for key, record in cache.entries.items():
        data = record["data"]
        if key.startswith("spy_all:") or key in {"spy_vr", "spy_vr_only"}:
            apps.update({integer(item["appid"]): (item, record["collected_at"]) for item in data.values()
                         if isinstance(item, dict) and item.get("appid") not in (None, 999999)})
        elif key.startswith("spy_app:") and data:
            apps[integer(data["appid"])] = (data, record["collected_at"])
    return apps


def initial_sources(cache, client):
    if cache.get("steamdb_proper") is None:
        code, challenge, _ = client.request("https://steamdb.info/tag/21978/", attempts=1)
        cache.put("steamdb_proper", {"status": code, "cf_mitigated": challenge})
    status = cache.get("steamdb_proper")
    print(f"SteamDB: HTTP {status['status']}, cf-mitigated={status['cf_mitigated'] or '-'}", flush=True)
    for key, tag in (("spy_vr", "VR"), ("spy_vr_only", "VR Only")):
        if cache.get(key) is None:
            data = client.json(url(SPY, request="tag", tag=tag))
            if isinstance(data, dict):
                cache.put(key, data)
        print(f"SteamSpy {tag}: {len(cache.get(key, {}))} records", flush=True)


def browse_batch(cache, client, ids):
    request = {
        "ids": [{"appid": appid} for appid in ids],
        "context": {"language": "english", "country_code": "US", "steam_realm": 1},
        "data_request": {
            "include_basic_info": True, "include_release": True, "include_platforms": True,
            "include_ratings": True, "include_reviews": True, "include_screenshots": True,
            "include_trailers": True, "include_supported_languages": True,
            "include_extra_details": True, "include_links": True,
        },
    }
    payload = client.json(url(BROWSE, input_json=json.dumps(request, separators=(",", ":"))))
    if not isinstance(payload, dict):
        return
    returned = payload.get("response", {}).get("store_items", [])
    for item in returned:
        appid = integer(item.get("appid", item.get("id")))
        if appid in ids and item.get("success") == 1:
            cache.put(f"browse:{appid}", item)


def release_iso(value):
    if not value:
        return None
    for pattern in ("%b %d, %Y", "%d %b, %Y", "%B %d, %Y", "%d %B, %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value.strip(), pattern).date().isoformat()
        except ValueError:
            continue
    return None


def vr_support(store_item, detail=None):
    if detail:
        categories = {item["id"] for item in detail.get("categories", [])}
        if 54 in categories:
            return "VR Only"
        if categories & {31, 52, 53}:
            return "VR Supported"
    categories = set(store_item.get("categories", {}).get("feature_categoryids", []))
    vr = store_item.get("platforms", {}).get("vr_support", {})
    if 54 in categories or vr.get("vrhmd_only"):
        return "VR Only"
    if categories & {31, 52, 53} or vr.get("vrhmd"):
        return "VR Supported"
    return None


def rows_from_catalog(cache, ids):
    for appid in ids:
        item = cache.get(f"browse:{appid}", {})
        raw = cache.get(f"details:{appid}", {})
        envelope = raw.get(str(appid), {})
        detail = envelope.get("data") if envelope.get("success") else None
        # Steam item_type=0 is an app. The Store app type enum assigns 0 to games.
        if item.get("item_type") != 0 or item.get("type") != 0 or item.get("is_coming_soon"):
            continue
        if item.get("release", {}).get("is_coming_soon"):
            continue
        if detail and detail.get("type") != "game":
            continue
        support = vr_support(item, detail)
        if support:
            yield appid, item, detail, support


def collect_catalog(cache, client, target, spy_pages):
    ids = dict.fromkeys(
        int(key) for source in ("spy_vr_only", "spy_vr") for key in cache.get(source, {})
        if key.isdigit() and key != "999999"
    )
    last_spy = max((entry["collected_at"] for key, entry in cache.entries.items()
                    if key.startswith("spy_all:")), default=None)
    elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(last_spy)).total_seconds() if last_spy else 60
    next_spy = time.monotonic() + max(0, 60 - elapsed)
    attempted = set()
    for start in range(0, 10000, 100):
        key = f"search:{start}"
        search = cache.get(key)
        if search is None:
            search = client.json(url(
                f"{STORE}/search/results/", query="", start=start, count=100, infinite=1,
                category1=998, vrsupport="401,402", cc="us", l="english", hidef2p=0,
            ))
            if not isinstance(search, dict) or not search.get("success"):
                break
            cache.put(key, search)
        ids.update(dict.fromkeys(SearchApps(search.get("results_html", "")).apps))
        new_ids = [appid for appid in ids if appid not in attempted and f"browse:{appid}" not in cache.entries]
        attempted.update(new_ids)
        for offset in range(0, len(new_ids), 100):
            browse_batch(cache, client, new_ids[offset:offset + 100])
        if time.monotonic() >= next_spy:
            page = next((p for p in range(spy_pages) if f"spy_all:{p}" not in cache.entries), None)
            if page is not None:
                data = client.json(url(SPY, request="all", page=page))
                if isinstance(data, dict) and data:
                    cache.put(f"spy_all:{page}", data)
                next_spy = time.monotonic() + 60
        qualified = sum(1 for _ in rows_from_catalog(cache, ids))
        print(f"Search offset {start}: {len(ids)} candidates, {qualified} verified games", flush=True)
        if qualified >= target or start + 100 >= search.get("total_count", 0):
            break
    return list(ids)


def collect_prices(cache, client, games):
    """Steam's price_overview filter accepts multiple app IDs per request."""
    ids = [str(appid) for appid, _, detail, _ in games
           if detail is None and f"price:{appid}" not in cache.entries]
    for offset in range(0, len(ids), 100):
        batch = ids[offset:offset + 100]
        data = client.json(url(f"{STORE}/api/appdetails", appids=",".join(batch),
                               filters="price_overview", cc="us", l="english"))
        if not isinstance(data, dict):
            continue
        for appid in batch:
            if appid not in data:
                continue
            payload = data[appid].get("data")
            price = payload.get("price_overview", {}) if isinstance(payload, dict) else {}
            cache.put(f"price:{appid}", price)


def cents_to_dollars(value):
    amount = integer(value)
    return f"{amount / 100:.2f}" if amount is not None else None


def make_row(cache, appid, item, detail, support, spy_record):
    key = f"browse:{appid}"
    sources = ["steam_store_browse"]
    timestamp = cache.entries[key]["collected_at"]
    basic = item.get("basic_info", {})
    extra = item.get("extra_details", {})
    links = extra.get("links_and_info", {})
    epoch = item.get("release", {}).get("steam_release_date")
    release = datetime.fromtimestamp(epoch, timezone.utc).date().isoformat() if epoch else None
    genres = [GENRES[code] for code in links.get("genreids", []) if code in GENRES]
    option = item.get("self_purchase_option") or item.get("best_purchase_option", {})
    free = bool(item.get("is_free"))
    final, initial, discount = None, None, None
    if option.get("included_game_count", 1) == 1 and not option.get("bundleid"):
        final = option.get("final_price_in_cents")
        initial = option.get("original_price_in_cents")
        discount = option.get("discount_pct")
        if final is not None and discount is None:
            discount = 0
        if initial is None and discount == 0:
            initial = final
    if free:
        final = initial = discount = 0
    price = cache.get(f"price:{appid}", {})
    detail_price = (detail or {}).get("price_overview", {})
    if price.get("currency") == "USD" and detail_price.get("currency") != "USD" and not free:
        sources.append("steam_store_appdetails_price")
        timestamp = max(timestamp, cache.entries[f"price:{appid}"]["collected_at"])
        final, initial, discount = price.get("final"), price.get("initial"), price.get("discount_percent")
    spy, spy_timestamp = spy_record
    owner_text = str(spy.get("owners") or "").replace(",", "")
    owner_match = re.fullmatch(r"(\d+)\s*\.\.\s*(\d+)", owner_text)
    low, high = map(int, owner_match.groups()) if owner_match else (None, None)
    positive = integer(spy.get("positive"))
    negative = integer(spy.get("negative"))
    if spy:
        sources.append("steamspy")
        timestamp = max(timestamp, spy_timestamp)
    screenshot_data = item.get("screenshots", {})
    screenshots = screenshot_data.get("all_ages_screenshots", []) + screenshot_data.get("mature_content_screenshots", [])
    trailers = [trailer for group in item.get("trailers", {}).values()
                if isinstance(group, list) for trailer in group]
    language_ids = {(lang.get("elanguage", -1), lang.get("eadditionallanguage", -1))
                    for lang in item.get("supported_languages", [])
                    if lang.get("supported") or lang.get("full_audio") or lang.get("subtitles")}
    review_catalog = item.get("reviews", {}).get("summary_filtered", {})
    label = review_catalog.get("review_score_label") or None
    dlc_info = extra.get("dlc_for_purchase", {})
    dlc = dlc_info.get("dlc_count", len(dlc_info.get("dlc", []))) if extra else None
    metacritic = extra.get("metacritic", {}).get("score")
    website = bool(links.get("website")) if extra else None
    developers = " | ".join(entry["name"] for entry in basic.get("developers", []))
    publishers = " | ".join(entry["name"] for entry in basic.get("publishers", []))
    desc = basic.get("short_description")
    screenshot_count = len({shot["filename"] for shot in screenshots if shot.get("filename")})
    movie_count = len({movie["trailer_base_id"] for movie in trailers if movie.get("trailer_base_id")})
    language_count = len(language_ids) if "supported_languages" in item else None

    if detail:
        sources.append("steam_store_appdetails")
        timestamp = max(timestamp, cache.entries[f"details:{appid}"]["collected_at"])
        release = release_iso(detail.get("release_date", {}).get("date")) or release
        genres = [genre["description"] for genre in detail.get("genres", [])] or genres
        developers = " | ".join(detail.get("developers", [])) or developers
        publishers = " | ".join(detail.get("publishers", [])) or publishers
        free = detail.get("is_free", free)
        if detail_price.get("currency") == "USD":
            final = detail_price.get("final")
            initial = detail_price.get("initial")
            discount = detail_price.get("discount_percent")
        if free:
            final = initial = discount = 0
        desc = detail.get("short_description", desc)
        screenshot_count = len(detail.get("screenshots", []))
        movie_count = len(detail.get("movies", []))
        dlc = len(detail.get("dlc", []))
        metacritic = detail.get("metacritic", {}).get("score", metacritic)
        website = bool(detail.get("website"))
        names = detail.get("supported_languages")
        if names:
            # Steam appdetails appends a footnote for full-audio support.
            names = re.split(r"<br\s*/?>", names, maxsplit=1, flags=re.I)[0]
            names = re.sub(r"<[^>]+>", "", names)
            language_count = len({name.strip().strip("*") for name in unescape(names).split(",") if name.strip()})

    summary = cache.get(f"reviews:{appid}")
    if summary:
        sources.append("steam_reviews")
        timestamp = max(timestamp, cache.entries[f"reviews:{appid}"]["collected_at"])
        positive, negative = summary.get("total_positive"), summary.get("total_negative")
        label = summary.get("review_score_desc") or None
    elif (positive is not None and negative is not None and positive + negative == 0
          and review_catalog.get("review_count", 0) > 0
          and review_catalog.get("percent_positive") is not None):
        positive = negative = None
    if positive is not None and negative is not None:
        total = positive + negative
        ratio = round(positive / total, 8) if total else None
    else:
        # Store Browse provides an independently reported total and rounded share.
        # It does not report exact positive or negative counts.
        total = review_catalog.get("review_count")
        percent = review_catalog.get("percent_positive")
        ratio = percent / 100 if total and percent is not None else None
    return {
        "appid": appid,
        "title": item.get("name"),
        "developer": developers or spy.get("developer") or None,
        "publisher": publishers or spy.get("publisher") or None,
        "release_date": release,
        "release_year": release[:4] if release else None,
        "genres": " | ".join(genres) or None,
        "vr_support": support,
        "price_usd": cents_to_dollars(final),
        "initial_price_usd": cents_to_dollars(initial),
        "discount_pct": discount,
        "is_free": free,
        "positive": positive,
        "negative": negative,
        "total_reviews": total,
        "positive_ratio": ratio,
        "review_score_desc": label,
        "owners_low": low,
        "owners_high": high,
        "owners_mid": (low + high) / 2 if owner_match else None,
        "ccu": integer(spy.get("ccu")),
        "avg_playtime_min": integer(spy.get("average_forever")),
        "median_playtime_min": integer(spy.get("median_forever")),
        "screenshot_count": screenshot_count,
        "movie_count": movie_count,
        "desc_chars": len(desc) if isinstance(desc, str) else None,
        "language_count": language_count,
        "dlc_count": dlc,
        "metacritic": metacritic,
        "has_website": website,
        "source": " | ".join(sources),
        "collected_at": timestamp,
    }


def export(cache, ids, target):
    spy = steamspy_data(cache)
    games = list(rows_from_catalog(cache, ids))[:target]
    destination = HERE / "SteamVR_Games_2026.csv"
    temporary = destination.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for appid, item, detail, support in games:
            writer.writerow(make_row(cache, appid, item, detail, support, spy.get(appid, ({}, None))))
    temporary.replace(destination)
    return games


def enrich(cache, client, ids, target, limit):
    games = list(rows_from_catalog(cache, ids))[:target]
    attempts = 0
    spy = steamspy_data(cache)
    games.sort(key=lambda game: game[0] in spy)
    review_redirects = 0
    for appid, _, _, _ in games:
        if limit is not None and attempts >= limit:
            break
        keys = [f"details:{appid}", f"reviews:{appid}", f"spy_app:{appid}"]
        needs_review = keys[1] not in cache.entries and review_redirects < 5
        if keys[0] in cache.entries and not needs_review and appid in spy:
            continue
        attempts += 1
        if keys[0] not in cache.entries:
            data = client.json(url(f"{STORE}/api/appdetails", appids=appid, cc="us", l="english"))
            if isinstance(data, dict) and data.get(str(appid), {}).get("success"):
                cache.put(keys[0], data)
        if needs_review:
            data = client.json(url(
                f"{STORE}/appreviews/{appid}", json=1, language="all",
                purchase_type="all", num_per_page=0,
            ))
            if isinstance(data, dict) and data.get("success") == 1 and "query_summary" in data:
                cache.put(keys[1], data["query_summary"])
                review_redirects = 0
            elif client.last_status == 302:
                cache.put(f"review_status:{appid}", {"status": 302})
                review_redirects += 1
                if review_redirects == 5:
                    print("Steam reviews: five HTTP 302 responses, pausing that endpoint for this run", flush=True)
        if appid not in spy:
            data = client.json(url(SPY, request="appdetails", appid=appid))
            if isinstance(data, dict) and integer(data.get("appid")) == appid:
                cache.put(keys[2], data)
        if attempts % 10 == 0:
            export(cache, ids, target)
            print(f"Enrichment: {attempts} games processed this run", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=2000)
    parser.add_argument("--spy-pages", type=int, default=4, help="maximum SteamSpy all pages, spaced at least 60 s apart")
    parser.add_argument("--bulk-only", action="store_true", help="export catalog and cached data without per-app requests")
    parser.add_argument("--enrich-limit", type=int, help="limit per-app enrichment attempts in this run")
    options = parser.parse_args()
    if options.target < 1 or options.spy_pages < 0 or (options.enrich_limit is not None and options.enrich_limit < 0):
        parser.error("target must be positive and limits must be non-negative")

    with (HERE / "_cache.jsonl").open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache = Cache(handle)
        client = Client()
        initial_sources(cache, client)
        ids = collect_catalog(cache, client, options.target, options.spy_pages)
        games = export(cache, ids, options.target)
        print(f"CSV: {len(games)} rows, {len(COLUMNS)} columns", flush=True)
        if len(games) < options.target:
            raise SystemExit(f"Target not reached: {len(games)} / {options.target}")
        collect_prices(cache, client, games)
        export(cache, ids, options.target)
        print("CSV: batch USD prices applied", flush=True)
        if not options.bulk_only:
            try:
                enrich(cache, client, ids, options.target, options.enrich_limit)
            finally:
                games = export(cache, ids, options.target)
                print(f"CSV after enrichment: {len(games)} rows", flush=True)


if __name__ == "__main__":
    main()
