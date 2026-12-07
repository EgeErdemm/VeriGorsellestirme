#!/usr/bin/env python3
"""Steam VR ile eşlenen arama derinliğinden 2.000 yayımlanmış VR dışı oyun toplar."""

from collections import Counter
import csv
import fcntl
import hashlib
from html.parser import HTMLParser
from pathlib import Path
import random
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
STEAM = HERE.parent / "steam"
sys.dont_write_bytecode = True
sys.path.insert(0, str(STEAM))

from collect_steam_vr import (
    COLUMNS, STORE, Cache, Client, browse_batch, collect_prices, integer,
    make_row, url, vr_support,
)
from extract_languages import CSV_ALANLARI, dil_bilgisi

TARGET = 2000
PAGE_SIZE = 100
SEED = 2026
GAMES = HERE / "SteamGenel_Games_2026.csv"
LANGUAGES = HERE / "SteamGenel_Languages_2026.csv"
RANKS = HERE / "SteamGenel_SearchRanks_2026.csv"
README = HERE / "README_steam_genel.md"


class RankedSearchRows(HTMLParser):
    def __init__(self, markup):
        super().__init__()
        self.apps = []
        self.feed(markup)

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        fields = dict(attrs)
        if "search_result_row" not in fields.get("class", "").split():
            return
        appid = integer(fields.get("data-ds-appid"))
        # Non-app rows occupy a result position too.
        self.apps.append(appid if appid and fields.get("data-ds-itemkey") == f"App_{appid}" else None)


def save_search_page(cache, start, response):
    if not isinstance(response, dict) or not response.get("success") or response.get("start") != start:
        raise RuntimeError(f"Steam Store araması alınamadı (ofset {start}).")
    total_count = int(response["total_count"])
    apps = RankedSearchRows(response["results_html"]).apps
    if len(apps) != min(PAGE_SIZE, max(total_count - start, 0)):
        raise RuntimeError(f"Steam Store sonuç sıraları eksik (ofset {start}, {len(apps)} satır).")
    page = {"appids": apps, "total_count": total_count}
    cache.put(f"ranked_search:{start}", page)
    return page


def search_page(cache, client, start):
    page = cache.get(f"ranked_search:{start}")
    if page is not None:
        return page
    legacy = cache.get(f"search:{start}")
    if legacy and len(legacy["appids"]) == PAGE_SIZE:
        return legacy
    response = client.json(url(
        f"{STORE}/search/results/", category1=998, cc="us", l="english",
        start=start, count=PAGE_SIZE, infinite=1,
    ))
    return save_search_page(cache, start, response)


def collect_games(cache, client, vr_ids, window):
    games, seen = [], set()
    ranks, used_starts = [], []
    starts = list(range(0, window, PAGE_SIZE))
    random.Random(SEED).shuffle(starts)
    for start in starts:
        page = search_page(cache, client, start)
        used_starts.append(start)
        candidates = {}
        for rank, appid in enumerate(page["appids"][:window - start], start=start + 1):
            if appid is not None and appid not in seen and appid not in vr_ids:
                candidates.setdefault(appid, rank)
        missing = [appid for appid in candidates if cache.get(f"browse:{appid}") is None]
        if missing:
            browse_batch(cache, client, missing)

        for appid, rank in candidates.items():
            item = cache.get(f"browse:{appid}")
            if item is None:
                raise RuntimeError(f"Store Browse doğrulaması eksik (ofset {start}, appid {appid}).")
            if (item.get("item_type") == 0 and item.get("type") == 0
                    and not item.get("is_coming_soon")
                    and not item.get("release", {}).get("is_coming_soon")
                    and vr_support(item) is None):
                games.append((appid, item, None, "None"))
                ranks.append((appid, rank))
                if len(games) == TARGET:
                    break
        seen.update(candidates)
        print(f"Arama ofseti {start}: {len(seen)} aday, {len(games)}/{TARGET} geçerli oyun", flush=True)
        if len(games) == TARGET:
            return games, ranks, used_starts
    raise RuntimeError(f"Arama penceresi tükendi ({len(games)}/{TARGET}).")


def csv_rows(path, fields, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)
    temporary.replace(path)


def language_rows(games):
    rows, unknown = {}, Counter()
    for appid, item, _, _ in games:
        for record in item.get("supported_languages", []):
            if record["supported"] is not True:
                continue
            code, name, turkish = dil_bilgisi(record)
            if name is None:
                unknown[code] += 1
            _, audio, subtitles = rows.get((appid, code), (None, False, False))
            rows[appid, code] = (turkish, audio or record["full_audio"], subtitles or record["subtitles"])
    return [(*key, *values) for key, values in sorted(rows.items())], unknown


def write_readme(rows, languages, unknown, ranks, starts, vr_rows, vr_total, general_total, window):
    timestamps = [row["collected_at"] for row in rows]
    dates = dict.fromkeys(stamp[:10] for stamp in (min(timestamps), max(timestamps)))
    date_range = " – ".join(dates)
    language_apps = len({row[0] for row in languages})
    price_count = sum("steam_store_appdetails_price" in row["source"] for row in rows)
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (GAMES, LANGUAGES, RANKS)}
    positions = [rank for _, rank in ranks]
    start_list = ", ".join(map(str, starts))
    vr_discounts = sum(int(row["discount_pct"] or 0) > 0 for row in vr_rows)
    general_discounts = sum(int(row["discount_pct"] or 0) > 0 for row in rows)
    vr_pct = 100 * vr_discounts / len(vr_rows)
    general_pct = 100 * general_discounts / len(rows)
    vr_date = max(row["collected_at"] for row in vr_rows)[:10]
    missing_table = []
    for column in COLUMNS:
        missing = sum(row[column] in (None, "") for row in rows)
        ratio = f"{missing / len(rows):.2%}".replace(".", ",").rstrip("%")
        missing_table.append(f"| `{column}` | {missing} | %{ratio} |")
    missing_lines = "\n".join(missing_table)
    checksums = "\n".join(f"- `{name}` — `{digest}`" for name, digest in hashes.items())
    unknown_codes = ", ".join(f"`{code}` ({count} kayıt)" for code, count in sorted(unknown.items()))
    text = f"""# Steam Genel oyunları

`{GAMES.name}`, ABD Steam mağazasından İngilizce toplanan VR dışı oyun örneklemidir. Her oyun satırı bir Steam `appid` değerini temsil eder.

## Derleme ve doğrulama

**{date_range} UTC.** Oyun CSV’si **{len(rows)} benzersiz oyun ve {len(COLUMNS)} sütun** içerir. Kaynak zamanları `{min(timestamps)}` ile `{max(timestamps)}` arasındadır. Toplu `appdetails` fiyatı {price_count} oyun satırında kullanıldı.

`{LANGUAGES.name}` **{len(languages)} oyun–dil satırı ve {len(CSV_ALANLARI)} sütun** içerir. Desteklenen en az bir dil {language_apps} oyun için listelendi. Adı doğrulanmayan dil kodları: {unknown_codes or 'yok'}.

### SHA-256

{checksums}

| Sütun | Eksik satır | Eksik oranı |
| --- | ---: | ---: |
{missing_lines}

## Kaynaklar ve kapsam

- Steam Store araması `category1=998`, `cc=us`, `l=english` parametreleriyle, varsayılan sıralamada ve VR filtresi kapalı olarak sayfalandı. [Steam Store araması](https://store.steampowered.com/search/results/?category1=998&cc=us&l=english&start=0&count=100&infinite=1)
- Store Browse, uygulama türünü, yayım durumunu, VR kategorilerini ve oyun meta verisini doğrular. [Store Browse](https://api.steampowered.com/IStoreBrowseService/GetItems/v1/)
- ABD fiyatları toplu `appdetails` `price_overview` filtresiyle alındı. Store Browse’daki tek oyun fiyatı ve ücretsiz işareti Steam VR betiğindeki kurallarla kullanıldı. [Store appdetails](https://store.steampowered.com/api/appdetails?appids=1091500&filters=price_overview&cc=us&l=english)

### Örneklem tasarımı

- Steam VR arama önbelleğinin `search:0` kaydında `total_count={vr_total}`. Derinlik oranı `{TARGET} / {vr_total}` (%{100 * TARGET / vr_total:.4f}).
- Steam Genel arama önbelleğinin `search:0` kaydında `total_count={general_total}`. Arama penceresi `round({general_total} × {TARGET} / {vr_total}) = {window}` ve bir tabanlı sıralar 1–{window} aralığında.
- `seed={SEED}` ile 100 sonuçluk, çakışmasız sayfaların sıfır tabanlı başlangıçları karıştırıldı. Ziyaret sırasıyla {len(starts)} ofset: `{start_list}`. Bir sayfa pencere sınırını aşarsa yalnız pencere içindeki sonuçları kullanılır.
- Steam VR CSV’siyle çakışan kimlikler, mağazada VR desteği bildirilen oyunlar, oyun olmayan girdiler, yayımlanmamış oyunlar ve tekrarlanan kimlikler elendi. Ziyaret sırasındaki {TARGET}. geçerli oyunda duruldu. Arama sırası en küçük {min(positions)}, medyan {median(positions):g}, en büyük {max(positions)}.
- Eski tasarım varsayılan sıralamanın başından ilk {TARGET} geçerli oyunu alıyordu. `{TARGET} / {general_total}` katalog derinliği için yaklaşık %{100 * TARGET / general_total:.4f} referansıdır. Yeni tasarım VR ile aynı göreli pencere derinliğinde rastgele sayfalar kullanır.

Steam VR örneklemi SteamSpy `VR` ve `VR Only` etiket adaylarıyla başladı ve VR filtreli Steam aramasıyla tamamlandı. Steam Genel adaylarının tamamı Steam Store aramasından geldi. Varsayılan mağaza sırası iki örneklemi de popüler oyunlara eğilimli kılar. Steam VR örnekleminde sınırlı tekil ayrıntı ve SteamSpy verisi kullanıldı. Steam Genel derlemesi Store Browse ve toplu fiyat yanıtlarına dayanır.

## Sütunlar

Oyun CSV’si Steam VR sütun şemasını aynı sırayla kullanır. Tüm oyunların `vr_support` değeri `None` metnidir. Pandas’ta bu metni korumak ve yalnız boş alanları eksik okumak için `pd.read_csv(path, keep_default_na=False, na_values=[""])` kullanın. İnceleme sayısı ve olumlu yorum oranı Store Browse özetinden alınır. Kesin olumlu ve olumsuz inceleme adetleri, sahiplik, eşzamanlı oyuncu ve oynama süreleri boş bırakılır. [Steam VR sütun şeması](../steam/README_steam.md#sütunlar)

`{RANKS.name}` dosyasındaki `appid` oyun kimliğidir. `arama_sirasi` adayın elenmeyen ve elenen sonuçlar birlikte sayıldığında mağaza yanıtındaki bir tabanlı konumudur. Satır sırası oyun CSV’siyle aynıdır.

Dil CSV’si [Steam VR dil şemasını](../steam/README_languages.md) kullanır. `appid` Steam uygulama kimliğidir. `dil_kodu` Steam dil enum kodudur. Ek dil kodları `ek:` öneki taşır. `dil` Türkçe dil adıdır. `tam_ses` ve `altyazi` mağazanın destek işaretleridir. `supported=True` kayıtları alınır ve yinelenen oyun–dil çiftlerinde ses ve altyazı işaretleri birleştirilir.

## Yeniden çalıştırma

```bash
notebook_review/.venv/bin/python data/steam_genel/collect_steam_general.py
```

İstekler arasında en az 1,5 saniye bırakılır. HTTP 429 durumunda `Retry-After` ve artan bekleme süresi uygulanır. HTTP 5xx yanıtlarında artan bekleme süresi uygulanır. Bu dizindeki `_cache.jsonl` arama sonuçlarını, Store Browse yanıtlarını ve fiyat kayıtlarını saklar. Aynı komut önbellekteki yanıtları kullanarak devam eder.

## Sınırlılıklar

- Örneklem ABD mağazasındaki görünürlüğe ve derleme sırasında gözlenen varsayılan sıraya bağlıdır. Sıra, fiyat ve inceleme değerleri zamanla değişir.
- Sayfalar gruplar hâlinde örneklenir. Son sayfada yalnız hedefe ulaşana kadar ilerlenir. Eşlenen oran katalogdaki göreli derinliği karşılaştırır. İki örneklemin seçim yöntemi farklıdır ve üst pencerenin dışı temsil edilmez.
- İndirimdeki oyun payı (`discount_pct > 0`, payda tüm oyunlar, boş fiyatlar indirimli sayılmadı) Steam VR örnekleminde %{vr_pct:.2f} ({vr_discounts}/{len(vr_rows)}, {vr_date} UTC) ve Steam Genel örnekleminde %{general_pct:.2f} ({general_discounts}/{len(rows)}, {date_range} UTC). Genel ile VR arasındaki fark {general_pct - vr_pct:+.2f} yüzde puan. Önbellek kullanıldığı için fiyatların kaynak zamanları değişebilir. Derleme tarihleri ve mağaza kampanyaları karşılaştırmayı etkileyebilir.
- Store Browse inceleme özeti Steam’in mağaza filtrelerine tabidir. Olumlu yorum oranı kaynaktaki tam yüzdeden türetilir.
- Steam çıkış tarihi eksikse tarih ve yıl sütunları boş bırakılır. Oyunun ilk çıkış tarihi Steam çıkış tarihinin yerine kullanılmaz.
- Mağaza dil alanları oyunların dil desteğini ölçer. Oyuncu coğrafyası bu kaynaklarda bulunmaz.
"""
    excel_heading = "\n## Excel çalışma kitabı\n"
    if README.exists():
        previous = README.read_text(encoding="utf-8")
        if excel_heading in previous:
            text += excel_heading + previous.split(excel_heading, 1)[1]
    temporary = README.with_suffix(".md.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(README)


def main():
    with (STEAM / "_cache.jsonl").open("rb") as file:
        vr_total = int(Cache(file).get("search:0")["total_count"])
    with (STEAM / "SteamVR_Games_2026.csv").open(encoding="utf-8", newline="") as file:
        vr_rows = list(csv.DictReader(file))
    vr_ids = {int(row["appid"]) for row in vr_rows}
    with (HERE / "_cache.jsonl").open("a+b") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache, client = Cache(file), Client()
        general_total = int(search_page(cache, client, 0)["total_count"])
        window = round(general_total * TARGET / vr_total)
        games, ranks, starts = collect_games(cache, client, vr_ids, window)
        collect_prices(cache, client, games)
        rows = [make_row(cache, *game, ({}, None)) for game in games]
        languages, unknown = language_rows(games)
        csv_rows(GAMES, COLUMNS, ([row[column] for column in COLUMNS] for row in rows))
        csv_rows(LANGUAGES, CSV_ALANLARI, languages)
        csv_rows(RANKS, ("appid", "arama_sirasi"), ranks)
        write_readme(rows, languages, unknown, ranks, starts, vr_rows, vr_total, general_total, window)
        print(f"{GAMES.name}: {len(rows)} satır. {LANGUAGES.name}: {len(languages)} satır.", flush=True)


if __name__ == "__main__":
    main()
