"""Steam oyuncu etiketlerini toplar ve oyunlara bağlar -> Oyun_Etiketleri_2026.csv (proje kökünden çalıştırın).

Steam oyunları appid ile, Meta Quest oyunları Steam'deki VR sürümünün adıyla eşleşir.
Yalnız standart kütüphane ve Steam'in açık mağaza servisleri kullanılır.
"""
import csv
import html
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

KOK = Path(__file__).resolve().parents[2]
CIKTI = Path(__file__).with_name("Oyun_Etiketleri_2026.csv")
MAGAZA = "https://store.steampowered.com"
BROWSE = "https://api.steampowered.com/IStoreBrowseService/GetItems/v1/?input_json="
# Oynanışı anlatmayan etiketler
GENEL = {"VR", "Indie", "Early Access", "Free to Play", "Singleplayer", "Casual"}
SURUM = re.compile(r"\b(vr|the|and|demo|remastered|edition|deluxe)\b")


def getir(adres):
    for deneme in range(5):
        try:
            istek = urllib.request.Request(adres, headers={"User-Agent": "Mozilla/5.0"})
            return json.load(urllib.request.urlopen(istek, timeout=40))
        except OSError:
            if deneme == 4:
                raise
            time.sleep(5 * (deneme + 1))


def anahtar(ad):
    ad = unicodedata.normalize("NFKC", re.sub("[™®©]", "", ad)).casefold().replace("&", " and ")
    return re.sub(r"[\W_]+", "", SURUM.sub(" ", ad))


def on_ad(ad):
    return re.split(r"\s*[:–—]\s*|\s+-\s+", re.sub("[™®©]", "", ad))[0]


def vr_oyunlari():
    oyunlar, bas, toplam = {}, 0, 1
    while bas < toplam:
        sorgu = urllib.parse.urlencode(dict(
            query="", start=bas, count=100, infinite=1, category1=998, vrsupport="401,402", cc="us", l="english",
        ))
        sayfa = getir(f"{MAGAZA}/search/results/?{sorgu}")
        toplam = sayfa["total_count"]
        for m in re.finditer(r'data-ds-appid="(\d+)".*?<span class="title">(.*?)</span>', sayfa["results_html"], re.S):
            oyunlar[int(m[1])] = html.unescape(m[2])
        bas += 100
        time.sleep(1.2)
    return oyunlar


def etiketleri_getir(kimlikler):
    adlar = {t["tagid"]: t["name"] for t in getir(f"{MAGAZA}/tagdata/populartags/english")}
    sonuc = {}
    for i in range(0, len(kimlikler), 50):
        istek = dict(
            ids=[{"appid": a} for a in kimlikler[i:i + 50]],
            context=dict(language="english", country_code="US"),
            data_request=dict(include_tag_count=20),
        )
        for oyun in getir(BROWSE + urllib.parse.quote(json.dumps(istek)))["response"].get("store_items", []):
            etiketler = [(adlar.get(t["tagid"]), t["weight"]) for t in oyun.get("tags", [])]
            etiketler = [(ad, w) for ad, w in etiketler if ad and ad not in GENEL]
            if oyun.get("success") == 1 and etiketler:
                en_cok = max(w for _, w in etiketler)
                sonuc[oyun["appid"]] = "|".join(f"{ad}:{w / en_cok:.2f}" for ad, w in etiketler)
        time.sleep(0.6)
    return sonuc


def eslestirici(vr):
    """Tam ad; olmazsa alt başlıksız ad (en az 8 harf ve tek aday)."""
    tam, on = {}, defaultdict(set)
    for appid, ad in vr.items():
        if anahtar(ad):
            tam.setdefault(anahtar(ad), appid)
            on[anahtar(on_ad(ad))].add(appid)

    def esle(ad):
        k, kisa = anahtar(ad), anahtar(on_ad(ad))
        if len(k) > 2 and k in tam:
            return tam[k]
        if len(k) >= 8 and len(on.get(k, ())) == 1:
            return next(iter(on[k]))
        return tam.get(kisa) if len(kisa) >= 8 else None
    return esle


def oku(yol):
    with open(KOK / yol, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    steam = [int(s["appid"]) for s in oku("data/steam_genel/SteamGenel_Games_2026.csv")]
    vr = vr_oyunlari()
    etiketler = etiketleri_getir(sorted({*steam, *vr}))
    esle = eslestirici({a: ad for a, ad in vr.items() if a in etiketler})
    satirlar = [("Steam", a, a, etiketler[a]) for a in steam if a in etiketler]
    for s in oku("MetaQuest_VR_Games_2026.csv"):
        appid = esle(s["Title"])
        if appid:
            satirlar.append(("Meta Quest", s["Meta_App_ID"], appid, etiketler[appid]))
    with open(CIKTI, "w", encoding="utf-8", newline="") as f:
        yaz = csv.writer(f)
        yaz.writerow(("magaza", "kimlik", "steam_appid", "etiketler"))
        yaz.writerows(satirlar)
    print(len(satirlar), "oyun yazıldı", file=sys.stderr)


if __name__ == "__main__":
    assert anahtar("Blade & Sorcery") == anahtar("Blade and Sorcery VR")
    assert eslestirici({1: "The Thrill of the Fight - VR Boxing"})("The Thrill of the Fight") == 1
    main()
