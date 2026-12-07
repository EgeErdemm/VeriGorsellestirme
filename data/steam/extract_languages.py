"""Steam VR dil tablosunu yerel mağaza önbelleğinden çıkarır ve doğrular."""

from collections import Counter
import csv
from html import unescape
import json
from pathlib import Path
import re

DIZIN = Path(__file__).resolve().parent
CSV_ALANLARI = ("appid", "dil_kodu", "dil", "tam_ses", "altyazi")

# elanguage -> (appdetails adı, Türkçe ad)
ELANGUAGE = {
    0: ("English", "İngilizce"),
    1: ("German", "Almanca"),
    2: ("French", "Fransızca"),
    3: ("Italian", "İtalyanca"),
    4: ("Korean", "Korece"),
    5: ("Spanish - Spain", "İspanya İspanyolcası"),
    6: ("Simplified Chinese", "Basitleştirilmiş Çince"),
    7: ("Traditional Chinese", "Geleneksel Çince"),
    8: ("Russian", "Rusça"),
    9: ("Thai", "Tayca"),
    10: ("Japanese", "Japonca"),
    11: ("Portuguese - Portugal", "Portekiz Portekizcesi"),
    12: ("Polish", "Lehçe"),
    13: ("Danish", "Danca"),
    14: ("Dutch", "Felemenkçe"),
    15: ("Finnish", "Fince"),
    16: ("Norwegian", "Norveççe"),
    17: ("Swedish", "İsveççe"),
    18: ("Hungarian", "Macarca"),
    19: ("Czech", "Çekçe"),
    20: ("Romanian", "Rumence"),
    21: ("Turkish", "Türkçe"),
    22: ("Portuguese - Brazil", "Brezilya Portekizcesi"),
    23: ("Bulgarian", "Bulgarca"),
    24: ("Greek", "Yunanca"),
    25: ("Arabic", "Arapça"),
    26: ("Ukrainian", "Ukraynaca"),
    27: ("Spanish - Latin America", "Latin Amerika İspanyolcası"),
    28: ("Vietnamese", "Vietnamca"),
    30: ("Indonesian", "Endonezce"),
}

# elanguage=-1 olan kayıtlar ayrı eadditionallanguage kodları taşır.
EK_DIL = {
    10: ("Catalan", "Katalanca"),
    21: ("Hebrew", "İbranice"),
    22: ("Hindi", "Hintçe"),
    35: ("Lithuanian", "Litvanca"),
}


def onbellek_oku(appidler):
    browse, details = {}, {}
    with (DIZIN / "_cache.jsonl").open(encoding="utf-8") as dosya:
        for satir in dosya:
            kayit = json.loads(satir)
            kaynak, _, appid = kayit["key"].partition(":")
            if appid not in appidler:
                continue
            if kaynak == "browse":
                browse[appid] = kayit["data"]
            elif kaynak == "details":
                icerik = kayit["data"].get(appid, {}).get("data", {})
                details[appid] = icerik.get("supported_languages")
    return browse, details


def dil_bilgisi(kayit):
    kod = kayit["elanguage"]
    tablo = ELANGUAGE
    if kod == -1:
        kod = kayit["eadditionallanguage"]
        tablo = EK_DIL
        csv_kodu = f"ek:{kod}"
    else:
        csv_kodu = str(kod)
    adlar = tablo.get(kod)
    if adlar is None:
        return csv_kodu, None, f"Adı doğrulanmadı ({csv_kodu})"
    return csv_kodu, *adlar


def details_adlari(metin):
    liste = re.split(r"<br\s*/?>", metin, maxsplit=1, flags=re.I)[0]
    liste = unescape(re.sub(r"<[^>]+>", "", liste)).replace("*", "")
    return {ad.strip().casefold() for ad in liste.split(",") if ad.strip()}


def dogrula(browse, details):
    eslesen = birlesim = tam = oyun = 0
    farklar = []
    gorulen_kodlar = set()
    for appid, metin in details.items():
        kayitlar = browse.get(appid, {}).get("supported_languages")
        if kayitlar is None or not metin:
            continue
        oyun += 1
        beklenen = details_adlari(metin)
        bulunan = {}
        for kayit in kayitlar:
            if kayit["supported"] is True:
                kod, ad, _ = dil_bilgisi(kayit)
                gorulen_kodlar.add(kod)
                bulunan[ad.casefold() if ad else f"kod:{kod}"] = kod
        eslesen += len(bulunan.keys() & beklenen)
        birlesim += len(bulunan.keys() | beklenen)
        fazla = sorted(bulunan[ad] for ad in bulunan.keys() - beklenen)
        eksik = sorted(beklenen - bulunan.keys())
        if fazla or eksik:
            farklar.append((appid, fazla, eksik))
        else:
            tam += 1
    oran = eslesen / birlesim if birlesim else 0
    print(f"Enum–metin uyumu: {eslesen}/{birlesim} (%{oran * 100:.2f}); tam eşleşen oyun: {tam}/{oyun}.")
    print(f"Metinle karşılaştırılan farklı kod: {len(gorulen_kodlar)}.")
    print(f"Eşleşmeyen oyun/kod/metin: {farklar or 'yok'}.")
    if oran < 0.98:
        raise ValueError("Enum–metin uyumu %98’in altında.")


def main():
    with (DIZIN / "SteamVR_Games_2026.csv").open(encoding="utf-8", newline="") as dosya:
        appidler = {satir["appid"] for satir in csv.DictReader(dosya)}
    browse, details = onbellek_oku(appidler)
    dogrula(browse, details)

    satirlar, bilinmeyen = {}, Counter()
    for appid, oyun in browse.items():
        for kayit in oyun.get("supported_languages", []):
            if kayit["supported"] is not True:
                continue
            kod, ad, turkce = dil_bilgisi(kayit)
            if ad is None:
                bilinmeyen[kod] += 1
            anahtar = int(appid), kod
            eski_ses, eski_altyazi = satirlar.get(anahtar, (None, False, False))[1:]
            satirlar[anahtar] = (turkce, eski_ses or kayit["full_audio"],
                                eski_altyazi or kayit["subtitles"])

    hedef = DIZIN / "SteamVR_Languages_2026.csv"
    with hedef.open("w", encoding="utf-8", newline="") as dosya:
        yazici = csv.writer(dosya, lineterminator="\n")
        yazici.writerow(CSV_ALANLARI)
        for (appid, kod), bayraklar in sorted(satirlar.items()):
            yazici.writerow((appid, kod, *bayraklar))
    oyun_sayisi = len({appid for appid, _ in satirlar})
    print(f"{hedef.name}: {len(satirlar)} satır, {oyun_sayisi}/{len(appidler)} oyun, "
          f"{len(browse)} browse kaydı.")
    print(f"Adı doğrulanmayan {len(bilinmeyen)} kod, {sum(bilinmeyen.values())} ham kayıt: "
          + ", ".join(f"{kod}={adet}" for kod, adet in sorted(bilinmeyen.items())))


if __name__ == "__main__":
    main()
