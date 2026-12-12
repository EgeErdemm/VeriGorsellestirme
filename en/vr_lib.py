"""Data loading and statistics helpers.

load_data() -> (mq, sv): one DataFrame for the Meta Quest store and one for a sample of
non-VR games on Steam (data/steam_genel). The two are never merged row by row.
Shared columns are listed in COMMON_COLUMNS; the raw columns are kept as well.
- platform: "Meta Quest" or "Steam". baslik / yayinci: game and publisher name.
- cikis_tarihi, cikis_yili: store release date and year.
- populerlik: number of ratings or reviews. ay_yasi: age in months, at least 1.
  aylik_populerlik: populerlik / ay_yasi.
- kalite: stars (1–5) on Quest, share of positive reviews (0–1) on Steam.
- fiyat: list price in US dollars before discounts, so that sales running on the
  collection day do not distort comparisons. ucretsiz: price is 0.
  fiyat_katmani follows FIYAT_KATMANLARI, is_modeli follows IS_MODELLERI.
- turler: genres in source order ([] if missing). ana_tur: the first one. Steam tags
  that are not genres (STEAM_TUR_DISI) are removed.
- yayinci_portfoy: games by the same publisher in the same store's data.
  yayinci_grup: "1", "2–3", "4–9" or "10+". Both stay empty if the publisher is unknown.
- kohort_ust25: monthly popularity strictly above the 75th percentile of games released
  in the same store and year.

clean_report(mq, sv) -> (notes, completeness): cleaning notes and a table with the share
of filled records (0–100) per column and store.
bootstrap_ci(seri, fn, n=1000, grup=None) -> (low, high): 95% percentile interval.
wilson_ci(basari, toplam, z=1.959963984540054) -> (low, high): Wilson interval for a share.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

COMMON_COLUMNS = (
    "platform", "baslik", "yayinci", "cikis_tarihi", "cikis_yili", "ay_yasi",
    "populerlik", "aylik_populerlik", "kalite", "fiyat", "ucretsiz",
    "fiyat_katmani", "is_modeli", "ana_tur", "turler", "yayinci_portfoy",
    "yayinci_grup", "kohort_ust25",
)
FIYAT_KATMANLARI = ("Free", "<$10", "$10–20", "$20+")
IS_MODELLERI = ("Free", "Free+IAP", "Paid", "Paid+IAP-DLC")

_MQ_FILE = Path("MetaQuest_VR_Games_2026.csv")
_SV_FILE = Path("data/steam/SteamVR_Games_2026.csv")
_SG_FILE = Path("data/steam_genel/SteamGenel_Games_2026.csv")
_ETIKET_FILE = Path("data/etiketler/Oyun_Etiketleri_2026.csv")
STEAM = "Steam"
_MQ_REFERENCE = pd.Timestamp("2026-11-24")
_SV_REFERENCE = pd.Timestamp("2026-11-27")
_SG_REFERENCE = pd.Timestamp("2026-11-28")


def _find_csv(relative_path):
    content = Path("/content")
    roots = (Path(__file__).resolve().parent.parent, Path.cwd(), content)
    for root in roots:
        for candidate in dict.fromkeys((root / relative_path, root / relative_path.name)):
            if candidate.is_file():
                return candidate

    drive_root = content / "drive" / "MyDrive"
    if not drive_root.is_dir() and "google.colab" in sys.modules:
        from google.colab import drive

        drive.mount(str(drive_root.parent))
    if drive_root.is_dir():
        matches = sorted(drive_root.rglob(relative_path.name))
        for candidate in matches:
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"{relative_path.name} not found. Searched: {(*roots, drive_root)}")


def _ayir(seri, ayirac):
    return seri.fillna("").map(
        lambda metin: [parca.strip() for parca in metin.split(ayirac) if parca.strip()]
    )


# Entries in Steam's "genres" field that describe funding, price or release state, not genre.
# Meta Quest has no equivalent, so they are left out of genre comparisons.
STEAM_TUR_DISI = frozenset({"Indie", "Free To Play", "Free to Play", "Early Access"})


def _steam_turleri(seri):
    return _ayir(seri, "|").map(lambda turler: [t for t in turler if t not in STEAM_TUR_DISI])


def _ortak(veri, referans, ek_satin_alma):
    if veri["cikis_tarihi"].gt(referans).any():
        raise ValueError("A release date falls after the reference date.")
    veri["cikis_yili"] = veri["cikis_tarihi"].dt.year.astype("Int64")
    veri["ay_yasi"] = ((referans - veri["cikis_tarihi"]).dt.days / 30.44).clip(lower=1)
    veri["aylik_populerlik"] = veri["populerlik"] / veri["ay_yasi"]

    fiyat = veri["fiyat"].astype("Float64")
    veri["ucretsiz"] = fiyat.eq(0)
    katman = pd.cut(fiyat, [0, 10, 20, np.inf], labels=FIYAT_KATMANLARI[1:], right=False)
    veri["fiyat_katmani"] = katman.cat.add_categories("Free").cat.reorder_categories(FIYAT_KATMANLARI)
    veri.loc[veri["ucretsiz"].fillna(False), "fiyat_katmani"] = "Free"
    model = pd.Series(pd.NA, index=veri.index, dtype="string")
    ucretsiz, ucretli = fiyat.eq(0), fiyat.gt(0)
    model.loc[ucretsiz & ~ek_satin_alma] = "Free"
    model.loc[ucretsiz & ek_satin_alma] = "Free+IAP"
    model.loc[ucretli & ~ek_satin_alma] = "Paid"
    model.loc[ucretli & ek_satin_alma] = "Paid+IAP-DLC"
    veri["is_modeli"] = pd.Categorical(model, categories=IS_MODELLERI, ordered=True)

    veri["ana_tur"] = veri["turler"].str[0].astype("string")
    veri["yayinci_portfoy"] = veri.groupby("yayinci")["yayinci"].transform("size").astype("Int64")
    veri["yayinci_grup"] = pd.cut(
        veri["yayinci_portfoy"], [0, 1, 3, 9, np.inf], labels=["1", "2–3", "4–9", "10+"],
    )
    aylik = veri["aylik_populerlik"].astype("Float64")
    esik = aylik.groupby(veri["cikis_yili"]).transform("quantile", q=0.75)
    veri["kohort_ust25"] = aylik.gt(esik).where(aylik.notna() & esik.notna())
    return veri


def load_etiketler(platform):
    """{game id: {Steam player tag: weight 0–1}}, used by ML-1."""
    veri = pd.read_csv(_find_csv(_ETIKET_FILE))
    veri = veri[veri["magaza"] == platform]
    return {
        int(kimlik): {ad: float(w) for ad, w in (parca.rsplit(":", 1) for parca in metin.split("|"))}
        for kimlik, metin in zip(veri["kimlik"], veri["etiketler"])
    }


def load_data(steam="genel"):
    """Loads the CSV files and returns the prepared (Meta Quest, Steam) tables.

    steam="genel" (default): the general Steam sample, labelled "Steam".
    steam="vr": an older Steam VR sample, labelled "Steam VR".
    """
    if steam not in ("genel", "vr"):
        raise ValueError("steam must be 'genel' or 'vr'.")
    genel = steam == "genel"
    mq = pd.read_csv(_find_csv(_MQ_FILE))
    sv = pd.read_csv(_find_csv(_SG_FILE if genel else _SV_FILE),
                     keep_default_na=False, na_values=[""])
    referans = _SG_REFERENCE if genel else _SV_REFERENCE

    mq = mq.assign(
        platform="Meta Quest",
        baslik=mq["Title"],
        yayinci=mq["publisher_name"].str.strip().replace("", pd.NA),
        cikis_tarihi=pd.to_datetime(mq["Release_Date_Str"], format="mixed"),
        populerlik=mq["Rating_Count"],
        kalite=mq["Star_Rating"],
        fiyat=mq["Base_Price_USD"],  # list price before discounts
        turler=_ayir(mq["Genres_Raw"], "∙"),
        mr=mq["Mixed_Reality"].astype("boolean").astype("Int64"),
        horizon_plus=mq["In_Horizon_Plus"].astype("boolean").astype("Int64"),
    )
    mq = _ortak(mq, _MQ_REFERENCE, mq["Has_IAP"].astype("boolean"))

    toplama = pd.to_datetime(sv["collected_at"], utc=True)
    if toplama.max().date() != referans.date():
        raise ValueError(f"Unexpected Steam collection date: {toplama.max()}")
    sv = sv.assign(
        platform=STEAM if genel else "Steam VR",
        baslik=sv["title"],
        yayinci=sv["publisher"].str.split("|").str[0].str.strip().replace("", pd.NA),
        cikis_tarihi=pd.to_datetime(sv["release_date"]),
        populerlik=sv["total_reviews"],
        kalite=sv["positive_ratio"],
        fiyat=sv["initial_price_usd"],  # list price, ignoring discounts on the collection day
        turler=_steam_turleri(sv["genres"]),
        **({} if genel else {"vr_tipi": sv["vr_support"]}),
    )
    tarih_yok = sv["cikis_tarihi"].isna()
    sv = sv.loc[~tarih_yok].copy()
    sv.attrs["tarihsiz_satir"] = int(tarih_yok.sum())
    sv = _ortak(sv, referans, sv["dlc_count"].astype("Float64").gt(0))
    return mq, sv


def clean_report(mq, sv):
    """Returns the cleaning notes and the share of filled records per column."""
    from vr_style import ETIKET

    steam = sv["platform"].iloc[0] if len(sv) else "Steam"
    tarih_disi = sv.attrs.get("tarihsiz_satir")
    steam_tarih_notu = (
        f"{tarih_disi} {steam} rows without a release date were dropped."
        if tarih_disi is not None else f"{steam} rows without a release date are dropped."
    )
    maddeler = [
        f"Release dates were parsed into a date type. {steam_tarih_notu}",
        "Game age is the difference in days divided by 30.44, with a minimum of one month. "
        f"The reference date is 24 November 2026 for Meta Quest (assumed) and the collection date for {steam} "
        f"({pd.to_datetime(sv['collected_at'], utc=True).max():%d.%m.%Y}, day first).",
        "Monthly popularity is the number of ratings or reviews divided by game age. "
        "Games above the 75th percentile of their own store and release year were flagged.",
        "Price means the list price before discounts, so games that happened to be on sale on the collection day "
        "do not distort comparisons. Prices were split into four tiers. The business model uses in-app purchase data "
        f"on Meta Quest and downloadable content data on {steam}.",
        f"Genre lists were split and the first genre was taken as the main one. Tags in {steam}'s "
        "list that are not genres (indie, free to play, early access) were removed, "
        "because Meta Quest has no equivalent.",
        f"For {steam} games with several publishers, the first was used. Publisher catalogues were counted within each store's data "
        "and grouped as 1, 2–3, 4–9, and 10 or more games. "
        f"On {steam} this counts games in our sample, not the publisher's full catalogue.",
        f"Missing values: games with no known price ({mq['fiyat'].isna().sum()} on Meta Quest, "
        f"{sv['fiyat'].isna().sum()} on {steam}) were not imputed and are left out of price charts and ML-2. In ML-1 a missing "
        "price or business model is coded “Unknown”, and games without detailed tags fall back on genre similarity.",
        "Outliers: very popular games are real, so they were kept. Medians, a log(1 + value) transform and "
        "log axes limit their pull.",
        "Encoding and scaling: ML-1 uses TF-IDF for player tags, genres and title words, and one-hot encoding for price tier and business model. "
        "ML-2 turns genres into 0/1 columns; every column is standardised for the linear model.",
    ]
    sutunlar = (*COMMON_COLUMNS, "vr_tipi", "mr", "horizon_plus")
    doluluk = {}
    for platform, veri in (("Meta Quest", mq), (steam, sv)):
        yuzdeler = {}
        for sutun in sutunlar:
            if sutun in veri:
                dolu = veri[sutun].str.len().gt(0) if sutun == "turler" else veri[sutun].notna()
                yuzdeler[ETIKET[sutun]] = 100 * dolu.mean()
        doluluk[platform] = yuzdeler
    etiketler = [ETIKET[sutun] for sutun in sutunlar]
    return maddeler, pd.DataFrame(doluluk, index=etiketler).rename_axis("Field")


def bootstrap_ci(seri, fn, n=1000, grup=None):
    """Resamples observations (or whole groups) with replacement and returns a 95% interval."""
    if n < 1:
        raise ValueError("The number of bootstrap repeats must be at least 1.")
    degerler = pd.Series(seri).reset_index(drop=True)
    gecerli = degerler.notna()
    gruplar = None
    if grup is not None:
        grup = pd.Series(grup).reset_index(drop=True)
        if len(grup) != len(degerler):
            raise ValueError("The group array must be as long as the series.")
        gecerli &= grup.notna()
        grup = grup[gecerli].reset_index(drop=True)
        gruplar = list(grup.groupby(grup, sort=False, observed=True).indices.values())

    degerler = degerler[gecerli].to_numpy()
    if not len(degerler):
        return np.nan, np.nan

    rng = np.random.default_rng(42)
    tahminler = []
    for _ in range(n):
        if gruplar is None:
            secim = rng.integers(len(degerler), size=len(degerler))
        else:
            cekilis = rng.integers(len(gruplar), size=len(gruplar))
            secim = [i for g in cekilis for i in gruplar[g]]
        tahmin = fn(degerler[secim])
        if pd.notna(tahmin) and np.isfinite(tahmin):
            tahminler.append(tahmin)
    if not tahminler:
        return np.nan, np.nan
    alt, ust = np.percentile(tahminler, [2.5, 97.5])
    return float(alt), float(ust)


def wilson_ci(basari, toplam, z=1.959963984540054):
    """Wilson lower and upper limits for a binomial share, on a 0–1 scale."""
    basari, toplam = np.broadcast_arrays(
        np.asarray(basari, dtype=float), np.asarray(toplam, dtype=float),
    )
    if not np.isfinite(z) or z <= 0:
        raise ValueError("z must be positive and finite.")
    if ((basari < 0) | (toplam < 0) | (basari > toplam)).any():
        raise ValueError("Successes must lie between zero and the total.")
    n = np.where((toplam > 0) & np.isfinite(toplam) & np.isfinite(basari), toplam, np.nan)
    p = basari / n
    z2 = z * z
    payda = 1 + z2 / n
    merkez = (p + z2 / (2 * n)) / payda
    yari = z * np.sqrt(p * (1 - p) / n + z2 / (4 * n**2)) / payda
    alt, ust = np.clip(merkez - yari, 0, 1), np.clip(merkez + yari, 0, 1)
    if alt.ndim == 0:
        return float(alt), float(ust)
    return alt, ust
