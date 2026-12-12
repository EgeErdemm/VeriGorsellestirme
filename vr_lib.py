"""V3 veri ve istatistik arayüzü.

load_data() -> (mq, sv): Meta Quest mağazası ve Steam geneli (VR olmayan oyunlar,
data/steam_genel) için iki ayrı DataFrame. İkinci tablo tarihsel nedenle "sv" adını
taşır ama platform etiketi "Steam"dir. Eski Steam VR verisi için load_data(steam="vr").
Ortak sütunlar COMMON_COLUMNS ile listelenir. Ham sütunlar korunur.
- platform: "Meta Quest" veya "Steam" (load_data(steam="vr") ile "Steam VR"). baslik ve yayinci oyun/yayıncı adıdır.
- cikis_tarihi ve cikis_yili: mağazaya çıkış tarihi ve yılı.
- populerlik: puan/yorum sayısı. ay_yasi: referans tarihinde en az 1 ay.
  aylik_populerlik: populerlik / ay_yasi.
- kalite: Quest'te yıldız (1–5), Steam'de olumlu yorum oranı (0–1).
- fiyat: indirimsiz liste fiyatı (ABD doları; Quest Base_Price_USD, Steam
  initial_price_usd). Toplama günündeki indirimler karşılaştırmayı bozmasın diye.
  ucretsiz: fiyatı 0 olan oyun.
  fiyat_katmani sırası FIYAT_KATMANLARI, is_modeli sırası IS_MODELLERI.
- turler: kaynak sırasıyla tür listesi (eksikse []). ana_tur: ilk tür. Steam'de
  tür olmayan etiketler (STEAM_TUR_DISI: Indie, Free To Play, Early Access) çıkarılır.
- yayinci_portfoy: aynı platformdaki yayıncının oyun sayısı. yayinci_grup:
  "1", "2–3", "4–9" veya "10+". Yayıncı bilinmiyorsa iki sütun da eksik kalır.
- kohort_ust25: kendi platformunda ve yılında aylık popülerliği 75. yüzdelik
  eşiğini kesin olarak aşan oyun. Eşikteki bağlar seçilmez.
- Steam'e özgü vr_tipi: "VR Only" veya "VR Supported". Quest'e özgü mr ve
  horizon_plus: 0/1. Benzer analizlerde ham mağaza özelliklerine erişilebilir.

clean_report(mq, sv) -> (maddeler, doluluk): açıklama listesi ve okunur etiket
indeksli DataFrame. Platform sütunları 0–100 arası doluluk yüzdesi taşır. İlgili
platformda bulunmayan sütunlar için NaN kullanılır.
bootstrap_ci(seri, fn, n=1000, grup=None) -> (alt, üst): %95 yüzdelik aralık.
fn bir NumPy dizisinden tek sayı hesaplar. grup satırlarla aynı sırada verilir.
wilson_ci(basari, toplam, z=1.959963984540054) -> (alt, üst): Wilson oran aralığı.
Başarı ve toplam, sayı veya NumPy'nin birlikte işleyebildiği dizilerdir.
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
FIYAT_KATMANLARI = ("Ücretsiz", "<$10", "$10–20", "$20+")
IS_MODELLERI = ("Ücretsiz", "Ücretsiz+IAP", "Ücretli", "Ücretli+IAP-DLC")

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
    roots = (Path(__file__).resolve().parent, Path.cwd(), content)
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
    raise FileNotFoundError(f"{relative_path.name} bulunamadı. Aranan yerler: {(*roots, drive_root)}")


def _ayir(seri, ayirac):
    return seri.fillna("").map(
        lambda metin: [parca.strip() for parca in metin.split(ayirac) if parca.strip()]
    )


# Steam'in "genres" alanında tür olmayan etiketler: bağımsızlık, fiyat ve yayın durumu.
# Meta Quest'te karşılığı olmadığı için tür karşılaştırmasından çıkarılır.
STEAM_TUR_DISI = frozenset({"Indie", "Free To Play", "Free to Play", "Early Access"})


def _steam_turleri(seri):
    return _ayir(seri, "|").map(lambda turler: [t for t in turler if t not in STEAM_TUR_DISI])


def _ortak(veri, referans, ek_satin_alma):
    if veri["cikis_tarihi"].gt(referans).any():
        raise ValueError("Referans tarihinden sonra çıkış tarihi var.")
    veri["cikis_yili"] = veri["cikis_tarihi"].dt.year.astype("Int64")
    veri["ay_yasi"] = ((referans - veri["cikis_tarihi"]).dt.days / 30.44).clip(lower=1)
    veri["aylik_populerlik"] = veri["populerlik"] / veri["ay_yasi"]

    fiyat = veri["fiyat"].astype("Float64")
    veri["ucretsiz"] = fiyat.eq(0)
    katman = pd.cut(fiyat, [0, 10, 20, np.inf], labels=FIYAT_KATMANLARI[1:], right=False)
    veri["fiyat_katmani"] = katman.cat.add_categories("Ücretsiz").cat.reorder_categories(FIYAT_KATMANLARI)
    veri.loc[veri["ucretsiz"].fillna(False), "fiyat_katmani"] = "Ücretsiz"
    model = pd.Series(pd.NA, index=veri.index, dtype="string")
    ucretsiz, ucretli = fiyat.eq(0), fiyat.gt(0)
    model.loc[ucretsiz & ~ek_satin_alma] = "Ücretsiz"
    model.loc[ucretsiz & ek_satin_alma] = "Ücretsiz+IAP"
    model.loc[ucretli & ~ek_satin_alma] = "Ücretli"
    model.loc[ucretli & ek_satin_alma] = "Ücretli+IAP-DLC"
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
    """{oyun kimliği: {Steam oyuncu etiketi: 0–1 ağırlık}} sözlüğü (ML-1 için)."""
    veri = pd.read_csv(_find_csv(_ETIKET_FILE))
    veri = veri[veri["magaza"] == platform]
    return {
        int(kimlik): {ad: float(w) for ad, w in (parca.rsplit(":", 1) for parca in metin.split("|"))}
        for kimlik, metin in zip(veri["kimlik"], veri["etiketler"])
    }


def load_data(steam="genel"):
    """CSV'leri yükle ve işlenmiş (Meta Quest, Steam) tablolarını döndür.

    steam="genel" (varsayılan): Steam geneli örneklemi, platform etiketi "Steam".
    steam="vr": eski Steam VR örneklemi, platform etiketi "Steam VR".
    """
    if steam not in ("genel", "vr"):
        raise ValueError("steam 'genel' veya 'vr' olmalı.")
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
        fiyat=mq["Base_Price_USD"],  # indirimsiz liste fiyatı
        turler=_ayir(mq["Genres_Raw"], "∙"),
        mr=mq["Mixed_Reality"].astype("boolean").astype("Int64"),
        horizon_plus=mq["In_Horizon_Plus"].astype("boolean").astype("Int64"),
    )
    mq = _ortak(mq, _MQ_REFERENCE, mq["Has_IAP"].astype("boolean"))

    toplama = pd.to_datetime(sv["collected_at"], utc=True)
    if toplama.max().date() != referans.date():
        raise ValueError(f"Steam toplama tarihi uyuşmuyor: {toplama.max()}")
    sv = sv.assign(
        platform=STEAM if genel else "Steam VR",
        baslik=sv["title"],
        yayinci=sv["publisher"].str.split("|").str[0].str.strip().replace("", pd.NA),
        cikis_tarihi=pd.to_datetime(sv["release_date"]),
        populerlik=sv["total_reviews"],
        kalite=sv["positive_ratio"],
        fiyat=sv["initial_price_usd"],  # indirimsiz liste fiyatı (toplama günü indirimleri hariç)
        turler=_steam_turleri(sv["genres"]),
        **({} if genel else {"vr_tipi": sv["vr_support"]}),
    )
    tarih_yok = sv["cikis_tarihi"].isna()
    sv = sv.loc[~tarih_yok].copy()
    sv.attrs["tarihsiz_satir"] = int(tarih_yok.sum())
    sv = _ortak(sv, referans, sv["dlc_count"].astype("Float64").gt(0))
    return mq, sv


def clean_report(mq, sv):
    """Temizleme maddelerini ve analiz sütunlarının doluluk yüzdelerini ver."""
    from vr_style import ETIKET

    steam = sv["platform"].iloc[0] if len(sv) else "Steam"
    ek = "’de" if steam == "Steam" else "’da"
    tarih_disi = sv.attrs.get("tarihsiz_satir")
    steam_tarih_notu = (
        f"{steam}{ek} çıkış tarihi eksik {tarih_disi} satır analiz dışında bırakıldı."
        if tarih_disi is not None else f"{steam}{ek} çıkış tarihi eksik satırlar analiz dışı kalır."
    )
    maddeler = [
        f"Çıkış tarihleri tarih biçimine çevrildi. {steam_tarih_notu}",
        "Oyun yaşı gün farkı 30,44’e bölünerek hesaplandı ve en az bir ay olarak "
        f"alındı. Meta Quest için 24 Kasım 2026 varsayıldı. {steam} için toplama kaydının "
        f"tarihi ({pd.to_datetime(sv['collected_at'], utc=True).max():%d.%m.%Y}) kullanıldı.",
        "Aylık popülerlik, puan veya yorum sayısının oyun yaşına bölünmesiyle hesaplandı. "
        "Her platform ve çıkış yılı için 75. yüzdelik eşiğini aşan oyunlar işaretlendi.",
        "Fiyat olarak indirimsiz liste fiyatı kullanıldı (veri toplandığı gün indirimdeki oyunlar "
        "karşılaştırmayı bozmasın diye) ve dört katmana ayrıldı. İş modeli için Meta Quest’te uygulama içi "
        f"satın alma, {steam}{ek} indirilebilir içerik bilgisi kullanıldı.",
        f"Tür listeleri ayrıştırıldı ve listedeki ilk tür ana tür olarak seçildi. {steam}’in "
        "listesindeki tür olmayan etiketler (bağımsız yapım, ücretsiz oynanır, erken erişim) çıkarıldı; "
        "Meta Quest’te bu etiketlerin karşılığı yok.",
        f"{steam}{ek} ilk yayıncı kullanıldı. Yayıncı portföyleri her platformun kendi verisinde ayrı "
        "sayıldı ve 1, 2–3, 4–9 veya 10 ve üzeri oyun olarak gruplandı. "
        f"{steam}’de bu sayı 2.000 oyunluk örneklemdeki oyun sayısıdır, yayıncının tüm kataloğu değildir.",
        f"Eksik değerler: fiyatı bilinmeyen oyunlar (Meta Quest’te {mq['fiyat'].isna().sum()}, {steam}{ek} "
        f"{sv['fiyat'].isna().sum()}) tahmin edilmedi, fiyat kullanan grafiklere ve ML-2’ye alınmadı. ML-1’de eksik "
        "fiyat ve iş modeli “Bilinmiyor” sayıldı; ayrıntılı etiketi olmayan oyunlarda tür benzerliği kullanıldı.",
        "Aykırı değerler: çok popüler oyunlar gerçek olduğu için silinmedi. Etkileri ortanca, log(1 + değer) dönüşümü "
        "ve log eksenle azaltıldı.",
        "Kodlama ve ölçekleme: ML-1’de oyuncu etiketleri, türler ve addaki kelimeler TF-IDF, fiyat katmanı ve iş modeli tek-sıcak (one-hot) kodlandı. "
        "ML-2’de türler 0/1 sütunlarına çevrildi; doğrusal modelde bütün sütunlar standartlaştırıldı.",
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
    return maddeler, pd.DataFrame(doluluk, index=etiketler).rename_axis("Alan")


def bootstrap_ci(seri, fn, n=1000, grup=None):
    """Gözlemleri veya bütün grupları iadeli örnekleyip %95 aralık hesapla."""
    if n < 1:
        raise ValueError("Bootstrap tekrar sayısı en az 1 olmalı.")
    degerler = pd.Series(seri).reset_index(drop=True)
    gecerli = degerler.notna()
    gruplar = None
    if grup is not None:
        grup = pd.Series(grup).reset_index(drop=True)
        if len(grup) != len(degerler):
            raise ValueError("Grup dizisi seriyle aynı uzunlukta olmalı.")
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
    """Binom oranı için Wilson alt/üst sınırlarını 0–1 ölçeğinde hesapla."""
    basari, toplam = np.broadcast_arrays(
        np.asarray(basari, dtype=float), np.asarray(toplam, dtype=float),
    )
    if not np.isfinite(z) or z <= 0:
        raise ValueError("z değeri pozitif ve sonlu olmalı.")
    if ((basari < 0) | (toplam < 0) | (basari > toplam)).any():
        raise ValueError("Başarı sayısı sıfır ile toplam arasında olmalı.")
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
