"""Ek (v4.1) ML-C: "Bu oyunu sevene ne önerilir?" içerik tabanlı öneri modülü.

İşlevler:
- oneri_compute(mq, sv) -> hesaplanan öneriler, değerlendirme ölçüleri ve ağ verisi
- oneri_figures(mq, sv, r) -> [degerlendirme_fig, ag_fig]
- oneri_text(r) -> [(mesaj, okuma, dikkat), (mesaj, okuma, dikkat)]
- oneri_arama_html(r) -> yazarak oyun seçilen, iki mağazada da çalışan öneri arama kutusu (HTML)

Meta Quest ve Steam verileri ayrı ayrı modellenir; satır düzeyinde birleştirilmez.
Kalite, popülerlik ve yayıncı bilgileri benzerlik vektörüne alınmaz.
"""

from collections import Counter
from html import escape
import json
import re
import time
import unicodedata

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from vr_lib import FIYAT_KATMANLARI, IS_MODELLERI
from vr_style import NOTR, PLATFORM_RENK, VURGU, baslik, fmt_sayi, model_etiketi, tr_tur

QUEST, STEAM = "Meta Quest", "Steam"
PLATFORMLAR = (QUEST, STEAM)
STEAM_NOTU = "Steam verisi tüm mağaza değil, en görünür dilimden rastgele seçilen 2.000 VR dışı oyundur."

ONERI_MIN_POP = 30
ONERI_K = 5
SECMELI_N = 10
AG_N = 20
AG_KOMSU_K = 2
AG_ESIK = 0.60  # ağda çizgi çizmek için en düşük benzerlik
RASTGELE_TEKRAR = 5
RANDOM_STATE = 42

# Sabit ve belgeli özellik bloğu ağırlıkları (toplam = 1,0; tür bloğu baskın).
# Her blok satır bazında L2-normalize edilir, ardından sqrt(ağırlık) ile ölçeklenir;
# böylece kosinüs benzerliğinde her bloğun katkısı bu ağırlıklarla orantılı olur.
_BLOK_AGIRLIKLARI = {
    "tur": 0.55,        # Tüm türlerin TF-IDF ağırlıklı vektörü (baskın blok)
    "sayisal": 0.30,    # Sürekli, log1p + %1–%99 kırpılmış + standartlaştırılmış sayısallar
    "kategorik": 0.15,  # Tek-sıcak fiyat katmanı, iş modeli ve mağazaya özgü ikililer
}

_SAYISAL_SUTUNLAR = {
    QUEST: (
        "fiyat", "Desc_Chars", "Screenshot_Count", "Promo_Videos_Count",
        "ay_yasi", "Installed_Size_GB", "Headsets_Count",
    ),
    STEAM: (
        "fiyat", "desc_chars", "screenshot_count", "movie_count",
        "ay_yasi", "language_count", "dlc_count",
    ),
}

_IKILI_SUTUNLAR = {
    QUEST: ("mr", "horizon_plus", "Has_Free_Trial"),
    STEAM: ("has_website",),
}

_YASAK_OZELLIKLER = frozenset({
    "kalite", "populerlik", "aylik_populerlik", "kohort_ust25",
    "Star_Rating", "Rating_Count", "positive_ratio", "total_reviews",
    "positive", "negative", "yayinci", "yayinci_portfoy", "yayinci_grup",
    "publisher_name", "publisher",
})

_IS_MODELI_TR = {
    "Ücretsiz": "Ücretsiz",
    "Ücretsiz+IAP": "Ücretsiz + uygulama içi satın alma",
    "Ücretli": "Ücretli",
    "Ücretli+IAP-DLC": "Ücretli + ek içerik",
    "Bilinmiyor": "Bilinmiyor",
}

# Yalnız başlık sonundaki sürüm/deneme eklerini (Demo, Remastered, VR Edition, Deluxe, GOTY vb.)
# ayıklar; adın içindeki 'vr', 'gold', 'free', 'classic', 'pack', 'special' sözcüklerine dokunmaz.
_SURUM_EK_RE = re.compile(
    r"(?:[\s:\-–—|/,]+|\s*\(\s*|\s*\[\s*)"
    r"(?:"
    r"(?:free|open|closed|public|early)?\s*(?:demo|trial|beta|alpha|prologue|lite)|"
    r"(?:deluxe\s+)?remaster(?:ed)?|remake|"
    r"(?:vr|deluxe|ultimate|complete|definitive|goty|game\s+of\s+the\s+year|"
    r"gold|platinum|standard|special|expanded|enhanced|anniversary|"
    r"collector'?s?|director'?s?|free|apprentice|farewell|classic|legacy|"
    r"championship|steam|quest)\s+edition|"
    r"director'?s?\s+cut|"
    r"game\s+of\s+the\s+year|goty|deluxe|definitive|enhanced|legacy"
    r")"
    r"(?:\s*\)|\s*\])?\s*$",
    re.IGNORECASE,
)

def _veriler(mq, sv):
    return ((QUEST, mq), (STEAM, sv))


def _yer(platform):
    return "Meta Quest’te" if platform == QUEST else "Steam’de"


def _temiz_ad(ad):
    metin = unicodedata.normalize("NFKC", re.sub("[™®©]", "", str(ad)))  # NFKC ™ işaretini "TM" yapar
    metin = re.sub(r"[\u200b-\u200f\u2060\ufeff]", "", metin)
    return " ".join(metin.split())


def _kisa_ad(ad, sinir=26):
    metin = _temiz_ad(ad)
    return metin if len(metin) <= sinir else metin[: sinir - 1].rstrip() + "…"


def _sayi(deger, basamak=1):
    if deger is None or not np.isfinite(float(deger)):
        return "—"
    metin = f"{float(deger):,.{basamak}f}"
    if basamak > 0:
        metin = metin.rstrip("0").rstrip(".")
    return metin.translate(str.maketrans(",.", ".,"))


def _fiyat_metni(deger):
    if deger is None or pd.isna(deger) or not np.isfinite(float(deger)):
        return "Bilinmiyor"
    v = float(deger)
    if v == 0.0:
        return "Ücretsiz"
    return "$" + f"{v:,.2f}".translate(str.maketrans(",.", ".,"))


def _tur_tr(deger):
    if pd.isna(deger) or not str(deger).strip():
        return "Bilinmiyor"
    return tr_tur(str(deger).strip())


def _turler_tr_listesi(turler):
    if not isinstance(turler, (list, tuple)):
        return []
    gorulen = []
    for t in turler:
        tr_ad = _tur_tr(t)
        if tr_ad and tr_ad not in gorulen:
            gorulen.append(tr_ad)
    return gorulen


def _baslik_kok(ad):
    """Aynı oyunun sondaki sürüm eklerini (Demo, Remastered, VR Edition, Deluxe, GOTY vb.) ayıklar."""
    ham = unicodedata.normalize("NFKC", str(ad))
    s = re.sub(r"[\u200b-\u200f\u2060\ufeff®™©]", "", ham).casefold().strip()
    onceki = None
    while onceki != s:
        onceki = s
        s = _SURUM_EK_RE.sub("", s).strip()
    s_temiz = re.sub(r"[^\w]+", " ", s.replace("_", " ")).strip()
    if s_temiz:
        return s_temiz
    return re.sub(r"[^\w]+", " ", ham.casefold().replace("_", " ")).strip()


def _baslik_metni(mesaj, alt):
    temiz = mesaj.replace("<b>", "").replace("</b>", "")
    return (
        f"<b>{escape(temiz)}</b><br>"
        f"<span style='font-size:13px;color:#475569'>{escape(alt)}</span>"
    )


def _tur_matrisi(df):
    """Tüm türlerin TF-IDF ağırlıklı, satır bazında L2-normalize vektörünü kurar."""
    n = len(df)
    tur_sozluk = sorted({g for lst in df["turler"] for g in lst})
    if not tur_sozluk:
        return np.zeros((n, 1), dtype=float)
    g_idx = {g: idx for idx, g in enumerate(tur_sozluk)}
    M = np.zeros((n, len(tur_sozluk)), dtype=float)
    for row_i, lst in enumerate(df["turler"]):
        for g in lst:
            M[row_i, g_idx[g]] = 1.0
    df_sayim = M.sum(axis=0)
    idf = np.log((1.0 + n) / (1.0 + df_sayim)) + 1.0
    G = M * idf
    g_norm = np.linalg.norm(G, axis=1, keepdims=True)
    return np.divide(G, g_norm, out=np.zeros_like(G), where=g_norm > 0)


def _ikili_etiket(deger):
    if pd.isna(deger):
        return "Bilinmiyor"
    if isinstance(deger, (bool, np.bool_)):
        return "1" if bool(deger) else "0"
    if isinstance(deger, (int, float, np.integer, np.floating)):
        if not np.isfinite(float(deger)):
            return "Bilinmiyor"
        return "1" if float(deger) != 0.0 else "0"
    s = str(deger).strip().casefold()
    if s in ("1", "true", "evet", "yes"):
        return "1"
    if s in ("0", "false", "hayır", "no"):
        return "0"
    return "Bilinmiyor"


def _ozellik_matrisi(platform, df, G=None):
    """Tek platform için blok ağırlıklı, L2-normalize içerik özellik matrisini kurar."""
    sayisal_sutunlar = _SAYISAL_SUTUNLAR[platform]
    ikili_sutunlar = _IKILI_SUTUNLAR[platform]
    yasak = (set(sayisal_sutunlar) | set(ikili_sutunlar)) & _YASAK_OZELLIKLER
    if yasak:
        raise ValueError(f"Benzerlik vektöründe yasak özellik: {yasak}")

    # 1. Tür bloğu: TF-IDF ağırlıklı çok-sıcak (satır L2-normu = 1)
    if G is None:
        G = _tur_matrisi(df)

    # 2. İkili ve kategorik blok: tek-sıcak kodlama (satır L2-normu = 1)
    kat_parcalar = []
    fk_seri = df["fiyat_katmani"].astype("object").fillna("Bilinmiyor").astype(str)
    kat_parcalar.append(
        np.column_stack([(fk_seri == kat).to_numpy(dtype=float) for kat in (*FIYAT_KATMANLARI, "Bilinmiyor")])
    )
    im_seri = df["is_modeli"].astype("object").fillna("Bilinmiyor").astype(str)
    kat_parcalar.append(
        np.column_stack([(im_seri == kat).to_numpy(dtype=float) for kat in (*IS_MODELLERI, "Bilinmiyor")])
    )
    for col in ikili_sutunlar:
        if col not in df.columns:
            continue
        seri = df[col].astype("object").map(_ikili_etiket)
        kat_parcalar.append(
            np.column_stack([(seri == kat).to_numpy(dtype=float) for kat in ("0", "1", "Bilinmiyor")])
        )
    K = np.hstack(kat_parcalar)
    k_norm = np.linalg.norm(K, axis=1, keepdims=True)
    K = np.divide(K, k_norm, out=np.zeros_like(K), where=k_norm > 0)

    # 3. Sürekli sayısal blok: medyan doldurma -> log1p -> %1–%99 kırpma -> z-ölçek -> satır L2-normu = 1
    num_sutunlar = []
    for col in sayisal_sutunlar:
        if col not in df.columns:
            continue
        x = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        gecerli = np.isfinite(x)
        med = float(np.median(x[gecerli])) if gecerli.any() else 0.0
        x = np.where(gecerli, x, med)
        x = np.log1p(np.clip(x, 0.0, None))
        alt, ust = np.quantile(x, [0.01, 0.99])
        if ust <= alt:
            continue
        x = np.clip(x, alt, ust)
        std = float(np.std(x))
        if std <= 1e-12:
            continue
        num_sutunlar.append((x - float(np.mean(x))) / std)
    if num_sutunlar:
        N = np.column_stack(num_sutunlar)
        n_norm = np.linalg.norm(N, axis=1, keepdims=True)
        N = np.divide(N, n_norm, out=np.zeros_like(N), where=n_norm > 0)
    else:
        N = np.zeros((len(df), 1), dtype=float)

    X = np.hstack([
        np.sqrt(_BLOK_AGIRLIKLARI["tur"]) * G,
        np.sqrt(_BLOK_AGIRLIKLARI["kategorik"]) * K,
        np.sqrt(_BLOK_AGIRLIKLARI["sayisal"]) * N,
    ])
    x_norm = np.linalg.norm(X, axis=1, keepdims=True)
    return np.divide(X, x_norm, out=np.zeros_like(X), where=x_norm > 0)


def _en_yakin_oneriler(S, kokler, k=ONERI_K, seed=RANDOM_STATE):
    """Her oyun için kendisini ve aynı köklü sürümleri hariç tutarak ilk k komşuyu bulur."""
    n = S.shape[0]
    rng = np.random.default_rng(seed)
    # Eşitlik durumlarında CSV sırasına (popülerlik) kaymaması için sabit tohumlu çok küçük kırıcı
    kirici = rng.uniform(0.0, 1e-12, size=n)
    aday_pencere = min(max(k * 8, 40), n)

    recs = np.empty((n, k), dtype=int)
    sims = np.empty((n, k), dtype=float)

    for i in range(n):
        skor = S[i] + kirici
        if aday_pencere < n:
            kismi = np.argpartition(-skor, aday_pencere - 1)[:aday_pencere]
            sira = kismi[np.argsort(-skor[kismi])]
        else:
            sira = np.argsort(-skor)

        gorulen = {kokler[i]}
        secilen = []
        for j in sira:
            j_int = int(j)
            if j_int == i:
                continue
            kj = kokler[j_int]
            if kj in gorulen:
                continue
            gorulen.add(kj)
            secilen.append(j_int)
            if len(secilen) == k:
                break

        if len(secilen) < k:
            for j in np.argsort(-skor):
                j_int = int(j)
                if j_int == i:
                    continue
                kj = kokler[j_int]
                if kj in gorulen:
                    continue
                gorulen.add(kj)
                secilen.append(j_int)
                if len(secilen) == k:
                    break

        recs[i] = secilen
        sims[i] = np.clip(S[i, secilen], 0.0, 1.0)
    return recs, sims


def _ortak_tur_payi(recs, tur_kumeleri):
    n, _ = recs.shape
    eslesen = 0
    toplam = 0
    for i in range(n):
        ti = tur_kumeleri[i]
        if not ti:
            continue
        for j in recs[i]:
            tj = tur_kumeleri[j]
            if not tj:
                continue
            toplam += 1
            if ti & tj:
                eslesen += 1
    return float(eslesen / toplam) if toplam else 0.0


def _ayni_ana_tur_payi(recs, ana_arr, ana_ok):
    k = recs.shape[1]
    src_ana = np.repeat(ana_arr, k)
    src_ok = np.repeat(ana_ok, k)
    dst = recs.ravel()
    iki_dolu = src_ok & ana_ok[dst]
    return float((src_ana[iki_dolu] == ana_arr[dst][iki_dolu]).mean()) if iki_dolu.any() else 0.0


def _ayni_yayinci_payi(recs, pub, pub_ok):
    k = recs.shape[1]
    src_pub = np.repeat(pub, k)
    src_ok = np.repeat(pub_ok, k)
    dst = recs.ravel()
    iki_dolu = src_ok & pub_ok[dst]
    return float((src_pub[iki_dolu] == pub[dst][iki_dolu]).mean()) if iki_dolu.any() else 0.0


def _tam_esitlik_orani(sims, atol=1e-12):
    """Yuvarlanmamış ilk-K benzerlikleri içinde en az bir tam eşitlik bulunan aday payı."""
    if sims.shape[1] < 2:
        return 0.0
    esit_satir = np.any(np.isclose(np.diff(sims, axis=1), 0.0, atol=atol), axis=1)
    return float(esit_satir.mean())


def _olculeri_hesapla(recs, sims, n, is_top10, pub, pub_ok, ana_arr, ana_ok, tur_kumeleri):
    return dict(
        katalog_kapsami=float(len(np.unique(recs)) / n),
        kesif_payi=float((~is_top10[recs]).mean()),
        ayni_yayinci_payi=_ayni_yayinci_payi(recs, pub, pub_ok),
        ayni_ana_tur_payi=_ayni_ana_tur_payi(recs, ana_arr, ana_ok),
        ortak_tur_payi=_ortak_tur_payi(recs, tur_kumeleri),
        tam_esitlik_orani=_tam_esitlik_orani(sims),
        ort_benzerlik=float(sims.mean()),
    )


def _rastgele_kiyas(
    n, kokler, is_top10, pub, pub_ok, ana_arr, ana_ok, tur_kumeleri,
    k=ONERI_K, tekrar=RASTGELE_TEKRAR,
):
    """Aynı kural ve aday sayısıyla sabit tohumlu rastgele öneri taban ölçülerini hesaplar."""
    rng = np.random.default_rng(RANDOM_STATE + 101)
    kapsamlar, kesifler, yayincilar, ana_turler, ortak_turler = [], [], [], [], []

    for _ in range(tekrar):
        r_recs = np.empty((n, k), dtype=int)
        for i in range(n):
            gorulen = {kokler[i]}
            secilen = []
            while len(secilen) < k:
                j = int(rng.integers(0, n))
                if j == i or kokler[j] in gorulen:
                    continue
                gorulen.add(kokler[j])
                secilen.append(j)
            r_recs[i] = secilen

        kapsamlar.append(len(np.unique(r_recs)) / n)
        kesifler.append(float((~is_top10[r_recs]).mean()))
        yayincilar.append(_ayni_yayinci_payi(r_recs, pub, pub_ok))
        ana_turler.append(_ayni_ana_tur_payi(r_recs, ana_arr, ana_ok))
        ortak_turler.append(_ortak_tur_payi(r_recs, tur_kumeleri))

    return dict(
        rastgele_kapsam=float(np.mean(kapsamlar)),
        rastgele_kesif_payi=float(np.mean(kesifler)),
        rastgele_ayni_yayinci_payi=float(np.mean(yayincilar)),
        rastgele_ayni_ana_tur_payi=float(np.mean(ana_turler)),
        rastgele_ortak_tur_payi=float(np.mean(ortak_turler)),
    )


def _klasik_mds_2b(S_sub):
    """Benzerlik matrisinden deterministik 2B klasik MDS konumu ve hafif çakışma açma."""
    n = S_sub.shape[0]
    D2 = np.clip(2.0 * (1.0 - S_sub), 0.0, None)
    H = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * (H @ D2 @ H)
    ozdeger, ozvektor = np.linalg.eigh(B)
    sira = np.argsort(ozdeger)[::-1][:2]
    degerler = np.maximum(ozdeger[sira], 0.0)
    konum = ozvektor[:, sira] * np.sqrt(degerler)

    # Deterministik yön hizalama
    for eksen in range(2):
        en_buyuk = int(np.argmax(np.abs(konum[:, eksen])))
        if konum[en_buyuk, eksen] < 0:
            konum[:, eksen] *= -1.0

    # [-1, 1] aralığına ölçekle
    for eksen in range(2):
        span = float(np.max(np.abs(konum[:, eksen])))
        if span > 1e-9:
            konum[:, eksen] /= span

    # Çok yakın düğümleri hafifçe ayır (deterministik)
    min_mesafe = 0.20
    for _ in range(30):
        hareket = False
        for i in range(n):
            for j in range(i + 1, n):
                fark = konum[i] - konum[j]
                mesafe = float(np.hypot(fark[0], fark[1]))
                if mesafe < min_mesafe:
                    if mesafe < 1e-6:
                        aci = 2.0 * np.pi * ((i * 7 + j * 13) % 360) / 360.0
                        yon = np.array([np.cos(aci), np.sin(aci)])
                    else:
                        yon = fark / mesafe
                    itme = 0.5 * (min_mesafe - mesafe) * 0.55 * yon
                    konum[i] += itme
                    konum[j] -= itme
                    hareket = True
        if not hareket:
            break

    # Yeniden [-1, 1] sınırına oturt
    for eksen in range(2):
        span = float(np.max(np.abs(konum[:, eksen])))
        if span > 1e-9:
            konum[:, eksen] /= span
    return konum


def _benzersiz_populer_indeksler(df, kokler, adet):
    """Popülerliğe göre azalan sırada, aynı köklü sürümleri tekrarlamadan ilk N oyunu seçer."""
    sirali = df["populerlik"].astype(float).sort_values(ascending=False).index.tolist()
    gorulen = set()
    secilen = []
    for idx in sirali:
        k = kokler[idx]
        if k in gorulen:
            continue
        gorulen.add(k)
        secilen.append(int(idx))
        if len(secilen) == adet:
            break
    return secilen


def _platform_hesapla(platform, veri):
    df = veri.loc[
        veri["populerlik"].notna()
        & veri["populerlik"].ge(ONERI_MIN_POP)
        & veri["baslik"].notna()
    ].copy().reset_index(drop=True)

    n = len(df)
    if n <= ONERI_K:
        raise ValueError(f"{platform} aday havuzu öneri için yetersiz ({n} oyun).")

    adlar = [_temiz_ad(v) for v in df["baslik"]]
    kokler = [_baslik_kok(v) for v in adlar]
    turler_tr = [_turler_tr_listesi(lst) for lst in df["turler"]]
    tur_kumeleri = [set(lst) for lst in turler_tr]
    ana_turler_tr = [_tur_tr(v) for v in df["ana_tur"]]
    ana_arr = df["ana_tur"].astype("object").to_numpy()
    ana_ok = pd.notna(ana_arr) & (pd.Series(ana_arr).astype(str).str.strip() != "").to_numpy()

    G = _tur_matrisi(df)
    X_birim = _ozellik_matrisi(platform, df, G=G)
    S_ham = X_birim @ X_birim.T
    S = np.clip(S_ham, 0.0, 1.0)
    recs, sims = _en_yakin_oneriler(S, kokler, k=ONERI_K, seed=RANDOM_STATE)

    # Basit temel yöntem: yalnız tür benzerliği (TF-IDF kosinüs)
    S_tur = np.clip(G @ G.T, 0.0, 1.0)
    recs_tur, sims_tur = _en_yakin_oneriler(S_tur, kokler, k=ONERI_K, seed=RANDOM_STATE)

    # Değerlendirme ölçütleri (gerçek oyuncu davranışı yok -> dolaylı göstergeler)
    q90 = float(veri["populerlik"].dropna().quantile(0.90))
    pop_dizi = df["populerlik"].to_numpy(dtype=float)
    is_top10 = pop_dizi > q90

    pub = df["yayinci"].astype("object").to_numpy()
    pub_ok = pd.notna(pub) & (pd.Series(pub).astype(str).str.strip() != "").to_numpy()

    model_olcu = _olculeri_hesapla(recs, sims, n, is_top10, pub, pub_ok, ana_arr, ana_ok, tur_kumeleri)
    temel_olcu = _olculeri_hesapla(recs_tur, sims_tur, n, is_top10, pub, pub_ok, ana_arr, ana_ok, tur_kumeleri)
    rastgele = _rastgele_kiyas(n, kokler, is_top10, pub, pub_ok, ana_arr, ana_ok, tur_kumeleri, k=ONERI_K)

    r_yay = rastgele["rastgele_ayni_yayinci_payi"]
    t_yay = temel_olcu["ayni_yayinci_payi"]
    ayni_yayinci_kat = float(model_olcu["ayni_yayinci_payi"] / r_yay) if r_yay > 0 else 0.0
    ayni_yayinci_temel_kat = float(model_olcu["ayni_yayinci_payi"] / t_yay) if t_yay > 0 else 0.0

    # Grafik 1: En popüler SECMELI_N oyun ve her biri için 5 öneri
    secmeli_indeksler = _benzersiz_populer_indeksler(df, kokler, SECMELI_N)
    secmeli = []
    secmeli_esitliksiz = 0
    for i in secmeli_indeksler:
        fiyat_i = float(df.loc[i, "fiyat"]) if pd.notna(df.loc[i, "fiyat"]) else None
        im_ham = str(df.loc[i, "is_modeli"]) if pd.notna(df.loc[i, "is_modeli"]) else "Bilinmiyor"
        fk_ham = str(df.loc[i, "fiyat_katmani"]) if pd.notna(df.loc[i, "fiyat_katmani"]) else "Bilinmiyor"
        oneri_listesi = []
        for j, sim_val in zip(recs[i], sims[i]):
            j_int = int(j)
            fiyat_j = float(df.loc[j_int, "fiyat"]) if pd.notna(df.loc[j_int, "fiyat"]) else None
            ortak = [t for t in turler_tr[i] if t in tur_kumeleri[j_int]]
            ayni_y = bool(pub_ok[i] and pub_ok[j_int] and pub[i] == pub[j_int])
            oneri_listesi.append(dict(
                indeks=j_int,
                baslik=adlar[j_int],
                kok=kokler[j_int],
                benzerlik=float(sim_val),
                populerlik=int(df.loc[j_int, "populerlik"]),
                fiyat=fiyat_j,
                fiyat_metin=_fiyat_metni(fiyat_j),
                fiyat_katmani=(
                    str(df.loc[j_int, "fiyat_katmani"])
                    if pd.notna(df.loc[j_int, "fiyat_katmani"]) else "Bilinmiyor"
                ),
                ana_tur_tr=ana_turler_tr[j_int],
                turler_tr=turler_tr[j_int],
                ortak_turler_tr=ortak,
                ayni_yayinci=ayni_y,
                ilk10_disi=bool(not is_top10[j_int]),
            ))
        sim_dizi = np.array([o["benzerlik"] for o in oneri_listesi], dtype=float)
        if not np.any(np.isclose(np.diff(sim_dizi), 0.0, atol=1e-12)):
            secmeli_esitliksiz += 1
        secmeli.append(dict(
            indeks=i,
            baslik=adlar[i],
            kok=kokler[i],
            populerlik=int(df.loc[i, "populerlik"]),
            aylik_populerlik=float(df.loc[i, "aylik_populerlik"]),
            fiyat=fiyat_i,
            fiyat_metin=_fiyat_metni(fiyat_i),
            fiyat_katmani=fk_ham,
            is_modeli_tr=_IS_MODELI_TR.get(im_ham, im_ham),
            ana_tur_tr=ana_turler_tr[i],
            turler_tr=turler_tr[i],
            yayinci=str(pub[i]) if pub_ok[i] else "Bilinmiyor",
            oneriler=oneri_listesi,
        ))

    olculer = dict(
        katalog_kapsami=model_olcu["katalog_kapsami"],
        rastgele_kapsam=rastgele["rastgele_kapsam"],
        temel_kapsam=temel_olcu["katalog_kapsami"],
        kesif_payi=model_olcu["kesif_payi"],
        rastgele_kesif_payi=rastgele["rastgele_kesif_payi"],
        temel_kesif_payi=temel_olcu["kesif_payi"],
        ayni_yayinci_payi=model_olcu["ayni_yayinci_payi"],
        rastgele_ayni_yayinci_payi=r_yay,
        temel_ayni_yayinci_payi=t_yay,
        ayni_yayinci_kat=ayni_yayinci_kat,
        ayni_yayinci_temel_kat=ayni_yayinci_temel_kat,
        ayni_ana_tur_payi=model_olcu["ayni_ana_tur_payi"],
        temel_ayni_ana_tur_payi=temel_olcu["ayni_ana_tur_payi"],
        rastgele_ayni_ana_tur_payi=rastgele["rastgele_ayni_ana_tur_payi"],
        ortak_tur_payi=model_olcu["ortak_tur_payi"],
        temel_ortak_tur_payi=temel_olcu["ortak_tur_payi"],
        rastgele_ortak_tur_payi=rastgele["rastgele_ortak_tur_payi"],
        tam_esitlik_orani=model_olcu["tam_esitlik_orani"],
        temel_tam_esitlik_orani=temel_olcu["tam_esitlik_orani"],
        secmeli_farkli_sayi=int(secmeli_esitliksiz),
        secmeli_toplam=len(secmeli),
        ort_benzerlik=model_olcu["ort_benzerlik"],
    )

    yontem_kiyas = dict(
        bu_model=dict(
            ayni_yayinci_payi=model_olcu["ayni_yayinci_payi"],
            ayni_ana_tur_payi=model_olcu["ayni_ana_tur_payi"],
            kesif_payi=model_olcu["kesif_payi"],
            katalog_kapsami=model_olcu["katalog_kapsami"],
            tam_esitlik_orani=model_olcu["tam_esitlik_orani"],
        ),
        yalniz_tur=dict(
            ayni_yayinci_payi=temel_olcu["ayni_yayinci_payi"],
            ayni_ana_tur_payi=temel_olcu["ayni_ana_tur_payi"],
            kesif_payi=temel_olcu["kesif_payi"],
            katalog_kapsami=temel_olcu["katalog_kapsami"],
            tam_esitlik_orani=temel_olcu["tam_esitlik_orani"],
        ),
        rastgele=dict(
            ayni_yayinci_payi=r_yay,
            ayni_ana_tur_payi=rastgele["rastgele_ayni_ana_tur_payi"],
            kesif_payi=rastgele["rastgele_kesif_payi"],
            katalog_kapsami=rastgele["rastgele_kapsam"],
        ),
    )

    # Grafik 2: En popüler AG_N oyun ve bu grup içinde en yakın AG_KOMSU_K komşusu
    ag_indeksler = _benzersiz_populer_indeksler(df, kokler, AG_N)
    S_ag_ham = S_ham[np.ix_(ag_indeksler, ag_indeksler)]
    S_ag = np.clip(S_ag_ham, 0.0, 1.0)
    konumlar = _klasik_mds_2b(S_ag_ham)

    kenar_set = set()
    kenarlar = []
    node_komsular = [[] for _ in range(len(ag_indeksler))]

    for u_pos, u_idx in enumerate(ag_indeksler):
        satir = S_ag[u_pos].copy()
        satir[u_pos] = -1.0
        komsu_poslar = np.argsort(-satir)[:AG_KOMSU_K]
        for v_pos in komsu_poslar:
            v_pos = int(v_pos)
            v_idx = ag_indeksler[v_pos]
            sim_uv = float(np.clip(S_ag[u_pos, v_pos], 0.0, 1.0))
            node_komsular[u_pos].append((adlar[v_idx], sim_uv))
            anahtar = (min(u_pos, v_pos), max(u_pos, v_pos))
            if anahtar not in kenar_set:
                kenar_set.add(anahtar)
                ortak = [t for t in turler_tr[u_idx] if t in tur_kumeleri[v_idx]]
                kenarlar.append(dict(
                    kaynak=anahtar[0],
                    hedef=anahtar[1],
                    benzerlik=sim_uv,
                    kaynak_ad=adlar[ag_indeksler[anahtar[0]]],
                    hedef_ad=adlar[ag_indeksler[anahtar[1]]],
                    ortak_turler_tr=ortak,
                    ayni_ana_tur=(ana_turler_tr[ag_indeksler[anahtar[0]]] == ana_turler_tr[ag_indeksler[anahtar[1]]]),
                ))

    dugumler = []
    for pos, idx in enumerate(ag_indeksler):
        fiyat_i = float(df.loc[idx, "fiyat"]) if pd.notna(df.loc[idx, "fiyat"]) else None
        ilk_rec_idx = int(recs[idx, 0])
        ilk_rec_sim = float(sims[idx, 0])
        dugumler.append(dict(
            sira=pos + 1,
            indeks=idx,
            baslik=adlar[idx],
            x=float(konumlar[pos, 0]),
            y=float(konumlar[pos, 1]),
            populerlik=int(df.loc[idx, "populerlik"]),
            aylik_populerlik=float(df.loc[idx, "aylik_populerlik"]),
            fiyat_metin=_fiyat_metni(fiyat_i),
            ana_tur_tr=ana_turler_tr[idx],
            turler_tr=turler_tr[idx],
            komsular=node_komsular[pos],
            ilk_oneri=(adlar[ilk_rec_idx], ilk_rec_sim),
        ))

    tur_sayim = Counter(d["ana_tur_tr"] for d in dugumler)
    baskin_tur_tr, baskin_tur_sayi = tur_sayim.most_common(1)[0]
    ayni_tur_kenar_payi = (
        float(sum(1 for e in kenarlar if e["ayni_ana_tur"]) / len(kenarlar))
        if kenarlar else 0.0
    )
    # Rastgele eşleşmede tür bileşimine göre beklenen aynı-tür payı: sum(p_t^2)
    n_dugum = len(dugumler)
    beklenen_ayni_tur_payi = float(sum((c / n_dugum) ** 2 for c in tur_sayim.values())) if n_dugum else 0.0

    return dict(
        n_toplam=int(len(veri)),
        n_aday=int(n),
        min_pop=ONERI_MIN_POP,
        k=ONERI_K,
        pop_ilk10_esik=q90,
        olculer=olculer,
        yontem_kiyas=yontem_kiyas,
        secmeli=secmeli,
        ag=dict(
            dugumler=dugumler,
            kenarlar=kenarlar,
            baskin_tur_tr=baskin_tur_tr,
            baskin_tur_sayi=int(baskin_tur_sayi),
            ayni_tur_kenar_payi=ayni_tur_kenar_payi,
            beklenen_ayni_tur_payi=beklenen_ayni_tur_payi,
        ),
        tum_oneriler=recs,
        tum_benzerlik=sims,
        aday_basliklar=adlar,
        aday_kokler=kokler,
        aday_turler_tr=turler_tr,
        aday_ana_tur_tr=ana_turler_tr,
        aday_fiyat_metin=[
            _fiyat_metni(float(v) if pd.notna(v) else None) for v in df["fiyat"]
        ],
        aday_populerlik=[int(v) for v in df["populerlik"]],
    )


def oneri_compute(mq, sv):
    """Meta Quest ve Steam için ayrı ayrı içerik tabanlı öneri sistemini hesaplar."""
    t0 = time.perf_counter()
    platformlar = {
        platform: _platform_hesapla(platform, veri)
        for platform, veri in _veriler(mq, sv)
    }
    return dict(
        platformlar=platformlar,
        blok_agirliklari=dict(_BLOK_AGIRLIKLARI),
        sure_sn=float(time.perf_counter() - t0),
    )


def _ag_yerlesimi(dugumler, kenarlar):
    """Bağlı oyunları birbirine yaklaştırır, etiketleri çakıştırmaz; bağsız oyunları alt sıraya dizer."""
    n = len(dugumler)
    bagli = sorted({u for e in kenarlar for u in (e["kaynak"], e["hedef"])})
    yalniz = [i for i in range(n) if i not in bagli]
    konum = np.array([[d["x"], d["y"]] for d in dugumler], dtype=float)
    if bagli:
        yer = {u: i for i, u in enumerate(bagli)}
        P = konum[bagli].copy()
        ideal = 1.1 / np.sqrt(len(bagli))
        for adim in range(400):  # yay modeli: bağlılar çeker, hepsi birbirini iter
            fark = P[:, None, :] - P[None, :, :]
            uzak = np.maximum(np.linalg.norm(fark, axis=2), 0.02)
            kuvvet = (fark / uzak[..., None] * (ideal ** 2 / uzak)[..., None]).sum(axis=1)
            for e in kenarlar:
                a, b = yer[e["kaynak"]], yer[e["hedef"]]
                cekim = (P[a] - P[b]) * np.linalg.norm(P[a] - P[b]) / ideal
                kuvvet[a] -= cekim
                kuvvet[b] += cekim
            kuvvet -= 0.6 * P
            boy = np.maximum(np.linalg.norm(kuvvet, axis=1, keepdims=True), 1e-9)
            P += kuvvet / boy * np.minimum(boy, 0.08 * (1 - adim / 400))

        def sigdir(Q):
            alt, ust = Q.min(axis=0), Q.max(axis=0)
            return (Q - (alt + ust) / 2) / np.maximum((ust - alt) / 2, 1e-9)

        P = sigdir(P)
        for _ in range(300):  # etiket kutuları (geniş ve alçak) üst üste binmesin
            hareket = False
            for i in range(len(P)):
                for j in range(i + 1, len(P)):
                    dx, dy = P[i] - P[j]
                    if abs(dx) < 0.36 and abs(dy) < 0.19:
                        it = 0.5 * (0.19 - abs(dy)) + 0.002
                        yon = 1.0 if dy >= 0 else -1.0
                        P[i, 1] += yon * it
                        P[j, 1] -= yon * it
                        hareket = True
            if not hareket:
                break
        konum[bagli] = sigdir(P)
    for sira, i in enumerate(yalniz):  # satır başına en çok 5 oyun, adlar çakışmasın
        satir, sutun = divmod(sira, 5)
        konum[i] = [-0.88 + 0.44 * sutun, -1.55 - 0.25 * satir]
    return konum, yalniz


def _ag_figure(r):
    """Grafik 2: En popüler AG_N oyundan birbirine benzeyenler çizgiyle bağlı; mağaza düğmeyle seçilir."""
    fig = go.Figure()
    alt_baslik = f"Çizgi = birbirine benzeyen iki oyun (benzerlik en az {_sayi(AG_ESIK, 2)})"
    basliklar, notlar, iz_platform = [], [], []

    for platform in PLATFORMLAR:
        ag = r["platformlar"][platform]["ag"]
        dugumler = ag["dugumler"]
        kenarlar = [e for e in ag["kenarlar"] if e["benzerlik"] >= AG_ESIK]
        konum, yalniz = _ag_yerlesimi(dugumler, kenarlar)
        gorunur = platform == PLATFORMLAR[0]

        ex, ey = [], []
        for e in kenarlar:
            ex.extend([konum[e["kaynak"], 0], konum[e["hedef"], 0], None])
            ey.extend([konum[e["kaynak"], 1], konum[e["hedef"], 1], None])
        fig.add_trace(go.Scatter(
            x=ex, y=ey, mode="lines", line=dict(color="#94A3B8", width=2),
            hoverinfo="skip", visible=gorunur, name=f"{platform} bağlantıları",
        ))
        fig.add_trace(go.Scatter(
            x=konum[:, 0], y=konum[:, 1], mode="markers", visible=gorunur, name=platform,
            cliponaxis=False,
            marker=dict(
                size=18, line=dict(width=2, color="white"),
                color=[NOTR if i in yalniz else PLATFORM_RENK[platform] for i in range(len(dugumler))],
            ),
            customdata=[[
                escape(d["baslik"]),
                escape(", ".join(d["turler_tr"]) or "Belirtilmemiş"),
                escape(d["fiyat_metin"]),
                escape(f"{d['komsular'][0][0]} ({_sayi(d['komsular'][0][1], 2)})"),
            ] for d in dugumler],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>Türler: %{customdata[1]}<br>Fiyat: %{customdata[2]}<br>"
                "Bu grupta en benzeri: %{customdata[3]}<extra></extra>"
            ),
        ))
        iz_platform.extend([platform, platform])
        basliklar.append(
            f"{'Meta Quest’in' if platform == QUEST else 'Steam örnekleminin'} en popüler "
            f"{len(dugumler)} oyunundan hangileri birbirine benziyor?"
        )
        # Adlar açık zeminli not olarak yazılır; altlarından geçen çizgiler okumayı bozmaz
        adlar = [dict(
            x=float(x), y=float(y), xref="x", yref="y", yshift=-20, showarrow=False,
            text=escape(_kisa_ad(d["baslik"], 24)), font=dict(size=12, color="#0F172A"),
            bgcolor="rgba(255,255,255,0.85)", borderpad=0,
        ) for d, (x, y) in zip(dugumler, konum)]
        notlar.append(adlar + ([dict(
            x=-1.12, y=-1.40, xref="x", yref="y", xanchor="left", yanchor="bottom", showarrow=False,
            text="<b>Bu grupta yakın benzeri olmayanlar</b>", font=dict(size=12, color="#475569"),
        )] if yalniz else []))

    baslik(fig, basliklar[0], alt_baslik)
    fig.update_xaxes(visible=False, range=[-1.18, 1.18])
    fig.update_yaxes(visible=False, range=[-2.0, 1.1])
    fig.update_layout(
        height=740, showlegend=False, margin=dict(l=20, r=20, t=140, b=20),
        annotations=notlar[0],
        updatemenus=[dict(
            type="buttons", direction="right", showactive=True,
            x=0.0, xanchor="left", y=1.0, yanchor="bottom", pad=dict(t=0, b=0),
            bgcolor="#F8FAFC", bordercolor="#CBD5E1", font=dict(size=13, color="#0F172A"),
            buttons=[dict(
                label=platform, method="update",
                args=[
                    {"visible": [p == platform for p in iz_platform]},
                    {"title.text": _baslik_metni(basliklar[i], alt_baslik), "annotations": notlar[i]},
                ],
            ) for i, platform in enumerate(PLATFORMLAR)],
        )],
    )
    return fig


def _degerlendirme_figure(r):
    """Grafik 1: Modelin önerileri rastgele seçimle iki basit sayımda karşılaştırılır."""
    paneller = (
        ("ayni_ana_tur_payi", f"{ONERI_K} önerinin kaçı aynı ana türde?", ONERI_K),
        ("ayni_yayinci_payi", "1.000 önerinin kaçı aynı yayıncıdan?", 1000),
    )
    yontemler = (("bu_model", "Modelin önerisi", VURGU), ("rastgele", "Rastgele seçim", NOTR))
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.1,
        subplot_titles=[f"<b>{ad}</b>" for _, ad, _ in paneller],
    )
    for col, (anahtar, _, carpan) in enumerate(paneller, 1):
        en_buyuk = 0.0
        for kod, ad, renk in yontemler:
            degerler = [r["platformlar"][p]["yontem_kiyas"][kod][anahtar] * carpan for p in PLATFORMLAR]
            en_buyuk = max(en_buyuk, *degerler)
            metinler = [_sayi(v, 1) if v < 10 else _sayi(v, 0) for v in degerler]
            fig.add_trace(go.Bar(
                x=list(PLATFORMLAR), y=degerler, name=ad, legendgroup=kod, showlegend=col == 1,
                marker=dict(color=renk, line=dict(width=0)),
                text=[f"<b>{m}</b>" for m in metinler], textposition="outside",
                textfont=dict(size=15, color="#0F172A"), cliponaxis=False,
                hovertemplate=f"%{{x}} · {ad}: %{{text}}<extra></extra>",
            ), row=1, col=col)
        fig.update_yaxes(
            visible=False, range=[0, ONERI_K * 1.08 if col == 1 else en_buyuk * 1.2], row=1, col=col,
        )
    fig.update_xaxes(showgrid=False)
    iyi = all(
        r["platformlar"][p]["yontem_kiyas"]["bu_model"][a] > r["platformlar"][p]["yontem_kiyas"]["rastgele"][a]
        for p in PLATFORMLAR for a, _, _ in paneller
    )
    baslik(
        fig,
        "Model, rastgele seçimden çok daha benzer oyunlar öneriyor" if iyi
        else "Modelin önerileri rastgele seçimle karşılaştırılıyor",
        f"Her oyun için ilk {ONERI_K} öneri · en az {ONERI_MIN_POP} puan/yorumlu oyunlar",
    )
    fig.update_layout(
        barmode="group", bargap=0.35, bargroupgap=0.08, height=460,
        margin=dict(l=30, r=30, t=118, b=76),
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0.0, font=dict(size=13)),
    )
    return fig


def oneri_figures(mq, sv, r):
    """[degerlendirme_fig, ag_fig] figür listesini döndürür."""
    return [
        model_etiketi(_degerlendirme_figure(r), f"en yakın komşular (k-NN, k = {ONERI_K}) · kosinüs benzerliği"),
        model_etiketi(_ag_figure(r), f"en yakın komşular (k-NN, k = {AG_KOMSU_K}) · kosinüs benzerliği"),
    ]


def oneri_text(r):
    """İki grafik için [(mesaj, okuma, dikkat), ...] listesini döndürür; ilk mesaj özet kartında da kullanılır."""
    mq_r, sv_r = (r["platformlar"][p] for p in PLATFORMLAR)
    mq_o, sv_o = mq_r["olculer"], sv_r["olculer"]

    def kac(olcu, anahtar):
        return _sayi(olcu[anahtar] * ONERI_K, 1)

    ornek = mq_r["secmeli"][0]
    ornek_uc = ", ".join(o["baslik"] for o in ornek["oneriler"][:3])
    mesaj1 = (
        f"Modelin önerdiği her {ONERI_K} oyundan ortalama <b>{kac(mq_o, 'ayni_ana_tur_payi')}</b> tanesi Meta Quest’te, "
        f"<b>{kac(sv_o, 'ayni_ana_tur_payi')}</b> tanesi Steam’de seçilen oyunla aynı ana türde; rastgele seçimde bu sayı "
        f"{kac(mq_o, 'rastgele_ayni_ana_tur_payi')} ve {kac(sv_o, 'rastgele_ayni_ana_tur_payi')}. "
        f"Örneğin “{ornek['baslik']}” sevene ilk üç öneri: {ornek_uc}. "
        "<b>Yani:</b> Sevdiğiniz bir oyuna benzer oyunları bulmak için iyi bir başlangıç listesi verir."
    )
    okuma1 = (
        "Renkli çubuk modelin önerilerini, gri çubuk rastgele seçilen oyunları gösterir; aradaki fark modelin katkısıdır. "
        f"Soldaki ölçü öneri sistemlerinde Precision@{ONERI_K} diye geçer: doğru sayılan, aynı ana türden öneridir "
        f"(Quest %{_sayi(mq_o['ayni_ana_tur_payi'] * 100, 0)}, Steam %{_sayi(sv_o['ayni_ana_tur_payi'] * 100, 0)}). "
        "Yayıncı adı modele verilmedi; bu yüzden sağdaki karşılaştırma, modelin görmediği bir bilgiyle yapılan bir kontroldür."
    )
    dikkat1 = (
        "Tür bilgisi modelin içinde olduğu için soldaki fark beklenen bir sonuçtur. Yalnız türe bakan basit bir yöntem "
        f"aynı ana türü daha sık tutturur ({ONERI_K} öneride {kac(mq_o, 'temel_ayni_ana_tur_payi')} ve "
        f"{kac(sv_o, 'temel_ayni_ana_tur_payi')}), aynı yayıncıyı ise daha seyrek bulur "
        f"(1.000 öneride {_sayi(mq_o['temel_ayni_yayinci_payi'] * 1000, 0)} ve "
        f"{_sayi(sv_o['temel_ayni_yayinci_payi'] * 1000, 0)}). "
        f"Oyuncuların önerileri beğenip beğenmediği ölçülmedi; {STEAM_NOTU}"
    )

    parcalar = []
    for platform, pr in ((QUEST, mq_r), (STEAM, sv_r)):
        ag = pr["ag"]
        guclu = max(ag["kenarlar"], key=lambda e: e["benzerlik"])
        bagli = {u for e in ag["kenarlar"] if e["benzerlik"] >= AG_ESIK for u in (e["kaynak"], e["hedef"])}
        yalniz = [d["baslik"] for i, d in enumerate(ag["dugumler"]) if i not in bagli]
        parca = f"{_yer(platform)} en benzer ikili <b>{guclu['kaynak_ad']}</b> ve <b>{guclu['hedef_ad']}</b>"
        if yalniz:
            parca += f"; {len(yalniz)} oyunun yakın benzeri yok (örneğin {yalniz[0]})"
        parcalar.append(parca + ".")
    mesaj2 = (
        " ".join(parcalar)
        + " <b>Yani:</b> Bağlı oyunlar mağaza sayfasında birbirine yakın duran rakipler, gri oyunlar ise bu grupta kendine özgü kalanlardır."
    )
    okuma2 = (
        "Her nokta bir oyun. Aralarında çizgi olan oyunlar tür, fiyat ve mağaza sayfası bakımından birbirine benzer. "
        "Mağazayı üstteki düğmelerle değiştirin."
    )
    dikkat2 = (
        f"Her oyun yalnız bu {AG_N} oyun içindeki en yakın {AG_KOMSU_K} oyunla karşılaştırılır; gri bir oyunun mağazanın "
        f"geri kalanında benzeri olabilir. Benzerlik sınırını ({_sayi(AG_ESIK, 2)}) biz belirledik; {STEAM_NOTU}"
    )
    return [(mesaj1, okuma1, dikkat1), (mesaj2, okuma2, dikkat2)]


def _arama_verisi(r):
    """Arama kutusu için her mağazanın aday oyunlarını ve ilk ONERI_K önerisini sıkıştırır."""
    veri = {}
    for platform in PLATFORMLAR:
        pr = r["platformlar"][platform]
        tur_sozluk = sorted(
            {t for lst in pr["aday_turler_tr"] for t in lst} | set(pr["aday_ana_tur_tr"]),
            key=lambda t: t.casefold(),
        )
        t_idx = {t: i for i, t in enumerate(tur_sozluk)}
        oyunlar = []
        for i, ad in enumerate(pr["aday_basliklar"]):
            oyunlar.append([
                ad,
                pr["aday_populerlik"][i],
                pr["aday_fiyat_metin"][i],
                t_idx[pr["aday_ana_tur_tr"][i]],
                [t_idx[t] for t in pr["aday_turler_tr"][i]],
                [int(j) for j in pr["tum_oneriler"][i]],
                [round(float(v), 3) for v in pr["tum_benzerlik"][i]],
            ])
        ilk = pr["secmeli"][0]["indeks"] if pr["secmeli"] else 0
        veri[platform] = dict(
            renk=PLATFORM_RENK[platform],
            turler=tur_sozluk,
            oyunlar=oyunlar,
            ilk=int(ilk),
        )
    return veri


def oneri_arama_html(r):
    """Oyun adını yazarak Meta Quest ya da Steam'de seçilen oyuna ilk ONERI_K öneriyi gösteren kutu.

    Plotly'ye bağlı değildir; Colab, Jupyter ve dışa aktarılan HTML'de kendi başına çalışır.
    Öneriler oneri_compute'un hesapladığı modelin aynısıdır (aday havuzu: en az ONERI_MIN_POP
    puan/yorumlu oyunlar).
    """
    from uuid import uuid4

    kok_id = f"vr-oneri-arama-{uuid4().hex[:8]}"
    veri_json = json.dumps(_arama_verisi(r), ensure_ascii=False, separators=(",", ":"))
    veri_json = veri_json.replace("</", "<\\/")
    havuz = " · ".join(
        f"{p}: {fmt_sayi(r['platformlar'][p]['n_aday'], 0)} oyun" for p in PLATFORMLAR
    )
    q_renk, s_renk = PLATFORM_RENK[QUEST], PLATFORM_RENK[STEAM]
    return f"""
<div id="{kok_id}" class="vr-oneri-arama" style="margin:10px 0 16px;padding:14px 16px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;font:14px/1.45 Inter,'Segoe UI',sans-serif;color:#0f172a;">
  <style>
    #{kok_id} .vo-btn {{padding:6px 12px;border:1px solid #cbd5e1;border-radius:999px;background:#fff;color:#334155;font:600 13px/1.2 inherit;cursor:pointer;}}
    #{kok_id} .vo-btn[aria-pressed="true"] {{color:#fff;border-color:transparent;}}
    #{kok_id} .vo-oneri {{padding:6px 10px;cursor:pointer;display:flex;gap:8px;align-items:center;justify-content:space-between;}}
    #{kok_id} .vo-oneri:hover, #{kok_id} .vo-oneri.vo-aktif {{background:#eff6ff;}}
    #{kok_id} .vo-rozet {{font:600 11px/1 inherit;padding:3px 7px;border-radius:999px;color:#fff;white-space:nowrap;}}
    #{kok_id} .vo-satir {{display:grid;grid-template-columns:26px minmax(140px,1.1fr) 2fr;gap:10px;align-items:center;padding:7px 0;border-top:1px solid #e2e8f0;}}
    #{kok_id} .vo-satir:first-child {{border-top:none;}}
    #{kok_id} .vo-ad {{font-weight:600;cursor:pointer;}}
    #{kok_id} .vo-ad:hover {{text-decoration:underline;}}
    #{kok_id} .vo-iz {{background:#e2e8f0;border-radius:4px;height:16px;position:relative;}}
    #{kok_id} .vo-cubuk {{height:100%;border-radius:4px;}}
    #{kok_id} .vo-deger {{position:absolute;right:6px;top:0;font:600 11.5px/16px inherit;color:#0f172a;}}
    #{kok_id} .vo-not {{font-size:12px;color:#475569;margin-top:3px;}}
  </style>
  <div style="font-weight:700;font-size:15px;margin-bottom:2px;">Sevdiğiniz oyunu yazın, benzerlerini görün</div>
  <div style="font-size:12.5px;color:#475569;margin-bottom:10px;"><b>Model:</b> en yakın komşular (k-NN), kosinüs benzerliği (tür, fiyat, iş modeli, vitrin, oyun yaşı). Aranabilen oyunlar: en az {ONERI_MIN_POP} puan/yorumlu aday havuzu ({escape(havuz)}).</div>
  <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
    <div role="group" aria-label="Mağaza" style="display:flex;gap:6px;">
      <button type="button" class="vo-btn" data-p="" aria-pressed="true">İkisi de</button>
      <button type="button" class="vo-btn" data-p="{QUEST}" aria-pressed="false">{QUEST}</button>
      <button type="button" class="vo-btn" data-p="{STEAM}" aria-pressed="false">{STEAM}</button>
    </div>
    <div style="position:relative;flex:1 1 260px;min-width:200px;">
      <input type="text" class="vo-girdi" autocomplete="off" spellcheck="false" aria-label="Oyun adı"
             placeholder="Oyun adı yazın (ör. Beat Saber, Gorilla Tag, Spiritfarer)..."
             style="width:100%;box-sizing:border-box;padding:8px 10px;border:1px solid #cbd5e1;border-radius:6px;font:14px/1.3 inherit;background:#fff;color:#0f172a;outline:none;">
      <div class="vo-liste" role="listbox" style="display:none;position:absolute;left:0;right:0;top:100%;margin-top:4px;background:#fff;border:1px solid #cbd5e1;border-radius:6px;box-shadow:0 8px 20px rgba(15,23,42,0.12);z-index:999;max-height:280px;overflow-y:auto;"></div>
    </div>
  </div>
  <div class="vo-durum" style="margin-top:8px;font-size:12.5px;color:#475569;min-height:17px;"></div>
  <div class="vo-secilen" style="margin-top:6px;padding:9px 11px;background:#fff;border:1px solid #e2e8f0;border-radius:8px;"></div>
  <div class="vo-sonuc" style="margin-top:8px;"></div>
</div>
<script>
(function() {{
  const kok = document.getElementById({json.dumps(kok_id)});
  if (!kok) return;
  const VERI = {veri_json};
  const RENK = {{{json.dumps(QUEST)}: {json.dumps(q_renk)}, {json.dumps(STEAM)}: {json.dumps(s_renk)}}};
  const girdi = kok.querySelector(".vo-girdi");
  const liste = kok.querySelector(".vo-liste");
  const durum = kok.querySelector(".vo-durum");
  const secilenKutu = kok.querySelector(".vo-secilen");
  const sonuc = kok.querySelector(".vo-sonuc");
  const butonlar = Array.from(kok.querySelectorAll(".vo-btn"));
  let filtre = "";
  let adaylar = [];
  let aktif = -1;

  function kacis(m) {{
    return String(m == null ? "" : m).replace(/[&<>"']/g, (c) => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}})[c]);
  }}
  function norm(m) {{
    return String(m || "").toLocaleLowerCase("tr").normalize("NFKD").replace(/[\\u0300-\\u036f]/g, "")
      .replace(/ı/g, "i").replace(/[^\\p{{L}}\\p{{N}}]+/gu, " ").trim();
  }}
  function sayi(v) {{ return Number(v).toLocaleString("tr-TR"); }}
  function ondalik(v) {{ return Number(v).toLocaleString("tr-TR", {{minimumFractionDigits: 3, maximumFractionDigits: 3}}); }}

  const DIZIN = [];
  for (const p of Object.keys(VERI)) {{
    VERI[p].oyunlar.forEach((o, i) => DIZIN.push({{p, i, ad: o[0], n: norm(o[0]), pop: o[1]}}));
  }}

  function butonlariBoya() {{
    butonlar.forEach((b) => {{
      const secili = b.dataset.p === filtre;
      b.setAttribute("aria-pressed", secili ? "true" : "false");
      b.style.background = secili ? (RENK[b.dataset.p] || "#0f172a") : "#fff";
    }});
  }}

  function ara(sorgu) {{
    const q = norm(sorgu);
    if (!q) return [];
    const parcalar = q.split(" ");
    const out = [];
    for (const k of DIZIN) {{
      if (filtre && k.p !== filtre) continue;
      if (!parcalar.every((w) => k.n.includes(w))) continue;
      const oncelik = k.n === q ? 0 : k.n.startsWith(q) ? 1 : k.n.includes(q) ? 2 : 3;
      out.push({{k, oncelik}});
    }}
    out.sort((a, b) => a.oncelik - b.oncelik || b.k.pop - a.k.pop || a.k.ad.localeCompare(b.k.ad, "tr"));
    return out.slice(0, 12).map((e) => e.k);
  }}

  function listeyiGoster() {{
    if (!adaylar.length) {{ liste.style.display = "none"; return; }}
    liste.innerHTML = adaylar.map((k, idx) =>
      `<div class="vo-oneri${{idx === aktif ? " vo-aktif" : ""}}" role="option" data-idx="${{idx}}">` +
      `<span>${{kacis(k.ad)}} <span style="color:#64748b;font-size:12px;">· ${{sayi(k.pop)}} puan/yorum</span></span>` +
      `<span class="vo-rozet" style="background:${{RENK[k.p]}}">${{kacis(k.p)}}</span></div>`
    ).join("");
    liste.style.display = "block";
  }}

  function goster(p, i) {{
    const V = VERI[p];
    const o = V.oyunlar[i];
    const turler = o[4].map((t) => V.turler[t]);
    const renk = V.renk;
    secilenKutu.innerHTML =
      `<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">` +
      `<span class="vo-rozet" style="background:${{renk}}">${{kacis(p)}}</span>` +
      `<b style="font-size:15px;">${{kacis(o[0])}}</b></div>` +
      `<div class="vo-not">${{kacis(o[2])}} · Ana tür: ${{kacis(V.turler[o[3]])}} · ` +
      `Türler: ${{kacis(turler.length ? turler.join(", ") : "Belirtilmemiş")}} · ${{sayi(o[1])}} puan/yorum</div>`;
    const satirlar = o[5].map((j, s) => {{
      const r = V.oyunlar[j];
      const sim = o[6][s];
      const ortak = r[4].filter((t) => o[4].includes(t)).map((t) => V.turler[t]);
      const ortakMetin = ortak.length ? "Ortak türler: " + ortak.join(", ") : "Ortak tür yok (fiyat/vitrin yakın)";
      const genislik = Math.max(0, Math.min(1, sim)) * 100;
      const opak = s === 0 ? 1 : 0.6;
      return `<div class="vo-satir">` +
        `<div style="font-weight:700;color:#64748b;text-align:right;">${{s + 1}}</div>` +
        `<div><div class="vo-ad" data-p="${{kacis(p)}}" data-i="${{j}}" title="Bu oyunun önerilerini göster">${{kacis(r[0])}}</div>` +
        `<div class="vo-not">${{kacis(r[2])}} · ${{kacis(V.turler[r[3]])}} · ${{sayi(r[1])}} puan/yorum</div></div>` +
        `<div><div class="vo-iz"><div class="vo-cubuk" style="width:${{genislik}}%;background:${{renk}};opacity:${{opak}}"></div>` +
        `<span class="vo-deger">${{ondalik(sim)}}</span></div>` +
        `<div class="vo-not">${{kacis(ortakMetin)}}</div></div></div>`;
    }}).join("");
    sonuc.innerHTML =
      `<div style="font-size:12.5px;color:#475569;margin-bottom:2px;">${{kacis(o[0])}} sevene ${{p === "Meta Quest" ? "Meta Quest’te" : "Steam’de"}} en yakın ${{o[5].length}} oyun ` +
      `(benzerlik: 0 = farklı, 1 = ölçülen özelliklerde aynı; aynı oyunun başka sürümleri hariç). Bir öneriye tıklayınca onun önerileri açılır.</div>` + satirlar;
  }}

  function sec(k) {{
    girdi.value = k.ad;
    adaylar = []; aktif = -1; listeyiGoster();
    durum.textContent = "";
    goster(k.p, k.i);
  }}

  function guncelle() {{
    adaylar = ara(girdi.value);
    aktif = adaylar.length ? 0 : -1;
    listeyiGoster();
    if (!girdi.value.trim()) {{ durum.textContent = ""; return; }}
    if (!adaylar.length) {{
      const digerde = filtre ? DIZIN.some((k) => k.p !== filtre && norm(girdi.value) && k.n.includes(norm(girdi.value))) : false;
      durum.innerHTML = digerde
        ? `<span style="color:#b45309;">${{kacis(filtre)}} havuzunda bulunamadı; diğer mağazada var, “İkisi de”yi seçin.</span>`
        : `<span style="color:#b45309;">Bulunamadı. Yalnız en az {ONERI_MIN_POP} puan/yorumlu oyunlar aranabilir; adın bir kısmını yazmayı deneyin.</span>`;
    }} else {{
      durum.textContent = adaylar.length >= 12 ? "İlk 12 eşleşme gösteriliyor; daha fazla harf yazın." : `${{adaylar.length}} eşleşme`;
    }}
  }}

  girdi.addEventListener("input", guncelle);
  girdi.addEventListener("focus", () => {{ if (girdi.value.trim()) guncelle(); }});
  girdi.addEventListener("keydown", (e) => {{
    if (e.key === "ArrowDown" && adaylar.length) {{ aktif = (aktif + 1) % adaylar.length; listeyiGoster(); e.preventDefault(); }}
    else if (e.key === "ArrowUp" && adaylar.length) {{ aktif = (aktif - 1 + adaylar.length) % adaylar.length; listeyiGoster(); e.preventDefault(); }}
    else if (e.key === "Enter") {{ if (aktif >= 0 && adaylar[aktif]) sec(adaylar[aktif]); e.preventDefault(); }}
    else if (e.key === "Escape") {{ adaylar = []; listeyiGoster(); }}
  }});
  liste.addEventListener("mousedown", (e) => {{
    const el = e.target.closest(".vo-oneri");
    if (el) {{ e.preventDefault(); sec(adaylar[Number(el.dataset.idx)]); }}
  }});
  girdi.addEventListener("blur", () => setTimeout(() => {{ liste.style.display = "none"; }}, 120));
  sonuc.addEventListener("click", (e) => {{
    const el = e.target.closest(".vo-ad");
    if (!el) return;
    const p = el.dataset.p, i = Number(el.dataset.i);
    sec({{p, i, ad: VERI[p].oyunlar[i][0]}});
  }});
  butonlar.forEach((b) => b.addEventListener("click", () => {{
    filtre = b.dataset.p;
    butonlariBoya();
    if (girdi.value.trim()) {{ guncelle(); girdi.focus(); }}
  }}));

  butonlariBoya();
  const ilkP = {json.dumps(QUEST)};
  goster(ilkP, VERI[ilkP].ilk);
}})();
</script>
"""
