"""Meta Quest ve Steam karşılaştırması için Soru 6–9 hesapları, Plotly figürleri, tablolar ve Türkçe anlatım."""

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from vr_lib import FIYAT_KATMANLARI, bootstrap_ci
from vr_style import (
    ETIKET,
    NOTR,
    PLATFORM_RENK,
    VURGU,
    baslik,
    fmt_sayi,
    log_ticks,
    tr_tur,
)

QUEST, STEAM = "Meta Quest", "Steam"
PLATFORMLAR = (QUEST, STEAM)
STEAM_NOTU = "Steam verisi tüm mağaza değil, en görünür dilimden rastgele seçilen 2.000 VR dışı oyundur."
KALITE_ADI = {QUEST: "Yıldız puanı (1–5)", STEAM: "Olumlu yorum oranı (%)"}
YAYINCI_GRUPLARI = ("1", "2–3", "4–9", "10+")
YAYINCI_SINIRLARI = [0, 1, 3, 9, np.inf]
YAYINCI_ETIKET = {"1": "1 oyunlu", "2–3": "2–3 oyunlu", "4–9": "4–9 oyunlu", "10+": "10+ oyunlu"}
YAYINCI_RENK = {"1": NOTR, "2–3": "#64748B", "4–9": "#0E7490", "10+": VURGU}
YAYINCI_SEMBOL = {"1": "circle", "2–3": "square", "4–9": "triangle-up", "10+": "diamond"}
BUYUK = "10+"
KALITE_BANTLARI = ("Düşük kalite", "Orta kalite", "Yüksek kalite")

Q8_MIN_POP = 30
Q8_MAX_FIYAT = 60.0
Q8_YONTEMLER = (
    ("kesisim", "İki yöntemin ortak buldukları"),
    ("if", "1. yöntem (ağaç tabanlı)"),
    ("lof", "2. yöntem (komşuluk tabanlı)"),
)

Q9_MIN_POP = 30
Q9_MODELLER = (
    "Karar ağacı topluluğu (gradient boosting)",
    "Basit doğrusal model",
)
Q9_MODEL_KISA = {
    "Karar ağacı topluluğu (gradient boosting)": "Karar ağacı topluluğu",
    "Basit doğrusal model": "Basit doğrusal model",
}
Q9_OZELLIKLER = {
    QUEST: dict(
        sayisal=(
            "Installed_Size_GB",
            "mr",
            "Has_IAP",
            "Gamepad_Support",
            "Screenshot_Count",
            "Promo_Videos_Count",
            "Desc_Chars",
            "Headsets_Count",
            "yayinci_portfoy",
            "cikis_yili",
        ),
        kategorik=("ana_tur",),
    ),
    STEAM: dict(
        sayisal=(
            "screenshot_count",
            "movie_count",
            "desc_chars",
            "language_count",
            "dlc_count",
            "yayinci_portfoy",
            "cikis_yili",
        ),
        kategorik=("ana_tur",),
    ),
}
Q9_YASAK_OZELLIKLER = frozenset({
    "kalite", "populerlik", "aylik_populerlik",
    "Star_Rating", "Rating_Count", "positive_ratio", "total_reviews",
    "Base_Price_USD", "initial_price_usd", "On_Sale_Now", "discount_pct",
    "fiyat", "Price_USD", "price_usd",
})


def _veriler(mq, sv):
    return ((QUEST, mq), (STEAM, sv))


def _yer(platform):
    return "Meta Quest’te" if platform == QUEST else "Steam’de"


def _sayi(deger, basamak=2):
    """Hover ve tablolar için Türkçe binlik/ondalık ayırıcılı sayı."""
    if deger is None or (isinstance(deger, (float, np.floating)) and not np.isfinite(deger)):
        return "—"
    metin = f"{float(deger):,.{basamak}f}"
    if basamak > 0:
        metin = metin.rstrip("0").rstrip(".")
    return metin.translate(str.maketrans(",.", ".,"))


def _usd(deger):
    if deger is None or not np.isfinite(float(deger)):
        return "—"
    v = float(deger)
    isaret = "-" if v < 0 else ""
    metin = f"{abs(v):,.2f}".translate(str.maketrans(",.", ".,"))
    return f"{isaret}${metin}"


def _temiz_ad(ad):
    return " ".join(str(ad).split())


def _kucult_ilk(metin):
    if not metin:
        return metin
    ilk = "i" if metin[0] == "İ" else ("ı" if metin[0] == "I" else metin[0].lower())
    return ilk + metin[1:]


def _kalite_degeri(platform, deger):
    return float(deger) if platform == QUEST else float(deger) * 100.0


def _kalite_metni(platform, deger):
    if deger is None or not np.isfinite(float(deger)):
        return "—"
    val = _kalite_degeri(platform, deger)
    return f"{_sayi(val, 2)} yıldız" if platform == QUEST else f"%{_sayi(val, 1)}"


def _tur_tr(deger):
    if pd.isna(deger) or not str(deger).strip():
        return "Bilinmiyor"
    return tr_tur(str(deger).strip())


def _baslik_metni(mesaj, alt):
    temiz = mesaj.replace("<b>", "").replace("</b>", "")
    return (
        f"<b>{escape(temiz)}</b><br>"
        f"<span style='font-size:13px;color:#475569'>{escape(alt)}</span>"
    )


def _fig_baslik(fig, mesaj, alt):
    return baslik(fig, mesaj.replace("<b>", "").replace("</b>", ""), alt)


def _panel_basliklari():
    return [
        f"<b style='color:{PLATFORM_RENK[p]}'>{escape(p)}</b>"
        for p in PLATFORMLAR
    ]


def _tr_belirtme(sayi_metni):
    """Türkçe biçimli sayı sonuna doğru belirtme ekini döndürür."""
    metin = str(sayi_metni)
    parca = metin.split(",")[-1]
    rakamlar = [c for c in parca if c.isdigit()]
    if not rakamlar:
        return "’ini"
    son = rakamlar[-1]
    if "," not in metin and son == "0" and len(rakamlar) >= 2:
        return {
            "1": "’unu", "2": "’sini", "3": "’unu", "4": "’ını", "5": "’sini",
            "6": "’ını", "7": "’ini", "8": "’ini", "9": "’ını", "0": "’ünü",
        }.get(rakamlar[-2], "’ını")
    return {
        "0": "’ını", "1": "’ini", "2": "’sini", "3": "’ünü", "4": "’ünü",
        "5": "’ini", "6": "’sını", "7": "’sini", "8": "’ini", "9": "’unu",
    }[son]


def _ok(fig, x, y, metin, **ayar):
    taban = dict(
        x=x, y=y, text=metin, showarrow=True, arrowhead=2,
        arrowcolor="#334155", ax=38, ay=-34,
        font=dict(size=12, color="#0F172A"),
        bgcolor="rgba(255,255,255,0.94)", bordercolor="#CBD5E1",
        borderwidth=1, borderpad=4,
    )
    taban.update(ayar)
    fig.add_annotation(**taban)


def _menu(fig, butonlar, y=1.13):
    fig.update_layout(updatemenus=[dict(
        buttons=butonlar,
        direction="down",
        showactive=True,
        x=1.0, xanchor="right",
        y=y, yanchor="top",
        bgcolor="#F8FAFC", bordercolor="#CBD5E1",
        font=dict(size=12, color="#0F172A"),
    )])


def _kisa_ad(ad, sinir=24):
    metin = _temiz_ad(ad)
    return metin if len(metin) <= sinir else metin[: sinir - 1].rstrip() + "…"


def _log_eksen(alt, ust, eksen_adi=None):
    """vr_style.log_ticks temelinde; dar aralıklarda 1-2-5 adımlı gerçek sayı tikleri ekler."""
    ayar = log_ticks(alt, ust, eksen_adi)
    if len(ayar["tickvals"]) < 3:
        adaylar = [
            carpan * (10.0 ** k)
            for k in range(int(np.floor(np.log10(alt))) - 1, int(np.ceil(np.log10(ust))) + 1)
            for carpan in (1.0, 2.0, 5.0)
        ]
        tikler = [v for v in adaylar if alt <= v <= ust]
        if len(tikler) >= 3:
            ayar["tickvals"] = tikler
            ayar["ticktext"] = [fmt_sayi(v) for v in tikler]
    ayar["range"] = [float(np.log10(alt)), float(np.log10(ust))]
    return ayar


# ---------------------------------------------------------------------------
# SORU 6 · Büyük yayıncı avantajı
# ---------------------------------------------------------------------------

def _q6_etiket_sec(df_buyuk, x_min, x_max, y_min_log, y_max_log, max_etiket=9):
    """4+ oyunlu yayıncılar arasından üst üste binmeyen en belirgin isimleri seçer."""
    if df_buyuk.empty:
        return set()
    x_span = max(x_max - x_min, 1e-6)
    y_span = max(y_max_log - y_min_log, 1e-6)
    sirali = df_buyuk.assign(
        _skor=np.log1p(df_buyuk["n_oyun"]) * 1.35 + np.log10(df_buyuk["med_pop"].clip(lower=0.1))
    ).sort_values(["_skor", "n_oyun", "med_pop"], ascending=[False, False, False])

    secilen = set()
    konumlar = []
    for _, row in sirali.iterrows():
        if len(secilen) >= max_etiket:
            break
        xn = (float(row["x_kal"]) - x_min) / x_span
        yn = (np.log10(max(float(row["med_pop"]), 1e-3)) - y_min_log) / y_span
        if all(abs(xn - px) >= 0.13 or abs(yn - py) >= 0.085 for px, py in konumlar):
            secilen.add(row["yayinci"])
            konumlar.append((xn, yn))
    return secilen


def _q6_orneklem_sec(df_grup, sinir):
    """Kalabalık gruplarda animasyonu akıcı tutmak için deterministik temsilci seçimi."""
    if len(df_grup) <= sinir:
        return df_grup
    sirali = df_grup.sort_values(["med_pop", "x_kal", "yayinci"], ascending=[False, False, True])
    ust_n = min(24, sinir // 4)
    alt_n = min(12, sinir // 8)
    orta = sirali.iloc[ust_n : len(sirali) - alt_n]
    kalan = sinir - ust_n - alt_n
    if len(orta) > kalan > 0:
        indeks = np.linspace(0, len(orta) - 1, kalan, dtype=int)
        orta = orta.iloc[indeks]
    return pd.concat([sirali.iloc[:ust_n], orta, sirali.iloc[len(sirali) - alt_n :]], ignore_index=True)


def _q6_animasyon_hesapla(mq, sv, esikler):
    """Her yıl (o yıla kadar kümülatif) için yayıncı baloncukları ve grup medyan eğrileri."""
    platform_verileri = {}
    ortak_yil_kumesi = None
    for platform, veri in _veriler(mq, sv):
        s = veri.loc[
            veri["yayinci"].notna()
            & veri["kalite"].notna()
            & veri["aylik_populerlik"].notna()
            & veri["aylik_populerlik"].gt(0)
            & veri["cikis_yili"].notna()
        ].copy()
        s["_yil"] = s["cikis_yili"].astype(int)
        platform_verileri[platform] = s
        yillar_p = set(s["_yil"].unique())
        ortak_yil_kumesi = yillar_p if ortak_yil_kumesi is None else (ortak_yil_kumesi & yillar_p)

    yillar = [int(y) for y in sorted(ortak_yil_kumesi)] if ortak_yil_kumesi else []
    x_aralik = {QUEST: (1.5, 5.15), STEAM: (25.0, 103.0)}

    tum_pop = []
    for platform, s in platform_verileri.items():
        if len(s):
            tum_pop.extend(s["aylik_populerlik"].quantile([0.02, 0.995]).tolist())
    y_alt = max(min(tum_pop) * 0.55 if tum_pop else 0.08, 0.05)
    y_ust = max(tum_pop) * 1.85 if tum_pop else 5000.0
    y_min_log, y_max_log = float(np.log10(y_alt)), float(np.log10(y_ust))

    kareler = {p: {} for p in PLATFORMLAR}
    max_oyun = 5

    for platform, s in platform_verileri.items():
        q33, q67 = esikler[platform]
        x_min, x_max = x_aralik[platform]
        band_merkez = [
            (x_min + _kalite_degeri(platform, q33)) / 2.0,
            (_kalite_degeri(platform, q33) + _kalite_degeri(platform, q67)) / 2.0,
            (_kalite_degeri(platform, q67) + x_max) / 2.0,
        ]
        s_sirali = s.sort_values("aylik_populerlik", ascending=False)
        for yil in yillar:
            sub = s_sirali.loc[s_sirali["_yil"].le(yil)]
            if sub.empty:
                kareler[platform][yil] = dict(gruplar={g: [] for g in YAYINCI_GRUPLARI}, medyan={})
                continue
            ozet = (
                sub.groupby("yayinci", sort=False)
                .agg(
                    n_oyun=("baslik", "size"),
                    med_kal=("kalite", "median"),
                    med_pop=("aylik_populerlik", "median"),
                    en_pop_oyun=("baslik", "first"),
                )
                .reset_index()
            )
            ozet["x_kal"] = ozet["med_kal"].map(lambda v: _kalite_degeri(platform, v))
            ozet["grup"] = pd.cut(
                ozet["n_oyun"], YAYINCI_SINIRLARI, labels=list(YAYINCI_GRUPLARI)
            ).astype(str)
            if len(ozet):
                max_oyun = max(max_oyun, int(ozet["n_oyun"].max()))

            etiketliler = _q6_etiket_sec(
                ozet.loc[ozet["grup"].isin(["4–9", BUYUK])], x_min, x_max, y_min_log, y_max_log, max_etiket=9
            )

            gruplar = {}
            for grup, sinir in (("1", 120), ("2–3", 180), ("4–9", 9999), (BUYUK, 9999)):
                df_g = _q6_orneklem_sec(ozet.loc[ozet["grup"].eq(grup)], sinir)
                kayitlar = []
                for _, row in df_g.iterrows():
                    ad = _temiz_ad(row["yayinci"])
                    kayitlar.append(dict(
                        yayinci=ad,
                        x=float(np.clip(row["x_kal"], x_min + 0.02, x_max - 0.02)),
                        y=float(np.clip(row["med_pop"], y_alt * 1.05, y_ust * 0.95)),
                        n_oyun=int(row["n_oyun"]),
                        kalite_str=_kalite_metni(platform, row["med_kal"]),
                        pop_str=_sayi(row["med_pop"], 2),
                        en_pop_oyun=_kisa_ad(row["en_pop_oyun"], 28),
                        etiket=escape(_kisa_ad(ad, 18)) if row["yayinci"] in etiketliler else "",
                    ))
                gruplar[grup] = kayitlar

            # O yıla kadar oyun bazlı kalite bandı × yayıncı grubu medyanları (tüm yayıncı grupları)
            sub_band = sub.assign(
                _grup=sub["yayinci"].map(ozet.set_index("yayinci")["grup"]),
                _band=pd.cut(sub["kalite"], bins=[-np.inf, q33, q67, np.inf], labels=list(KALITE_BANTLARI)),
            )
            medyan = {}
            for grup in YAYINCI_GRUPLARI:
                xs, ys, metinler = [], [], []
                for band, bx in zip(KALITE_BANTLARI, band_merkez):
                    alt_v = sub_band.loc[sub_band["_band"].eq(band) & sub_band["_grup"].eq(grup)]
                    if len(alt_v) >= 3:
                        m = float(np.median(alt_v["aylik_populerlik"]))
                        xs.append(bx)
                        ys.append(float(np.clip(m, y_alt * 1.05, y_ust * 0.95)))
                        metinler.append([
                            platform, str(yil), YAYINCI_ETIKET[grup], band,
                            _sayi(m, 2), fmt_sayi(len(alt_v), 0), fmt_sayi(alt_v["yayinci"].nunique(), 0),
                        ])
                medyan[grup] = dict(x=xs, y=ys, custom=metinler)

            kareler[platform][yil] = dict(gruplar=gruplar, medyan=medyan)

    return dict(
        yillar=yillar,
        kareler=kareler,
        x_aralik=x_aralik,
        y_aralik=(y_alt, y_ust),
        max_oyun=max_oyun,
    )


def q6_compute(mq, sv):
    """Kalite bandı × yayıncı büyüklüğü için medyan aylık popülerlik, CI ve yıllık animasyon verisi."""
    satirlar = {}
    band_aralik = {}
    esikler = {}
    oran_yuksek = {}
    oran_orta = {}
    oran_dusuk = {}

    for platform, veri in _veriler(mq, sv):
        s = veri.loc[
            veri["yayinci"].notna()
            & veri["yayinci_grup"].notna()
            & veri["kalite"].notna()
            & veri["aylik_populerlik"].notna()
            & veri["aylik_populerlik"].gt(0)
        ].copy()
        q33, q67 = [float(x) for x in s["kalite"].quantile([1 / 3, 2 / 3])]
        esikler[platform] = (q33, q67)
        s["_band"] = pd.cut(
            s["kalite"],
            bins=[-np.inf, q33, q67, np.inf],
            labels=list(KALITE_BANTLARI),
        )
        if platform == QUEST:
            band_aralik[platform] = {
                KALITE_BANTLARI[0]: f"≤ {_sayi(q33, 1)} yıldız",
                KALITE_BANTLARI[1]: f"{_sayi(q33, 1)}–{_sayi(q67, 1)} yıldız",
                KALITE_BANTLARI[2]: f"> {_sayi(q67, 1)} yıldız",
            }
        else:
            band_aralik[platform] = {
                KALITE_BANTLARI[0]: f"≤ %{_sayi(q33 * 100, 1)}",
                KALITE_BANTLARI[1]: f"%{_sayi(q33 * 100, 1)}–%{_sayi(q67 * 100, 1)}",
                KALITE_BANTLARI[2]: f"> %{_sayi(q67 * 100, 1)}",
            }

        kayitlar = []
        med_harita = {}
        for band in KALITE_BANTLARI:
            for grup in YAYINCI_GRUPLARI:
                alt_veri = s.loc[s["_band"].eq(band) & s["yayinci_grup"].eq(grup)]
                med = float(np.median(alt_veri["aylik_populerlik"])) if len(alt_veri) else np.nan
                ci_alt, ci_ust = bootstrap_ci(
                    alt_veri["aylik_populerlik"], np.median, n=1000, grup=alt_veri["yayinci"],
                )
                med_harita[(band, grup)] = med
                kayitlar.append(dict(
                    platform=platform,
                    band=band,
                    band_aralik=band_aralik[platform][band],
                    grup=grup,
                    grup_etiket=YAYINCI_ETIKET[grup],
                    medyan=med,
                    ci_alt=ci_alt,
                    ci_ust=ci_ust,
                    n_oyun=int(len(alt_veri)),
                    n_yayinci=int(alt_veri["yayinci"].nunique()),
                ))
        satirlar[platform] = kayitlar
        oran_yuksek[platform] = float(
            med_harita[("Yüksek kalite", BUYUK)] / med_harita[("Yüksek kalite", "1")]
        )
        oran_orta[platform] = float(
            med_harita[("Orta kalite", BUYUK)] / med_harita[("Orta kalite", "1")]
        )
        oran_dusuk[platform] = float(
            med_harita[("Düşük kalite", BUYUK)] / med_harita[("Düşük kalite", "1")]
        )

    anim = _q6_animasyon_hesapla(mq, sv, esikler)

    return dict(
        satirlar=satirlar,
        band_aralik=band_aralik,
        esikler=esikler,
        oran_yuksek=oran_yuksek,
        oran_orta=oran_orta,
        oran_dusuk=oran_dusuk,
        anim=anim,
        steam_orneklem_adedi=len(sv) + sv.attrs.get("tarihsiz_satir", 0),
    )


def _q6_yuksek_sonuc(r, platform, kisa=False):
    gruplar = {s["grup"]: s for s in r["satirlar"][platform] if s["band"] == "Yüksek kalite"}
    tek, buyuk = gruplar["1"], gruplar[BUYUK]
    if buyuk["ci_alt"] > tek["ci_ust"]:
        if kisa:
            return f"büyük yayıncılar {fmt_sayi(r['oran_yuksek'][platform], 1)} kat önde"
        return f"büyük yayıncıların tipik oyunu <b>{fmt_sayi(r['oran_yuksek'][platform], 1)} kat</b> daha çok ilgi görüyor"
    if tek["ci_alt"] > buyuk["ci_ust"]:
        if kisa:
            return f"tek oyunlu yayıncılar {fmt_sayi(1 / r['oran_yuksek'][platform], 1)} kat önde"
        return f"tek oyunlu yayıncıların tipik oyunu <b>{fmt_sayi(1 / r['oran_yuksek'][platform], 1)} kat</b> daha çok ilgi görüyor"
    return "fark belirsiz"


def q6_text(r):
    bulgular = [f"{_yer(p)} {_q6_yuksek_sonuc(r, p)}" for p in PLATFORMLAR]
    mesaj = (
        f"Yüksek puanlı oyunlarda 10 ve üzeri oyun yayımlayanlarla tek oyunlu yayıncıları karşılaştırınca "
        f"{' ve '.join(bulgular)}. "
        "<b>Yani:</b> Benzer oyunların gördüğü ilgiyi kıyaslarken yayıncıların oyun sayısına ve grafikteki aralıkların örtüşüp örtüşmediğine bakın."
    )
    okuma = (
        "İlk grafikte Oynat düğmesi ve yıl kaydırıcısıyla yayıncıların yıllara göre büyümesini ve öne çıkan yayıncı isimlerini izleyebilirsiniz; "
        "balon boyutu o yıla kadar çıkan oyun sayısını, çizgiler ise dört yayıncı grubunun (1, 2–3, 4–9 ve 10+ oyunlu) kalite grubuna göre medyanlarını gösterir; lejanttan istediğiniz çizgiyi açıp kapatabilirsiniz. "
        "İkinci grafikte noktalar tipik oyunun aylık ilgisini, çizgiler %95 güven aralığını gösterir."
    )
    dikkat = (
        "Geçmiş yıllar da oyunların 2026’daki puan ve yorum sayılarıyla hesaplanır; o yılki ilgi ölçülmemiştir. "
        f"Steam’de yayıncı büyüklüğü, yayıncının {fmt_sayi(r['steam_orneklem_adedi'], 0)} oyunluk örneklemdeki oyun sayısıdır."
    )
    return mesaj, okuma, dikkat


def _q6_animasyon_kare(r, yil):
    """Tek bir yıl karesi için iki platformun yayıncı baloncukları ve grup medyan eğrilerini döndürür."""
    anim = r["anim"]
    izler = []
    for platform in PLATFORMLAR:
        kare = anim["kareler"][platform][yil]
        for grup in YAYINCI_GRUPLARI:
            kayitlar = kare["gruplar"][grup]
            if grup == "1":
                boyutlar = [6.5] * len(kayitlar)
            elif grup == "2–3":
                boyutlar = [8.0 + k["n_oyun"] * 2.2 for k in kayitlar]
            else:
                boyutlar = [13.0 + np.sqrt(k["n_oyun"]) * 5.2 for k in kayitlar]
            custom = [
                [
                    escape(k["yayinci"]),
                    platform,
                    str(yil),
                    YAYINCI_ETIKET[grup],
                    fmt_sayi(k["n_oyun"], 0),
                    k["kalite_str"],
                    k["pop_str"],
                    escape(k["en_pop_oyun"]),
                ]
                for k in kayitlar
            ]
            iz_kwargs = dict(
                x=[k["x"] for k in kayitlar],
                y=[k["y"] for k in kayitlar],
                ids=[f"{platform}:{grup}:{k['yayinci']}" for k in kayitlar],
                marker=dict(size=boyutlar),
                customdata=custom,
            )
            if grup in ("4–9", BUYUK):
                iz_kwargs["text"] = [k["etiket"] for k in kayitlar]
            izler.append(go.Scatter(**iz_kwargs))

        for grup in YAYINCI_GRUPLARI:
            m = kare["medyan"][grup]
            izler.append(go.Scatter(
                x=m["x"],
                y=m["y"],
                customdata=m["custom"],
            ))
    return izler


def _q6_platform_duzen(r, platform):
    """Seçili platform için X ekseni, kalite bandı dikey çizgileri ve üst bant etiketleri."""
    x_min, x_max = r["anim"]["x_aralik"][platform]
    q33, q67 = r["esikler"][platform]
    x1, x2 = _kalite_degeri(platform, q33), _kalite_degeri(platform, q67)
    xaxis = dict(
        title=dict(text=f"Yayıncının medyan kalitesi · {KALITE_ADI[platform]}"),
        range=[x_min, x_max],
        ticksuffix="%" if platform == STEAM else "",
    )
    shapes = [
        dict(
            type="line", xref="x", yref="paper", x0=x_deger, x1=x_deger, y0=0, y1=1,
            line=dict(color="#CBD5E1", width=1.2, dash="dot"),
        )
        for x_deger in (x1, x2)
    ]
    merkezler = [(x_min + x1) / 2.0, (x1 + x2) / 2.0, (x2 + x_max) / 2.0]
    annotations = [
        dict(
            x=bx, y=1.01, xref="x", yref="paper", yanchor="bottom", xanchor="center",
            text=f"<span style='color:#64748B;font-size:11px'><b>{band}</b> ({r['band_aralik'][platform][band]})</span>",
            showarrow=False,
        )
        for band, bx in zip(KALITE_BANTLARI, merkezler)
    ]
    return dict(xaxis=xaxis, shapes=shapes, annotations=annotations)


def _q6_animasyon(r, kisa_baslik):
    """Yıl yıl hareketli yayıncı baloncuk grafiği (Meta Quest / Steam geçişli, yayıncı isimli)."""
    anim = r["anim"]
    yillar = anim["yillar"]
    son_yil = yillar[-1]
    izler = _q6_animasyon_kare(r, son_yil)

    hover_yayinci = (
        "<b>%{customdata[0]}</b> · %{customdata[1]}<br>"
        "%{customdata[2]} yılına kadar: <b>%{customdata[4]} oyun</b> (%{customdata[3]})<br>"
        "Medyan kalite: %{customdata[5]}<br>"
        "Tipik oyun aylık ilgisi: %{customdata[6]}<br>"
        "Öne çıkan oyun: %{customdata[7]}"
        "<extra></extra>"
    )
    hover_medyan = (
        "<b>%{customdata[0]} · %{customdata[2]} medyanı (%{customdata[1]})</b><br>"
        "Kalite grubu: %{customdata[3]}<br>"
        "Tipik oyun aylık ilgisi: %{customdata[4]}<br>"
        "Kapsam: %{customdata[5]} oyun · %{customdata[6]} yayıncı"
        "<extra></extra>"
    )

    iz_sayisi = len(YAYINCI_GRUPLARI) * 2
    gorunum = {
        "1": dict(opacity=0.32, line=dict(width=0), ad="1 oyunlu", mode="markers"),
        "2–3": dict(opacity=0.55, line=dict(width=0.9, color="white"), ad="2–3 oyunlu", mode="markers"),
        "4–9": dict(opacity=0.75, line=dict(width=1.2, color="white"), ad="4–9 oyunlu", mode="markers+text"),
        BUYUK: dict(opacity=0.88, line=dict(width=1.4, color="white"), ad="10+ oyunlu (büyük yayıncı)",
                    mode="markers+text"),
    }
    medyan_gorunum = {
        "1": dict(ad="1 oyunlu grup medyanı", dash="dash", width=2.2, symbol="circle", size=8, lg="med1"),
        "2–3": dict(ad="2–3 oyunlu grup medyanı", dash="dot", width=2.4, symbol="square", size=8, lg="med23"),
        "4–9": dict(ad="4–9 oyunlu grup medyanı", dash="dashdot", width=2.6, symbol="triangle-up", size=9, lg="med49"),
        BUYUK: dict(ad="10+ oyunlu grup medyanı", dash="solid", width=3.0, symbol="diamond", size=11, lg="med10"),
    }
    for p_idx, platform in enumerate(PLATFORMLAR):
        taban = p_idx * iz_sayisi
        gorunur = platform == QUEST
        for g_idx, grup in enumerate(YAYINCI_GRUPLARI):
            g = gorunum[grup]
            izler[taban + g_idx].update(
                name=g["ad"], mode=g["mode"], visible=gorunur, legendgroup=grup,
                textposition="top center",
                textfont=dict(size=10.5, color="#065F46" if grup == BUYUK else "#155E75"),
                marker=dict(color=YAYINCI_RENK[grup], opacity=g["opacity"], symbol="circle", line=g["line"]),
                hovertemplate=hover_yayinci,
            )
        # Son dört iz: tüm yayıncı gruplarının kalite bandı medyan eğrileri
        for m_idx, grup in enumerate(YAYINCI_GRUPLARI):
            mg = medyan_gorunum[grup]
            renk = "#64748B" if grup == "1" else ("#047857" if grup == BUYUK else YAYINCI_RENK[grup])
            izler[taban + len(YAYINCI_GRUPLARI) + m_idx].update(
                name=mg["ad"], mode="lines+markers", visible=gorunur, legendgroup=mg["lg"],
                line=dict(color=renk, width=mg["width"], dash=mg["dash"]),
                marker=dict(size=mg["size"], color=renk, symbol=mg["symbol"], line=dict(width=1.4, color="white")),
                hovertemplate=hover_medyan,
            )

    fig = go.Figure(izler)
    hareket = dict(mode="immediate", frame=dict(duration=750, redraw=True), transition=dict(duration=550))
    bekle = dict(mode="immediate", frame=dict(duration=0, redraw=False), transition=dict(duration=0))
    fig.frames = [
        go.Frame(name=str(yil), data=_q6_animasyon_kare(r, yil), traces=list(range(len(izler))))
        for yil in yillar
    ]

    duzenler = {p: _q6_platform_duzen(r, p) for p in PLATFORMLAR}
    y_alt, y_ust = anim["y_aralik"]
    fig.update_yaxes(**_log_eksen(y_alt, y_ust, ETIKET["aylik_populerlik"]))
    fig.update_layout(**duzenler[QUEST])

    platform_butonlari = [
        dict(
            label=p,
            method="update",
            args=[
                dict(visible=[i // iz_sayisi == idx for i in range(len(izler))]),
                duzenler[p],
            ],
        )
        for idx, p in enumerate(PLATFORMLAR)
    ]

    fig.update_layout(
        height=670,
        margin=dict(l=72, r=32, t=175, b=155),
        legend=dict(
            title=dict(text="Göster / gizle (tıkla): ", font=dict(size=11, color="#475569")),
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="left",
            x=0.0,
            bgcolor="#F8FAFC",
            bordercolor="#E2E8F0",
            borderwidth=1,
            font=dict(size=11.5),
            itemclick="toggle",
            itemdoubleclick="toggleothers",
            groupclick="togglegroup",
        ),
        updatemenus=[
            dict(
                type="buttons", direction="right", showactive=False,
                x=0.0, y=-0.22, xanchor="left", yanchor="top",
                buttons=[
                    dict(label="▶ Oynat", method="animate", args=[None, dict(hareket, fromcurrent=False)]),
                    dict(label="⏸ Durdur", method="animate", args=[[None], bekle]),
                ],
            ),
            dict(
                type="buttons", direction="right", showactive=True, active=0,
                x=1.0, xanchor="right", y=1.17, yanchor="bottom",
                bgcolor="#F8FAFC", bordercolor="#CBD5E1",
                font=dict(size=12, color="#0F172A"),
                buttons=platform_butonlari,
            ),
        ],
        sliders=[dict(
            active=len(yillar) - 1,
            currentvalue=dict(prefix="Yıl (kümülatif): ", font=dict(size=13, color="#0F172A")),
            x=0.0, len=1.0, y=-0.10, yanchor="top", pad=dict(t=12),
            transition=dict(duration=550),
            steps=[dict(label=str(yil), method="animate", args=[[str(yil)], hareket]) for yil in yillar],
        )],
    )
    _fig_baslik(
        fig,
        kisa_baslik,
        f"Yıllara göre yayıncıların kalite ve aylık ilgi haritası ({yillar[0]}–{son_yil} kümülatif; balon boyutu = oyun sayısı)",
    )
    # Sekiz öğeli lejant iki satıra kayabildiği için başlık en üste sabitlenir, üst boşluk büyütülür
    fig.update_layout(
        title=dict(y=1, yref="container", yanchor="top", pad=dict(t=14)),
        height=730,
        margin=dict(t=235),
    )
    fig.update_layout(updatemenus=[
        fig.layout.updatemenus[0],
        dict(fig.layout.updatemenus[1].to_plotly_json(), y=1.24),
    ])
    return fig


def _q6_statik_ozet(r, kisa_baslik):
    """Gruplu nokta-aralık grafiği: kalite bandı × yayıncı büyüklüğü (MQ ve SV yan yana, %95 CI)."""
    fig = make_subplots(
        rows=1, cols=2, subplot_titles=_panel_basliklari(), horizontal_spacing=0.10,
    )
    kayma = {"1": -0.27, "2–3": -0.09, "4–9": 0.09, BUYUK: 0.27}

    tum_degerler = [
        v
        for p in PLATFORMLAR
        for row in r["satirlar"][p]
        for v in (row["ci_alt"], row["ci_ust"], row["medyan"])
        if np.isfinite(v) and v > 0
    ]
    y_alt = max(min(tum_degerler) * 0.65, 0.05)
    y_ust = max(tum_degerler) * 1.45

    for col_i, platform in enumerate(PLATFORMLAR, 1):
        tablo = pd.DataFrame(r["satirlar"][platform])
        for grup in YAYINCI_GRUPLARI:
            sub = tablo.loc[tablo["grup"].eq(grup)].reset_index(drop=True)
            x_konum = [KALITE_BANTLARI.index(b) + kayma[grup] for b in sub["band"]]
            y_med = sub["medyan"].to_numpy(dtype=float)
            ci_alt = np.clip(sub["ci_alt"].to_numpy(dtype=float), 1e-3, y_med)
            ci_ust = np.maximum(sub["ci_ust"].to_numpy(dtype=float), y_med)
            custom = [
                [
                    platform,
                    row["band"],
                    row["band_aralik"],
                    row["grup_etiket"],
                    _sayi(row["medyan"], 2),
                    _sayi(row["ci_alt"], 2),
                    _sayi(row["ci_ust"], 2),
                    fmt_sayi(row["n_oyun"], 0),
                    fmt_sayi(row["n_yayinci"], 0),
                ]
                for _, row in sub.iterrows()
            ]
            fig.add_trace(
                go.Scatter(
                    x=x_konum,
                    y=y_med,
                    mode="markers",
                    name=YAYINCI_ETIKET[grup],
                    legendgroup=grup,
                    showlegend=(col_i == 1),
                    marker=dict(
                        size=11 if grup == BUYUK else 9,
                        color=YAYINCI_RENK[grup],
                        symbol=YAYINCI_SEMBOL[grup],
                        line=dict(width=1.4, color="white"),
                    ),
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=(ci_ust - y_med).tolist(),
                        arrayminus=(y_med - ci_alt).tolist(),
                        color=YAYINCI_RENK[grup],
                        thickness=2,
                        width=5,
                    ),
                    customdata=custom,
                    hovertemplate=(
                        "<b>%{customdata[0]} · %{customdata[3]}</b><br>"
                        "Kalite grubu: %{customdata[1]} (%{customdata[2]})<br>"
                        "Tipik oyun aylık ilgisi: %{customdata[4]}<br>"
                        "%95 güven aralığı: [%{customdata[5]}, %{customdata[6]}]<br>"
                        "Kapsam: %{customdata[7]} oyun · %{customdata[8]} yayıncı"
                        "<extra></extra>"
                    ),
                ),
                row=1, col=col_i,
            )

        tik_metin = [
            f"{b}<br><span style='font-size:11px;color:#64748B'>({r['band_aralik'][platform][b]})</span>"
            for b in KALITE_BANTLARI
        ]
        fig.update_xaxes(
            tickmode="array",
            tickvals=[0, 1, 2],
            ticktext=tik_metin,
            range=[-0.55, 2.55],
            title_text="Kalite grubu (platform içi üçte birlikler)",
            row=1, col=col_i,
        )
        eksen_adi = ETIKET["aylik_populerlik"] if col_i == 1 else None
        fig.update_yaxes(**_log_eksen(y_alt, y_ust, eksen_adi), row=1, col=col_i)

        yuksek_5 = tablo.loc[tablo["band"].eq("Yüksek kalite") & tablo["grup"].eq(BUYUK)].iloc[0]
        if np.isfinite(yuksek_5["medyan"]):
            _ok(
                fig,
                x=2 + kayma[BUYUK],
                y=np.log10(yuksek_5["medyan"]),
                metin=_q6_yuksek_sonuc(r, platform),
                xref=f"x{'' if col_i == 1 else col_i}",
                yref=f"y{'' if col_i == 1 else col_i}",
                ax=-75,
                ay=-38 if col_i == 1 else -44,
            )

    _fig_baslik(
        fig,
        kisa_baslik,
        "Kalite grubu ve yayıncı büyüklüğüne göre tipik oyunun aylık ilgisi (%95 güven aralığı ile)",
    )
    grup_filtre_butonlari = [
        dict(label="Tüm yayıncı grupları", method="restyle", args=[{"visible": [True, True, True, True] * 2}]),
        dict(label="10+ oyunluyu gizle", method="restyle", args=[{"visible": [True, True, True, "legendonly"] * 2}]),
        dict(label="1 oyunluyu gizle", method="restyle", args=[{"visible": ["legendonly", True, True, True] * 2}]),
        dict(label="Sadece 4–9 ve 10+ oyunlu", method="restyle", args=[{"visible": ["legendonly", "legendonly", True, True] * 2}]),
    ]
    fig.update_layout(
        height=560,
        margin=dict(l=72, r=32, t=168, b=82),
        legend=dict(
            title=dict(text="Göster / gizle (tıkla): ", font=dict(size=11, color="#475569")),
            orientation="h",
            yanchor="bottom",
            y=1.07,
            xanchor="left",
            x=0.0,
            bgcolor="#F8FAFC",
            bordercolor="#E2E8F0",
            borderwidth=1,
            font=dict(size=11.5),
            itemclick="toggle",
            itemdoubleclick="toggleothers",
            groupclick="togglegroup",
        ),
        updatemenus=[dict(
            type="dropdown",
            direction="down",
            showactive=True,
            active=0,
            x=1.0,
            xanchor="right",
            y=1.15,
            yanchor="bottom",
            bgcolor="#F8FAFC",
            bordercolor="#CBD5E1",
            font=dict(size=11.5, color="#0F172A"),
            buttons=grup_filtre_butonlari,
        )],
    )
    return fig


def q6_figures(mq, sv, r):
    """Soru 6 için yıl yıl animasyonlu yayıncı haritası ve %95 güven aralıklı özet grafik."""
    kisa_baslik = "Yüksek puanlı oyunlarda " + ", ".join(
        f"{_yer(p)} {_q6_yuksek_sonuc(r, p, kisa=True)}" for p in PLATFORMLAR
    )
    return [_q6_animasyon(r, kisa_baslik), _q6_statik_ozet(r, kisa_baslik)]


# ---------------------------------------------------------------------------
# SORU 7 · Mağaza vitrini işe yarıyor mu?
# ---------------------------------------------------------------------------

def _katman_gruplari(yil, katman_kod):
    anahtar = yil * 10 + katman_kod
    sira = np.argsort(anahtar, kind="stable")
    bolme = np.flatnonzero(np.diff(anahtar[sira])) + 1
    return np.split(sira, bolme)


def _katmanli_oran(y, bayrak, katmanlar, detay=False):
    loglar, agirliklar, kullanilan = [], [], []
    for idx in katmanlar:
        b = bayrak[idx]
        var = y[idx][b]
        yok = y[idx][~b]
        if len(var) >= 5 and len(yok) >= 5:
            m_var = float(np.median(var))
            m_yok = float(np.median(yok))
            if m_var > 0 and m_yok > 0:
                loglar.append(np.log(m_var / m_yok))
                agirliklar.append(len(var) * len(yok) / (len(var) + len(yok)))
                kullanilan.append(idx)
    tahmin = float(np.exp(np.average(loglar, weights=agirliklar))) if agirliklar else np.nan
    return (tahmin, kullanilan) if detay else tahmin


def _ham_oran(y, bayrak):
    if not bayrak.any() or not (~bayrak).any():
        return np.nan
    m_yok = float(np.median(y[~bayrak]))
    m_var = float(np.median(y[bayrak]))
    return float(m_var / m_yok) if m_yok > 0 and m_var > 0 else np.nan


def _vitrin_etkisi(veri, bayrak_serisi, n_boot=1000):
    gecerli = (
        veri["fiyat_katmani"].notna()
        & veri["cikis_yili"].notna()
        & veri["aylik_populerlik"].notna()
        & bayrak_serisi.notna()
    )
    s = veri.loc[gecerli].copy()
    bayrak = bayrak_serisi.loc[s.index].astype(bool).to_numpy()
    y = s["aylik_populerlik"].to_numpy(dtype=float)
    yil = s["cikis_yili"].to_numpy(dtype=int)
    katman_map = {k: i for i, k in enumerate(FIYAT_KATMANLARI)}
    katman_kod = s["fiyat_katmani"].astype(str).map(katman_map).to_numpy(dtype=int)

    ham = _ham_oran(y, bayrak)
    oran, kullanilan = _katmanli_oran(y, bayrak, _katman_gruplari(yil, katman_kod), detay=True)
    if kullanilan:
        kapsam_idx = np.concatenate(kullanilan)
        kapsanan_var = int(bayrak[kapsam_idx].sum())
        kapsanan_yok = int((~bayrak[kapsam_idx]).sum())
    else:
        kapsanan_var, kapsanan_yok = 0, 0

    yayincilar = s["yayinci"].astype("object").fillna(
        pd.Series([f"__tekil_{i}" for i in range(len(s))], index=s.index)
    )
    gruplar = list(pd.Series(yayincilar.to_numpy()).groupby(yayincilar.to_numpy(), sort=False).indices.values())
    rng = np.random.default_rng(42)
    boot = []
    n_grup = len(gruplar)
    for _ in range(n_boot if kullanilan else 0):
        secilen_gruplar = rng.integers(0, n_grup, size=n_grup)
        idx = np.concatenate([gruplar[g] for g in secilen_gruplar])
        val = _katmanli_oran(y[idx], bayrak[idx], _katman_gruplari(yil[idx], katman_kod[idx]))
        if np.isfinite(val):
            boot.append(val)
    if boot:
        ci_alt, ci_ust = [float(v) for v in np.percentile(boot, [2.5, 97.5])]
    else:
        ci_alt, ci_ust = np.nan, np.nan

    return dict(
        oran=oran,
        ci_alt=ci_alt,
        ci_ust=ci_ust,
        ham_oran=ham,
        n_var=int(bayrak.sum()),
        n_yok=int((~bayrak).sum()),
        kapsanan_var=kapsanan_var,
        kapsanan_yok=kapsanan_yok,
        katman_sayisi=int(len(kullanilan)),
    )


def _bayrak(seri, kosul):
    return pd.Series(kosul, index=seri.index, dtype="boolean").where(seri.notna())


def q7_compute(mq, sv):
    """Yaş ve fiyat katmanına göre düzeltilmiş mağaza vitrini popülerlik oranlarını hesaplar."""
    mq_desc_med = float(mq["Desc_Chars"].median())
    mq_ss_med = float(mq["Screenshot_Count"].median())
    sv_ss_med = float(sv["screenshot_count"].median())
    sv_mv_med = float(sv["movie_count"].median())
    sv_dc_med = float(sv["desc_chars"].median())

    sinyaller = {
        QUEST: (
            ("Tanıtım videosu var", _bayrak(mq["Promo_Videos_Count"], mq["Promo_Videos_Count"].gt(0))),
            (f"Ekran görüntüsü sayısı en az {fmt_sayi(mq_ss_med, 0)}", _bayrak(mq["Screenshot_Count"], mq["Screenshot_Count"].ge(mq_ss_med))),
            (f"Uzun açıklama (> {fmt_sayi(mq_desc_med, 0)} karakter)", _bayrak(mq["Desc_Chars"], mq["Desc_Chars"].gt(mq_desc_med))),
            ("Resmî web sitesi var", _bayrak(mq["Has_Website"], mq["Has_Website"].eq(True))),
            ("Ücretsiz deneme var", _bayrak(mq["Has_Free_Trial"], mq["Has_Free_Trial"].eq(True))),
            ("Karma gerçeklik (MR)", _bayrak(mq["mr"], mq["mr"].eq(1))),
        ),
        STEAM: (
            (f"Çok ekran görüntüsü (> {fmt_sayi(sv_ss_med, 0)})", _bayrak(sv["screenshot_count"], sv["screenshot_count"].gt(sv_ss_med))),
            (f"Birden fazla video (> {fmt_sayi(sv_mv_med, 0)})", _bayrak(sv["movie_count"], sv["movie_count"].gt(sv_mv_med))),
            (f"Uzun açıklama (> {fmt_sayi(sv_dc_med, 0)} karakter)", _bayrak(sv["desc_chars"], sv["desc_chars"].gt(sv_dc_med))),
            ("Birden çok dil desteği", _bayrak(sv["language_count"], sv["language_count"].gt(1))),
            ("Resmî web sitesi var", _bayrak(sv["has_website"], sv["has_website"].eq(True))),
        ),
    }

    sonuclar = {}
    en_guclu = {}
    for platform, veri in _veriler(mq, sv):
        satirlar = []
        for etiket, bayrak_serisi in sinyaller[platform]:
            etki = _vitrin_etkisi(veri, bayrak_serisi, n_boot=1000)
            satirlar.append(dict(platform=platform, sinyal=etiket, **etki))
        satirlar.sort(key=lambda d: (np.nan_to_num(d["oran"], nan=-1.0)))
        sonuclar[platform] = satirlar
        en_guclu[platform] = next((d for d in reversed(satirlar) if np.isfinite(d["oran"])), None)

    return dict(
        sonuclar=sonuclar,
        en_guclu=en_guclu,
        esikler=dict(
            mq_desc=mq_desc_med,
            mq_ss=mq_ss_med,
            sv_ss=sv_ss_med,
            sv_mv=sv_mv_med,
            sv_dc=sv_dc_med,
        ),
    )


def _q7_sonuc_basligi(platform, en):
    if en is None:
        return f"{platform} için vitrin farkı ölçülemedi"
    yer = _yer(platform)
    kat = fmt_sayi(en["oran"], 1)
    sinyal = en["sinyal"]
    if sinyal == "Tanıtım videosu var":
        ifade = "tanıtım videosu olan oyunlar"
    elif sinyal.startswith("Çok ekran görüntüsü"):
        ifade = "çok ekran görüntüsü olan oyunlar"
    elif sinyal.startswith("Birden fazla video"):
        ifade = "birden fazla videosu olan oyunlar"
    elif sinyal.startswith("Uzun açıklama"):
        ifade = "uzun açıklamalı oyunlar"
    elif sinyal == "Birden çok dil desteği":
        ifade = "birden çok dili destekleyen oyunlar"
    elif sinyal == "Resmî web sitesi var":
        ifade = "resmî web sitesi olan oyunlar"
    else:
        ifade = f"“{_kucult_ilk(sinyal)}” özelliğindeki oyunlar"
    return f"{yer} {ifade} {kat} kat daha çok ilgi görüyor"


def q7_text(r):
    mq_d = r["en_guclu"][QUEST]
    sv_d = r["en_guclu"][STEAM]
    if mq_d is not None and sv_d is not None:
        mesaj = (
            f"Aynı yıl ve fiyat aralığındaki oyunlara bakıldığında "
            f"{_q7_sonuc_basligi(QUEST, mq_d).replace(fmt_sayi(mq_d['oran'], 1) + ' kat', '<b>' + fmt_sayi(mq_d['oran'], 1) + ' kat</b>')} ve "
            f"{_q7_sonuc_basligi(STEAM, sv_d).replace(fmt_sayi(sv_d['oran'], 1) + ' kat', '<b>' + fmt_sayi(sv_d['oran'], 1) + ' kat</b>')}. "
            "<b>Yani:</b> Mağaza sayfanızı hazırlarken aynı mağazadaki benzer oyunların hangi tanıtım öğelerini kullandığına bakın."
        )
    else:
        mesaj = (
            "Vitrin farkını ölçmek için yeterli karşılaştırılabilir oyun bulunamadı. "
            "<b>Yani:</b> Bu örneklemde mağaza vitrini öğelerini kıyaslayacak kadar çeşitlilik yok."
        )
    okuma = (
        "Çubuklar, aynı yıl ve fiyat grubundaki oyunlarda o vitrin öğesine sahip tipik oyunun "
        "olmayana göre kaç kat ilgi gördüğünü ve %95 belirsizlik aralığını gösterir. "
        "Kalın 1× çizgisinin sağı daha yüksek ilgi demektir."
    )
    dikkat = (
        "Bu bir ilişki, popüler oyunlar zaten daha çok video ve görsel ekliyor olabilir; "
        + STEAM_NOTU
    )
    return mesaj, okuma, dikkat


def q7_figures(mq, sv, r):
    """Yatay 'kaç kat fark' çubuk grafiği, hata çizgileri ve platform seçme menüsü."""
    fig = go.Figure()
    butonlar = []
    annot_map = {}
    xrange_map = {}
    baslik_map = {}
    alt_metin = "Aynı çıkış yılı ve fiyat grubundaki oyunların aylık ilgi katı (%95 güven aralığı)"

    for i, platform in enumerate(PLATFORMLAR):
        tum_satirlar = r["sonuclar"][platform]
        satirlar = [d for d in tum_satirlar if np.isfinite(d["oran"])]
        eksik = [d["sinyal"].split(" (>")[0] for d in tum_satirlar if not np.isfinite(d["oran"])]
        sinyaller = [d["sinyal"] for d in satirlar]
        oranlar = np.array([d["oran"] for d in satirlar], dtype=float)
        ci_alt = np.array([d["ci_alt"] for d in satirlar], dtype=float)
        ci_ust = np.array([d["ci_ust"] for d in satirlar], dtype=float)
        renkler = [PLATFORM_RENK[platform] if o >= 1.0 else NOTR for o in oranlar]
        custom = [
            [
                platform,
                d["sinyal"],
                _sayi(d["oran"], 2),
                _sayi(d["ci_alt"], 2),
                _sayi(d["ci_ust"], 2),
                _sayi(d["ham_oran"], 2),
                fmt_sayi(d["kapsanan_var"], 0),
                fmt_sayi(d["kapsanan_yok"], 0),
                fmt_sayi(d["katman_sayisi"], 0),
            ]
            for d in satirlar
        ]
        fig.add_trace(
            go.Bar(
                orientation="h",
                y=sinyaller,
                x=oranlar,
                name=platform,
                visible=(i == 0),
                marker=dict(color=renkler, line=dict(width=0)),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=(np.maximum(ci_ust - oranlar, 0)).tolist(),
                    arrayminus=(np.maximum(oranlar - ci_alt, 0)).tolist(),
                    color="#0F172A",
                    thickness=2,
                    width=5,
                ),
                customdata=custom,
                hovertemplate=(
                    "<b>%{customdata[1]}</b> (%{customdata[0]})<br>"
                    "Aynı yıl-fiyat grubunda kat: <b>%{customdata[2]}×</b> [%{customdata[3]}×, %{customdata[4]}×]<br>"
                    "Genel kat: %{customdata[5]}×<br>"
                    "Karşılaştırılan: var %{customdata[6]}, yok %{customdata[7]} oyun (%{customdata[8]} grup)"
                    "<extra></extra>"
                ),
            )
        )

        en_ust_val = max((v for v in np.r_[oranlar, ci_ust] if np.isfinite(v)), default=1.0)
        x_ust = max(2.6, en_ust_val * (1.18 if platform == QUEST else 1.38))
        xrange_map[platform] = [0, x_ust]
        en = r["en_guclu"][platform]
        baslik_map[platform] = _q7_sonuc_basligi(platform, en)
        annot_map[platform] = [
            dict(
                x=1.0,
                y=1.04,
                xref="x",
                yref="paper",
                text="<b>1×</b> = fark yok · Sağı daha çok ilgi →",
                showarrow=False,
                xanchor="left",
                font=dict(size=12, color="#334155"),
                bgcolor="rgba(255,255,255,0.9)",
            ),
        ]
        if en is not None:
            if platform == QUEST:
                ok_x, ax_o, ay_o = en["oran"], 0, 48
            else:
                ok_x = en["ci_ust"] if np.isfinite(en["ci_ust"]) else en["oran"]
                ax_o, ay_o = 46, 0
            annot_map[platform].append(dict(
                x=ok_x,
                y=en["sinyal"],
                xref="x",
                yref="y",
                text=f"En güçlü fark: <b>{fmt_sayi(en['oran'], 1)} kat</b>",
                showarrow=True,
                arrowhead=2,
                arrowcolor="#0F172A",
                ax=ax_o,
                ay=ay_o,
                font=dict(size=12, color="#0F172A"),
                bgcolor="rgba(255,255,255,0.95)",
                bordercolor="#CBD5E1",
                borderwidth=1,
                borderpad=4,
            ))
        if eksik:
            annot_map[platform].append(dict(
                x=0, y=-0.27, xref="paper", yref="paper", xanchor="left", yanchor="top", showarrow=False,
                font=dict(size=11.5, color="#475569"),
                text=(
                    f"Neredeyse tüm {platform} oyunlarında zaten bulunduğu için karşılaştırılamayan öğeler: "
                    + ", ".join(eksik)
                ),
            ))

    for i, platform in enumerate(PLATFORMLAR):
        gorunur = [j == i for j in range(len(PLATFORMLAR))]
        butonlar.append(dict(
            label=platform,
            method="update",
            args=[
                {"visible": gorunur},
                {
                    "xaxis.range": xrange_map[platform],
                    "annotations": annot_map[platform],
                    "title.text": _baslik_metni(baslik_map[platform], alt_metin),
                },
            ],
        ))

    fig.add_vline(x=1.0, line_width=2.8, line_color="#0F172A")
    fig.update_xaxes(
        title_text="Aylık ilgi katı (var ÷ yok, aynı yıl ve fiyat grubunda)",
        range=xrange_map[QUEST],
        ticksuffix="×",
    )
    fig.update_yaxes(title_text="")
    _fig_baslik(fig, baslik_map[QUEST], alt_metin)
    fig.update_layout(
        height=560,
        showlegend=False,
        margin=dict(l=225, r=42, t=118, b=136),
        annotations=annot_map[QUEST],
    )
    _menu(fig, butonlar, y=1.16)
    return [fig]


# ---------------------------------------------------------------------------
# SORU 8 · ML-1 · Gizli hazineler
# ---------------------------------------------------------------------------

def _q8_matris(platform, df):
    if platform == QUEST:
        kolonlar = pd.DataFrame(dict(
            k=df["kalite"].astype(float),
            p=np.log1p(df["aylik_populerlik"].astype(float)),
            f=np.log1p(df["fiyat"].fillna(0).clip(lower=0).astype(float)),
            y=np.log1p(df["ay_yasi"].astype(float)),
            b=np.log1p(df["Installed_Size_GB"].clip(lower=0).astype(float)),
            a=np.log1p(df["Desc_Chars"].clip(lower=0).astype(float)),
        ), index=df.index)
    else:
        kolonlar = pd.DataFrame(dict(
            k=df["kalite"].astype(float),
            p=np.log1p(df["aylik_populerlik"].astype(float)),
            f=np.log1p(df["fiyat"].fillna(0).clip(lower=0).astype(float)),
            y=np.log1p(df["ay_yasi"].astype(float)),
            b=np.log1p(df["screenshot_count"].clip(lower=0).astype(float)),
            a=np.log1p(df["desc_chars"].clip(lower=0).astype(float)),
        ), index=df.index)
    borular = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("std", StandardScaler()),
    ])
    return borular.fit_transform(kolonlar)


def _jaccard(a, b):
    birlesim = int((a | b).sum())
    return float((a & b).sum() / birlesim) if birlesim else 0.0


def _norm_01(dizi):
    alt, ust = float(np.nanmin(dizi)), float(np.nanmax(dizi))
    return (dizi - alt) / (ust - alt) if ust > alt else np.zeros_like(dizi, dtype=float)


def q8_compute(mq, sv):
    """Her platformda ayrı IsolationForest ve LocalOutlierFactor ile gizli hazine ve hype tespiti."""
    platform_sonuc = {}

    for platform, veri in _veriler(mq, sv):
        df = veri.loc[
            veri["kalite"].notna()
            & veri["aylik_populerlik"].notna()
            & veri["aylik_populerlik"].gt(0)
            & veri["populerlik"].ge(Q8_MIN_POP)
            & veri["fiyat"].notna()
            & veri["fiyat"].le(Q8_MAX_FIYAT)
        ].copy().reset_index(drop=True)

        X = _q8_matris(platform, df)
        if_model = IsolationForest(n_estimators=300, contamination=0.10, random_state=42)
        if_pred = if_model.fit_predict(X)
        if_anom = if_pred == -1
        if_skor = -if_model.decision_function(X)

        lof_model = LocalOutlierFactor(n_neighbors=25, contamination=0.10)
        lof_pred = lof_model.fit_predict(X)
        lof_anom = lof_pred == -1
        lof_skor = -lof_model.negative_outlier_factor_

        kesisim_anom = if_anom & lof_anom

        kalite = df["kalite"].to_numpy(dtype=float)
        aylik = df["aylik_populerlik"].to_numpy(dtype=float)
        q_yuksek = float(np.quantile(kalite, 0.75))
        q_med = float(np.median(kalite))
        p_dusuk = float(np.quantile(aylik, 0.50))
        p_yuksek = float(np.quantile(aylik, 0.75))

        def _sinifla(anom_maske):
            etiket = np.full(len(df), "Normal", dtype=object)
            hazine = anom_maske & (kalite >= q_yuksek) & (aylik <= p_dusuk)
            hype = anom_maske & (aylik >= p_yuksek) & (kalite <= q_med)
            etiket[hazine] = "Gizli hazine"
            etiket[hype] = "Hype"
            return etiket, hazine, hype

        durumlar = {}
        sayimlar = {}
        en_iyi3 = {}
        birlesik_skor = 0.5 * (_norm_01(if_skor) + _norm_01(lof_skor))

        for kod, maske, skor in (
            ("if", if_anom, _norm_01(if_skor)),
            ("lof", lof_anom, _norm_01(lof_skor)),
            ("kesisim", kesisim_anom, birlesik_skor),
        ):
            etiket, hazine, hype = _sinifla(maske)
            durumlar[kod] = etiket
            sayimlar[kod] = dict(
                anomali=int(maske.sum()),
                hazine=int(hazine.sum()),
                hype=int(hype.sum()),
            )
            aday = df.loc[hazine].copy()
            aday["_skor"] = skor[hazine]
            aday = aday.sort_values(
                by=["kalite", "_skor", "aylik_populerlik"],
                ascending=[False, False, True],
            )
            en_iyi3[kod] = [
                dict(
                    baslik=_temiz_ad(row["baslik"]),
                    aylik_populerlik=float(row["aylik_populerlik"]),
                    kalite=float(row["kalite"]),
                    populerlik=int(row["populerlik"]),
                    fiyat=float(row["fiyat"]) if pd.notna(row["fiyat"]) else np.nan,
                )
                for _, row in aday.head(3).iterrows()
            ]

        if_hazine = durumlar["if"] == "Gizli hazine"
        lof_hazine = durumlar["lof"] == "Gizli hazine"
        jaccard_anomali = _jaccard(if_anom, lof_anom)
        jaccard_hazine = _jaccard(if_hazine, lof_hazine)

        havuz_maske = if_hazine | lof_hazine
        havuz = df.loc[havuz_maske].copy()
        havuz["_kesisim"] = (if_hazine & lof_hazine)[havuz_maske].astype(int)
        havuz["_skor"] = birlesik_skor[havuz_maske]
        havuz["_yontem"] = np.where(
            (if_hazine & lof_hazine)[havuz_maske],
            "İki yöntem ortak",
            np.where(if_hazine[havuz_maske], "1. yöntem", "2. yöntem"),
        )
        havuz = havuz.sort_values(
            by=["_kesisim", "kalite", "_skor", "aylik_populerlik"],
            ascending=[False, False, False, True],
        ).head(10)

        ilk10 = pd.DataFrame({
            "Oyun adı": [_temiz_ad(v) for v in havuz["baslik"]],
            "Kalite": [_kalite_metni(platform, v) for v in havuz["kalite"]],
            "Aylık popülerlik": [_sayi(v, 2) for v in havuz["aylik_populerlik"]],
            "Popülerlik": [fmt_sayi(v, 0) for v in havuz["populerlik"]],
            "Fiyat ($)": ["Ücretsiz" if pd.notna(v) and v == 0 else _usd(v) for v in havuz["fiyat"]],
            "Ana tür": [_tur_tr(v) for v in havuz["ana_tur"]],
            "Yöntem": havuz["_yontem"].tolist(),
        })

        noktalar = pd.DataFrame({
            "baslik": [_temiz_ad(v) for v in df["baslik"]],
            "kalite": df["kalite"].astype(float),
            "aylik_populerlik": df["aylik_populerlik"].astype(float),
            "populerlik": df["populerlik"].astype(int),
            "fiyat": df["fiyat"].astype(float),
            "ana_tur_tr": [_tur_tr(v) for v in df["ana_tur"]],
            "durum_if": durumlar["if"],
            "durum_lof": durumlar["lof"],
            "durum_kesisim": durumlar["kesisim"],
        })

        platform_sonuc[platform] = dict(
            noktalar=noktalar,
            sayimlar=sayimlar,
            en_iyi3=en_iyi3,
            ilk10=ilk10,
            jaccard_anomali=jaccard_anomali,
            jaccard_hazine=jaccard_hazine,
            esikler=dict(q_yuksek=q_yuksek, q_med=q_med, p_dusuk=p_dusuk, p_yuksek=p_yuksek),
            n_oyun=int(len(df)),
        )

    return dict(platformlar=platform_sonuc)


def q8_tables(r):
    """Her platform için 'Gizli hazineler: ilk 10' tablolarını döndürür."""
    return {p: r["platformlar"][p]["ilk10"].copy() for p in PLATFORMLAR}


def q8_text(r):
    mq_r = r["platformlar"][QUEST]
    sv_r = r["platformlar"][STEAM]
    mq_kes = mq_r["sayimlar"]["kesisim"]["hazine"]
    sv_kes = sv_r["sayimlar"]["kesisim"]["hazine"]
    toplam_kes = mq_kes + sv_kes
    mq_adlar = ", ".join(d["baslik"] for d in mq_r["en_iyi3"]["kesisim"]) or "—"
    sv_adlar = ", ".join(d["baslik"] for d in sv_r["en_iyi3"]["kesisim"]) or "—"

    mesaj = (
        f"İki ayrı yöntemin birlikte işaretlediği, kaliteli ama az bilinen <b>{fmt_sayi(toplam_kes, 0)}</b> oyun bulduk "
        f"(Meta Quest’te <b>{fmt_sayi(mq_kes, 0)}</b>, ilk üçü: {mq_adlar}; "
        f"Steam’de <b>{fmt_sayi(sv_kes, 0)}</b>, ilk üçü: {sv_adlar}). "
        "<b>Yani:</b> Beğenilen oyunlar ararken popüler listelerin dışında kalan oyunların puanlarına da bakın."
    )
    okuma = (
        "Yeşil noktalar, iki farklı aykırı-değer bulma yönteminin (Isolation Forest ve LOF) birlikte işaretlediği "
        "yüksek kaliteli ama az bilinen oyunları; turuncu karolar ilgisi kalitesini aşan oyunları gösterir. "
        "Menüden tek tek yöntemlere geçebilirsiniz."
    )
    dikkat = (
        f"Aşırı uç değerleri elemek için yalnızca en az {Q8_MIN_POP} puan/yorumu olan ve fiyatı "
        f"{fmt_sayi(Q8_MAX_FIYAT, 0)} ABD dolarını aşmayan oyunlar aday alındı; "
        + STEAM_NOTU
    )
    return mesaj, okuma, dikkat


def q8_figures(mq, sv, r):
    """Soru 8 için iki figür: (1) yöntem menülü saçılım grafiği, (2) Gizli hazineler ilk 10 tablosu."""
    fig = make_subplots(
        rows=1, cols=2, subplot_titles=_panel_basliklari(), horizontal_spacing=0.10,
    )

    kategoriler = (
        ("Normal", NOTR, "circle", 4.5, 0.28, False),
        ("Gizli hazine", VURGU, "circle", 10.5, 0.92, True),
        ("Hype", "#EA580C", "diamond", 10.0, 0.90, True),
    )
    etiket_harita = {
        "Normal": "Diğer oyunlar",
        "Gizli hazine": "Gizli hazine (yüksek kalite, az ilgi)",
        "Hype": "İlgi kalitesini aşıyor",
    }

    yontem_izleri = {kod: [] for kod, _ in Q8_YONTEMLER}
    annot_map = {kod: [] for kod, _ in Q8_YONTEMLER}
    x_sinir = {}

    for col_i, platform in enumerate(PLATFORMLAR, 1):
        pr = r["platformlar"][platform]
        nokta = pr["noktalar"]
        x_sinir[platform] = (
            max(float(nokta["aylik_populerlik"].min()) * 0.8, 0.01),
            float(nokta["aylik_populerlik"].max()) * 1.4,
        )

        for y_i, (kod, y_ad) in enumerate(Q8_YONTEMLER):
            durum_col = f"durum_{kod}"
            for kat, renk, sembol, boyut, opak, sinir_var in kategoriler:
                sub = nokta.loc[nokta[durum_col].eq(kat)]
                y_deger = (
                    sub["kalite"].to_numpy(dtype=float)
                    if platform == QUEST
                    else (sub["kalite"].to_numpy(dtype=float) * 100.0)
                )
                custom = [
                    [
                        escape(row["baslik"]),
                        _kalite_metni(platform, row["kalite"]),
                        _sayi(row["aylik_populerlik"], 2),
                        fmt_sayi(row["populerlik"], 0),
                        "Ücretsiz" if pd.notna(row["fiyat"]) and row["fiyat"] == 0 else _usd(row["fiyat"]),
                        row["ana_tur_tr"],
                    ]
                    for _, row in sub.iterrows()
                ]
                iz_indeks = len(fig.data)
                yontem_izleri[kod].append(iz_indeks)
                fig.add_trace(
                    go.Scatter(
                        x=sub["aylik_populerlik"].to_numpy(dtype=float),
                        y=y_deger,
                        mode="markers",
                        name=etiket_harita[kat],
                        legendgroup=kat,
                        showlegend=(col_i == 1),
                        visible=(y_i == 0),
                        marker=dict(
                            color=renk,
                            symbol=sembol,
                            size=boyut,
                            opacity=opak,
                            line=dict(width=1.3, color="white") if sinir_var else dict(width=0),
                        ),
                        customdata=custom,
                        hovertemplate=(
                            f"<b>%{{customdata[0]}}</b> ({platform})<br>"
                            f"Durum ({y_ad}): {etiket_harita[kat]}<br>"
                            "Kalite: %{customdata[1]} · Aylık ilgi: %{customdata[2]}<br>"
                            "Puan/yorum: %{customdata[3]} · Fiyat: %{customdata[4]} · Tür: %{customdata[5]}"
                            "<extra></extra>"
                        ),
                    ),
                    row=1, col=col_i,
                )

            ofsetler = ((-36, 34), (48, 58), (44, 88))
            for k_i, haz in enumerate(pr["en_iyi3"][kod]):
                ax_o, ay_o = ofsetler[k_i % len(ofsetler)]
                annot_map[kod].append(dict(
                    x=np.log10(haz["aylik_populerlik"]),
                    y=_kalite_degeri(platform, haz["kalite"]),
                    xref=f"x{'' if col_i == 1 else col_i}",
                    yref=f"y{'' if col_i == 1 else col_i}",
                    text=f"<b>{_kisa_ad(haz['baslik'], 20)}</b>",
                    showarrow=True,
                    arrowhead=2,
                    arrowcolor=VURGU,
                    ax=ax_o,
                    ay=ay_o,
                    font=dict(size=11, color="#14532D"),
                    bgcolor="rgba(240,253,244,0.94)",
                    bordercolor="#86EFAC",
                    borderwidth=1,
                    borderpad=3,
                ))

        x_alt, x_ust = x_sinir[platform]
        x_ayar = log_ticks(x_alt, x_ust, ETIKET["aylik_populerlik"])
        x_ayar["range"] = [np.log10(x_alt), np.log10(x_ust)]
        fig.update_xaxes(**x_ayar, row=1, col=col_i)
        if platform == QUEST:
            fig.update_yaxes(title_text=KALITE_ADI[QUEST], range=[0.8, 5.25], row=1, col=col_i)
        else:
            fig.update_yaxes(title_text=KALITE_ADI[STEAM], range=[25, 105], ticksuffix="%", row=1, col=col_i)

    subplot_basliklar = list(fig.layout.annotations)
    toplam_iz = len(fig.data)
    alt = (
        f"En az {Q8_MIN_POP} puan/yorumlu ve en fazla {fmt_sayi(Q8_MAX_FIYAT, 0)} $ fiyatlı "
        "oyunlarda aylık ilgi ile kalite karşılaştırması"
    )

    def _q8_baslik(kod):
        mq_n = r["platformlar"][QUEST]["sayimlar"][kod]["hazine"]
        sv_n = r["platformlar"][STEAM]["sayimlar"][kod]["hazine"]
        if kod == "kesisim":
            return (
                f"İki yöntem ortak olarak Quest’te {fmt_sayi(mq_n, 0)}, "
                f"Steam’de {fmt_sayi(sv_n, 0)} gizli hazine buldu"
            )
        ad = "1. yöntem" if kod == "if" else "2. yöntem"
        return f"{ad} Quest’te {fmt_sayi(mq_n, 0)}, Steam’de {fmt_sayi(sv_n, 0)} gizli hazine buldu"

    butonlar = []
    for kod, y_ad in Q8_YONTEMLER:
        secili = set(yontem_izleri[kod])
        gorunur = [idx in secili for idx in range(toplam_iz)]
        butonlar.append(dict(
            label=y_ad,
            method="update",
            args=[
                {"visible": gorunur},
                {
                    "annotations": subplot_basliklar + annot_map[kod],
                    "title.text": _baslik_metni(_q8_baslik(kod), alt),
                },
            ],
        ))

    _fig_baslik(fig, _q8_baslik("kesisim"), alt)
    fig.update_layout(
        height=580,
        margin=dict(l=72, r=32, t=142, b=68),
        annotations=subplot_basliklar + annot_map["kesisim"],
        legend=dict(orientation="h", yanchor="bottom", y=1.07, xanchor="left", x=0.0),
    )
    _menu(fig, butonlar, y=1.20)

    # İkinci figür: Gizli hazineler ilk 10 yan yana tablo
    mq_kes = r["platformlar"][QUEST]["sayimlar"]["kesisim"]["hazine"]
    sv_kes = r["platformlar"][STEAM]["sayimlar"]["kesisim"]["hazine"]
    toplam_kes = mq_kes + sv_kes
    fig_tablo = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "table"}, {"type": "table"}]],
        subplot_titles=(f"{QUEST} · Gizli hazineler: ilk 10", f"{STEAM} · Gizli hazineler: ilk 10"),
        horizontal_spacing=0.04,
    )
    goster_kolonlar = ["Oyun adı", "Kalite", "Popülerlik", "Fiyat ($)", "Yöntem"]
    for col_i, platform in enumerate(PLATFORMLAR, 1):
        t = r["platformlar"][platform]["ilk10"]
        satir_renk = [["white" if k % 2 == 0 else "#F8FAFC" for k in range(len(t))]] * len(goster_kolonlar)
        fig_tablo.add_trace(
            go.Table(
                columnwidth=[185, 78, 72, 72, 105],
                header=dict(
                    values=[f"<b>{k}</b>" for k in goster_kolonlar],
                    fill_color=PLATFORM_RENK[platform],
                    font=dict(color="white", size=12),
                    align=["left", "right", "right", "right", "center"],
                    height=30,
                ),
                cells=dict(
                    values=[t[k].tolist() for k in goster_kolonlar],
                    fill_color=satir_renk,
                    font=dict(color="#0F172A", size=11.5),
                    align=["left", "right", "right", "right", "center"],
                    height=28,
                ),
            ),
            row=1, col=col_i,
        )
    _fig_baslik(
        fig_tablo,
        f"İki yöntemin ortak bulduğu {fmt_sayi(toplam_kes, 0)} gizli hazine listenin başında yer alıyor",
        f"Önce iki yöntemin ortak buldukları, ardından kalite puanına göre sıralanan ilk 10 aday (en az {Q8_MIN_POP} puan/yorum, en fazla {fmt_sayi(Q8_MAX_FIYAT, 0)} $)",
    )
    fig_tablo.update_layout(height=520, margin=dict(l=20, r=20, t=95, b=24))
    return [fig, fig_tablo]


# ---------------------------------------------------------------------------
# SORU 9 · ML-2 · Adil fiyat
# ---------------------------------------------------------------------------

def _q9_hazirla(platform, veri):
    oz = Q9_OZELLIKLER[platform]
    tum_ozellikler = list(oz["sayisal"]) + list(oz["kategorik"])
    yasak_cakisma = set(tum_ozellikler) & Q9_YASAK_OZELLIKLER
    if yasak_cakisma:
        raise ValueError(f"Soru 9 modelinde yasak özellik bulundu: {yasak_cakisma}")

    df = veri.loc[veri["fiyat"].notna() & veri["fiyat"].gt(0)].copy().reset_index(drop=True)
    X = pd.DataFrame(index=df.index)
    for col in oz["sayisal"]:
        X[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    for col in oz["kategorik"]:
        X[col] = df[col].astype("object").fillna("Bilinmiyor").astype(str)
    y_log = np.log(df["fiyat"].to_numpy(dtype=float))
    return df, X, y_log, list(oz["sayisal"]), list(oz["kategorik"])


def _q9_boru(model_adi, sayisal, kategorik):
    if model_adi == "Basit doğrusal model":
        on_islem = ColumnTransformer([
            ("num", Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("std", StandardScaler()),
            ]), sayisal),
            ("cat", Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore")),
            ]), kategorik),
        ])
        return Pipeline([("prep", on_islem), ("model", Ridge(alpha=10.0))])

    on_islem = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), sayisal),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), kategorik),
    ])
    return Pipeline([
        ("prep", on_islem),
        ("model", HistGradientBoostingRegressor(
            max_depth=5,
            learning_rate=0.05,
            max_iter=200,
            min_samples_leaf=15,
            random_state=42,
        )),
    ])


def q9_compute(mq, sv):
    """Ücretli oyunlarda log(fiyat) için 5 katlı CV ile doğrusal vs karar ağacı topluluğu adil fiyat modeli."""
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    platform_sonuc = {}

    for platform, veri in _veriler(mq, sv):
        df, X, y_log, sayisal, kategorik = _q9_hazirla(platform, veri)
        fiyat = df["fiyat"].to_numpy(dtype=float)
        ozellik_listesi = sayisal + kategorik

        model_sonuc = {}
        for model_adi in Q9_MODELLER:
            boru = _q9_boru(model_adi, sayisal, kategorik)
            oof_log = cross_val_predict(boru, X, y_log, cv=kf)
            adil = np.exp(oof_log)

            kat_r2, kat_mae = [], []
            onem_matris = []
            for egitim_idx, dogrula_idx in kf.split(X):
                m = _q9_boru(model_adi, sayisal, kategorik)
                m.fit(X.iloc[egitim_idx], y_log[egitim_idx])
                tahmin_log = m.predict(X.iloc[dogrula_idx])
                kat_r2.append(float(r2_score(y_log[dogrula_idx], tahmin_log)))
                kat_mae.append(float(mean_absolute_error(fiyat[dogrula_idx], np.exp(tahmin_log))))
                perm = permutation_importance(
                    m,
                    X.iloc[dogrula_idx],
                    y_log[dogrula_idx],
                    scoring="r2",
                    n_repeats=10,
                    random_state=42,
                )
                onem_matris.append(perm.importances_mean)

            onem_dizi = np.asarray(onem_matris, dtype=float)
            onem_ort = onem_dizi.mean(axis=0)
            onem_std = onem_dizi.std(axis=0)
            onem_satirlar = [
                dict(
                    ozellik_tr=ETIKET[col],
                    ort=float(onem_ort[j]),
                    std=float(onem_std[j]),
                )
                for j, col in enumerate(ozellik_listesi)
            ]
            onem_satirlar.sort(key=lambda d: d["ort"])

            fark_usd = fiyat - adil
            oran_fark = (fiyat - adil) / adil
            durum = np.where(
                oran_fark <= -0.20,
                "Kelepir",
                np.where(oran_fark >= 0.20, "Pahalı", "Adil aralık"),
            )

            tahmin_df = pd.DataFrame({
                "baslik": [_temiz_ad(v) for v in df["baslik"]],
                "fiyat": fiyat,
                "adil_fiyat": adil,
                "fark_usd": fark_usd,
                "oran_fark": oran_fark,
                "durum": durum,
                "kalite": df["kalite"].astype(float),
                "populerlik": df["populerlik"].astype(float),
                "ana_tur_tr": [_tur_tr(v) for v in df["ana_tur"]],
            })

            model_sonuc[model_adi] = dict(
                r2=float(np.mean(kat_r2)),
                r2_std=float(np.std(kat_r2)),
                r2_oof=float(r2_score(y_log, oof_log)),
                mae_usd=float(np.mean(kat_mae)),
                mae_std=float(np.std(kat_mae)),
                mae_oof=float(mean_absolute_error(fiyat, adil)),
                onem=onem_satirlar,
                tahminler=tahmin_df,
            )

        en_iyi = max(Q9_MODELLER, key=lambda m: model_sonuc[m]["r2"])
        en_df = model_sonuc[en_iyi]["tahminler"]

        def _tablo_kur(sub):
            return pd.DataFrame({
                "Oyun adı": sub["baslik"].tolist(),
                "Gerçek fiyat ($)": [_usd(v) for v in sub["fiyat"]],
                "Adil fiyat ($)": [_usd(v) for v in sub["adil_fiyat"]],
                "Fark ($)": [_usd(v) for v in sub["fark_usd"]],
                "Kalite": [_kalite_metni(platform, v) for v in sub["kalite"]],
                "Popülerlik": [fmt_sayi(v, 0) for v in sub["populerlik"]],
                "Ana tür": sub["ana_tur_tr"].tolist(),
            })

        kelepir_5 = _tablo_kur(
            en_df.loc[en_df["fark_usd"].lt(0) & en_df["populerlik"].ge(Q9_MIN_POP)].nsmallest(5, "fark_usd")
        )
        pahali_5 = _tablo_kur(en_df.loc[en_df["fark_usd"].gt(0)].nlargest(5, "fark_usd"))

        q75 = float(en_df["kalite"].quantile(0.75))
        kaliteli_kelepir = en_df.loc[
            en_df["fark_usd"].lt(0)
            & en_df["kalite"].ge(q75)
            & en_df["populerlik"].ge(Q9_MIN_POP)
        ].nsmallest(5, "fark_usd")
        kaliteli_kelepir_adlar = kaliteli_kelepir["baslik"].head(2).tolist()

        kelepir_med_kalite = float(en_df.loc[en_df["durum"].eq("Kelepir"), "kalite"].median())
        pahali_med_kalite = float(en_df.loc[en_df["durum"].eq("Pahalı"), "kalite"].median())

        platform_sonuc[platform] = dict(
            n_ucretli=int(len(df)),
            ozellik_sayisi=int(len(ozellik_listesi)),
            ozellikler_tr=[ETIKET[c] for c in ozellik_listesi],
            modeller=model_sonuc,
            en_iyi_model=en_iyi,
            kelepir_5=kelepir_5,
            pahali_5=pahali_5,
            kaliteli_kelepirler=kaliteli_kelepir_adlar,
            kelepir_med_kalite=kelepir_med_kalite,
            pahali_med_kalite=pahali_med_kalite,
        )

    return dict(platformlar=platform_sonuc)


def q9_tables(r):
    """Her platform için en kelepir 5 ve en pahalı 5 oyun tablolarını döndürür."""
    return {
        p: {
            "Kelepir": r["platformlar"][p]["kelepir_5"].copy(),
            "Pahalı": r["platformlar"][p]["pahali_5"].copy(),
        }
        for p in PLATFORMLAR
    }


def q9_text(r):
    mq_r = r["platformlar"][QUEST]
    sv_r = r["platformlar"][STEAM]
    mq_m = mq_r["modeller"][mq_r["en_iyi_model"]]
    sv_m = sv_r["modeller"][sv_r["en_iyi_model"]]
    mq_yuzde = fmt_sayi(mq_m["r2"] * 100, 1)
    sv_yuzde = fmt_sayi(sv_m["r2"] * 100, 1)
    yani = (
        "Bu özellikler iki mağazada da oyunlar arasındaki fiyat farklarının çoğunu açıklayamıyor."
        if max(mq_m["r2"], sv_m["r2"]) < 0.5 else
        "Bir oyunun fiyatını değerlendirirken benzer oyunların liste fiyatlarına da bakın."
    )
    mesaj = (
        f"Oyunun özellikleri (tür, ekran görüntüsü, açıklama…) fiyat farklarının "
        f"Meta Quest’te <b>%{mq_yuzde}</b>{_tr_belirtme(mq_yuzde)} "
        f"(tahmin ortalama <b>{fmt_sayi(mq_m['mae_usd'], 1)} $</b> sapıyor), "
        f"Steam’de <b>%{sv_yuzde}</b>{_tr_belirtme(sv_yuzde)} "
        f"(ortalama <b>{fmt_sayi(sv_m['mae_usd'], 1)} $</b> sapıyor) açıklıyor. "
        f"<b>Yani:</b> {yani}"
    )
    okuma = (
        "İlk grafikte kesikli çizginin altındaki yeşil noktalar modele göre ucuz görünen, üstündeki turuncu "
        "karolar pahalı oyunlardır; iki model 5 parçalı testle (CV) kıyaslanır. "
        "İkinci grafik, her özelliğin fiyatı açıklamaya (R²) katkısını gösterir."
    )
    dikkat = (
        f"Oyuncu puanları fiyat tahmininin dışında tutuldu ve kelepir listesi en az "
        f"{Q9_MIN_POP} puan ya da yorum alan oyunlarla sınırlı, {STEAM_NOTU}"
    )
    return mesaj, okuma, dikkat


def q9_figures(mq, sv, r):
    """Soru 9 için iki figür: (1) gerçek vs adil fiyat saçılımı, (2) özellik katkısı çubukları."""
    # --- Figür 1: Gerçek vs adil fiyat saçılımı (model menülü) ---
    fig_sacilim = make_subplots(
        rows=1, cols=2, subplot_titles=_panel_basliklari(), horizontal_spacing=0.10,
    )
    durum_ayar = (
        ("Adil aralık", NOTR, "circle", 5.0, 0.34, "Adil aralık (±%20)"),
        ("Kelepir", VURGU, "circle", 7.2, 0.78, "Kelepir (tahminden >%20 ucuz)"),
        ("Pahalı", "#EA580C", "diamond", 7.2, 0.78, "Pahalı (tahminden >%20 pahalı)"),
    )
    model_izleri = {m: [] for m in Q9_MODELLER}
    annot_map = {m: [] for m in Q9_MODELLER}

    for col_i, platform in enumerate(PLATFORMLAR, 1):
        pr = r["platformlar"][platform]
        tum_p = np.concatenate([
            pr["modeller"][m]["tahminler"][["fiyat", "adil_fiyat"]].to_numpy().ravel()
            for m in Q9_MODELLER
        ])
        p_alt = max(float(np.nanmin(tum_p)) * 0.85, 0.3)
        p_ust = float(np.nanmax(tum_p)) * 1.2

        # y = x adil fiyat çizgisi (her iki modelde de görünür)
        fig_sacilim.add_trace(
            go.Scatter(
                x=[p_alt, p_ust],
                y=[p_alt, p_ust],
                mode="lines",
                name="Adil fiyat çizgisi (gerçek = tahmin)",
                legendgroup="esit",
                showlegend=(col_i == 1),
                line=dict(color="#0F172A", width=2, dash="dash"),
                hoverinfo="skip",
            ),
            row=1, col=col_i,
        )

        for m_i, model_adi in enumerate(Q9_MODELLER):
            mr = pr["modeller"][model_adi]
            tdf = mr["tahminler"]
            kisa_ad = Q9_MODEL_KISA[model_adi]
            for durum_kod, renk, sembol, boyut, opak, etiket in durum_ayar:
                sub = tdf.loc[tdf["durum"].eq(durum_kod)]
                custom = [
                    [
                        escape(row["baslik"]),
                        _usd(row["fiyat"]),
                        _usd(row["adil_fiyat"]),
                        _usd(row["fark_usd"]),
                        f"{'+' if row['oran_fark'] > 0 else ''}%{_sayi(row['oran_fark'] * 100, 0)}",
                        _kalite_metni(platform, row["kalite"]),
                        row["ana_tur_tr"],
                    ]
                    for _, row in sub.iterrows()
                ]
                iz_idx = len(fig_sacilim.data)
                model_izleri[model_adi].append(iz_idx)
                fig_sacilim.add_trace(
                    go.Scatter(
                        x=sub["adil_fiyat"].to_numpy(dtype=float),
                        y=sub["fiyat"].to_numpy(dtype=float),
                        mode="markers",
                        name=etiket,
                        legendgroup=durum_kod,
                        showlegend=(col_i == 1),
                        visible=(m_i == 0),
                        marker=dict(color=renk, symbol=sembol, size=boyut, opacity=opak),
                        customdata=custom,
                        hovertemplate=(
                            f"<b>%{{customdata[0]}}</b> ({platform} · {kisa_ad})<br>"
                            "Gerçek fiyat: %{customdata[1]} · Tahmin: %{customdata[2]}<br>"
                            "Fark: %{customdata[3]} (%{customdata[4]})<br>"
                            "Kalite (model dışı): %{customdata[5]} · Tür: %{customdata[6]}"
                            "<extra></extra>"
                        ),
                    ),
                    row=1, col=col_i,
                )

            # En dikkat çeken 1 kelepir (>=30 puan) ve 1 pahalı oyun işareti + özet rozeti
            xref = f"x{'' if col_i == 1 else col_i}"
            yref = f"y{'' if col_i == 1 else col_i}"
            en_kel = tdf.loc[tdf["fark_usd"].lt(0) & tdf["populerlik"].ge(Q9_MIN_POP)].nsmallest(1, "fark_usd")
            en_pah = tdf.loc[tdf["fark_usd"].gt(0)].nlargest(1, "fark_usd")
            if len(en_kel):
                row = en_kel.iloc[0]
                annot_map[model_adi].append(dict(
                    x=np.log10(row["adil_fiyat"]),
                    y=np.log10(row["fiyat"]),
                    xref=xref, yref=yref,
                    text=f"Kelepir: <b>{_kisa_ad(row['baslik'], 18)}</b>",
                    showarrow=True, arrowhead=2, arrowcolor=VURGU,
                    ax=-34, ay=36,
                    font=dict(size=11, color="#14532D"),
                    bgcolor="rgba(240,253,244,0.94)", bordercolor="#86EFAC",
                    borderwidth=1, borderpad=3,
                ))
            if len(en_pah):
                row = en_pah.iloc[0]
                annot_map[model_adi].append(dict(
                    x=np.log10(row["adil_fiyat"]),
                    y=np.log10(row["fiyat"]),
                    xref=xref, yref=yref,
                    text=f"Pahalı: <b>{_kisa_ad(row['baslik'], 18)}</b>",
                    showarrow=True, arrowhead=2, arrowcolor="#EA580C",
                    ax=44, ay=28,
                    font=dict(size=11, color="#7C2D12"),
                    bgcolor="rgba(255,247,237,0.94)", bordercolor="#FDBA74",
                    borderwidth=1, borderpad=3,
                ))
            annot_map[model_adi].append(dict(
                x=0.02 if col_i == 1 else 0.56,
                y=0.97,
                xref="paper", yref="paper",
                xanchor="left", yanchor="top",
                text=(
                    f"<b>{kisa_ad}</b><br>"
                    f"Açıklanan fark: %{fmt_sayi(mr['r2'] * 100, 1)} · Ort. sapma: {fmt_sayi(mr['mae_usd'], 1)} $"
                ),
                showarrow=False,
                align="left",
                font=dict(size=11.5, color="#0F172A"),
                bgcolor="rgba(248,250,252,0.94)", bordercolor="#CBD5E1",
                borderwidth=1, borderpad=5,
            ))

        x_ayar = log_ticks(p_alt, p_ust, "Adil fiyat tahmini, ABD doları")
        x_ayar["range"] = [np.log10(p_alt), np.log10(p_ust)]
        y_ayar = log_ticks(p_alt, p_ust, "Gerçek mağaza fiyatı, ABD doları" if col_i == 1 else None)
        y_ayar["range"] = [np.log10(p_alt), np.log10(p_ust)]
        fig_sacilim.update_xaxes(**x_ayar, row=1, col=col_i)
        fig_sacilim.update_yaxes(**y_ayar, row=1, col=col_i)

    alt_1 = "Yalnız ücretli oyunlarda modelin tahmin ettiği adil fiyat ile gerçek mağaza fiyatının karşılaştırması"

    def _q9_baslik_1(model_adi):
        mq_y = fmt_sayi(r["platformlar"][QUEST]["modeller"][model_adi]["r2"] * 100, 1)
        sv_y = fmt_sayi(r["platformlar"][STEAM]["modeller"][model_adi]["r2"] * 100, 1)
        return (
            f"Oyun özellikleri fiyat farklarının Quest’te %{mq_y}{_tr_belirtme(mq_y)}, "
            f"Steam’de %{sv_y}{_tr_belirtme(sv_y)} açıklıyor"
        )

    subplot_annot_1 = list(fig_sacilim.layout.annotations)
    butonlar_1 = []
    for model_adi in Q9_MODELLER:
        secili = set(model_izleri[model_adi])
        gorunur = [
            True if fig_sacilim.data[idx].mode == "lines" else (idx in secili)
            for idx in range(len(fig_sacilim.data))
        ]
        butonlar_1.append(dict(
            label=model_adi,
            method="update",
            args=[
                {"visible": gorunur},
                {
                    "annotations": subplot_annot_1 + annot_map[model_adi],
                    "title.text": _baslik_metni(_q9_baslik_1(model_adi), alt_1),
                },
            ],
        ))

    _fig_baslik(fig_sacilim, _q9_baslik_1(Q9_MODELLER[0]), alt_1)
    fig_sacilim.update_layout(
        height=580,
        margin=dict(l=74, r=32, t=142, b=68),
        annotations=subplot_annot_1 + annot_map[Q9_MODELLER[0]],
        legend=dict(orientation="h", yanchor="bottom", y=1.07, xanchor="left", x=0.0),
    )
    _menu(fig_sacilim, butonlar_1, y=1.20)

    # --- Figür 2: Fiyatı açıklamaya katkı çubuk grafiği (model menülü) ---
    fig_onem = make_subplots(
        rows=1, cols=2, subplot_titles=_panel_basliklari(), horizontal_spacing=0.25,
    )
    onem_izleri = {m: [] for m in Q9_MODELLER}
    onem_annot = {m: [] for m in Q9_MODELLER}

    for col_i, platform in enumerate(PLATFORMLAR, 1):
        pr = r["platformlar"][platform]
        max_x = max(
            d["ort"] + d["std"]
            for m in Q9_MODELLER
            for d in pr["modeller"][m]["onem"]
        )
        for m_i, model_adi in enumerate(Q9_MODELLER):
            satirlar = pr["modeller"][model_adi]["onem"]
            adlar = [d["ozellik_tr"] for d in satirlar]
            ortlar = [d["ort"] for d in satirlar]
            stdler = [d["std"] for d in satirlar]
            renkler = [
                PLATFORM_RENK[platform] if idx == len(satirlar) - 1 else (
                    "#64748B" if ortlar[idx] > 0.005 else NOTR
                )
                for idx in range(len(satirlar))
            ]
            kisa_ad = Q9_MODEL_KISA[model_adi]
            custom = [
                [platform, kisa_ad, d["ozellik_tr"], _sayi(d["ort"], 3), _sayi(d["std"], 3)]
                for d in satirlar
            ]
            onem_izleri[model_adi].append(len(fig_onem.data))
            fig_onem.add_trace(
                go.Bar(
                    orientation="h",
                    y=adlar,
                    x=ortlar,
                    name=f"{platform} · {kisa_ad}",
                    showlegend=False,
                    visible=(m_i == 0),
                    marker=dict(color=renkler),
                    error_x=dict(
                        type="data",
                        array=stdler,
                        color="#0F172A",
                        thickness=1.6,
                        width=4,
                    ),
                    customdata=custom,
                    hovertemplate=(
                        "<b>%{customdata[2]}</b> (%{customdata[0]})<br>"
                        "Model: %{customdata[1]}<br>"
                        "Fiyatı açıklamaya katkı: %{customdata[3]} (±%{customdata[4]})"
                        "<extra></extra>"
                    ),
                ),
                row=1, col=col_i,
            )
            en_onemli = satirlar[-1]
            onem_annot[model_adi].append(dict(
                x=en_onemli["ort"],
                y=en_onemli["ozellik_tr"],
                xref=f"x{'' if col_i == 1 else col_i}",
                yref=f"y{'' if col_i == 1 else col_i}",
                text=f"En güçlü ipucu · katkı: <b>{fmt_sayi(en_onemli['ort'], 2)}</b>",
                showarrow=True,
                arrowhead=2,
                arrowcolor=PLATFORM_RENK[platform],
                ax=-36,
                ay=38,
                font=dict(size=11.5, color="#0F172A"),
                bgcolor="rgba(255,255,255,0.95)",
                bordercolor="#CBD5E1",
                borderwidth=1,
                borderpad=3,
            ))

        fig_onem.update_xaxes(
            title_text="Fiyatı açıklamaya katkı",
            range=[-0.02, max(max_x * 1.18, 0.15)],
            row=1, col=col_i,
        )
        fig_onem.update_yaxes(title_text="", row=1, col=col_i)

    alt_2 = "Her özelliğin fiyat tahminini açıklamaya katkısı (oyuncu puanı ve popülerlik hariç)"

    def _q9_baslik_2(model_adi):
        mq_1 = r["platformlar"][QUEST]["modeller"][model_adi]["onem"][-1]["ozellik_tr"]
        sv_1 = r["platformlar"][STEAM]["modeller"][model_adi]["onem"][-1]["ozellik_tr"]
        return f"Fiyat tahmininde en güçlü ipucu Quest’te {_kucult_ilk(mq_1)}, Steam’de {_kucult_ilk(sv_1)}"

    subplot_annot_2 = list(fig_onem.layout.annotations)
    butonlar_2 = []
    for model_adi in Q9_MODELLER:
        secili = set(onem_izleri[model_adi])
        gorunur = [idx in secili for idx in range(len(fig_onem.data))]
        butonlar_2.append(dict(
            label=model_adi,
            method="update",
            args=[
                {"visible": gorunur},
                {
                    "annotations": subplot_annot_2 + onem_annot[model_adi],
                    "title.text": _baslik_metni(_q9_baslik_2(model_adi), alt_2),
                },
            ],
        ))

    _fig_baslik(fig_onem, _q9_baslik_2(Q9_MODELLER[0]), alt_2)
    fig_onem.update_layout(
        height=560,
        margin=dict(l=195, r=42, t=130, b=66),
        annotations=subplot_annot_2 + onem_annot[Q9_MODELLER[0]],
    )
    _menu(fig_onem, butonlar_2, y=1.18)
    return [fig_sacilim, fig_onem]
