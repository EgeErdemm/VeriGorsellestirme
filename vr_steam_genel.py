"""V3.2 "Bağlam: VR, Steam'in geneline göre nerede?" bölümü modülü.

İşlevler:
- load_steam_genel() -> Steam Genel oyun DataFrame'i (vr_lib Steam ön işlemesiyle aynı)
- load_steam_genel_languages() -> Steam Genel dil tablosu DataFrame'i
- genel_compute(sv, sg, sv_dil, sg_dil) -> dört panelin hesaplanan sonuç sözlüğü
- genel_figures(sv, sg, r) -> [fark_kartlari_fig, tur_profili_fig, yogunluk_fig, dil_dumbbell_fig]
- genel_text(r) -> [(mesaj, okuma, dikkat)] x 4

Steam VR ve Steam Genel veri setleri asla satır düzeyinde birleştirilmez; her
ölçü kendi veri setinde ayrı hesaplanır ve grafikte ayrı izlerle gösterilir.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from vr_lib import _ayir, _find_csv, _ortak, bootstrap_ci, wilson_ci
from vr_style import PLATFORM_RENK, VURGU, baslik, fmt_sayi, tr_tur

STEAM_VR = "Steam VR"
STEAM_GENEL = "Steam Genel"
RENK_VR = PLATFORM_RENK["Steam VR"]
RENK_GENEL = "#64748B"

_SG_FILE = Path("data/steam_genel/SteamGenel_Games_2026.csv")
_SG_LANG_FILE = Path("data/steam_genel/SteamGenel_Languages_2026.csv")
_SG_REFERENCE = pd.Timestamp("2026-11-28")

TUR_MIN_OYUN = 20
DIL_ILK_N = 12

_YOGUNLUK_X_MIN = 0.0
_YOGUNLUK_X_MAX = 7.2
_YOGUNLUK_X_BIN = 24
_YOGUNLUK_Y_MIN = 30.0
_YOGUNLUK_Y_MAX = 100.0
_YOGUNLUK_Y_BIN = 18

_ISI_SKALA = [
    [0.00, "#FFFFFF"],
    [0.08, "#FEF3C7"],
    [0.28, "#FDBA74"],
    [0.58, "#EA580C"],
    [0.85, "#C2410C"],
    [1.00, "#7C2D12"],
]

_LOG_TIK_DEGER = [0, 1, 2, 3, 4, 5, 6, 7]
_LOG_TIK_METIN = ["1", "10", "100", "1 bin", "10 bin", "100 bin", "1 Mn", "10 Mn"]

_ORTAK_EK = (
    "iki Steam örneklemi de kendi kataloğunun aynı büyüklükteki en görünür diliminden geldiği için popüler "
    "oyunlara eğilimlidir, Meta Quest bu bölümde yer almaz ve farklar neden-sonuç ilişkisi göstermez."
)
_DIKKAT_ORTAK = "İ" + _ORTAK_EK[1:]


def _sayi(deger, basamak=1):
    """Türkçe binlik ve ondalık ayırıcılı sayı metni üretir."""
    if deger is None or not np.isfinite(float(deger)):
        return "—"
    metin = f"{float(deger):,.{basamak}f}"
    if basamak > 0:
        metin = metin.rstrip("0").rstrip(".")
    return metin.translate(str.maketrans(",.", ".,"))


def _deger_metni(deger, bicim):
    if bicim == "fiyat":
        return f"{_sayi(deger, 2)} $"
    if bicim == "yuzde":
        return f"%{_sayi(deger, 1)}"
    if bicim == "yuzde0":
        return f"%{_sayi(deger, 0)}"
    if bicim == "sayi":
        return fmt_sayi(deger, 0) if abs(deger) < 10_000 else fmt_sayi(deger, 1)
    if bicim == "ondalik":
        return fmt_sayi(deger, 1)
    return fmt_sayi(deger)


def load_steam_genel():
    """Steam Genel CSV'sini vr_lib içindeki Steam ön işlemesiyle aynı biçimde yükler."""
    sg = pd.read_csv(_find_csv(_SG_FILE))
    sg["vr_support"] = sg["vr_support"].fillna("None")  # CSV'deki "None" metni NaN okunmasın
    toplama = pd.to_datetime(sg["collected_at"], utc=True)
    if toplama.max().date() != _SG_REFERENCE.date():
        raise ValueError(f"Steam Genel toplama tarihi uyuşmuyor: {toplama.max()}")
    sg = sg.assign(
        platform=STEAM_GENEL,
        baslik=sg["title"],
        yayinci=sg["publisher"].str.split("|").str[0].str.strip().replace("", pd.NA),
        cikis_tarihi=pd.to_datetime(sg["release_date"]),
        populerlik=sg["total_reviews"],
        kalite=sg["positive_ratio"],
        fiyat=sg["price_usd"],
        turler=_ayir(sg["genres"], "|"),
        vr_tipi=sg["vr_support"],
    )
    tarih_yok = sg["cikis_tarihi"].isna()
    sg = sg.loc[~tarih_yok].copy()
    sg.attrs["tarihsiz_satir"] = int(tarih_yok.sum())
    return _ortak(sg, _SG_REFERENCE, sg["dlc_count"].astype("Float64").gt(0))


def load_steam_genel_languages():
    """Steam Genel oyun–dil tablosunu yükler."""
    yol = _find_csv(_SG_LANG_FILE)
    return pd.read_csv(
        yol,
        dtype={
            "dil_kodu": "string",
            "dil": "string",
            "tam_ses": "boolean",
            "altyazi": "boolean",
        },
    )


def _olcu_istatistik(veri, tur, sutun, olcek=1.0):
    seri = veri[sutun].dropna().astype(float)
    n = int(len(seri))
    if n == 0:
        return dict(deger=np.nan, alt=np.nan, ust=np.nan, n=0)
    dizi = seri.to_numpy()
    if tur == "medyan":
        deger = float(np.median(dizi)) * olcek
        alt, ust = bootstrap_ci(dizi, np.median)
        return dict(deger=deger, alt=float(alt) * olcek, ust=float(ust) * olcek, n=n)
    if tur == "ortalama":
        deger = float(np.mean(dizi)) * olcek
        alt, ust = bootstrap_ci(dizi, np.mean)
        return dict(deger=deger, alt=float(alt) * olcek, ust=float(ust) * olcek, n=n)
    if tur == "sifir_pay":
        basari = int(np.sum(dizi == 0.0))
        alt, ust = wilson_ci(basari, n)
        return dict(
            deger=100.0 * basari / n,
            alt=100.0 * float(alt),
            ust=100.0 * float(ust),
            n=n,
            basari=basari,
        )
    if tur == "pozitif_pay":
        basari = int(np.sum(dizi > 0.0))
        alt, ust = wilson_ci(basari, n)
        return dict(
            deger=100.0 * basari / n,
            alt=100.0 * float(alt),
            ust=100.0 * float(ust),
            n=n,
            basari=basari,
        )
    raise ValueError(f"Bilinmeyen ölçü türü: {tur}")


def _kartlar_hesapla(sv, sg):
    tanimlar = (
        ("fiyat", "Tipik fiyat ($)", "medyan", "fiyat", 1.0, "fiyat"),
        ("ucretsiz_pay", "Ücretsiz oyun payı (%)", "sifir_pay", "fiyat", 1.0, "yuzde"),
        ("olumlu_oran", "Tipik olumlu yorum (%)", "medyan", "kalite", 100.0, "yuzde0"),
        ("yorum_sayisi", "Tipik yorum sayısı", "medyan", "populerlik", 1.0, "sayi"),
        ("aylik_pop", "Tipik aylık popülerlik (yorum/ay)", "medyan", "aylik_populerlik", 1.0, "ondalik"),
        ("ort_dil", "Ortalama dil sayısı", "ortalama", "language_count", 1.0, "ondalik"),
        ("ek_paket_pay", "Ek paketli oyun payı (%)", "pozitif_pay", "dlc_count", 1.0, "yuzde"),
    )
    kartlar = []
    for anahtar, etiket, tur, sutun, olcek, bicim in tanimlar:
        sv_st = _olcu_istatistik(sv, tur, sutun, olcek)
        sg_st = _olcu_istatistik(sg, tur, sutun, olcek)
        kartlar.append(dict(
            anahtar=anahtar,
            etiket=etiket,
            bicim=bicim,
            sv=sv_st,
            sg=sg_st,
        ))
    return kartlar


def _turler_hesapla(sv, sg):
    sv_ser = sv["ana_tur"].dropna().map(tr_tur)
    sg_ser = sg["ana_tur"].dropna().map(tr_tur)
    sv_sayim = sv_ser.value_counts()
    sg_sayim = sg_ser.value_counts()
    sv_toplam = int(len(sv_ser))
    sg_toplam = int(len(sg_ser))

    satirlar = []
    for tur in sorted(set(sv_sayim.index) | set(sg_sayim.index)):
        sv_n = int(sv_sayim.get(tur, 0))
        sg_n = int(sg_sayim.get(tur, 0))
        if sv_n + sg_n < TUR_MIN_OYUN:
            continue
        sv_pay = (100.0 * sv_n / sv_toplam) if sv_toplam else 0.0
        sg_pay = (100.0 * sg_n / sg_toplam) if sg_toplam else 0.0
        satirlar.append(dict(
            tur=tur,
            sv_n=sv_n,
            sg_n=sg_n,
            toplam=sv_n + sg_n,
            sv_pay=sv_pay,
            sg_pay=sg_pay,
            fark=sv_pay - sg_pay,
        ))
    satirlar.sort(key=lambda s: (s["fark"], s["tur"]))
    return dict(
        satirlar=satirlar,
        sv_toplam=sv_toplam,
        sg_toplam=sg_toplam,
        min_oyun=TUR_MIN_OYUN,
    )


def _yogunluk_tek(veri, x_kenar, y_kenar):
    gecerli = veri["populerlik"].notna() & veri["populerlik"].gt(0) & veri["kalite"].notna()
    dislanan = int((~gecerli).sum())
    alt = veri.loc[gecerli]
    pop = alt["populerlik"].astype(float).to_numpy()
    kal = alt["kalite"].astype(float).to_numpy() * 100.0
    n = int(len(pop))
    lx = np.log10(pop)
    matris, _, _ = np.histogram2d(lx, kal, bins=[x_kenar, y_kenar])
    pay_matris = (100.0 * matris / n) if n else matris
    med_pop = float(np.median(pop)) if n else np.nan
    med_kal = float(np.median(kal)) if n else np.nan
    return dict(
        n=n,
        dislanan=dislanan,
        adet=matris.T.astype(int).tolist(),
        pay=pay_matris.T.tolist(),
        max_pay=float(pay_matris.max()) if n else 0.0,
        med_pop=med_pop,
        med_lx=float(np.log10(med_pop)) if n and med_pop > 0 else np.nan,
        med_kal=med_kal,
    )


def _yogunluk_hesapla(sv, sg):
    x_kenar = np.linspace(_YOGUNLUK_X_MIN, _YOGUNLUK_X_MAX, _YOGUNLUK_X_BIN + 1)
    y_kenar = np.linspace(_YOGUNLUK_Y_MIN, _YOGUNLUK_Y_MAX, _YOGUNLUK_Y_BIN + 1)
    x_orta = (0.5 * (x_kenar[:-1] + x_kenar[1:])).tolist()
    y_orta = (0.5 * (y_kenar[:-1] + y_kenar[1:])).tolist()

    sv_y = _yogunluk_tek(sv, x_kenar, y_kenar)
    sg_y = _yogunluk_tek(sg, x_kenar, y_kenar)
    ortak_zmax = max(sv_y["max_pay"], sg_y["max_pay"], 1.0)
    return dict(
        x_kenar=x_kenar.tolist(),
        y_kenar=y_kenar.tolist(),
        x_orta=x_orta,
        y_orta=y_orta,
        x_aralik=[_YOGUNLUK_X_MIN, _YOGUNLUK_X_MAX],
        y_aralik=[_YOGUNLUK_Y_MIN, _YOGUNLUK_Y_MAX],
        zmax=ortak_zmax,
        sv=sv_y,
        sg=sg_y,
    )


def _dil_sayim(oyunlar, dil_tablosu):
    appidler = set(oyunlar["appid"].dropna())
    toplam = len(appidler)
    destek = dil_tablosu.loc[dil_tablosu["appid"].isin(appidler), ["appid", "dil"]].drop_duplicates()
    sayim = destek["dil"].value_counts()
    return toplam, sayim


def _diller_hesapla(sv, sg, sv_dil, sg_dil):
    sv_toplam, sv_sayim = _dil_sayim(sv, sv_dil)
    sg_toplam, sg_sayim = _dil_sayim(sg, sg_dil)

    tum_diller = sorted(set(sv_sayim.index) | set(sg_sayim.index))
    kayitlar = {}
    for dil in tum_diller:
        sv_n = int(sv_sayim.get(dil, 0))
        sg_n = int(sg_sayim.get(dil, 0))
        sv_pay = (100.0 * sv_n / sv_toplam) if sv_toplam else 0.0
        sg_pay = (100.0 * sg_n / sg_toplam) if sg_toplam else 0.0
        kayitlar[dil] = dict(
            dil=dil,
            sv_n=sv_n,
            sg_n=sg_n,
            sv_pay=sv_pay,
            sg_pay=sg_pay,
            ort_pay=0.5 * (sv_pay + sg_pay),
            fark=sv_pay - sg_pay,
        )

    en_yaygin = sorted(
        kayitlar.values(),
        key=lambda k: (-k["ort_pay"], -k["sg_pay"], k["dil"]),
    )[:DIL_ILK_N]
    secilen_adlar = [k["dil"] for k in en_yaygin]
    if "Türkçe" in kayitlar and "Türkçe" not in secilen_adlar:
        secilen_adlar.append("Türkçe")

    secilen = [kayitlar[d] for d in secilen_adlar]
    # Yatay dumbbell'da en alttan en üste artan ortalama pay (en üstte İngilizce).
    secilen.sort(key=lambda k: (k["ort_pay"], k["sg_pay"], k["dil"]))
    return dict(
        satirlar=secilen,
        sv_toplam=sv_toplam,
        sg_toplam=sg_toplam,
        turkce=kayitlar.get("Türkçe"),
        ingilizce=kayitlar.get("İngilizce"),
    )


def genel_compute(sv, sg, sv_dil, sg_dil):
    """Steam VR ve Steam Genel karşılaştırmasının dört panel sonuçlarını hesaplar."""
    return dict(
        kartlar=_kartlar_hesapla(sv, sg),
        turler=_turler_hesapla(sv, sg),
        yogunluk=_yogunluk_hesapla(sv, sg),
        diller=_diller_hesapla(sv, sg, sv_dil, sg_dil),
        ozet=dict(sv_n=int(len(sv)), sg_n=int(len(sg))),
        indirim=dict(sv=_indirim_payi(sv), sg=_indirim_payi(sg)),
    )


def _isaretli(deger):
    """Farkı işaretiyle yazar: +3,2 / -1,5 / 0."""
    metin = _sayi(deger, 1)
    return f"+{metin}" if deger > 0 else metin


def _indirim_payi(veri):
    """Toplama günü indirimde olan oyunların yüzdesi (indirim bilgisi olan oyunlar içinde)."""
    if "discount_pct" not in veri:
        return np.nan
    oran = pd.to_numeric(veri["discount_pct"], errors="coerce").dropna()
    return float(100 * oran.gt(0).mean()) if len(oran) else np.nan


def _kart_harita(r):
    return {k["anahtar"]: k for k in r["kartlar"]}


def _fark_kartlari_figure(r):
    kartlar = r["kartlar"]
    fig = make_subplots(
        rows=4,
        cols=2,
        subplot_titles=[*(k["etiket"] for k in kartlar), ""],
        horizontal_spacing=0.10,
        vertical_spacing=0.14,
    )

    for idx, k in enumerate(kartlar):
        satir = idx // 2 + 1
        sutun = idx % 2 + 1
        sv_s, sg_s, bicim = k["sv"], k["sg"], k["bicim"]
        sv_v, sg_v = sv_s["deger"], sg_s["deger"]

        eksen_sira = "" if idx == 0 else str(idx + 1)
        fig.add_shape(
            type="line",
            x0=min(sv_v, sg_v),
            x1=max(sv_v, sg_v),
            y0=0,
            y1=0,
            xref=f"x{eksen_sira}",
            yref=f"y{eksen_sira}",
            line=dict(color="#CBD5E1", width=3),
            layer="below",
        )

        sv_pos = "bottom right" if k["anahtar"] in ("yorum_sayisi", "aylik_pop") else "bottom center"
        for ad, ist, renk, pos in (
            (STEAM_GENEL, sg_s, RENK_GENEL, "top center"),
            (STEAM_VR, sv_s, RENK_VR, sv_pos),
        ):
            val, alt, ust = ist["deger"], ist["alt"], ist["ust"]
            val_txt = _deger_metni(val, bicim)
            alt_txt = _deger_metni(alt, bicim)
            ust_txt = _deger_metni(ust, bicim)
            fig.add_trace(
                go.Scatter(
                    name=ad,
                    legendgroup=ad,
                    showlegend=(idx == 0),
                    x=[val],
                    y=[0],
                    mode="markers+text",
                    marker=dict(color=renk, size=10, line=dict(color="white", width=1.4)),
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=[max(0.0, ust - val)],
                        arrayminus=[max(0.0, val - alt)],
                        color=renk,
                        thickness=2,
                        width=5,
                    ),
                    text=[val_txt],
                    textposition=pos,
                    textfont=dict(size=11.5, color=renk),
                    customdata=[[ad, k["etiket"], val_txt, alt_txt, ust_txt, fmt_sayi(ist["n"], 0)]],
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> · %{customdata[1]}<br>"
                        "Değer: <b>%{customdata[2]}</b><br>"
                        "%95 güven aralığı: %{customdata[3]} – %{customdata[4]}<br>"
                        "Oyun sayısı: %{customdata[5]}<extra></extra>"
                    ),
                ),
                row=satir,
                col=sutun,
            )

        en_alt = min(sv_s["alt"], sg_s["alt"], sv_v, sg_v)
        en_ust = max(sv_s["ust"], sg_s["ust"], sv_v, sg_v)
        genislik = max(en_ust - en_alt, abs(en_ust) * 0.15, 1.0)
        if k["anahtar"] == "olumlu_oran":
            x_min = max(0.0, en_alt - max(3.5, genislik * 0.45))
            x_max = min(100.0, en_ust + max(3.5, genislik * 0.45))
        else:
            x_min = max(0.0, en_alt - genislik * 0.18)
            x_max = en_ust + genislik * 0.22
        if x_max <= x_min:
            x_max = x_min + 1.0

        fig.update_xaxes(
            range=[x_min, x_max],
            nticks=5,
            showgrid=True,
            zeroline=False,
            tickfont=dict(size=11),
            row=satir,
            col=sutun,
        )
        fig.update_yaxes(
            range=[-1.15, 1.15],
            showticklabels=False,
            showgrid=False,
            zeroline=False,
            row=satir,
            col=sutun,
        )

    # 8. boş hücreyi gizle
    fig.update_xaxes(visible=False, row=4, col=2)
    fig.update_yaxes(visible=False, row=4, col=2)

    # Alt panel başlıklarını biraz daha okunur yap
    for ann in fig.layout.annotations:
        ann.font = dict(size=12.5, color="#0F172A")

    kh = _kart_harita(r)
    sv_yorum = _deger_metni(kh["yorum_sayisi"]["sv"]["deger"], "sayi")
    sg_yorum = _deger_metni(kh["yorum_sayisi"]["sg"]["deger"], "sayi")
    baslik(
        fig,
        f"Steam VR’da tipik yorum {sv_yorum}, Steam Genel’de {sg_yorum}; beğeni oranı yakın",
        "Yedi temel göstergede Steam VR ve Steam Genel karşılaştırması (%95 güven aralığıyla)",
    )
    fig.update_layout(
        height=590,
        margin=dict(l=35, r=30, t=105, b=35),
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=1.08,
            yanchor="bottom",
            font=dict(size=12.5),
        ),
    )
    return fig


def _tur_profili_figure(r):
    satirlar = r["turler"]["satirlar"]
    pozitif = [s for s in satirlar if s["fark"] >= 0]
    negatif = [s for s in satirlar if s["fark"] < 0]
    sirali_turler = [s["tur"] for s in satirlar]

    fig = go.Figure()
    for ad, grup, renk in (
        ("Steam VR’da daha yaygın", pozitif, RENK_VR),
        ("Steam Genel’de daha yaygın", negatif, RENK_GENEL),
    ):
        etiketler = [
            (f"+{_sayi(s['fark'], 1)}" if s["fark"] > 0 else _sayi(s["fark"], 1))
            for s in grup
        ]
        custom = [
            [
                s["tur"],
                f"%{_sayi(s['sv_pay'], 1)}",
                fmt_sayi(s["sv_n"], 0),
                f"%{_sayi(s['sg_pay'], 1)}",
                fmt_sayi(s["sg_n"], 0),
                (f"+{_sayi(s['fark'], 1)}" if s["fark"] > 0 else _sayi(s["fark"], 1)),
            ]
            for s in grup
        ]
        fig.add_trace(go.Bar(
            name=ad,
            orientation="h",
            y=[s["tur"] for s in grup],
            x=[s["fark"] for s in grup],
            marker=dict(color=renk),
            text=etiketler,
            textposition="outside",
            cliponaxis=False,
            customdata=custom,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Steam VR payı: %{customdata[1]} (%{customdata[2]} oyun)<br>"
                "Steam Genel payı: %{customdata[3]} (%{customdata[4]} oyun)<br>"
                "Fark (VR − Genel): <b>%{customdata[5]} yüzde puan</b><extra></extra>"
            ),
        ))

    fig.add_vline(x=0, line_color="#334155", line_width=1.6)

    en_neg = satirlar[0] if satirlar else None
    en_poz = satirlar[-1] if satirlar else None
    max_abs = max((abs(s["fark"]) for s in satirlar), default=10.0)
    sinir = max_abs * 1.24

    if en_poz and en_neg:
        sonuc = (
            f"Steam VR’da {en_poz['tur']} (+{_sayi(en_poz['fark'], 1)} puan), "
            f"Steam Genel’de {en_neg['tur']} ({_sayi(abs(en_neg['fark']), 1)} puan) önde"
        )
    else:
        sonuc = "Steam VR ve Steam Genel tür profili karşılaştırması"

    baslik(
        fig,
        sonuc,
        f"En az {r['turler']['min_oyun']} oyunlu ana türlerde Steam VR payı eksi Steam Genel payı (yüzde puan)",
    )
    fig.update_xaxes(
        title_text="Steam VR payı − Steam Genel payı (yüzde puan)",
        range=[-sinir, sinir],
        zeroline=False,
    )
    fig.update_yaxes(
        title_text="",
        categoryorder="array",
        categoryarray=sirali_turler,
    )
    fig.update_layout(
        barmode="overlay",
        height=560,
        margin=dict(l=155, r=40, t=105, b=60),
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=1.06,
            yanchor="bottom",
            font=dict(size=12.5),
        ),
    )
    return fig


def _yogunluk_customdata(veri_y, x_kenar, y_kenar):
    satirlar = []
    for yi in range(len(y_kenar) - 1):
        y_aralik = f"%{y_kenar[yi]:.0f}–%{y_kenar[yi + 1]:.0f}"
        satir = []
        for xi in range(len(x_kenar) - 1):
            x0 = 10.0 ** x_kenar[xi]
            x1 = 10.0 ** x_kenar[xi + 1]
            x_aralik = f"{fmt_sayi(x0, 0)}–{fmt_sayi(x1, 0)}"
            adet = veri_y["adet"][yi][xi]
            pay = veri_y["pay"][yi][xi]
            satir.append([x_aralik, y_aralik, fmt_sayi(adet, 0), f"%{_sayi(pay, 2)}"])
        satirlar.append(satir)
    return satirlar


def _yogunluk_figure(r):
    yog = r["yogunluk"]
    sv_y, sg_y = yog["sv"], yog["sg"]
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[
            f"<b style='color:{RENK_VR}'>{STEAM_VR}</b> ({fmt_sayi(sv_y['n'], 0)} oyun)",
            f"<b style='color:{RENK_GENEL}'>{STEAM_GENEL}</b> ({fmt_sayi(sg_y['n'], 0)} oyun)",
        ],
        horizontal_spacing=0.10,
        shared_yaxes=True,
    )

    paneller = (
        (1, STEAM_VR, sv_y, RENK_VR),
        (2, STEAM_GENEL, sg_y, RENK_GENEL),
    )
    for col, ad, veri_y, renk in paneller:
        custom = _yogunluk_customdata(veri_y, yog["x_kenar"], yog["y_kenar"])
        fig.add_trace(
            go.Heatmap(
                name=ad,
                x=yog["x_orta"],
                y=yog["y_orta"],
                z=veri_y["pay"],
                coloraxis="coloraxis",
                customdata=custom,
                hovertemplate=(
                    f"<b>{ad}</b><br>"
                    "Yorum aralığı: %{customdata[0]}<br>"
                    "Olumlu yorum: %{customdata[1]}<br>"
                    "Oyun: %{customdata[2]} (%{customdata[3]})<extra></extra>"
                ),
            ),
            row=1,
            col=col,
        )

        tipik_pop_txt = _deger_metni(veri_y["med_pop"], "sayi")
        tipik_kal_txt = f"%{_sayi(veri_y['med_kal'], 0)}"
        fig.add_trace(
            go.Scatter(
                name=f"{ad} tipik oyun",
                x=[veri_y["med_lx"]],
                y=[veri_y["med_kal"]],
                mode="markers",
                showlegend=False,
                marker=dict(
                    symbol="diamond",
                    size=13,
                    color=VURGU,
                    line=dict(color="white", width=2),
                ),
                customdata=[[ad, tipik_pop_txt, tipik_kal_txt]],
                hovertemplate=(
                    "<b>%{customdata[0]} · Tipik oyun</b><br>"
                    "Yorum sayısı: <b>%{customdata[1]}</b><br>"
                    "Olumlu yorum: <b>%{customdata[2]}</b><extra></extra>"
                ),
            ),
            row=1,
            col=col,
        )

        eksen_ek = "" if col == 1 else "2"
        fig.add_annotation(
            x=veri_y["med_lx"],
            y=veri_y["med_kal"],
            xref=f"x{eksen_ek}",
            yref=f"y{eksen_ek}",
            text=f"<b>Yorumu olan tipik oyun</b><br>{tipik_pop_txt} yorum · {tipik_kal_txt}",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=1.5,
            arrowcolor="#0F172A",
            ax=55 if col == 1 else -55,
            ay=58,
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor=renk,
            borderwidth=1.2,
            borderpad=4,
            font=dict(size=11.5, color="#0F172A"),
        )

        fig.update_xaxes(
            title_text="Yorum sayısı (log ölçek)",
            range=yog["x_aralik"],
            tickmode="array",
            tickvals=_LOG_TIK_DEGER,
            ticktext=_LOG_TIK_METIN,
            row=1,
            col=col,
        )
        fig.update_yaxes(
            range=yog["y_aralik"],
            ticksuffix="%",
            row=1,
            col=col,
        )

    fig.update_yaxes(title_text="Olumlu yorum oranı (%)", row=1, col=1)

    kat = (sg_y["med_pop"] / sv_y["med_pop"]) if sv_y["med_pop"] > 0 else 0.0
    baslik(
        fig,
        f"Tipik beğeni iki örneklemde de yakın (%{_sayi(sv_y['med_kal'], 0)} ve %{_sayi(sg_y['med_kal'], 0)}); "
        f"yorum sayısı Steam Genel’de {_sayi(kat, 1)} kat sağda",
        "Yorum sayısı ve olumlu yorum oranı yoğunluk ısı haritası · Aynı eksen aralıkları · Yeşil elmas = tipik oyun",
    )
    fig.update_layout(
        height=560,
        margin=dict(l=65, r=85, t=95, b=65),
        coloraxis=dict(
            cmin=0.0,
            cmax=yog["zmax"],
            colorscale=_ISI_SKALA,
            colorbar=dict(
                title=dict(text="Oyun payı (%)", side="right", font=dict(size=12)),
                ticksuffix="%",
                thickness=14,
                len=0.86,
            ),
        ),
    )
    return fig


def _dil_dumbbell_figure(r):
    diller_r = r["diller"]
    satirlar = diller_r["satirlar"]
    dil_adlari = [s["dil"] for s in satirlar]

    fig = go.Figure()

    for idx, s in enumerate(satirlar):
        turkce_mi = s["dil"] == "Türkçe"
        fig.add_shape(
            type="line",
            x0=min(s["sv_pay"], s["sg_pay"]),
            x1=max(s["sv_pay"], s["sg_pay"]),
            y0=s["dil"],
            y1=s["dil"],
            line=dict(color=VURGU if turkce_mi else "#CBD5E1", width=3.2 if turkce_mi else 2.5),
            layer="below",
        )
        if turkce_mi:
            fig.add_shape(
                type="rect",
                x0=0,
                x1=106,
                y0=idx - 0.42,
                y1=idx + 0.42,
                xref="x",
                yref="y",
                fillcolor="rgba(22, 163, 74, 0.09)",
                line=dict(width=0),
                layer="below",
            )

    sv_custom = [
        [
            s["dil"],
            f"%{_sayi(s['sv_pay'], 1)}",
            fmt_sayi(s["sv_n"], 0),
            fmt_sayi(diller_r["sv_toplam"], 0),
            f"%{_sayi(s['sg_pay'], 1)}",
            _isaretli(s["fark"]),
        ]
        for s in satirlar
    ]
    sg_custom = [
        [
            s["dil"],
            f"%{_sayi(s['sg_pay'], 1)}",
            fmt_sayi(s["sg_n"], 0),
            fmt_sayi(diller_r["sg_toplam"], 0),
            f"%{_sayi(s['sv_pay'], 1)}",
            _isaretli(-s["fark"]),
        ]
        for s in satirlar
    ]

    fig.add_trace(go.Scatter(
        name=STEAM_GENEL,
        x=[s["sg_pay"] for s in satirlar],
        y=dil_adlari,
        mode="markers+text",
        marker=dict(color=RENK_GENEL, size=11, line=dict(color="white", width=1.4)),
        text=[
            f"%{_sayi(s['sg_pay'], 1)}" if s["dil"] in ("Türkçe", "İngilizce") else f"%{_sayi(s['sg_pay'], 0)}"
            for s in satirlar
        ],
        textposition="middle right",
        textfont=dict(size=11, color="#334155"),
        customdata=sg_custom,
        hovertemplate=(
            "<b>%{customdata[0]}</b> · Steam Genel<br>"
            "Destekleyen oyun payı: <b>%{customdata[1]}</b> (%{customdata[2]} / %{customdata[3]})<br>"
            "Steam VR payı: %{customdata[4]} · Fark: %{customdata[5]} puan<extra></extra>"
        ),
    ))
    fig.add_trace(go.Scatter(
        name=STEAM_VR,
        x=[s["sv_pay"] for s in satirlar],
        y=dil_adlari,
        mode="markers+text",
        marker=dict(color=RENK_VR, size=11, line=dict(color="white", width=1.4)),
        text=[
            f"%{_sayi(s['sv_pay'], 1)}" if s["dil"] in ("Türkçe", "İngilizce") else f"%{_sayi(s['sv_pay'], 0)}"
            for s in satirlar
        ],
        textposition="middle left",
        textfont=dict(size=11, color="#9A3412"),
        customdata=sv_custom,
        hovertemplate=(
            "<b>%{customdata[0]}</b> · Steam VR<br>"
            "Destekleyen oyun payı: <b>%{customdata[1]}</b> (%{customdata[2]} / %{customdata[3]})<br>"
            "Steam Genel payı: %{customdata[4]} · Fark: %{customdata[5]} puan<extra></extra>"
        ),
    ))

    tr = diller_r["turkce"]
    if tr:
        fig.add_annotation(
            x=tr["sg_pay"] + 8.5,
            y="Türkçe",
            text=f"<b>Türkçe:</b> VR %{_sayi(tr['sv_pay'], 1)} · Genel %{_sayi(tr['sg_pay'], 1)}",
            showarrow=False,
            xanchor="left",
            bgcolor="#F0FDF4",
            bordercolor=VURGU,
            borderwidth=1,
            borderpad=4,
            font=dict(size=11.5, color="#14532D"),
        )
        sonuc = (
            f"İngilizce dışında Steam VR tüm yaygın dillerde geride; "
            f"Türkçe payı Steam Genel’de %{_sayi(tr['sg_pay'], 1)}, Steam VR’da %{_sayi(tr['sv_pay'], 1)}"
        )
    else:
        sonuc = "İngilizce dışında Steam VR tüm yaygın dillerde Steam Genel’in gerisinde"

    baslik(
        fig,
        sonuc,
        f"İki örneklemde en yaygın {DIL_ILK_N} dil ve Türkçe için destekleyen oyun payı (%)",
    )
    fig.update_xaxes(
        title_text="Dili destekleyen oyunların payı (%)",
        range=[-4, 108],
        ticksuffix="%",
        dtick=20,
    )
    fig.update_yaxes(
        title_text="",
        categoryorder="array",
        categoryarray=dil_adlari,
    )
    fig.update_layout(
        height=580,
        margin=dict(l=175, r=35, t=105, b=60),
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=1.06,
            yanchor="bottom",
            font=dict(size=12.5),
        ),
    )
    return fig


def genel_figures(sv, sg, r):
    """Dört bağlam panelinin Plotly figürlerini döndürür."""
    return [
        _fark_kartlari_figure(r),
        _tur_profili_figure(r),
        _yogunluk_figure(r),
        _dil_dumbbell_figure(r),
    ]


def genel_text(r):
    """Dört panel için [(ana_mesaj, nasil_okunur, dikkat)] listesini döndürür."""
    kh = _kart_harita(r)
    sv_yorum = kh["yorum_sayisi"]["sv"]["deger"]
    sg_yorum = kh["yorum_sayisi"]["sg"]["deger"]
    sv_fiyat = kh["fiyat"]["sv"]["deger"]
    sg_fiyat = kh["fiyat"]["sg"]["deger"]
    sv_kal = kh["olumlu_oran"]["sv"]["deger"]
    sg_kal = kh["olumlu_oran"]["sg"]["deger"]
    sv_ucretsiz = kh["ucretsiz_pay"]["sv"]["deger"]
    sg_ucretsiz = kh["ucretsiz_pay"]["sg"]["deger"]
    ucretsiz_kat = (sv_ucretsiz / sg_ucretsiz) if sg_ucretsiz > 0 else 0.0
    yorum_kat = (sg_yorum / sv_yorum) if sv_yorum > 0 else 0.0
    fiyat_yon = "daha pahalı" if sv_fiyat > sg_fiyat else ("daha ucuz" if sv_fiyat < sg_fiyat else "aynı fiyatta")
    m1 = (
        f"Steam VR’da tipik oyun <b>{_deger_metni(sv_yorum, 'sayi')}</b> yorum alıyor, Steam Genel’de "
        f"<b>{_deger_metni(sg_yorum, 'sayi')}</b> (<b>{_sayi(yorum_kat, 1)} kat</b>); tipik fiyat VR’da "
        f"<b>{_deger_metni(sv_fiyat, 'fiyat')}</b>, Genel’de <b>{_deger_metni(sg_fiyat, 'fiyat')}</b>; "
        f"olumlu yorum oranı neredeyse aynı (<b>%{_sayi(sv_kal, 0)}</b> ve <b>%{_sayi(sg_kal, 0)}</b>) ve "
        f"VR’da ücretsiz oyun payı <b>{_sayi(ucretsiz_kat, 1)} kat</b> daha yüksek. "
        f"<b>Yani:</b> Aynı görünürlük dilimindeki VR oyunları genel Steam oyunları kadar beğeniliyor ama "
        f"daha az kişiye ulaşıyor; tipik VR oyunu {fiyat_yon}, ücretsiz VR oyunu ise çok daha yaygın."
    )
    o1 = (
        "Her kutu ayrı bir göstergeyi kendi ölçeğinde gösterir; turuncu nokta Steam VR, "
        "gri nokta Steam Genel değeridir. Noktaların yanındaki ince çizgiler %95 güven aralığını verir."
    )
    ind = r.get("indirim", {})
    d1 = _DIKKAT_ORTAK
    if pd.notna(ind.get("sv", np.nan)) and pd.notna(ind.get("sg", np.nan)):
        d1 = (f"Fiyatlar toplama günündekidir (indirimdeki oyun payı Steam VR’da %{_sayi(ind['sv'], 0)}, "
              f"Steam Genel’de %{_sayi(ind['sg'], 0)}); " + _ORTAK_EK)

    tur_satirlar = r["turler"]["satirlar"]
    en_vr = tur_satirlar[-1]
    ikinci_vr = tur_satirlar[-2]
    en_sg = tur_satirlar[0]
    ikinci_sg = tur_satirlar[1]
    m2 = (
        f"Steam VR kataloğunda <b>{en_vr['tur']}</b> payı Steam Genel’den "
        f"<b>+{_sayi(en_vr['fark'], 1)}</b> puan, <b>{ikinci_vr['tur']}</b> payı "
        f"<b>+{_sayi(ikinci_vr['fark'], 1)}</b> puan daha yüksek; buna karşılık "
        f"<b>{en_sg['tur']}</b> <b>{_sayi(abs(en_sg['fark']), 1)}</b> puan, "
        f"<b>{ikinci_sg['tur']}</b> <b>{_sayi(abs(ikinci_sg['fark']), 1)}</b> puan daha düşük. "
        f"<b>Yani:</b> Steam Genel’e kıyasla VR’da {en_vr['tur']} ve {ikinci_vr['tur']} oyunlarının payı daha "
        f"yüksek; {en_sg['tur']} ve {ikinci_sg['tur']} ise ana akım Steam’de çok daha geniş yer tutuyor, "
        "bu türlerde VR’da rakip görece az."
    )
    o2 = (
        "Sıfırın sağındaki turuncu çubuklar Steam VR’da, solundaki gri çubuklar Steam Genel’de "
        "payı daha yüksek türleri gösterir. Çubuk uzunluğu iki örneklem arasındaki yüzde puan farkıdır."
    )
    d2 = _DIKKAT_ORTAK

    yog = r["yogunluk"]
    sv_y, sg_y = yog["sv"], yog["sg"]
    pop_kat = (sg_y["med_pop"] / sv_y["med_pop"]) if sv_y["med_pop"] > 0 else 0.0
    m3 = (
        f"İki örneklemde de oyunların yoğunlaştığı beğeni düzeyi birbirine yakın "
        f"(Steam VR tipik <b>%{_sayi(sv_y['med_kal'], 0)}</b>, Steam Genel <b>%{_sayi(sg_y['med_kal'], 0)}</b>); "
        f"buna karşılık yorumu olan tipik oyun Steam Genel’de <b>{_sayi(pop_kat, 1)}</b> kat daha çok yorum alıyor "
        f"(<b>{_deger_metni(sg_y['med_pop'], 'sayi')}</b> ve <b>{_deger_metni(sv_y['med_pop'], 'sayi')}</b>). "
        f"<b>Yani:</b> VR oyunları beğenide genel Steam’den geri kalmıyor; fark, benzer beğeni alan bir VR "
        f"oyununun yaklaşık {_sayi(pop_kat, 1)} kat daha az kişiye ulaşması."
    )
    o3 = (
        "Renk koyulaştıkça o bölgedeki oyun payı artar; yatay eksen soldan sağa onar kat büyüyen "
        "yorum sayısını, dikey eksen olumlu yorum yüzdesini gösterir. Yeşil elmaslar tipik oyunu belirtir."
    )
    d3 = (
        f"Yorum sayısı veya beğeni oranı olmayan oyunlar hariç tutulduğu için (Steam VR’da {fmt_sayi(sv_y['dislanan'], 0)}, "
        f"Steam Genel’de {fmt_sayi(sg_y['dislanan'], 0)}) tipik yorum sayısı ilk paneldekinden biraz farklıdır; "
        + _ORTAK_EK
    )

    dil_r = r["diller"]
    ing = dil_r["ingilizce"]
    tr = dil_r["turkce"]
    ing_disi_farklar = [
        s["sg_pay"] - s["sv_pay"]
        for s in dil_r["satirlar"]
        if s["dil"] not in ("İngilizce", "Türkçe")
    ]
    min_fark = min(ing_disi_farklar) if ing_disi_farklar else 0.0
    max_fark = max(ing_disi_farklar) if ing_disi_farklar else 0.0
    m4 = (
        f"İngilizce iki örneklemde de neredeyse tüm oyunlarda var "
        f"(Steam VR <b>%{_sayi(ing['sv_pay'], 1)}</b>, Steam Genel <b>%{_sayi(ing['sg_pay'], 1)}</b>); "
        f"ancak ilk 12’deki diğer dillerde Steam VR <b>{_sayi(min_fark, 0)}–{_sayi(max_fark, 0)}</b> puan geride "
        f"ve Türkçe desteği Steam Genel’de <b>%{_sayi(tr['sg_pay'], 1)}</b> iken Steam VR’da "
        f"<b>%{_sayi(tr['sv_pay'], 1)}</b>. "
        f"<b>Yani:</b> VR oyunları genel Steam oyunlarından daha az dile çevriliyor ve fark Türkçede en "
        f"belirgin (yaklaşık {_sayi(tr['sg_pay'] / tr['sv_pay'], 0) if tr['sv_pay'] else '—'} kat); "
        "Türkçe çeviri yapan bir VR oyunu, kendi pazarında çok daha az rakiple karşılaşır."
    )
    o4 = (
        "Her satır bir dili gösterir; turuncu nokta Steam VR, gri nokta Steam Genel oyunlarının "
        "o dili destekleme yüzdesidir. Tüm çıkış yılları dahildir; dünya haritası ise son tam yılın sonunu gösterir."
    )
    d4 = (
        "Veri oyuncuların ülkesini değil oyunların desteklediği dilleri gösterir; " + _ORTAK_EK
    )

    return [
        (m1, o1, d1),
        (m2, o2, d2),
        (m3, o3, d3),
        (m4, o4, d4),
    ]
