"""Questions 4 and 5: calculations, Plotly figures and text."""

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from vr_lib import FIYAT_KATMANLARI, bootstrap_ci
from vr_style import (
    ETIKET,
    NOTR,
    PLATFORM_RENK,
    VURGU,
    baslik,
    fmt_sayi,
    log_ticks,
)

QUEST, STEAM = "Meta Quest", "Steam"
PLATFORMLAR = (QUEST, STEAM)
STEAM_NOTU = "the Steam data is not the whole store but 2,000 non-VR games drawn at random from its most visible part."
KALITE_ADI = {QUEST: "Star rating (1–5)", STEAM: "Share of positive reviews (%)"}
YAYINCI_GRUPLARI = ("1", "2–3", "4–9", "10+")
YAYINCI_SINIRLARI = [0, 1, 3, 9, np.inf]
YAYINCI_ETIKET = {"1": "1 game", "2–3": "2–3 games", "4–9": "4–9 games", "10+": "10+ games"}
YAYINCI_RENK = {"1": NOTR, "2–3": "#64748B", "4–9": "#0E7490", "10+": VURGU}
YAYINCI_SEMBOL = {"1": "circle", "2–3": "square", "4–9": "triangle-up", "10+": "diamond"}
BUYUK = "10+"
KALITE_BANTLARI = ("Low quality", "Mid quality", "High quality")



def _veriler(mq, sv):
    return ((QUEST, mq), (STEAM, sv))


def _yer(platform):
    return "on Meta Quest" if platform == QUEST else "on Steam"


def _sayi(deger, basamak=2):
    """Number with separators, for hover text and tables."""
    if deger is None or (isinstance(deger, (float, np.floating)) and not np.isfinite(deger)):
        return "—"
    metin = f"{float(deger):,.{basamak}f}"
    if basamak > 0:
        metin = metin.rstrip("0").rstrip(".")
    return metin



def _temiz_ad(ad):
    return " ".join(str(ad).split())



def _kalite_degeri(platform, deger):
    return float(deger) if platform == QUEST else float(deger) * 100.0


def _kalite_metni(platform, deger):
    if deger is None or not np.isfinite(float(deger)):
        return "—"
    val = _kalite_degeri(platform, deger)
    return f"{_sayi(val, 2)} stars" if platform == QUEST else f"{_sayi(val, 1)}%"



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
    """Builds on vr_style.log_ticks and adds 1-2-5 ticks when the range is narrow."""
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
# QUESTION 4 · The big-publisher advantage
# ---------------------------------------------------------------------------

def _q6_etiket_sec(df_buyuk, x_min, x_max, y_min_log, y_max_log, max_etiket=9):
    """Picks the most visible, non-overlapping names among publishers with 4+ games."""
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
    """Deterministic subset of crowded groups, so the animation stays smooth."""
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
    """Publisher bubbles and group median curves for each year (cumulative)."""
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

            # Game-level medians by quality band × publisher group up to that year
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
    """Median monthly popularity, interval and yearly frames by quality band × publisher size."""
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
                KALITE_BANTLARI[0]: f"≤ {_sayi(q33, 1)} stars",
                KALITE_BANTLARI[1]: f"{_sayi(q33, 1)}–{_sayi(q67, 1)} stars",
                KALITE_BANTLARI[2]: f"> {_sayi(q67, 1)} stars",
            }
        else:
            band_aralik[platform] = {
                KALITE_BANTLARI[0]: f"≤ {_sayi(q33 * 100, 1)}%",
                KALITE_BANTLARI[1]: f"{_sayi(q33 * 100, 1)}%–{_sayi(q67 * 100, 1)}%",
                KALITE_BANTLARI[2]: f"> {_sayi(q67 * 100, 1)}%",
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
            med_harita[("High quality", BUYUK)] / med_harita[("High quality", "1")]
        )
        oran_orta[platform] = float(
            med_harita[("Mid quality", BUYUK)] / med_harita[("Mid quality", "1")]
        )
        oran_dusuk[platform] = float(
            med_harita[("Low quality", BUYUK)] / med_harita[("Low quality", "1")]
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
    gruplar = {s["grup"]: s for s in r["satirlar"][platform] if s["band"] == "High quality"}
    tek, buyuk = gruplar["1"], gruplar[BUYUK]
    if buyuk["ci_alt"] > tek["ci_ust"]:
        if kisa:
            return f"big publishers draw {fmt_sayi(r['oran_yuksek'][platform], 1)}× the interest {_yer(platform)}"
        return f"the typical game of a big publisher draws <b>{fmt_sayi(r['oran_yuksek'][platform], 1)} times</b> the interest"
    if tek["ci_alt"] > buyuk["ci_ust"]:
        if kisa:
            return f"one-game publishers draw {fmt_sayi(1 / r['oran_yuksek'][platform], 1)}× the interest {_yer(platform)}"
        return f"the typical game of a one-game publisher draws <b>{fmt_sayi(1 / r['oran_yuksek'][platform], 1)} times</b> the interest"
    return f"no clear gap {_yer(platform)}" if kisa else "the gap is not clear"


def q6_text(r):
    bulgular = [f"{_yer(p)} {_q6_yuksek_sonuc(r, p)}" for p in PLATFORMLAR]
    mesaj = (
        f"We compared highly rated games from publishers with 10 or more titles and from publishers with just one: "
        f"{', while '.join(bulgular)}. "
        "<b>In practice:</b> When you compare interest in similar games, check how many titles their publishers have and whether the ranges on the chart overlap."
    )
    okuma = (
        "In the first chart, Play and the year slider show publishers growing over time, with the best-known names labelled. "
        "Bubble size is the number of games released up to that year, and the lines are the medians of the four publisher groups (1, 2–3, 4–9 and 10+ games) in each quality band; click the legend to show or hide a line. "
        "In the second chart the dots are the monthly interest of the typical game and the lines are 95% confidence intervals."
    )
    dikkat = (
        "Earlier years also use the rating and review counts of 2026; interest was not measured back then. "
        f"On Steam, publisher size is the number of its games in our {fmt_sayi(r['steam_orneklem_adedi'], 0)}-game sample."
    )
    return mesaj, okuma, dikkat


def _q6_animasyon_kare(r, yil):
    """Publisher bubbles and group median curves of both stores for one yearly frame."""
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
    """X axis, quality band lines and band labels for the selected store."""
    x_min, x_max = r["anim"]["x_aralik"][platform]
    q33, q67 = r["esikler"][platform]
    x1, x2 = _kalite_degeri(platform, q33), _kalite_degeri(platform, q67)
    xaxis = dict(
        title=dict(text=f"Publisher's median quality · {KALITE_ADI[platform]}"),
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
    """Animated publisher bubbles by year, switchable between stores, with publisher names."""
    anim = r["anim"]
    yillar = anim["yillar"]
    son_yil = yillar[-1]
    izler = _q6_animasyon_kare(r, son_yil)

    hover_yayinci = (
        "<b>%{customdata[0]}</b> · %{customdata[1]}<br>"
        "Up to %{customdata[2]}: <b>%{customdata[4]} games</b> (%{customdata[3]})<br>"
        "Median quality: %{customdata[5]}<br>"
        "Typical game, monthly interest: %{customdata[6]}<br>"
        "Best-known game: %{customdata[7]}"
        "<extra></extra>"
    )
    hover_medyan = (
        "<b>%{customdata[0]} · median of %{customdata[2]} (%{customdata[1]})</b><br>"
        "Quality band: %{customdata[3]}<br>"
        "Typical game, monthly interest: %{customdata[4]}<br>"
        "Based on: %{customdata[5]} games · %{customdata[6]} publishers"
        "<extra></extra>"
    )

    iz_sayisi = len(YAYINCI_GRUPLARI) * 2
    gorunum = {
        "1": dict(opacity=0.32, line=dict(width=0), ad="1 game", mode="markers"),
        "2–3": dict(opacity=0.55, line=dict(width=0.9, color="white"), ad="2–3 games", mode="markers"),
        "4–9": dict(opacity=0.75, line=dict(width=1.2, color="white"), ad="4–9 games", mode="markers+text"),
        BUYUK: dict(opacity=0.88, line=dict(width=1.4, color="white"), ad="10+ games (big publisher)",
                    mode="markers+text"),
    }
    medyan_gorunum = {
        "1": dict(ad="Median, 1 game", dash="dash", width=2.2, symbol="circle", size=8, lg="med1"),
        "2–3": dict(ad="Median, 2–3 games", dash="dot", width=2.4, symbol="square", size=8, lg="med23"),
        "4–9": dict(ad="Median, 4–9 games", dash="dashdot", width=2.6, symbol="triangle-up", size=9, lg="med49"),
        BUYUK: dict(ad="Median, 10+ games", dash="solid", width=3.0, symbol="diamond", size=11, lg="med10"),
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
        # Last four traces: median curves of every publisher group by quality band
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
            title=dict(text="Click to show or hide: ", font=dict(size=11, color="#475569")),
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
                    dict(label="▶ Play", method="animate", args=[None, dict(hareket, fromcurrent=False)]),
                    dict(label="⏸ Pause", method="animate", args=[[None], bekle]),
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
            currentvalue=dict(prefix="Year (cumulative): ", font=dict(size=13, color="#0F172A")),
            x=0.0, len=1.0, y=-0.10, yanchor="top", pad=dict(t=12),
            transition=dict(duration=550),
            steps=[dict(label=str(yil), method="animate", args=[[str(yil)], hareket]) for yil in yillar],
        )],
    )
    _fig_baslik(
        fig,
        kisa_baslik,
        f"Publishers by quality and monthly interest ({yillar[0]}–{son_yil}, cumulative; bubble size = number of games)",
    )
    # The eight-item legend may wrap onto two lines, so the title is pinned to the top with extra space
    fig.update_layout(
        title=dict(y=1, yref="container", yanchor="top", pad=dict(t=34)),
        height=730,
        margin=dict(t=235),
    )
    fig.update_layout(updatemenus=[
        fig.layout.updatemenus[0],
        dict(fig.layout.updatemenus[1].to_plotly_json(), y=1.24),
    ])
    return fig


def _q6_statik_ozet(r, kisa_baslik):
    """Dot-and-range chart: quality band × publisher size, stores side by side, 95% intervals."""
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
                        "Quality band: %{customdata[1]} (%{customdata[2]})<br>"
                        "Typical game, monthly interest: %{customdata[4]}<br>"
                        "95% confidence interval: [%{customdata[5]}, %{customdata[6]}]<br>"
                        "Based on: %{customdata[7]} games · %{customdata[8]} publishers"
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
            title_text="Quality band (thirds within each store)",
            row=1, col=col_i,
        )
        eksen_adi = ETIKET["aylik_populerlik"] if col_i == 1 else None
        fig.update_yaxes(**_log_eksen(y_alt, y_ust, eksen_adi), row=1, col=col_i)

        yuksek_5 = tablo.loc[tablo["band"].eq("High quality") & tablo["grup"].eq(BUYUK)].iloc[0]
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
        "Monthly interest of the typical game by quality band and publisher size (95% confidence interval)",
    )
    grup_filtre_butonlari = [
        dict(label="All publisher groups", method="restyle", args=[{"visible": [True, True, True, True] * 2}]),
        dict(label="Hide 10+ games", method="restyle", args=[{"visible": [True, True, True, "legendonly"] * 2}]),
        dict(label="Hide 1 game", method="restyle", args=[{"visible": ["legendonly", True, True, True] * 2}]),
        dict(label="Only 4–9 and 10+ games", method="restyle", args=[{"visible": ["legendonly", "legendonly", True, True] * 2}]),
    ]
    fig.update_layout(
        height=560,
        margin=dict(l=72, r=32, t=168, b=82),
        legend=dict(
            title=dict(text="Click to show or hide: ", font=dict(size=11, color="#475569")),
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
    """Animated publisher map and the summary chart with 95% intervals."""
    kisa_baslik = "Highly rated games: " + ", ".join(
        _q6_yuksek_sonuc(r, p, kisa=True) for p in PLATFORMLAR
    )
    return [_q6_animasyon(r, kisa_baslik), _q6_statik_ozet(r, kisa_baslik)]


# ---------------------------------------------------------------------------
# QUESTION 5 · Does the store page matter?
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
    """Popularity ratios of store page features, adjusted for release year and price tier."""
    mq_desc_med = float(mq["Desc_Chars"].median())
    mq_ss_med = float(mq["Screenshot_Count"].median())
    sv_ss_med = float(sv["screenshot_count"].median())
    sv_mv_med = float(sv["movie_count"].median())
    sv_dc_med = float(sv["desc_chars"].median())

    sinyaller = {
        QUEST: (
            ("Has a trailer", _bayrak(mq["Promo_Videos_Count"], mq["Promo_Videos_Count"].gt(0))),
            (f"At least {fmt_sayi(mq_ss_med, 0)} screenshots", _bayrak(mq["Screenshot_Count"], mq["Screenshot_Count"].ge(mq_ss_med))),
            (f"Long description (> {fmt_sayi(mq_desc_med, 0)} characters)", _bayrak(mq["Desc_Chars"], mq["Desc_Chars"].gt(mq_desc_med))),
            ("Has an official website", _bayrak(mq["Has_Website"], mq["Has_Website"].eq(True))),
            ("Has a free trial", _bayrak(mq["Has_Free_Trial"], mq["Has_Free_Trial"].eq(True))),
            ("Mixed reality (MR)", _bayrak(mq["mr"], mq["mr"].eq(1))),
        ),
        STEAM: (
            (f"Many screenshots (> {fmt_sayi(sv_ss_med, 0)})", _bayrak(sv["screenshot_count"], sv["screenshot_count"].gt(sv_ss_med))),
            (f"More than one video (> {fmt_sayi(sv_mv_med, 0)})", _bayrak(sv["movie_count"], sv["movie_count"].gt(sv_mv_med))),
            (f"Long description (> {fmt_sayi(sv_dc_med, 0)} characters)", _bayrak(sv["desc_chars"], sv["desc_chars"].gt(sv_dc_med))),
            ("More than one language", _bayrak(sv["language_count"], sv["language_count"].gt(1))),
            ("Has an official website", _bayrak(sv["has_website"], sv["has_website"].eq(True))),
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
        return f"No store page effect could be measured for {platform}"
    yer = platform
    kat = fmt_sayi(en["oran"], 1)
    sinyal = en["sinyal"]
    if sinyal == "Has a trailer":
        ifade = "games with a trailer"
    elif sinyal.startswith("Many screenshots"):
        ifade = "games with many screenshots"
    elif sinyal.startswith("More than one video"):
        ifade = "games with more than one video"
    elif sinyal.startswith("Long description"):
        ifade = "games with a long description"
    elif sinyal == "More than one language":
        ifade = "games in more than one language"
    elif sinyal == "Has an official website":
        ifade = "games with an official website"
    else:
        ifade = f"games with “{sinyal.lower()}”"
    return f"On {yer}, {ifade} draw {kat} times the interest"


def q7_text(r):
    mq_d = r["en_guclu"][QUEST]
    sv_d = r["en_guclu"][STEAM]
    if mq_d is not None and sv_d is not None:
        mesaj = (
            f"Among games of the same release year and price range: "
            f"{_q7_sonuc_basligi(QUEST, mq_d).replace('On ', 'on ', 1).replace(fmt_sayi(mq_d['oran'], 1) + ' times', '<b>' + fmt_sayi(mq_d['oran'], 1) + ' times</b>')}; "
            f"{_q7_sonuc_basligi(STEAM, sv_d).replace('On ', 'on ', 1).replace(fmt_sayi(sv_d['oran'], 1) + ' times', '<b>' + fmt_sayi(sv_d['oran'], 1) + ' times</b>')}. "
            "<b>In practice:</b> While preparing your store page, look at which of these elements similar games in the same store use."
        )
    else:
        mesaj = (
            "There were not enough comparable games to measure the effect of the store page. "
            "<b>In practice:</b> This sample does not vary enough to compare store page features."
        )
    okuma = (
        "Each bar divides the interest in the typical game with that feature by the interest in one without it, "
        "among games of the same year and price tier, with a 95% confidence interval. "
        "To the right of the thick 1× line means more interest."
    )
    dikkat = (
        "This is an association: popular games may simply add more videos and images. Also, "
        + STEAM_NOTU
    )
    return mesaj, okuma, dikkat


def q7_figures(mq, sv, r):
    """Horizontal ratio bars with error bars and a store menu."""
    fig = go.Figure()
    butonlar = []
    annot_map = {}
    xrange_map = {}
    baslik_map = {}
    alt_metin = "Ratio of monthly interest among games of the same release year and price tier (95% confidence interval)"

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
                    "Ratio within year and price tier: <b>%{customdata[2]}×</b> [%{customdata[3]}×, %{customdata[4]}×]<br>"
                    "Overall ratio: %{customdata[5]}×<br>"
                    "Compared: %{customdata[6]} games with, %{customdata[7]} without (%{customdata[8]} groups)"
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
                text="<b>1×</b> = no difference · Right: more interest →",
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
                text=f"Largest gap: <b>{fmt_sayi(en['oran'], 1)}×</b>",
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
                    f"Not comparable, because almost every {platform} game has it: "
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
        title_text="Ratio of monthly interest (with ÷ without, same year and price tier)",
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


