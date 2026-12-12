"""Questions 1–3: calculations, Plotly figures and text."""

from html import escape
from math import erfc, log10, sqrt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from vr_lib import FIYAT_KATMANLARI, bootstrap_ci
from vr_style import ETIKET, NOTR, PLATFORM_RENK, baslik, log_ticks, tr_tur

QUEST, STEAM = "Meta Quest", "Steam"
PLATFORMLAR = (QUEST, STEAM)
KALITE_ADI = {QUEST: "Star rating (1–5)", STEAM: "Share of positive reviews (%)"}
Q3_GRUPLAR = ("ucretsiz_tumu", "ucretsiz_ilk10", "ucretli_tumu", "ucretli_ilk10")
Q3_GRUP_ADI = {
    "ucretsiz_tumu": "Typical free games",
    "ucretsiz_ilk10": "Top 10% of free games",
    "ucretli_tumu": "Typical paid games",
    "ucretli_ilk10": "Top 10% of paid games",
}
Q3_EKSEN_ADI = {
    "ucretsiz_tumu": "Typical<br>free games",
    "ucretsiz_ilk10": "Top 10% of<br>free games",
    "ucretli_tumu": "Typical<br>paid games",
    "ucretli_ilk10": "Top 10% of<br>paid games",
}
Q3_EN_AZ_OYUN = 10


def _sayi(deger, basamak=2):
    """Unabbreviated number with separators, for hover text."""
    metin = f"{deger:,.{basamak}f}"
    if basamak:
        metin = metin.rstrip("0").rstrip(".")
    return metin


def _kalite_degeri(platform, deger):
    return deger if platform == QUEST else deger * 100


def _kalite_metni(platform, deger, basamak=2):
    metin = _sayi(_kalite_degeri(platform, deger), basamak)
    return metin if platform == QUEST else f"{metin}%"


def _veriler(mq, sv):
    return ((QUEST, mq), (STEAM, sv))


def _yer(platform):
    return "on Meta Quest" if platform == QUEST else "on Steam"


def _fig_baslik(fig, mesaj, alt):
    sonuc = mesaj.split(" <b>In practice:</b>", 1)[0]
    return baslik(fig, sonuc.replace("<b>", "").replace("</b>", ""), alt)


def _ok(fig, x, y, metin, **ayar):
    fig.add_annotation(**dict(
        dict(x=x, y=y, text=metin, showarrow=True, arrowhead=2, arrowcolor=NOTR,
             ax=45, ay=-35, bgcolor="rgba(255,255,255,0.94)", borderpad=3),
        **ayar,
    ))


Q3_ILK_YIL = 2019  # first year of the Meta Quest catalogue; the animation starts here


def _q3_gruplar(veri):
    """Median and 95% bootstrap interval of two metrics, for all free/paid games and the top 10% of each."""
    alt_kumeler = {}
    for on_ek, ucretsiz in (("ucretsiz", True), ("ucretli", False)):
        parca = veri.loc[veri["ucretsiz"].eq(ucretsiz).fillna(False)]
        alt_kumeler[f"{on_ek}_tumu"] = parca
        pop = parca["aylik_populerlik"]
        esik = pop.quantile(0.90)
        alt_kumeler[f"{on_ek}_ilk10"] = parca.loc[pop.ge(esik).fillna(False)]

    sonuc = {}
    for metrik in ("aylik_populerlik", "kalite"):
        gruplar = {}
        for grup in Q3_GRUPLAR:
            seri = alt_kumeler[grup][metrik].dropna().to_numpy(dtype=float)
            if len(seri):
                alt, ust = bootstrap_ci(seri, np.median)
                gruplar[grup] = dict(n=len(seri), medyan=float(np.median(seri)), alt=alt, ust=ust)
        sonuc[metrik] = gruplar
    return sonuc


def q3_compute(mq, sv):
    """Median and 95% bootstrap interval for all free/paid games and the top 10% of each.

    `anim` repeats the calculation for each year using games released up to that year;
    the last frame is the result for the full data.
    """
    sonuc = {platform: _q3_gruplar(veri) for platform, veri in _veriler(mq, sv)}
    son_yil = max(int(v["cikis_yili"].max()) for _, v in _veriler(mq, sv))
    yillar = list(range(Q3_ILK_YIL, son_yil + 1))
    kareler = {}
    for yil in yillar:
        kareler[yil] = {}
        for platform, veri in _veriler(mq, sv):
            if yil == son_yil and veri["cikis_yili"].notna().all():
                kareler[yil][platform] = sonuc[platform]
            else:
                kareler[yil][platform] = _q3_gruplar(veri.loc[veri["cikis_yili"].le(yil).fillna(False)])
    sonuc["anim"] = dict(yillar=yillar, kareler=kareler)
    return sonuc


def _q3_liderler(gruplar):
    yeterli = {m: g for m, g in gruplar.items() if g["n"] >= Q3_EN_AZ_OYUN}
    en_yuksek = max((g["medyan"] for g in yeterli.values()), default=None)
    return [m for m, g in yeterli.items() if g["medyan"] == en_yuksek]


def _q3_deger(platform, metrik, deger, basamak=1):
    return _sayi(deger, basamak) if metrik == "aylik_populerlik" else _kalite_metni(platform, deger, basamak)


def _q3_mesaj(r, metrik, kisa=False):
    mq_g = r[QUEST][metrik]
    sv_g = r[STEAM][metrik]
    mq_u10 = _q3_deger(QUEST, metrik, mq_g["ucretsiz_ilk10"]["medyan"])
    mq_p10 = _q3_deger(QUEST, metrik, mq_g["ucretli_ilk10"]["medyan"])
    sv_u10 = _q3_deger(STEAM, metrik, sv_g["ucretsiz_ilk10"]["medyan"])
    sv_p10 = _q3_deger(STEAM, metrik, sv_g["ucretli_ilk10"]["medyan"])
    if kisa:  # chart titles have room for one line only
        ad = "monthly interest" if metrik == "aylik_populerlik" else "quality"
        return (f"Top 10% by {ad}: free {mq_u10} vs paid {mq_p10} on Quest, "
                f"free {sv_u10} vs paid {sv_p10} on Steam")
    if metrik == "aylik_populerlik":
        return (
            f"Free games lead the top 10%: <b>{mq_u10}</b> ratings/month on Meta Quest (paid: <b>{mq_p10}</b>) "
            f"and <b>{sv_u10}</b> reviews/month on Steam (paid: <b>{sv_p10}</b>)."
        )
    return (
        f"Quality in the top 10%: free games lead on Meta Quest (<b>{mq_u10}</b>; paid <b>{mq_p10}</b>), "
        f"paid games on Steam (<b>{sv_p10}</b>; free <b>{sv_u10}</b>)."
    )


def q3_text(r):
    mesaj = _q3_mesaj(r, "aylik_populerlik")
    mq_g = r[QUEST]["aylik_populerlik"]
    sv_g = r[STEAM]["aylik_populerlik"]
    mq_ut = _q3_deger(QUEST, "aylik_populerlik", mq_g["ucretsiz_tumu"]["medyan"])
    mq_pt = _q3_deger(QUEST, "aylik_populerlik", mq_g["ucretli_tumu"]["medyan"])
    sv_ut = _q3_deger(STEAM, "aylik_populerlik", sv_g["ucretsiz_tumu"]["medyan"])
    sv_pt = _q3_deger(STEAM, "aylik_populerlik", sv_g["ucretli_tumu"]["medyan"])
    sv_u10_n = sv_g["ucretsiz_ilk10"]["n"]
    yani = (
        "A free game that reaches the top 10% draws far more monthly interest. "
        "Among typical games the order changes by store: paid titles are ahead on Meta Quest, and on Steam the most popular paid games "
        "also keep a higher satisfaction score."
    )
    return (
        f"{mesaj} Among typical games, paid ones lead on Meta Quest (<b>{mq_pt}</b>; free <b>{mq_ut}</b>) "
        f"and free ones on Steam (<b>{sv_ut}</b>; paid <b>{sv_pt}</b>). <b>In practice:</b> {yani}",
        "The dot is the typical game of the group and the horizontal line is its plausible range. "
        "Use Play or the year slider to see how the groups change as games are added year by year; the last year holds the full data. "
        "The top 10% are the games with the highest monthly interest within their own free or paid group.",
        "Earlier years also use the rating and review counts of 2026; interest was not measured back then. In early years some very wide ranges run past the edge of the chart. "
        f"The Steam figures come from a sample, and its top 10% of free games holds only {sv_u10_n} titles, so that range is wider.",
    )


def _q3_izler(gruplar, platform, metrik, gorunur=None):
    """Returns two traces for a store and metric: groups with enough games, and small (grey) groups.

    Trace count and positions are the same in every yearly frame; a missing group stays empty (x=None).
    """
    aylik = metrik == "aylik_populerlik"
    liderler = set(_q3_liderler(gruplar))
    olcek = 100 if not aylik and platform == STEAM else 1
    metin = _sayi if aylik else (lambda deger: _kalite_metni(platform, deger))
    izler = []
    for az_oyun in (False, True):
        renk = "#CBD5E1" if az_oyun else PLATFORM_RENK[platform]
        x, etiket, arti, eksi, custom = [], [], [], [], []
        for m in Q3_GRUPLAR:
            g = gruplar.get(m)
            if g is None or (g["n"] < Q3_EN_AZ_OYUN) != az_oyun:
                x.append(None); etiket.append(""); arti.append(0); eksi.append(0)
                custom.append(["", "", "", "", ""])
                continue
            deger = _q3_deger(platform, metrik, g["medyan"], 1)
            x.append(g["medyan"] * olcek)
            etiket.append(f"<b>{deger}</b>" if m in liderler else deger)
            arti.append(max(0, g["ust"] - g["medyan"]) * olcek)
            eksi.append(max(0, g["medyan"] - g["alt"]) * olcek)
            custom.append([Q3_GRUP_ADI[m], metin(g["medyan"]), metin(g["alt"]), metin(g["ust"]),
                           _sayi(g["n"], 0) + (" · few games" if az_oyun else "")])
        izler.append(go.Scatter(
            x=x, y=list(range(len(Q3_GRUPLAR))),
            mode="markers+text", showlegend=False,
            text=etiket, textposition="top center",
            textfont=dict(size=11, color="#0F172A"),
            marker=dict(
                color=renk,
                size=[13 if m.endswith("_ilk10") else 11 for m in Q3_GRUPLAR],
                symbol=["diamond" if m.endswith("_ilk10") else "circle" for m in Q3_GRUPLAR],
            ),
            error_x=dict(type="data", symmetric=False, color=renk, array=arti, arrayminus=eksi),
            customdata=custom,
            hovertemplate=f"<b>{platform} · %{{customdata[0]}}</b><br>Typical game: %{{customdata[1]}}"
                          "<br>95% confidence interval: %{customdata[2]} – %{customdata[3]}"
                          "<br>Games: %{customdata[4]}<extra></extra>",
        ))
        if gorunur is not None:  # frames must not touch visibility, so the menu choice is kept
            izler[-1].visible = gorunur
    return izler


def _q3_kare(kare):
    """All traces of one yearly frame (metric × store × [enough, few games]), always in the same order."""
    izler = []
    for metrik in ("aylik_populerlik", "kalite"):
        for platform in PLATFORMLAR:
            izler.extend(_q3_izler(kare[platform][metrik], platform, metrik))
    return izler


def q3_figures(mq, sv, r):
    fig = make_subplots(rows=1, cols=2, subplot_titles=PLATFORMLAR, horizontal_spacing=0.29)
    panel_adlari = [a.to_plotly_json() for a in fig.layout.annotations]
    anim = r.get("anim") or dict(yillar=[], kareler={})
    yillar = anim["yillar"]
    tum_kareler = [anim["kareler"][y] for y in yillar] or [r]
    secimler = []
    alt_baslik = (
        "Typical games and the top 10%, free against paid · "
        "slider: games released up to that year · grey: fewer than 10 games"
    )
    for metrik, menu_adi in (("aylik_populerlik", "Monthly popularity"), ("kalite", "Quality")):
        baslangic = len(fig.data)
        eksenler = {}
        aylik = metrik == "aylik_populerlik"
        for kolon, platform in enumerate(PLATFORMLAR, 1):
            for iz in _q3_izler(r[platform][metrik], platform, metrik, gorunur=aylik):
                fig.add_trace(iz, row=1, col=kolon)
            ek = "" if kolon == 1 else str(kolon)
            # Axes are fixed across years so the last year's interval and every median fit.
            # Very wide intervals of small groups in early years can run off the axis.
            ust = max(
                max((g["ust"] for g in r[platform][metrik].values()), default=1),
                1.1 * max((g["medyan"] for k in tum_kareler for g in k[platform][metrik].values()), default=1),
            )
            aralik = [-ust * 0.04, max(ust * 1.18, 0.1)] if aylik else (
                [3.5, 5.1] if platform == QUEST else [60, 102]
            )
            eksenler[f"xaxis{ek}.range"] = aralik
            eksenler[f"xaxis{ek}.title.text"] = ETIKET["aylik_populerlik"] if aylik else KALITE_ADI[platform]
        title = _fig_baslik(go.Figure(), _q3_mesaj(r, metrik, kisa=True), alt_baslik).layout.title
        layout = dict(eksenler, title=title.to_plotly_json(), annotations=panel_adlari)
        secimler.append((menu_adi, baslangic, len(fig.data), layout))
    ilk = secimler[0][3]
    for kolon, ek in enumerate(("", "2"), 1):
        fig.update_xaxes(range=ilk[f"xaxis{ek}.range"], title_text=ilk[f"xaxis{ek}.title.text"], row=1, col=kolon)
        fig.update_yaxes(
            range=[len(Q3_GRUPLAR) - 0.4, -0.6], tickmode="array",
            tickvals=list(range(len(Q3_GRUPLAR))), ticktext=[Q3_EKSEN_ADI[m] for m in Q3_GRUPLAR],
            tickfont=dict(size=11), automargin=True, row=1, col=kolon,
        )
        fig.add_hline(y=1.5, line_dash="dot", line_color="#CBD5E1", line_width=1, row=1, col=kolon)
    fig.update_layout(title=ilk["title"], annotations=ilk["annotations"], margin=dict(t=125), height=600)

    metrik_menusu = dict(
        buttons=[
            dict(label=ad, method="update",
                 args=[dict(visible=[a <= j < b for j in range(len(fig.data))]), layout])
            for ad, a, b, layout in secimler
        ],
        x=1, xanchor="right", y=1.02, yanchor="bottom",
    )
    frames = [
        go.Frame(name=str(yil), data=_q3_kare(anim["kareler"][yil]), traces=list(range(len(fig.data))))
        for yil in yillar
    ]
    if frames:
        _animasyon(fig, frames, platform_menusu=metrik_menusu)
        fig.update_layout(sliders=[dict(
            fig.layout.sliders[0].to_plotly_json(),
            currentvalue=dict(prefix="Games released up to: "),
        )])
    else:
        fig.update_layout(updatemenus=[metrik_menusu])
    return [fig]


def _yillar(mq, sv):
    mevcut = {int(yil) for _, veri in _veriler(mq, sv) for yil in veri["cikis_yili"].dropna().unique()}
    return list(range(min(mevcut), max(mevcut) + 1)) if mevcut else []


def _animasyon(fig, frames, platform_menusu=None):
    if not frames:
        return
    fig.frames = frames
    hareket = dict(mode="immediate", frame=dict(duration=700, redraw=True),
                   transition=dict(duration=700))
    bekle = dict(mode="immediate", frame=dict(duration=0, redraw=False),
                 transition=dict(duration=0))
    dugmeler = dict(
        type="buttons", direction="right", showactive=False, x=0, y=-0.22,
        xanchor="left", yanchor="top",
        buttons=[
            dict(label="▶ Play", method="animate", args=[None, dict(hareket, fromcurrent=False)]),
            dict(label="⏸ Pause", method="animate", args=[[None], bekle]),
        ],
    )
    menu = [dugmeler] if platform_menusu is None else [dugmeler, platform_menusu]
    fig.update_layout(
        updatemenus=menu,
        sliders=[dict(
            active=len(frames) - 1, currentvalue=dict(prefix="Year: "),
            x=0, len=1, y=-0.11, yanchor="top", pad=dict(t=14), transition=dict(duration=700),
            steps=[dict(label=kare.name, method="animate", args=[[kare.name], hareket]) for kare in frames],
        )],
        margin=dict(b=155),
    )


def _q4_p_degeri(ilk, son):
    """Two-sided two-sample z test with a pooled share, for the share of free games."""
    x1, x2 = ilk["adetler"]["Free"], son["adetler"]["Free"]
    n1, n2 = ilk["toplam"], son["toplam"]
    ortak_pay = (x1 + x2) / (n1 + n2)
    hata = sqrt(ortak_pay * (1 - ortak_pay) * (1 / n1 + 1 / n2))
    return erfc(abs(x2 / n2 - x1 / n1) / (hata * sqrt(2))) if hata else 1.0


def q4_compute(mq, sv):
    """Counts price tiers among games with a known price, by release year."""
    yillar = _yillar(mq, sv)
    kismi_yil = None
    if "collected_at" in sv:
        toplama = pd.to_datetime(sv["collected_at"], utc=True).max()
        if pd.notna(toplama) and (toplama.month, toplama.day) != (12, 31):
            kismi_yil = toplama.year
    paylar = {}
    for platform, veri in _veriler(mq, sv):
        sayim = veri.groupby(["cikis_yili", "fiyat_katmani"], observed=True).size()
        paylar[platform] = {}
        for yil in yillar:
            adetler = {katman: int(sayim.get((yil, katman), 0)) for katman in FIYAT_KATMANLARI}
            toplam = sum(adetler.values())
            if toplam:
                paylar[platform][yil] = dict(
                    toplam=toplam, adetler=adetler, yuzdeler={k: 100 * n / toplam for k, n in adetler.items()},
                )
    animasyon_yillari = sorted(paylar[QUEST].keys() & paylar[STEAM].keys())
    ortak = [yil for yil in animasyon_yillari if yil != kismi_yil]
    degisimler = {
        p: paylar[p][ortak[-1]]["yuzdeler"]["Free"] - paylar[p][ortak[0]]["yuzdeler"]["Free"]
        for p in PLATFORMLAR
    } if len(ortak) >= 2 else {}
    p_degerleri = {p: _q4_p_degeri(paylar[p][ortak[0]], paylar[p][ortak[-1]])
                   for p in degisimler}
    return dict(yillar=yillar, paylar=paylar, ortak=ortak, degisimler=degisimler, p_degerleri=p_degerleri,
                animasyon_yillari=animasyon_yillari, kismi_yil=kismi_yil)


def _q4_baslik(r):
    """Short title that fits the chart; details go in the finding box."""
    parcalar = []
    for platform, fark in r["degisimler"].items():
        if r["p_degerleri"][platform] < 0.05:
            parcalar.append(f"{'up' if fark > 0 else 'down'} {_sayi(abs(fark), 1)} points {_yer(platform)}")
        else:
            parcalar.append(f"no clear trend {_yer(platform)}")
    return "Share of free games: " + (", ".join(parcalar) or "not enough years to compare")


def q4_text(r):
    bulgular = []
    for platform, fark in r["degisimler"].items():
        yer = _yer(platform)
        if r["p_degerleri"][platform] < 0.05:
            yon = "rose" if fark > 0 else "fell"
            bulgular.append(f"{yer} the free share {yon} by <b>{_sayi(abs(fark), 1)} percentage points</b>")
        else:
            paylar = [r["paylar"][platform][yil]["yuzdeler"]["Free"] for yil in r["ortak"]]
            aralik = f"{_sayi(min(paylar), 1)}% and {_sayi(max(paylar), 1)}%"
            bulgular.append(f"{yer} the free share shows no clear trend, moving between <b>{aralik}</b>")
    mesaj = (
        f"In the full years covered by both stores (<b>{r['ortak'][0]}–{r['ortak'][-1]}</b>), {', while '.join(bulgular)}."
        if bulgular else "At least two shared full years are needed to compare the free share."
    )
    yani = (
        "When you price a Meta Quest game, expect more of the new releases around it to be free."
        if r["p_degerleri"].get(QUEST, 1) < 0.05 and r["degisimler"][QUEST] > 0 else
        "When you price a game, look at each store's share of free releases separately."
    )
    return (
        mesaj + " <b>In practice:</b> " + yani,
        "The slider shows the price mix of one release year; the lines show the share of free games year by year."
        + (" The shaded area is a year whose data was collected before it ended." if r["kismi_yil"] in r["yillar"] else ""),
        "Shares use the 2026 list price of the games released each year, so a game that launched as paid may have turned free since. "
        f"The trend was tested by comparing {r['ortak'][0]} with {r['ortak'][-1]} only." if r["ortak"] else
        "Shares use the 2026 list price of the games released each year.",
    )


def _q4_kare(r, yil):
    izler = []
    for katman in FIYAT_KATMANLARI:
        y, bilgi = [], []
        for platform in PLATFORMLAR:
            veri = r["paylar"][platform].get(yil)
            y.append(veri["yuzdeler"][katman] if veri else None)
            bilgi.append([
                _sayi(veri["adetler"][katman]), _sayi(veri["toplam"]), _sayi(y[-1]),
            ] if veri else ["—", "—", "—"])
        izler.append(go.Bar(x=list(PLATFORMLAR), y=y, customdata=bilgi))
    return izler


def _q4_animasyon(r):
    yillar = r["animasyon_yillari"]
    secili_yil = yillar[-1] if yillar else None
    fig = go.Figure(_q4_kare(r, secili_yil))
    renkler = ("#DCE7F3", "#9AB8DA", "#527AAA", "#203A60")
    for iz, katman, renk in zip(fig.data, FIYAT_KATMANLARI, renkler):
        iz.update(
            name=katman, marker_color=renk,
            hovertemplate=f"<b>%{{x}} · {escape(katman)}</b><br>Share: %{{customdata[2]}}%"
                          "<br>Games: %{customdata[0]} / %{customdata[1]}<extra></extra>",
        )
    frames = []
    for yil in yillar:
        uyarilar = []
        if yil == r["kismi_yil"]:
            uyarilar.append(dict(x=1, y=1.04, xref="paper", yref="paper", xanchor="right",
                                 text=f"{yil} · Partial year", showarrow=False))
        frames.append(go.Frame(name=str(yil), data=_q4_kare(r, yil), layout=dict(annotations=uyarilar)))
    if frames:
        fig.update_layout(annotations=frames[-1].layout.annotations)
    fig.update_layout(barmode="stack", legend=dict(title_text="Price tier", orientation="h", y=1.02, yanchor="bottom"),
                      margin=dict(t=125), height=600)
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=list(PLATFORMLAR), range=[-0.5, 1.5])
    fig.update_yaxes(title_text="Share of games (%)", range=[0, 101], ticksuffix="%")
    _animasyon(fig, frames)
    return _fig_baslik(fig, _q4_baslik(r), "Price tiers of games by release year and store")


def q4_figures(mq, sv, r):
    statik = go.Figure()
    for platform in PLATFORMLAR:
        satirlar = [r["paylar"][platform].get(yil) for yil in r["yillar"]]
        statik.add_scatter(
            x=r["yillar"], y=[v["yuzdeler"]["Free"] if v else None for v in satirlar],
            name=platform, mode="lines+markers", line=dict(color=PLATFORM_RENK[platform], width=3),
            customdata=[[_sayi(v["yuzdeler"]["Free"]), _sayi(v["adetler"]["Free"]), _sayi(v["toplam"])]
                        if v else None for v in satirlar],
            hovertemplate=f"<b>{platform} · %{{x}}</b><br>Free share: %{{customdata[0]}}%"
                          "<br>Free games: %{customdata[1]} / %{customdata[2]}<extra></extra>",
        )
    kismi_yil = r["kismi_yil"]
    if kismi_yil in r["yillar"]:
        statik.add_vrect(x0=kismi_yil - 0.5, x1=kismi_yil + 0.5, fillcolor=NOTR, opacity=0.22, line_width=0)
        _ok(statik, kismi_yil, 97, f"{kismi_yil} · Partial year", ax=-65, ay=10)
    if r["ortak"]:
        yil = r["ortak"][-1]
        q = r["paylar"][QUEST][yil]["yuzdeler"]["Free"]
        s = r["paylar"][STEAM][yil]["yuzdeler"]["Free"]
        _ok(statik, yil, q, f"{QUEST} · {_sayi(q, 1)}%", ax=-75, ay=-36)
        _ok(statik, yil, s, f"{STEAM} · {_sayi(s, 1)}%", ax=-85, ay=-36)
    statik.update_xaxes(title_text="Release year", dtick=1, tickformat="d")
    statik.update_yaxes(title_text="Share of free games (%)", range=[0, 102], ticksuffix="%")
    statik.update_layout(legend=dict(orientation="h", y=1.02, yanchor="bottom"), margin_t=125)
    _fig_baslik(statik, _q4_baslik(r), "Share of games released each year that are free, in both stores")
    return [_q4_animasyon(r), statik]


def q5_compute(mq, sv):
    """Totals per main genre for games released up to each year, by store."""
    yillar = _yillar(mq, sv)
    kareler = {}
    for platform, veri in _veriler(mq, sv):
        kareler[platform] = {}
        for yil in yillar:
            secim = veri.loc[veri["cikis_yili"].le(yil)]
            turler = secim.groupby("ana_tur").agg(
                oyun=("ana_tur", "size"), ilgi=("populerlik", "sum"),
                gecerli=("kohort_ust25", "count"), onde=("kohort_ust25", "sum"),
            )
            kareler[platform][yil] = {
                tur: dict(oyun=int(v.oyun), ilgi=int(v.ilgi), gecerli=int(v.gecerli), onde=int(v.onde),
                          oran=100 * float(v.onde) / v.gecerli)
                for tur, v in turler.iterrows() if v.gecerli
            }

    kalabalik, referans, mesaj_alt_adet = 50, 25, 10
    ortak = [yil for yil in yillar if all(kareler[p][yil] for p in PLATFORMLAR)]
    final = {p: kareler[p].get(yillar[-1], {}) if yillar else {} for p in PLATFORMLAR}
    x_max = max((v["oyun"] for p in PLATFORMLAR for v in final[p].values()), default=kalabalik)
    ilgi_max = max((v["ilgi"] for p in PLATFORMLAR for v in final[p].values()), default=1)
    sonuc = dict(yillar=yillar, ortak=ortak, kareler=kareler, kalabalik=kalabalik, referans=referans,
                 mesaj_alt_adet=mesaj_alt_adet, x_max=x_max, ilgi_max=ilgi_max)
    sonuc["sonuclar"] = {p: _q5_one_cikanlar(sonuc, final[p]) for p in PLATFORMLAR}
    return sonuc


def _q5_one_cikanlar(r, turler):
    adaylar = [
        (tur, v) for tur, v in turler.items()
        if r["mesaj_alt_adet"] <= v["gecerli"] and v["oyun"] < r["kalabalik"] and v["oran"] >= r["referans"]
    ]
    firsat = max(adaylar, key=lambda oge: oge[1]["oran"], default=None)
    kalabalik = max(turler.items(), key=lambda oge: oge[1]["oyun"], default=None)
    return firsat, kalabalik


def _q5_sonuc(r, platform):
    firsat, kalabalik = r["sonuclar"][platform]
    yer = _yer(platform)
    if not firsat:
        return f"No small genre {yer} reaches a stand-out rate of {r['referans']}% with enough games."
    tur, v = firsat
    diger_tur, diger = kalabalik
    return (
        f"Stand-out rate {yer}: {tr_tur(tur)} <b>{_sayi(v['oran'], 1)}%</b>, "
        f"{tr_tur(diger_tur)} (the most crowded genre) <b>{_sayi(diger['oran'], 1)}%</b>"
    )


def q5_text(r):
    ozet = []
    for platform in PLATFORMLAR:
        firsat, _ = r["sonuclar"][platform]
        if firsat:
            tur, deger = firsat
            yer = "in the Steam sample" if platform == STEAM else _yer(platform)
            ozet.append(f"{tr_tur(tur)} {yer} with <b>{_sayi(deger['oran'], 1)}%</b> "
                        f"({_sayi(deger['onde'], 0)} of {_sayi(deger['gecerli'], 0)} games)")
    mesaj = (
        f"Among genres with few games, the highest stand-out rates belong to {' and '.join(ozet)}."
        if ozet else "The smaller genres do not have enough data to compare."
    )
    return (
        mesaj + " <b>In practice:</b> When choosing a genre, look at the small ones that draw a lot of interest too, and check how many games that interest rests on before deciding.",
        f"Further right means more games. Higher up means a larger share of them reach the top {r['referans']}% by monthly interest among games released the same year. "
        "The bubble grows with the total interest in games released up to the selected year.",
        "Earlier years also use the rating and review counts of 2026; interest was not measured back then. "
        "The Steam figures come from a sample, and in small genres a few games can move the rate a lot.",
    )


def _q5_kare(r, yil):
    izler = []
    for platform in PLATFORMLAR:
        turler = r["kareler"][platform].get(yil, {})
        firsat, kalabalik = _q5_one_cikanlar(r, turler)
        etiketli = {oge[0] for oge in (firsat, kalabalik) if oge}
        sirali = sorted(turler.items(), key=lambda oge: oge[1]["ilgi"], reverse=True)
        izler.append(go.Scatter(
            x=[v["oyun"] for _, v in sirali], y=[v["oran"] for _, v in sirali],
            ids=[tur for tur, _ in sirali],
            marker=dict(size=[v["ilgi"] for _, v in sirali]),
            text=[escape(tr_tur(tur)) if tur in etiketli else "" for tur, _ in sirali],
            customdata=[[escape(tr_tur(tur)), str(yil), _sayi(v["oyun"]), _sayi(v["oran"]), _sayi(v["ilgi"])]
                        for tur, v in sirali],
        ))
    return izler


def q5_figures(mq, sv, r):
    son = r["yillar"][-1] if r["yillar"] else None
    izler = _q5_kare(r, son)
    for iz, platform in zip(izler, PLATFORMLAR):
        iz.update(
            name=platform, mode="markers+text", textposition="top center",
            textfont=dict(size=11), visible=platform == (QUEST if izler[0].x else STEAM), showlegend=False,
            marker=dict(color=PLATFORM_RENK[platform], opacity=0.65, sizemode="area", sizemin=7,
                        sizeref=2 * max(1, r["ilgi_max"]) / 57**2, line=dict(width=1, color="white")),
            hovertemplate=f"<b>%{{customdata[0]}} · {platform}</b><br>Up to %{{customdata[1]}}"
                          "<br>Games: %{customdata[2]}<br>Stand-out rate: %{customdata[3]}%"
                          "<br>Total interest: %{customdata[4]}<extra></extra>",
        )
    fig = go.Figure(izler)
    frames = [go.Frame(name=str(yil), data=_q5_kare(r, yil), traces=[0, 1]) for yil in r["ortak"]]
    ust = max(r["x_max"], r["kalabalik"] * 2)
    fig.update_xaxes(**log_ticks(1, ust, "Games released up to that year"), range=[-0.16, log10(ust) + 0.22])
    fig.update_yaxes(title_text="Share of games that stand out (%)", range=[-5, 108], ticksuffix="%")
    fig.add_vline(x=r["kalabalik"], line_dash="dot", line_color=NOTR)
    fig.add_hline(y=r["referans"], line_dash="dot", line_color=NOTR)
    for x, y, metin, hizalama in (
        (0.02, 0.97, "Few games, high share", "left"),
        (0.98, 0.97, "Many games, high share", "right"),
        (0.02, 0.03, "Few games, low share", "left"),
        (0.98, 0.03, "Many games, low share", "right"),
    ):
        fig.add_annotation(x=x, y=y, xref="paper", yref="paper", xanchor=hizalama, text=metin,
                           font=dict(color="#475569", size=12), showarrow=False)
    _ok(fig, log10(r["kalabalik"]), r["referans"],
        f"{r['kalabalik']} games · {r['referans']}% reference", ax=80, ay=-31)
    alt_baslik = (
        f"The title gives the {son} result; the bubbles show games released up to the selected year"
        if son else "Number of games, stand-out rate and total interest by genre"
    )
    basliklar = {
        p: _fig_baslik(go.Figure(), _q5_sonuc(r, p), alt_baslik).layout.title.to_plotly_json()
        for p in PLATFORMLAR
    }
    platform_menusu = dict(
        x=1, xanchor="right", y=1.03, yanchor="bottom", active=0 if fig.data[0].visible else 1,
        buttons=[dict(label=p, method="update",
                      args=[dict(visible=[p == q for q in PLATFORMLAR]), dict(title=basliklar[p])])
                 for p in PLATFORMLAR],
    )
    fig.update_layout(height=590)
    _animasyon(fig, frames, platform_menusu)
    fig.update_layout(title=basliklar[QUEST if fig.data[0].visible else STEAM])
    return [fig]
