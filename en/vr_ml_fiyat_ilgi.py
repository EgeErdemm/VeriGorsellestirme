"""ML-2: expected monthly interest of paid games from four factors (supervised regression).

Factors: list price, publisher size, release year and all genres of the game.

Functions:
- fiyat_ilgi_compute(mq, sv) -> cross-validation, effect curves, prediction grid, market split
    (total vs per-game interest), genre × price totals, production scale and store earnings
- fiyat_ilgi_figures(mq, sv, r) -> [etki_fig, ucuz_pahali_fig, bolunme_fig, tur_fiyat_fig, olcek_fig, kazanc_fig]
- fiyat_ilgi_basari(r) -> model comparison (figure, text)
- fiyat_ilgi_text(r) -> (finding, how to read, caveat) for the six charts
- fiyat_ilgi_hesaplayici_html(r) -> HTML tool that shows the expected interest for four choices

Meta Quest and Steam are modelled separately. There are no sales figures, so the target is monthly
interest, an indirect sign of sales (ratings or reviews per month, on a log1p scale).
Test folds are split by publisher: one publisher's games are never in both training and test data.
"""

from html import escape
from itertools import product
import json
from uuid import uuid4

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer
from sklearn.model_selection import GroupKFold, cross_val_predict, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from vr_style import NOTR, PLATFORM_RENK, basari_grafigi, baslik, fmt_sayi, model_etiketi, tr_tur

QUEST, STEAM = "Meta Quest", "Steam"
PLATFORMLAR = (QUEST, STEAM)
ETKENLER = {"fiyat": "Price", "yayinci": "Publisher size", "yil": "Release year", "tur": "Genre"}
FIYATLAR = (5, 10, 15, 20, 25, 30)
FIYAT_KATMAN_UCRETLI = ("<$10", "$10–20", "$20+")
FIYAT_KATMAN_TUMU = ("Free", "<$10", "$10–20", "$20+")
YAYINCI_GRUPLARI = ("1", "2–3", "4–9", "10+")
_KATMAN_RENK = {"<$10": "#94A3B8", "$10–20": "#3B82F6", "$20+": "#1E3A8A"}
_KATMAN_RENK_STEAM = {"<$10": "#CBD5E1", "$10–20": "#FB923C", "$20+": "#9A3412"}
_ILK_YIL = {QUEST: 2019, STEAM: 2014}  # few Steam games predate 2014; they form one group
_MIN_TUR_OYUN = 30
# Store earnings assumptions: 1 rating/review = 100 sales, the store keeps 30%
SATIS_CARPANI = 100
MAGAZA_PAYI = 0.30
KAZANC_GRUPLARI = ("$5 or less", "$10", "$15", "$20", "$25", "$30", "$35+")
# Second scenario: more buyers of expensive games leave a review, so sales per review fall
# as the price rises. These numbers are assumptions, not measurements.
KADEMELI_CARPAN = dict(zip(KAZANC_GRUPLARI, (150, 120, 110, 100, 90, 80, 70)))
KAZANC_SENARYOLARI = (("kazanc", "100 sales at every price"), ("kazanc_kademeli", "Pricier games get reviewed more often"))
_TUM_TURLER = "All genres"
_TOHUM = 42
_SECILEN = "Gradient boosting (chosen)"
_TEKRAR = 3  # the test folds are repeated with three different shuffles


def _agac(quantile=None):
    ek = dict(loss="quantile", quantile=quantile) if quantile is not None else {}
    return HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=20,
        l2_regularization=1.5, random_state=_TOHUM, **ek,
    )


def _hazirla(veri, platform):
    """Returns the paid games and the numeric blocks of the four factors."""
    uygun = (
        veri["fiyat"].gt(0).fillna(False) & veri["aylik_populerlik"].notna()
        & veri["cikis_yili"].notna() & veri["turler"].str.len().gt(0)
    )
    d = veri.loc[uygun].reset_index(drop=True)
    tur = pd.DataFrame([{tr_tur(t): 1.0 for t in turler} for turler in d["turler"]]).fillna(0.0)
    sayilar = tur.sum().sort_values(ascending=False, kind="stable")
    tur = tur[[t for t in sayilar.index if sayilar[t] >= _MIN_TUR_OYUN]]
    portfoy = d["yayinci_portfoy"].astype("Float64").fillna(1).astype(float)
    bloklar = {
        "fiyat": np.log1p(d["fiyat"].astype(float)).to_numpy()[:, None],
        "yayinci": np.log1p(portfoy).to_numpy()[:, None],
        "yil": d["cikis_yili"].astype(float).clip(lower=_ILK_YIL[platform]).to_numpy()[:, None],
        "tur": tur.to_numpy(),
    }
    bilgi = pd.DataFrame({
        "fiyat": d["fiyat"].astype(float),
        "grup": pd.cut(portfoy, [0, 1, 3, 9, np.inf], labels=YAYINCI_GRUPLARI).astype(str),
        "portfoy": portfoy,
        "yil": bloklar["yil"][:, 0].astype(int),
    })
    # A game with no known publisher counts as a group of its own
    yayinci = d["yayinci"].astype("string").fillna(pd.Series(d.index, index=d.index).map("bilinmiyor-{}".format))
    y = np.log1p(d["aylik_populerlik"].astype(float)).to_numpy()
    return bloklar, bilgi, list(tur.columns), yayinci.to_numpy(dtype=str), y


def _magaza_kazanci(veri, carpanlar):
    """Hypothetical store income: monthly interest × multiplier of the price group × list price × MAGAZA_PAYI.

    Each paid game is counted in one price group. Sales and income of a game with several genres are
    split equally between them, so the genres never add up to more than the store total.
    """
    uygun = (
        veri["fiyat"].gt(0).fillna(False) & veri["aylik_populerlik"].notna()
        & veri["cikis_yili"].notna() & veri["turler"].str.len().gt(0)
    )
    d = veri.loc[uygun]
    fiyat = d["fiyat"].astype(float)
    grup = pd.cut(fiyat, [0, 7.5, 12.5, 17.5, 22.5, 27.5, 32.5, np.inf], right=False, labels=KAZANC_GRUPLARI).astype(str)
    satis = d["aylik_populerlik"].astype(float) * grup.map(carpanlar).astype(float)
    t = pd.DataFrame({
        "oyun": d["baslik"].astype(str), "satis": satis, "kazanc": satis * fiyat * MAGAZA_PAYI,
        "grup": grup,
        "tur": d["turler"].map(lambda ts: list(dict.fromkeys(tr_tur(x) for x in ts))),
    }).reset_index(drop=True)

    def ozet(alt):
        lider = alt.loc[alt["kazanc"].idxmax()]
        return dict(
            n=len(alt), satis=float(alt["satis"].sum()), kazanc=float(alt["kazanc"].sum()),
            lider=lider["oyun"], lider_kazanc=float(lider["kazanc"]),
        )

    toplam = ozet(t)
    gruplar = {g: ozet(t.loc[t["grup"].eq(g)]) for g in KAZANC_GRUPLARI}
    for g in gruplar.values():
        g["satis_payi"] = 100 * g["satis"] / toplam["satis"]
        g["kazanc_payi"] = 100 * g["kazanc"] / toplam["kazanc"]
    ex = t.assign(satis=t["satis"] / t["tur"].str.len(), kazanc=t["kazanc"] / t["tur"].str.len()).explode("tur")
    turler = {ad: ozet(alt.reset_index(drop=True)) for ad, alt in ex.groupby("tur") if len(alt) >= _MIN_TUR_OYUN}
    turler = dict(sorted(turler.items(), key=lambda x: -x[1]["kazanc"])[:8])
    return dict(toplam=toplam, gruplar=gruplar, turler=turler)


def _pazar_ve_nedenler(veri, platform):
    """Price and interest: how crowding splits interest, genre × price totals and production scale."""
    temel = veri["fiyat"].notna() & veri["aylik_populerlik"].notna() & veri["cikis_yili"].notna() & veri["turler"].str.len().gt(0)
    tumu = veri.loc[temel].copy()
    ucretli = tumu.loc[tumu["fiyat"].gt(0)].copy()

    def _katman_ozeti(df, katmanlar):
        top_oyun = len(df)
        top_ilgi = float(df["aylik_populerlik"].sum()) or 1.0
        satirlar = []
        for k in katmanlar:
            alt = df.loc[df["fiyat_katmani"].astype(str).eq(k)]
            oyun = int(len(alt))
            toplam = float(alt["aylik_populerlik"].sum())
            medyan = float(alt["aylik_populerlik"].median()) if oyun else 0.0
            satirlar.append(dict(
                katman=k,
                oyun=oyun,
                oyun_payi=100.0 * oyun / top_oyun if top_oyun else 0.0,
                toplam_ilgi=toplam,
                ilgi_payi=100.0 * toplam / top_ilgi,
                medyan_ilgi=medyan,
            ))
        return satirlar

    pazar = dict(
        ucretli=_katman_ozeti(ucretli, FIYAT_KATMAN_UCRETLI),
        tumu=_katman_ozeti(tumu, FIYAT_KATMAN_TUMU),
    )

    # Total monthly interest by genre × price, regardless of the number of games.
    # A game's interest is split equally between its genres to avoid double counting.
    ucretli["tur_sayisi"] = ucretli["turler"].str.len().clip(lower=1)
    ucretli["tur_tr"] = ucretli["turler"].map(lambda lst: [tr_tur(t) for t in lst])
    ex = ucretli.explode("tur_tr")
    ex["pay_ilgi"] = ex["aylik_populerlik"] / ex["tur_sayisi"]
    tur_oyun_sayisi = ex.groupby("tur_tr").size()
    yeterli_turler = tur_oyun_sayisi[tur_oyun_sayisi >= _MIN_TUR_OYUN].index
    en_cok_turler = (
        ex.loc[ex["tur_tr"].isin(yeterli_turler)]
        .groupby("tur_tr")["pay_ilgi"].sum().nlargest(8).index.tolist()
    )
    top_ucretli_ilgi = float(ucretli["aylik_populerlik"].sum()) or 1.0

    toplam_mat, pay_mat, medyan_mat, oyun_mat = [], [], [], []
    for tur_ad in en_cok_turler:
        sat_t, sat_p, sat_m, sat_o = [], [], [], []
        tur_alt = ex.loc[ex["tur_tr"].eq(tur_ad)]
        for k in FIYAT_KATMAN_UCRETLI:
            hucre = tur_alt.loc[tur_alt["fiyat_katmani"].astype(str).eq(k)]
            t_val = float(hucre["pay_ilgi"].sum())
            sat_t.append(round(t_val, 1))
            sat_p.append(round(100.0 * t_val / top_ucretli_ilgi, 1))
            sat_m.append(round(float(hucre["aylik_populerlik"].median()), 1) if len(hucre) else 0.0)
            sat_o.append(int(len(hucre)))
        toplam_mat.append(sat_t)
        pay_mat.append(sat_p)
        medyan_mat.append(sat_m)
        oyun_mat.append(sat_o)

    tur_fiyat = dict(
        turler=en_cok_turler,
        katmanlar=list(FIYAT_KATMAN_UCRETLI),
        toplam=toplam_mat,
        toplam_pay=pay_mat,
        medyan=medyan_mat,
        oyun=oyun_mat,
    )

    # How price relates to production scale and visibility (percentages, 0–100)
    if platform == QUEST:
        gostergeler = [
            ("Large production (≥2 GB)", lambda d: float(d["Installed_Size_GB"].dropna().ge(2.0).mean() * 100)),
            ("In-app purchases", lambda d: float(d["Has_IAP"].astype("boolean").fillna(False).mean() * 100)),
            ("In Horizon+", lambda d: float(d["In_Horizon_Plus"].astype("boolean").fillna(False).mean() * 100)),
            ("Has been on sale", lambda d: float(d["Has_Sale_History"].astype("boolean").fillna(False).mean() * 100)),
            ("Fewer than 10 ratings", lambda d: float(d["populerlik"].lt(10).mean() * 100)),
        ]
    else:
        gostergeler = [
            ("Has DLC", lambda d: float(d["dlc_count"].astype("Float64").gt(0).fillna(False).mean() * 100)),
            ("2+ trailers", lambda d: float(d["movie_count"].astype("Float64").ge(2).fillna(False).mean() * 100)),
            ("Official website", lambda d: float(d["has_website"].astype("boolean").fillna(False).mean() * 100)),
            ("5+ languages", lambda d: float(d["language_count"].astype("Float64").ge(5).fillna(False).mean() * 100)),
            ("Publisher with 4+ games", lambda d: float(d["yayinci_portfoy"].astype("Float64").ge(4).fillna(False).mean() * 100)),
        ]

    olcek = []
    for etiket, fn in gostergeler:
        degerler = {}
        for k in FIYAT_KATMAN_UCRETLI:
            alt = ucretli.loc[ucretli["fiyat_katmani"].astype(str).eq(k)]
            degerler[k] = round(fn(alt), 1) if len(alt) else 0.0
        olcek.append(dict(etiket=etiket, degerler=degerler))

    return pazar, tur_fiyat, olcek


def _ikili_dogruluk(y, tahmin):
    """How often the more popular of two random games is picked correctly (equal predictions count half)."""
    gercek = np.sign(np.subtract.outer(y, y))
    model = np.sign(np.subtract.outer(tahmin, tahmin))
    farkli = gercek != 0
    return float(((gercek * model)[farkli].mean() + 1) / 2)


def _platform_hesapla(veri, platform):
    bloklar, bilgi, turler, yayinci, y = _hazirla(veri, platform)
    X = np.hstack(list(bloklar.values()))  # columns: price, publisher, year, genres...
    bolmeler = [
        b for t in range(_TEKRAR)
        for b in GroupKFold(n_splits=5, shuffle=True, random_state=_TOHUM + t).split(X, y, yayinci)
    ]

    # The three models are tested on the same folds; "mae" is on the log1p scale
    kiyas = {}
    for ad, model in (
        ("Linear model (Ridge)", make_pipeline(StandardScaler(), Ridge())),
        ("Random Forest", RandomForestRegressor(
            n_estimators=100, min_samples_leaf=5, random_state=_TOHUM, n_jobs=-1,
        )),
        (_SECILEN, _agac()),
    ):
        s = cross_validate(model, X, y, cv=bolmeler, scoring={
            "r2": "r2", "neg_mean_absolute_error": "neg_mean_absolute_error", "ikili": make_scorer(_ikili_dogruluk),
        })
        kiyas[ad] = dict(
            r2=float(s["test_r2"].mean()), sapma=float(s["test_r2"].std()),
            mae=float(-s["test_neg_mean_absolute_error"].mean()), ikili=float(s["test_ikili"].mean()),
        )
    r2 = kiyas[_SECILEN]["r2"]
    sinama = np.sort(np.column_stack([
        cross_val_predict(_agac(q), X, y, cv=bolmeler[:5]) for q in (0.25, 0.50, 0.75)
    ]), axis=1)
    kapsama = float(np.mean((y >= sinama[:, 0]) & (y <= sinama[:, 2])))

    modeller = [_agac(q).fit(X, y) for q in (0.25, 0.50, 0.75)]
    T = bloklar["tur"]
    yillar = list(range(_ILK_YIL[platform], int(bilgi["yil"].max()) + 1))
    log_portfoy = {
        g: float(np.log1p(bilgi.loc[bilgi["grup"].eq(g), "portfoy"].median())) for g in YAYINCI_GRUPLARI
    }

    def tipik(Z):
        return float(np.expm1(modeller[1].predict(Z).mean()))

    # Effect: one factor changes while the other three keep the values of the real games
    def degistir(sutun, deger):
        Z = X.copy()
        Z[:, sutun] = deger
        return tipik(Z)

    rng = np.random.default_rng(_TOHUM)
    etki = {
        "fiyat": [(f"${f}", degistir(0, np.log1p(f)), int(bilgi["fiyat"].between(f - 2.5, f + 2.5).sum())) for f in FIYATLAR],
        "yayinci": [(f"{g} game{'' if g == '1' else 's'}", degistir(1, log_portfoy[g]), int(bilgi["grup"].eq(g).sum())) for g in YAYINCI_GRUPLARI],
        "yil": [
            (f"{yil} or earlier" if platform == STEAM and yil == yillar[0] else str(yil),
             degistir(2, yil), int(bilgi["yil"].eq(yil).sum()))
            for yil in yillar
        ],
        "tur": [],
    }
    for j, ad in enumerate(turler):
        sahip = np.flatnonzero(T[:, j])
        Z = X.copy()
        Z[:, 3:] = T[rng.choice(sahip, size=len(X))]
        etki["tur"].append((ad, tipik(Z), len(sahip)))
    etki["tur"].sort(key=lambda s: -s[1])

    # Grid for the prediction tool: genre × publisher × year × price, averaged over the genre
    # combinations of real games that carry the chosen genre.
    nokta = np.array([
        [np.log1p(f), log_portfoy[g], yil] for g in YAYINCI_GRUPLARI for yil in yillar for f in FIYATLAR
    ])
    grup, yil_d, fiyat_d = (bilgi[s].to_numpy() for s in ("grup", "yil", "fiyat"))
    yakin = np.array([
        (grup == g) & (np.abs(yil_d - yil) <= 1) & (np.abs(fiyat_d - f) <= 5)
        for g in YAYINCI_GRUPLARI for yil in yillar for f in FIYATLAR
    ])
    izgara, benzer = [], []
    for j in range(-1, len(turler)):
        maske = np.ones(len(T), dtype=bool) if j < 0 else T[:, j] > 0
        bilesim, adet = np.unique(T[maske], axis=0, return_counts=True)
        Z = np.hstack([np.repeat(nokta, len(bilesim), axis=0), np.tile(bilesim, (len(nokta), 1))])
        tahmin = np.sort(np.column_stack([
            np.average(m.predict(Z).reshape(len(nokta), -1), axis=1, weights=adet) for m in modeller
        ]), axis=1)
        izgara.append(np.round(np.maximum(np.expm1(tahmin), 0), 1).tolist())
        benzer.append((yakin & maske).sum(axis=1).tolist())

    # Real games: total and per-game monthly interest in each price band (±$2.5)
    ilgi, fiyat = np.expm1(y), bilgi["fiyat"].to_numpy()
    bant = {}
    for f in FIYATLAR:
        a = ilgi[(fiyat >= f - 2.5) & (fiyat <= f + 2.5)]
        bant[f] = dict(
            n=len(a), toplam=float(a.sum()), medyan=float(np.median(a)), p90=float(np.percentile(a, 90)), ilgi=a,
        )
    ucuz, pahali = bant[FIYATLAR[0]], bant[FIYATLAR[-1]]
    ucuz["gecen"] = int((ucuz["ilgi"] > pahali["medyan"]).sum())
    for b in bant.values():
        del b["ilgi"]

    pazar, tur_fiyat, olcek = _pazar_ve_nedenler(veri, platform)
    return dict(
        n=len(y), turler=turler, yillar=yillar, etki=etki, bant=bant, r2=r2, kiyas=kiyas,
        kazanc=_magaza_kazanci(veri, dict.fromkeys(KAZANC_GRUPLARI, SATIS_CARPANI)),
        kazanc_kademeli=_magaza_kazanci(veri, KADEMELI_CARPAN),
        kapsama=kapsama, izgara=izgara, benzer=benzer,
        pazar=pazar, tur_fiyat=tur_fiyat, olcek=olcek,
    )


def fiyat_ilgi_compute(mq, sv):
    """Fits the four-factor models separately for each store."""
    with threadpool_limits(1):
        return {p: _platform_hesapla(veri, p) for p, veri in ((QUEST, mq), (STEAM, sv))}


def _tam(v):
    """Whole number with thousands separators (14,108), for totals that should not be shortened."""
    return f"{v:,.0f}"


def _yuzde(v):
    return f"{fmt_sayi(v * 100, 0)}%"


def _etki_figuru(r):
    """Chart 1: typical interest as the chosen factor changes, the other three held fixed."""
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.2,
        subplot_titles=("<b>Meta Quest</b> · ratings / month", "<b>Steam</b> · reviews / month"),
    )
    for etken in ETKENLER:
        for col, p in enumerate(PLATFORMLAR, 1):
            satirlar = r[p]["etki"][etken]
            tipik = [fmt_sayi(s[1], 1) for s in satirlar]
            if etken == "fiyat":
                # The price view also states the total interest of all games in each band
                toplam = [_tam(r[p]["bant"][f]["toplam"]) for f in FIYATLAR]
                yazi = [f"<b>{t}</b> / game  ·  Σ {top}" for t, top in zip(tipik, toplam)]
                ek = "All games in the band: %{customdata[1]} / month<br>"
            else:
                toplam, yazi, ek = [""] * len(satirlar), tipik, ""
            fig.add_trace(go.Bar(
                y=[s[0] for s in satirlar], x=[s[1] for s in satirlar], orientation="h",
                visible=etken == "fiyat", marker_color=PLATFORM_RENK[p], showlegend=False,
                text=yazi, textposition="outside",
                textfont=dict(size=13), cliponaxis=False,
                customdata=[[fmt_sayi(s[2], 0), top, t] for s, top, t in zip(satirlar, toplam, tipik)],
                hovertemplate=f"<b>%{{y}}</b> · {p}<br>Expected typical interest: %{{customdata[2]}} / month<br>"
                              f"{ek}Games in the data: %{{customdata[0]}}<extra></extra>",
            ), row=1, col=col)
    def alt_baslik(etken):
        temel = "Bar: monthly interest the model expects from a typical game, other three factors unchanged"
        if etken == "fiyat":
            return temel + " · Σ: total for all real games near that price (±$2.5)"
        return temel

    def ana_baslik(etken):
        return f"How does expected interest change with {ETKENLER[etken].lower()}?"

    def eksenler(etken):
        # Each view has its own row order and scale
        ayar = {}
        for ek, p in (("", QUEST), ("2", STEAM)):
            satirlar = r[p]["etki"][etken]
            ayar[f"yaxis{ek}.categoryarray"] = [s[0] for s in satirlar]
            ayar[f"yaxis{ek}.range"] = [len(satirlar) - 0.5, -0.5]
            ayar[f"xaxis{ek}.range"] = [0, max(s[1] for s in satirlar) * (2.1 if etken == "fiyat" else 1.2)]
        return ayar

    baslik(fig, ana_baslik("fiyat"), alt_baslik("fiyat"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(type="category", categoryorder="array", showgrid=False, automargin=True, dtick=1)
    fig.update_layout(
        height=660, bargap=0.25, margin=dict(l=120, r=40, t=200, b=20),
        updatemenus=[dict(
            type="buttons", direction="right", showactive=True, x=0.0, xanchor="left", y=1.07, yanchor="bottom",
            bgcolor="#F8FAFC", bordercolor="#CBD5E1", font=dict(size=13, color="#0F172A"),
            buttons=[dict(
                label=ad, method="update",
                args=[
                    {"visible": [e == etken for e in ETKENLER for _ in PLATFORMLAR]},
                    {
                        "title.text": f"<b>{escape(ana_baslik(etken))}</b><br>"
                                      f"<span style='font-size:13px;color:#475569'>{escape(alt_baslik(etken))}</span>",
                        **eksenler(etken),
                    },
                ],
            ) for etken, ad in ETKENLER.items()],
        )],
    )
    fig.update_layout({k.replace(".", "_"): v for k, v in eksenler("fiyat").items()})
    return fig


_UCUZ_PAHALI_RENK = {
    QUEST: ("#BFDBFE", "#3B82F6", "#1E3A8A"),
    STEAM: ("#FED7AA", "#F97316", "#9A3412"),
}


def _ucuz_pahali_ozet(r, p):
    ucuz, pahali = r[p]["bant"][FIYATLAR[0]], r[p]["bant"][FIYATLAR[-1]]
    return ucuz, pahali, ucuz["toplam"] / pahali["toplam"]


def _ucuz_pahali_figuru(r):
    """Chart 2: the $5 and $30 bands; total interest, and a successful cheap game against a typical pricey one."""
    # The two "$" signs are written as HTML entities so they are not read as LaTeX
    ucuz_ad, pahali_ad = f"&#36;{FIYATLAR[0]}", f"&#36;{FIYATLAR[-1]}"
    fig = make_subplots(
        rows=2, cols=2, horizontal_spacing=0.2, vertical_spacing=0.2,
        subplot_titles=(
            f"<b>Meta Quest</b> · all games in the band (ratings / month)",
            f"<b>Steam</b> · all games in the band (reviews / month)",
            f"<b>Meta Quest</b> · a single game (ratings / month)",
            f"<b>Steam</b> · a single game (reviews / month)",
        ),
    )
    for col, p in enumerate(PLATFORMLAR, 1):
        ucuz, pahali, oran = _ucuz_pahali_ozet(r, p)
        acik, orta, koyu = _UCUZ_PAHALI_RENK[p]
        # Top row: total interest
        etiketler = [f"{ucuz_ad} games ({fmt_sayi(ucuz['n'], 0)})", f"{pahali_ad} games ({fmt_sayi(pahali['n'], 0)})"]
        degerler = [ucuz["toplam"], pahali["toplam"]]
        fig.add_trace(go.Bar(
            y=etiketler, x=degerler, orientation="h", marker_color=[orta, koyu], showlegend=False,
            text=[f"<b>{_tam(v)}</b>" for v in degerler], textposition="outside",
            textfont=dict(size=14), cliponaxis=False,
            hovertemplate=f"{p} · %{{y}}<br>Total monthly interest: %{{text}}<extra></extra>",
        ), row=1, col=col)
        fig.update_xaxes(range=[0, max(degerler) * 1.35], row=1, col=col)
        kat = oran if oran >= 1 else 1 / oran
        kim = ucuz_ad if oran >= 1 else pahali_ad
        fig.add_annotation(
            xref=f"x{col if col > 1 else ''} domain", yref=f"y{col if col > 1 else ''} domain",
            x=1, y=-0.18, xanchor="right", yanchor="top", showarrow=False, align="right",
            text=f"<b>{kim} games draw {fmt_sayi(kat, 1)}× the total interest</b>",
            font=dict(size=13, color=PLATFORM_RENK[p]),
        )
        # Bottom row: a single game
        etiketler = [
            f"Typical {ucuz_ad} game (median)",
            f"Successful {ucuz_ad} game (top 10%)",
            f"Typical {pahali_ad} game (median)",
        ]
        degerler = [ucuz["medyan"], ucuz["p90"], pahali["medyan"]]
        fig.add_trace(go.Bar(
            y=etiketler, x=degerler, orientation="h", marker_color=[acik, orta, koyu], showlegend=False,
            text=[f"<b>{fmt_sayi(v, 1)}</b>" for v in degerler], textposition="outside",
            textfont=dict(size=14), cliponaxis=False,
            hovertemplate=f"{p} · %{{y}}<br>Monthly interest: %{{x:.1f}}<extra></extra>",
        ), row=2, col=col)
        fig.update_xaxes(range=[0, max(degerler) * 1.35], row=2, col=col)
        eks = col + 2
        fig.add_annotation(
            xref=f"x{eks} domain", yref=f"y{eks} domain",
            x=1, y=-0.18, xanchor="right", yanchor="top", showarrow=False, align="right",
            text=(
                f"<b>{fmt_sayi(ucuz['gecen'], 0)} of {fmt_sayi(ucuz['n'], 0)} {ucuz_ad} games "
                f"({fmt_sayi(100 * ucuz['gecen'] / ucuz['n'], 0)}%)</b> beat a typical {pahali_ad} game"
            ),
            font=dict(size=13, color=PLATFORM_RENK[p]),
        )
    q_oran, s_oran = (_ucuz_pahali_ozet(r, p)[2] for p in PLATFORMLAR)
    if (q_oran >= 1) == (s_oran >= 1):
        ana = f"In both stores {ucuz_ad} games draw {'more' if q_oran >= 1 else 'less'} total interest than {pahali_ad} games"
    else:
        fazla, az = (STEAM, "Meta Quest") if s_oran >= 1 else ("Meta Quest", STEAM)
        ana = f"{ucuz_ad} games draw more total interest than {pahali_ad} games on {fazla}, but less on {az}"
    alt = f"Paid games · {ucuz_ad} and {pahali_ad} bands, ±&#36;2.5 · real data, not a model prediction"
    fig.update_layout(title_text=(
        f"<b>{ana}</b><br><span style='font-size:13px;color:#475569'>{alt}</span>"
    ))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, automargin=True)
    fig.update_layout(height=660, bargap=0.3, margin=dict(l=40, r=40, t=120, b=80))
    return fig


def _pazar_bolunme_figuru(r):
    """Chart 3: share of games against share of total monthly interest, with and without free games."""
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.14,
        subplot_titles=("<b>Meta Quest</b> · ratings / month", "<b>Steam</b> · reviews / month"),
    )
    modlar = (("ucretli", "Paid games only"), ("tumu", "Include free games"))
    for mod, _ in modlar:
        gorunur = mod == "ucretli"
        for col, p in enumerate(PLATFORMLAR, 1):
            satirlar = r[p]["pazar"][mod]
            x = [s["katman"] for s in satirlar]
            birim = "ratings/month" if p == QUEST else "reviews/month"
            fig.add_trace(go.Bar(
                x=x, y=[s["oyun_payi"] for s in satirlar],
                name="Share of games (%)", legendgroup="oyun", showlegend=(col == 1 and gorunur),
                visible=gorunur, marker_color=NOTR,
                text=[f"{fmt_sayi(s['oyun_payi'], 0)}%" for s in satirlar], textposition="outside",
                textfont=dict(size=12), cliponaxis=False,
                customdata=[[fmt_sayi(s["oyun"], 0), fmt_sayi(s["medyan_ilgi"], 1)] for s in satirlar],
                hovertemplate=(
                    f"<b>%{{x}}</b> · {p}<br>Games: %{{customdata[0]}} (%{{y:.1f}}%)<br>"
                    f"Median interest per game: %{{customdata[1]}} {birim}<extra></extra>"
                ),
            ), row=1, col=col)
            fig.add_trace(go.Bar(
                x=x, y=[s["ilgi_payi"] for s in satirlar],
                name="Share of total monthly interest (%)", legendgroup="ilgi", showlegend=(col == 1 and gorunur),
                visible=gorunur, marker_color=PLATFORM_RENK[p],
                text=[f"<b>{fmt_sayi(s['ilgi_payi'], 0)}%</b>" for s in satirlar], textposition="outside",
                textfont=dict(size=12), cliponaxis=False,
                customdata=[[fmt_sayi(s["toplam_ilgi"], 0), fmt_sayi(s["medyan_ilgi"], 1)] for s in satirlar],
                hovertemplate=(
                    f"<b>%{{x}}</b> · {p}<br>Total monthly interest: %{{customdata[0]}} {birim} (%{{y:.1f}}%)<br>"
                    f"Median interest per game: %{{customdata[1]}} {birim}<extra></extra>"
                ),
            ), row=1, col=col)

    def _y_ust(mod):
        return max(
            max(s["oyun_payi"], s["ilgi_payi"])
            for p in PLATFORMLAR for s in r[p]["pazar"][mod]
        ) * 1.18

    ana_baslik = {
        "ucretli": "Cheap games are crowded: their interest is split among many more titles",
        "tumu": "With free games included, they take 80% of all interest on Meta Quest",
    }
    alt_baslik = "Grey bar: share of games at that price · Coloured bar: share of total monthly interest"
    baslik(fig, ana_baslik["ucretli"], alt_baslik)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(visible=False, range=[0, _y_ust("ucretli")])
    fig.update_layout(
        barmode="group", bargap=0.26, bargroupgap=0.08, height=510,
        margin=dict(l=30, r=30, t=168, b=65),
        legend=dict(orientation="h", yanchor="top", y=-0.1, xanchor="left", x=0.0, font=dict(size=13)),
        updatemenus=[dict(
            type="buttons", direction="right", showactive=True, x=0.0, xanchor="left", y=1.08, yanchor="bottom",
            bgcolor="#F8FAFC", bordercolor="#CBD5E1", font=dict(size=13, color="#0F172A"),
            buttons=[dict(
                label=etiket, method="update",
                args=[
                    {
                        "visible": [m == mod for m, _ in modlar for _ in range(4)],
                        "showlegend": [
                            (m == mod and i in (0, 1))
                            for m, _ in modlar for i in range(4)
                        ],
                    },
                    {
                        "title.text": f"<b>{escape(ana_baslik[mod])}</b><br>".replace("$", "&#36;") +
                                      f"<span style='font-size:13px;color:#475569'>{alt_baslik}</span>",
                        "yaxis.range": [0, _y_ust(mod)],
                        "yaxis2.range": [0, _y_ust(mod)],
                    },
                ],
            ) for mod, etiket in modlar],
        )],
    )
    return fig


def _tur_fiyat_toplam_figuru(r):
    """Chart 4: total monthly interest by genre × price against the median per game."""
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.22,
        subplot_titles=("<b>Meta Quest</b> · ratings / month", "<b>Steam</b> · reviews / month"),
    )
    renkler = {QUEST: "Blues", STEAM: "Oranges"}
    modlar = (
        ("toplam", "Total monthly interest (market size)"),
        ("medyan", "Typical interest per game (median)"),
    )
    for mod, _ in modlar:
        gorunur = mod == "toplam"
        for col, p in enumerate(PLATFORMLAR, 1):
            tf = r[p]["tur_fiyat"]
            z = tf[mod]
            birim = "ratings/month" if p == QUEST else "reviews/month"
            if mod == "toplam":
                metin = [
                    [f"<b>{fmt_sayi(v, 0)}</b><br>({fmt_sayi(o, 0)} games)" for v, o in zip(sat_z, sat_o)]
                    for sat_z, sat_o in zip(z, tf["oyun"])
                ]
                hover = (
                    f"<b>%{{y}} · %{{x}}</b> ({p})<br>"
                    f"Total monthly interest: %{{z:,.0f}} {birim} (%{{customdata[0]:.1f}}%)<br>"
                    f"Games: %{{customdata[1]}}<br>"
                    f"Median per game: %{{customdata[2]}} {birim}<extra></extra>"
                )
            else:
                metin = [
                    [f"<b>{fmt_sayi(v, 1)}</b><br>({fmt_sayi(o, 0)} games)" for v, o in zip(sat_z, sat_o)]
                    for sat_z, sat_o in zip(z, tf["oyun"])
                ]
                hover = (
                    f"<b>%{{y}} · %{{x}}</b> ({p})<br>"
                    f"Median per game: %{{z:.1f}} {birim}<br>"
                    f"Games: %{{customdata[1]}}<br>"
                    f"Total monthly interest: %{{customdata[3]}} {birim}<extra></extra>"
                )
            custom = [
                [
                    [tf["toplam_pay"][i][j], fmt_sayi(tf["oyun"][i][j], 0),
                     fmt_sayi(tf["medyan"][i][j], 1), fmt_sayi(tf["toplam"][i][j], 0)]
                    for j in range(len(tf["katmanlar"]))
                ]
                for i in range(len(tf["turler"]))
            ]
            fig.add_trace(go.Heatmap(
                z=z, x=tf["katmanlar"], y=tf["turler"],
                colorscale=renkler[p], showscale=False, visible=gorunur,
                text=metin, texttemplate="%{text}", textfont=dict(size=12),
                customdata=custom, hovertemplate=hover, xgap=3, ygap=3,
            ), row=1, col=col)

    ana_baslik = {
        "toplam": "Total monthly interest peaks under $10 on Steam and at $10–20 on Quest",
        "medyan": "Per game the picture flips: the highest medians sit in the $20+ band",
    }
    alt_baslik = "The 8 genres with the most total interest · a game's interest is split equally between its genres"
    baslik(fig, ana_baslik["toplam"], alt_baslik)
    fig.update_annotations(yshift=26)  # keep the store name above the price labels
    fig.update_xaxes(showgrid=False, side="top")
    fig.update_yaxes(autorange="reversed", showgrid=False, automargin=True)
    fig.update_layout(
        height=560, margin=dict(l=115, r=30, t=185, b=25),
        title=dict(y=0.94, yanchor="top"),
        updatemenus=[dict(
            type="buttons", direction="right", showactive=True, x=0.0, xanchor="left", y=1.18, yanchor="bottom",
            bgcolor="#F8FAFC", bordercolor="#CBD5E1", font=dict(size=13, color="#0F172A"),
            buttons=[dict(
                label=etiket, method="update",
                args=[
                    {"visible": [m == mod for m, _ in modlar for _ in PLATFORMLAR]},
                    {
                        "title.text": f"<b>{escape(ana_baslik[mod])}</b><br>".replace("$", "&#36;") +
                                      f"<span style='font-size:13px;color:#475569'>{alt_baslik}</span>",
                    },
                ],
            ) for mod, etiket in modlar],
        )],
    )
    return fig


def _olcek_figuru(r):
    """Chart 5: how production scale, marketing and store visibility change with price."""
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.26,
        subplot_titles=("<b>Meta Quest</b> · by price tier (%)", "<b>Steam</b> · by price tier (%)"),
    )
    renk_haritasi = {QUEST: _KATMAN_RENK, STEAM: _KATMAN_RENK_STEAM}
    for col, p in enumerate(PLATFORMLAR, 1):
        satirlar = r[p]["olcek"]
        y = [s["etiket"] for s in satirlar]
        for k in FIYAT_KATMAN_UCRETLI:
            x = [s["degerler"][k] for s in satirlar]
            fig.add_trace(go.Bar(
                y=y, x=x, orientation="h", name=f"{p} · {k}" if col == 2 else k,
                legendgroup=k, showlegend=(col == 1),
                marker_color=renk_haritasi[p][k],
                text=[f"{fmt_sayi(v, 0)}%" for v in x], textposition="outside",
                textfont=dict(size=11.5), cliponaxis=False,
                hovertemplate=f"<b>%{{y}}</b> · {p} ({k}): %{{x:.1f}}%<extra></extra>",
            ), row=1, col=col)

    baslik(
        fig,
        "Pricier games are usually bigger productions with more promotion behind them",
        "Paid games: share with each sign of scale, marketing or visibility, by price tier (%)",
    )
    fig.update_xaxes(visible=False, range=[0, 108])
    fig.update_yaxes(autorange="reversed", showgrid=False, automargin=True)
    fig.update_layout(
        barmode="group", bargap=0.22, bargroupgap=0.06, height=520,
        margin=dict(l=155, r=40, t=118, b=65),
        legend=dict(
            orientation="h", yanchor="top", y=-0.1, xanchor="left", x=0.0, font=dict(size=13),
            title=dict(text="Price tier (blue shades left, orange right): "),
        ),
    )
    return fig


def _para(v):
    """Short dollar amount: $15.6M / $734k."""
    return f"${fmt_sayi(v / 1e6, 1)}M" if v >= 1e6 else f"${fmt_sayi(v / 1e3, 0)}k"


def _adet(v):
    """Short sales count: 1.6M / 387k."""
    return f"{fmt_sayi(v / 1e6, 1)}M" if v >= 1e6 else f"{fmt_sayi(v / 1e3, 0)}k"


def _magaza_kazanc_figuru(r):
    """Chart 6: what each price group sells and earns for the store, and the genres that earn most."""
    fig = make_subplots(
        rows=2, cols=2, horizontal_spacing=0.13, vertical_spacing=0.08, row_heights=[0.58, 0.42],
        subplot_titles=(
            "<b>Meta Quest</b> · monthly sales and revenue by price", "<b>Steam</b> · monthly sales and revenue by price",
            "<b>Meta Quest</b> · store's cut by genre / month", "<b>Steam</b> · store's cut by genre / month",
        ),
    )
    eksen = {anahtar: {} for anahtar, _ in KAZANC_SENARYOLARI}
    for (anahtar, _), (col, p) in product(KAZANC_SENARYOLARI, enumerate(PLATFORMLAR, 1)):
        k, renk, gorunur = r[p][anahtar], PLATFORM_RENK[p], anahtar == "kazanc"
        gruplar = list(k["gruplar"].values())
        # Bar length is the share; the label states sales and revenue
        for alan, dolgu, yazi in (
            ("satis", NOTR, [
                f"<b>{_adet(g['satis'])}</b> sales" + ("" if gorunur else f" · reviews × {KADEMELI_CARPAN[ad]}")
                for ad, g in k["gruplar"].items()
            ]),
            ("kazanc", renk, [f"<b>{_para(g['kazanc'] / MAGAZA_PAYI)}</b> revenue · store keeps {_para(g['kazanc'])}" for g in gruplar]),
        ):
            fig.add_trace(go.Bar(
                y=list(k["gruplar"]), x=[g[f"{alan}_payi"] for g in gruplar], orientation="h",
                marker_color=dolgu, showlegend=False, visible=gorunur, offsetgroup=alan,
                text=yazi, textposition="outside", textfont=dict(size=12), cliponaxis=False, constraintext="none",
                customdata=[
                    [_tam(g["n"]), _tam(g["satis"]), fmt_sayi(g["satis_payi"], 0), _para(g["kazanc"] / MAGAZA_PAYI),
                     fmt_sayi(g["kazanc_payi"], 0), _para(g["kazanc"]), escape(g["lider"])]
                    for g in gruplar
                ],
                hovertemplate=f"<b>%{{y}}</b> · {p} (%{{customdata[0]}} games)<br>"
                              "Sales: %{customdata[1]} / month (%{customdata[2]}% of the total)<br>"
                              "Revenue: %{customdata[3]} / month (%{customdata[4]}% of the total)<br>"
                              "Store keeps: %{customdata[5]}<br>Top earner: %{customdata[6]}<extra></extra>",
            ), row=1, col=col)
        ek = "" if col == 1 else "2"
        ust = max(max(g["satis_payi"], g["kazanc_payi"]) for g in gruplar)
        eksen[anahtar][f"xaxis{ek}.range"] = [0, ust * 2.1]
        fig.update_yaxes(type="category", autorange="reversed", showgrid=False, automargin=True, row=1, col=col)
        # Genres: the contribution of one giant game is shown in a lighter shade
        adlar, satirlar = list(k["turler"]), list(k["turler"].values())
        bilgi = [[_tam(t["n"]), _para(t["kazanc"]), escape(t["lider"]), _para(t["lider_kazanc"])] for t in satirlar]
        ipucu = (f"<b>%{{y}}</b> · {p}<br>Store's cut: %{{customdata[1]}} / month (%{{customdata[0]}} games)<br>"
                 "Top earner: %{customdata[2]} (%{customdata[3]})<extra></extra>")
        fig.add_trace(go.Bar(
            y=adlar, x=[t["kazanc"] - t["lider_kazanc"] for t in satirlar], orientation="h", offsetgroup="tur",
            marker_color=renk, showlegend=False, visible=gorunur, customdata=bilgi, hovertemplate=ipucu,
        ), row=2, col=col)
        fig.add_trace(go.Bar(
            y=adlar, x=[t["lider_kazanc"] for t in satirlar], base=[t["kazanc"] - t["lider_kazanc"] for t in satirlar],
            orientation="h", offsetgroup="tur", marker_color=_UCUZ_PAHALI_RENK[p][0], showlegend=False, visible=gorunur,
            text=[f"<b>{_para(t['kazanc'])}</b>" for t in satirlar], textposition="outside",
            textfont=dict(size=13), cliponaxis=False, customdata=bilgi, hovertemplate=ipucu,
        ), row=2, col=col)
        eksen[anahtar][f"xaxis{col + 2}.range"] = [0, satirlar[0]["kazanc"] * 1.28]
        eksen[anahtar][f"yaxis{col + 2}.categoryarray"] = adlar
        fig.update_yaxes(type="category", categoryorder="array", autorange="reversed", showgrid=False, automargin=True, row=2, col=col)
    fig.update_xaxes(visible=False)

    def ust_yazi(anahtar):
        en_iyi = {p: max(r[p][anahtar]["gruplar"].items(), key=lambda g: g[1]["kazanc"])[0] for p in PLATFORMLAR}
        ana = f"Scenario: the store earns most at {en_iyi[QUEST]} on Quest and {en_iyi[STEAM]} on Steam"
        if anahtar == "kazanc":
            varsayim = f"Assumption: 1 rating/review = {SATIS_CARPANI} sales at every price"
        else:
            c = list(KADEMELI_CARPAN.values())
            varsayim = f"Assumption: 1 rating/review = {c[0]} sales at $5, {c[3]} at $20, {c[-1]} at $35+"
        alt = (
            f"{varsayim} · store's cut {_yuzde(MAGAZA_PAYI)}<br>"
            f"Top: <b style='color:{NOTR}'>grey</b> = sales, <b>colour</b> = revenue · "
            "Bottom: <b>light shade</b> = the genre's single top earner"
        )
        # "$" signs are written as HTML entities so they are not read as LaTeX
        return f"<b>{ana}</b><br><span style='font-size:13px;color:#475569'>{alt}</span>".replace("$", "&#36;")

    iz = len(fig.data) // len(KAZANC_SENARYOLARI)
    fig.update_layout(
        title=dict(text=ust_yazi("kazanc"), yref="container", y=0.97, yanchor="top"), barmode="group", bargap=0.22, bargroupgap=0.04, height=990,
        margin=dict(l=40, r=40, t=175, b=30),
        updatemenus=[dict(
            type="buttons", direction="right", showactive=True, x=0.0, xanchor="left", y=1.045, yanchor="bottom",
            bgcolor="#F8FAFC", bordercolor="#CBD5E1", font=dict(size=13, color="#0F172A"),
            buttons=[dict(
                label=ad, method="update",
                args=[
                    {"visible": [i // iz == sira for i in range(len(fig.data))]},
                    {"title.text": ust_yazi(anahtar), **eksen[anahtar]},
                ],
            ) for sira, (anahtar, ad) in enumerate(KAZANC_SENARYOLARI)],
        )],
    )
    fig.update_layout({a.replace(".", "_"): v for a, v in eksen["kazanc"].items()})
    return fig


def _magaza_kazanc_metni(r):
    """(finding, how to read, caveat) for the store earnings chart."""
    ucuz_ad, on_ad = KAZANC_GRUPLARI[:2]
    cumleler = []
    for p, ad in ((QUEST, "On Meta Quest"), (STEAM, "On Steam")):
        k = r[p]["kazanc"]
        g, turler = k["gruplar"], list(k["turler"].items())
        satis_ad = max(g, key=lambda x: g[x]["satis"])
        kazanc_ad = max(g, key=lambda x: g[x]["kazanc"])
        dev = max(k["turler"].values(), key=lambda t: t["lider_kazanc"])["lider"]
        devsiz = sorted(
            ((t, v["kazanc"] - (v["lider_kazanc"] if v["lider"] == dev else 0)) for t, v in turler), key=lambda x: -x[1],
        )[0][0]
        cumle = (
            f"{ad}, games at {ucuz_ad} make <b>{_para(g[ucuz_ad]['kazanc'] / MAGAZA_PAYI)}</b> a month from <b>{_adet(g[ucuz_ad]['satis'])}</b> sales, "
            f"while {on_ad} games make <b>{_para(g[on_ad]['kazanc'] / MAGAZA_PAYI)}</b> from <b>{_adet(g[on_ad]['satis'])}</b>. "
            f"The {ucuz_ad} group brings <b>{fmt_sayi(g[ucuz_ad]['satis_payi'], 0)}%</b> of sales but only "
            f"<b>{fmt_sayi(g[ucuz_ad]['kazanc_payi'], 0)}%</b> of the store's income; {on_ad} games bring in "
            f"<b>{fmt_sayi(g[on_ad]['kazanc'] / g[ucuz_ad]['kazanc'], 1)} times</b> as much. The <b>{satis_ad}</b> group sells the most "
            f"and <b>{kazanc_ad}</b> earns the most, with "
            f"{fmt_sayi(100 * g[kazanc_ad]['lider_kazanc'] / g[kazanc_ad]['kazanc'], 0)}% of that coming from one game, "
            f"{escape(g[kazanc_ad]['lider'])}. The top-earning genre is <b>{turler[0][0]}</b> "
            f"({_para(turler[0][1]['kazanc'])} a month)"
        )
        if devsiz != turler[0][0]:
            cumle += f", but that depends on a single game: without {escape(dev)}, <b>{devsiz}</b> would be first"
        cumleler.append(cumle + ".")
    q, s = (r[p]["kazanc"]["gruplar"] for p in PLATFORMLAR)
    enler = [max(g, key=lambda x: g[x]["satis"]) == ucuz_ad for g in (q, s)]
    yani = {
        (False, True): f"In this scenario games at {ucuz_ad} take a large share of sales on Steam but a small share of income. "
                       "On Quest cheap games lead in neither.",
    }.get(tuple(enler), f"Games at {ucuz_ad} have a larger share of sales than of income.")
    # Second scenario: how much do the ranking and the $5 share change?
    degisim = []
    for p, ad in ((QUEST, "on Quest"), (STEAM, "on Steam")):
        once, sonra = r[p]["kazanc"]["gruplar"], r[p]["kazanc_kademeli"]["gruplar"]
        lider_once, lider_sonra = (max(x, key=lambda a: x[a]["kazanc"]) for x in (once, sonra))
        degisim.append(
            f"{ad} the {ucuz_ad} group makes <b>{_para(sonra[ucuz_ad]['kazanc'] / MAGAZA_PAYI)}</b> "
            f"instead of {_para(once[ucuz_ad]['kazanc'] / MAGAZA_PAYI)}, and the top earner "
            + (f"is still <b>{lider_sonra}</b>" if lider_once == lider_sonra else f"becomes <b>{lider_sonra}</b>")
        )
    gercekci = (
        " <b>A more realistic scenario:</b> People who pay more may play longer and review more often, while cheap games are "
        "often bought on sale or in bundles and never reviewed. For that reason we find the second button more realistic: it lets one review of a cheap game "
        "stand for more sales. In that view, " + "; ".join(degisim) + "."
    )
    okuma = (
        "The buttons switch between two assumptions: the first uses the same number of sales per review at every price, the second uses more for cheap games. "
        "In the top row each game counts once, in the nearest price group. Bar length is that group's share of the store total; "
        "the label gives monthly sales, revenue and the store's cut. A grey bar longer than the coloured one means the group sells a lot but "
        "earns little. In the bottom row the full bar is the store's monthly cut from that genre, and the light end comes from one game. "
        "A game with several genres has its income split equally between them."
    )
    dikkat = (
        f"This is a scenario, not real sales data. The first view assumes that every rating or review stands for {SATIS_CARPANI} sales and that the store "
        f"keeps {_yuzde(MAGAZA_PAYI)}. Changing those two numbers changes the dollar amounts but not the shares or the order. "
        "If the ratio differs by price or genre, the order can change too. The multipliers in the second view ("
        + ", ".join(f"{a}: {c}" for a, c in KADEMELI_CARPAN.items())
        + ") are our own assumption; our data cannot show that review rates rise with price. We used list prices, without discounts, free games or "
        "in-app purchases. Sales are not unique users, since one person can buy several games. "
        "The data also cannot tell how much being featured would raise sales."
    )
    return " ".join(cumleler) + gercekci + " <b>In practice:</b> " + yani, okuma, dikkat


def fiyat_ilgi_basari(r):
    """(figure, (finding, how to read, caveat)) of ML-2 for the models section."""
    kiyas = {p: r[p]["kiyas"] for p in PLATFORMLAR}
    (q_ridge, q_orman, q), (s_ridge, s_orman, s) = (k.values() for k in kiyas.values())
    en_iyi = all(max(k, key=lambda ad: k[ad]["ikili"]) == _SECILEN for k in kiyas.values())
    fig = basari_grafigi(
        {p: [v["ikili"] for v in k.values()] for p, k in kiyas.items()},
        ("Ridge", "Random Forest", "<b>Gradient boosting<br>(our model)</b>"),
        "ML-2: Gradient boosting is best at telling which of two games draws more interest" if en_iyi
        else "ML-2: How well do the models tell which of two games draws more interest?",
        "How often the more popular of two random games is picked correctly · publishers the model has never seen",
        vurgulu=2,
    )
    mesaj = (
        "We give the model the price, publisher size, release year and genres of two games and ask which one draws more interest. "
        f"It is right <b>{_yuzde(q['ikili'])}</b> of the time on Meta Quest and <b>{_yuzde(s['ikili'])}</b> on Steam. "
        f"Ridge gets {_yuzde(q_ridge['ikili'])} and {_yuzde(s_ridge['ikili'])}, Random Forest {_yuzde(q_orman['ikili'])} and "
        f"{_yuzde(s_orman['ikili'])}. "
        "<b>In practice:</b> A developer with two game ideas can use it to see which one is more likely to draw attention."
    )
    okuma = (
        "The taller the bar, the more often the model is right. The dark bars are the model we use. Tossing a coin would be right 50% of the time."
    )
    dikkat = (
        f"The lead over Random Forest is small. Technical measures for our model: R² is {fmt_sayi(q['r2'], 2)} on Quest and {fmt_sayi(s['r2'], 2)} on Steam; "
        f"mean absolute error is {fmt_sayi(q['mae'], 2)} and {fmt_sayi(s['mae'], 2)} (log scale). The model orders games better than it guesses exact "
        "numbers, because interest also depends on things these four inputs do not cover, such as quality and promotion."
    )
    return model_etiketi(fig, "Ridge, Random Forest and gradient boosting (regression)"), (mesaj, okuma, dikkat)


_MODELSIZ = "none · summary of the real data"


def fiyat_ilgi_figures(mq, sv, r):
    """Returns [etki_fig, ucuz_pahali_fig, bolunme_fig, tur_fiyat_fig, olcek_fig, kazanc_fig]."""
    return [
        model_etiketi(_etki_figuru(r), "gradient boosting (HistGradientBoostingRegressor) · median prediction"),
        model_etiketi(_ucuz_pahali_figuru(r), _MODELSIZ),
        model_etiketi(_pazar_bolunme_figuru(r), _MODELSIZ),
        model_etiketi(_tur_fiyat_toplam_figuru(r), _MODELSIZ),
        model_etiketi(_olcek_figuru(r), _MODELSIZ),
        model_etiketi(_magaza_kazanc_figuru(r), "none · scenario based on assumptions"),
    ]


def _ucuz_pahali_metni(r):
    ucuz_ad, pahali_ad = f"${FIYATLAR[0]}", f"${FIYATLAR[-1]}"
    cumleler = []
    for p, ad, birim in ((QUEST, "On Meta Quest", "ratings"), (STEAM, "On Steam", "reviews")):
        ucuz, pahali, oran = _ucuz_pahali_ozet(r, p)
        yon = f"{fmt_sayi(oran, 1)} times" if oran >= 1 else "about half" if 0.4 <= oran <= 0.6 else f"{fmt_sayi(oran, 1)} times"
        basari = (
            f"a successful {ucuz_ad} game at the edge of the top 10% ({fmt_sayi(ucuz['p90'], 1)}) "
            f"{'beats' if ucuz['p90'] > pahali['medyan'] else 'does not beat'} a typical {pahali_ad} game ({fmt_sayi(pahali['medyan'], 1)})"
        )
        cumleler.append(
            f"{ad}, {fmt_sayi(ucuz['n'], 0)} games around {ucuz_ad} collect <b>{_tam(ucuz['toplam'])}</b> {birim} a month in total and "
            f"{fmt_sayi(pahali['n'], 0)} games around {pahali_ad} collect <b>{_tam(pahali['toplam'])}</b>, "
            f"so the cheap band draws <b>{yon}</b> the interest of the expensive one. Game by game, {basari}, "
            f"and <b>{fmt_sayi(100 * ucuz['gecen'] / ucuz['n'], 0)}%</b> of {ucuz_ad} games draw more interest than the typical {pahali_ad} game."
        )
    paylar = [
        f"{fmt_sayi(100 * r[p]['bant'][FIYATLAR[0]]['gecen'] / r[p]['bant'][FIYATLAR[0]]['n'], 0)}% on {ad}"
        for p, ad in ((QUEST, "Quest"), (STEAM, "Steam"))
    ]
    mesaj = (
        " ".join(cumleler)
        + f" <b>In practice:</b> A cheap game can draw more interest than a typical {pahali_ad} one, but few "
        f"manage it ({', '.join(paylar)}). The typical cheap game stays far behind the typical expensive game."
    )
    okuma = (
        f"The top row adds up the monthly interest of every game at that price: what the market gives to {ucuz_ad} and {pahali_ad} games in total. "
        f"The bottom row looks at a single game. Its middle bar is the entry point to the top 10% of {ucuz_ad} games, so "
        "a “successful cheap game” draws at least that much. The stores use different units, so compare bars within one store."
    )
    dikkat = (
        f"This chart shows real games, not model predictions. The {pahali_ad} band holds few games, so "
        "one big hit can raise its total noticeably. We have no sales figures; "
        "monthly ratings or reviews are only an indirect sign of sales."
    )
    return mesaj, okuma, dikkat


def fiyat_ilgi_text(r):
    """Returns (finding, how to read, caveat) for the six charts."""
    q, s = r[QUEST], r[STEAM]

    def deger(p, etken, ad):
        return fmt_sayi(next(x[1] for x in r[p]["etki"][etken] if x[0] == ad), 1)

    mesaj_2 = (
        f"With the other three factors unchanged, raising the price from $10 to $25 takes expected interest on Meta Quest from "
        f"<b>{deger(QUEST, 'fiyat', '$10')}</b> to <b>{deger(QUEST, 'fiyat', '$25')}</b> ratings a month, and on Steam from "
        f"<b>{deger(STEAM, 'fiyat', '$10')}</b> to <b>{deger(STEAM, 'fiyat', '$25')}</b> reviews. "
        f"Moving from a one-game publisher to one with 10 or more games takes it from {deger(QUEST, 'yayinci', '1 game')} to "
        f"{deger(QUEST, 'yayinci', '10+ games')} on Quest and from {deger(STEAM, 'yayinci', '1 game')} to "
        f"{deger(STEAM, 'yayinci', '10+ games')} on Steam. The genre with the highest expected interest is <b>{q['etki']['tur'][0][0]}</b> on Quest "
        f"and <b>{s['etki']['tur'][0][0]}</b> on Steam. "
        "<b>In practice:</b> Compare your game with others of the same price, year, genre and publisher size."
    )
    okuma_2 = (
        "Pick a factor with the buttons. The bars show the monthly interest the model would expect from a typical game if only that factor "
        "changed. In the price view, the number after Σ is the total monthly interest of all real games "
        "at that price: a crowded price band can draw a lot in total even when each game draws little. "
        "The stores use different units, so compare bars within one store."
    )
    dikkat_2 = (
        "These are not causes and effects. Raising a price will not by itself bring more interest; big productions simply launch at higher prices. "
        f"For publishers the model has never seen, the four factors explain {_yuzde(q['r2'])} of the variation in log interest on Quest and {_yuzde(s['r2'])} on Steam. "
        "The rest lies outside these inputs. "
        "Games collect more ratings and reviews in their first months, so recent years look high. "
        "Publisher size is the number of games in 2026; the publisher may have been smaller at launch. "
        "The Steam data is not the whole store but 2,000 non-VR games drawn at random from its most visible part."
    )
    def _pazar_satir(p, mod, katman):
        return next(s for s in r[p]["pazar"][mod] if s["katman"] == katman)

    q_u10 = _pazar_satir(QUEST, "ucretli", "<$10")
    q_u20 = _pazar_satir(QUEST, "ucretli", "$10–20")
    q_u20p = _pazar_satir(QUEST, "ucretli", "$20+")
    q_ucr = _pazar_satir(QUEST, "tumu", "Free")
    s_u10 = _pazar_satir(STEAM, "ucretli", "<$10")
    s_u20p = _pazar_satir(STEAM, "ucretli", "$20+")

    mesaj_3 = (
        f"The simple view, that cheap games attract the most people, is partly right. Among paid Steam games the <b>largest share of total interest</b> "
        f"goes to the cheapest tier, under $10 (<b>{fmt_sayi(s_u10['ilgi_payi'], 0)}%</b>). But "
        f"<b>{fmt_sayi(s_u10['oyun_payi'], 0)}%</b> of the games are in that tier too, so the interest is divided among many titles and the "
        f"median game gets {fmt_sayi(s_u10['medyan_ilgi'], 1)} reviews a month (the $20+ tier has {fmt_sayi(s_u20p['oyun_payi'], 0)}% of games "
        f"and {fmt_sayi(s_u20p['ilgi_payi'], 0)}% of interest). On Meta Quest there is also <b>pressure from free games</b>: "
        f"they take <b>{fmt_sayi(q_ucr['ilgi_payi'], 0)}%</b> of all interest in the data. Among paid games the biggest "
        f"share belongs to $10–20 ({fmt_sayi(q_u20['ilgi_payi'], 0)}%), while the {fmt_sayi(q_u10['oyun_payi'], 0)}% of games under $10 "
        f"share only {fmt_sayi(q_u10['ilgi_payi'], 0)}% of the interest. "
        "<b>In practice:</b> The cheap tier draws a lot of interest in total, but spreads it over far more games. That fits with the low interest per game."
    )
    okuma_3 = (
        "In each price tier the grey bar is the share of games and the coloured bar the share of total monthly interest. "
        "A grey bar longer than the coloured one means the tier is crowded and each game gets less. Use the button to add free games."
    )
    dikkat_3 = (
        "The ML-2 regression predicts the expected interest of one game, not the size of the market. "
        "A crowded price tier can therefore look weak per game even when it draws a lot in total."
    )

    def _en_buyuk_hucre(p, alan):
        tf = r[p]["tur_fiyat"]
        en_i, en_j, en_v = 0, 0, -1.0
        for i, sat in enumerate(tf[alan]):
            for j, v in enumerate(sat):
                if v > en_v:
                    en_i, en_j, en_v = i, j, v
        return tf["turler"][en_i], tf["katmanlar"][en_j], en_v, tf["oyun"][en_i][en_j]

    q_t_tur, q_t_kat, q_t_val, q_t_n = _en_buyuk_hucre(QUEST, "toplam")
    s_t_tur, s_t_kat, s_t_val, s_t_n = _en_buyuk_hucre(STEAM, "toplam")
    q_m_tur, q_m_kat, q_m_val, _ = _en_buyuk_hucre(QUEST, "medyan")
    s_m_tur, s_m_kat, s_m_val, _ = _en_buyuk_hucre(STEAM, "medyan")

    mesaj_4 = (
        f"Total interest and interest per game peak in different places. The largest monthly total on "
        f"Meta Quest is <b>{q_t_tur} · {q_t_kat}</b> ({fmt_sayi(q_t_val, 0)} ratings/month, {fmt_sayi(q_t_n, 0)} games) and on "
        f"Steam <b>{s_t_tur} · {s_t_kat}</b> ({fmt_sayi(s_t_val, 0)} reviews/month, {fmt_sayi(s_t_n, 0)} games). "
        f"By the median per game, the peak moves to <b>{q_m_tur} · {q_m_kat}</b> on Meta Quest ({fmt_sayi(q_m_val, 1)}) "
        f"and <b>{s_m_tur} · {s_m_kat}</b> on Steam ({fmt_sayi(s_m_val, 1)}). "
        "<b>In practice:</b> Look at totals to see where demand gathers, and at medians to see what one game is left with after competition."
    )
    okuma_4 = (
        "Darker cells hold higher values. The number of games in each cell is written under its value. "
        "Switch between total and typical interest with the buttons and watch where the dark cells move."
    )
    dikkat_4 = (
        "A game can have several genres. To avoid counting it twice, its monthly interest was split equally between them."
    )

    def _olcek_val(p, etiket, katman):
        return next(s["degerler"][katman] for s in r[p]["olcek"] if s["etiket"] == etiket)

    mesaj_5 = (
        f"Crowding is not the only reason for the gap: expensive and cheap games are different kinds of product. "
        f"On Meta Quest, productions of 2 GB or more make up <b>{fmt_sayi(_olcek_val(QUEST, 'Large production (≥2 GB)', '<$10'), 0)}%</b> of games under $10 "
        f"and <b>{fmt_sayi(_olcek_val(QUEST, 'Large production (≥2 GB)', '$20+'), 0)}%</b> at $20+. Being in Horizon+ "
        f"and having been on sale are also clearly more common in the top tier. Small projects that never reached 10 ratings "
        f"are <b>{fmt_sayi(_olcek_val(QUEST, 'Fewer than 10 ratings', '<$10'), 0)}%</b> of games under $10 and only "
        f"<b>{fmt_sayi(_olcek_val(QUEST, 'Fewer than 10 ratings', '$20+'), 0)}%</b> at $20+. "
        f"On Steam, DLC is more common at $20+ as well ({fmt_sayi(_olcek_val(STEAM, 'Has DLC', '$20+'), 0)}% against "
        f"{fmt_sayi(_olcek_val(STEAM, 'Has DLC', '<$10'), 0)}% under $10), as are multiple trailers and larger publishers. "
        "<b>In practice:</b> This does not show that a high price raises interest. Well-funded, heavily promoted games that later go on sale tend to launch at a high list price, so price and interest rise together."
    )
    okuma_5 = (
        "Each row is a sign of production scale or visibility; the three bars give its share (%) in the <$10, $10–20 and $20+ tiers. "
        "Read along the price tiers within a row: the wider the bars spread, the more that sign changes with price."
    )
    dikkat_5 = (
        "The large-production share uses only games with a known install size. "
        "Prices are list prices before discounts. Expensive games go on sale more often, so some players paid less for them."
    )
    return [
        (mesaj_2, okuma_2, dikkat_2),
        _ucuz_pahali_metni(r),
        (mesaj_3, okuma_3, dikkat_3),
        (mesaj_4, okuma_4, dikkat_4),
        (mesaj_5, okuma_5, dikkat_5),
        _magaza_kazanc_metni(r),
    ]


def fiyat_ilgi_hesaplayici_html(r):
    """Tool that shows the expected interest for a store, price, publisher size, year and genre.

    All predictions are computed in advance, so it works in Colab without calling Python again.
    """
    kok = f"vr-tahmin-{uuid4().hex[:8]}"
    veri = {
        p: dict(
            renk=PLATFORM_RENK[p], birim="ratings" if p == QUEST else "reviews",
            turler=[_TUM_TURLER, *r[p]["turler"]],
            yillar=[f"{y} or earlier" if p == STEAM and y == r[p]["yillar"][0] else str(y) for y in r[p]["yillar"]],
            izgara=r[p]["izgara"], benzer=r[p]["benzer"],
        ) for p in PLATFORMLAR
    }
    veri_json = json.dumps(veri, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    kapsama = " and ".join(f"{_yuzde(r[p]['kapsama'])} of real games {ad}" for ad, p in (("on Quest", QUEST), ("on Steam", STEAM)))

    def secim(ad, etiket, secenekler=()):
        ic = "".join(f'<option value="{i}">{escape(s)}</option>' for i, s in enumerate(secenekler))
        return (
            f'<label style="flex:1 1 150px;font-size:12.5px;font-weight:600;color:#475569">{etiket}'
            f'<select data-s="{ad}" style="display:block;width:100%;margin-top:4px;padding:8px;border:1px solid #cbd5e1;'
            f'border-radius:6px;background:#fff;color:#0f172a;font-size:14px">{ic}</select></label>'
        )

    secimler = (
        secim("magaza", "Store", PLATFORMLAR) + secim("fiyat", "Price", [f"${f}" for f in FIYATLAR])
        + secim("yayinci", "Games by the publisher", YAYINCI_GRUPLARI) + secim("yil", "Release year") + secim("tur", "Genre")
    )
    return f"""
<div id="{kok}" style="margin:10px 0 16px;padding:14px 16px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;font:14px/1.45 Arial,Helvetica,sans-serif;color:#0f172a;">
  <div style="font-weight:700;font-size:15px;">Describe your game and see its expected interest</div>
  <div style="font-size:12.5px;color:#475569;margin-bottom:10px;"><b>Model:</b> gradient boosting (HistGradientBoostingRegressor), using price, publisher size, release year and genre together.</div>
  <div style="display:flex;flex-wrap:wrap;gap:10px;">{secimler}</div>
  <div data-s="sonuc" style="margin-top:12px;padding:12px 14px;background:#fff;border:1px solid #e2e8f0;border-radius:8px;"></div>
  <div style="font-size:12px;color:#475569;margin-top:8px;">In testing, {kapsama} fell inside the range the model gave for that game (target 50%). The range above averages over similar genre mixes and was not tested separately. Very new games draw more interest in their first months, so predictions for the latest year run high.</div>
</div>
<script>
(function() {{
  const kok = document.getElementById("{kok}");
  if (!kok) return;
  const V = {veri_json};
  const MAGAZA = {json.dumps(PLATFORMLAR)}, NF = {len(FIYATLAR)};
  const el = (ad) => kok.querySelector('[data-s="' + ad + '"]');
  const sayi = (v) => Number(v).toLocaleString("en-US", {{maximumFractionDigits: v < 100 ? 1 : 0}});
  function doldur(s, liste, secili) {{
    s.replaceChildren(...liste.map((ad, i) => new Option(ad, i)));
    s.value = Math.max(0, liste.indexOf(secili));
  }}
  function magazaDegisti() {{
    const m = V[MAGAZA[el("magaza").value]];
    const yil = el("yil").selectedOptions[0], tur = el("tur").selectedOptions[0];
    const eskiYil = yil ? yil.text : "";
    doldur(el("yil"), m.yillar, m.yillar.includes(eskiYil) ? eskiYil : m.yillar[m.yillar.length - 1]);
    doldur(el("tur"), m.turler, tur ? tur.text : m.turler[0]);
    goster();
  }}
  function goster() {{
    const m = V[MAGAZA[el("magaza").value]];
    const i = (Number(el("yayinci").value) * m.yillar.length + Number(el("yil").value)) * NF + Number(el("fiyat").value);
    const t = Number(el("tur").value), d = m.izgara[t][i], n = m.benzer[t][i];
    const uyari = n === 0
      ? '<span style="color:#b45309;font-weight:600;">Our data has no game like this; treat the number as a rough guess.</span>'
      : n < 10
      ? '<span style="color:#b45309;font-weight:600;">Our data has only ' + n + (n === 1 ? ' game' : ' games') + ' like this; do not rely on the estimate.</span>'
      : 'Our data has ' + sayi(n) + ' games like this.';
    el("sonuc").innerHTML =
      '<div style="font-size:12.5px;color:#475569;">Expected typical interest</div>' +
      '<div style="font-size:26px;font-weight:700;color:' + m.renk + ';">' + sayi(d[1]) + ' ' + m.birim + ' a month</div>' +
      (n ? '<div>Middle range the model expects: <b>' + sayi(d[0]) + ' – ' + sayi(d[2]) + '</b></div>' : '') +
      '<div style="font-size:12.5px;color:#475569;margin-top:4px;">' + uyari + ' (same genre and publisher group, ±1 year, ±$5)</div>';
  }}
  el("fiyat").value = {FIYATLAR.index(20)};
  el("magaza").addEventListener("change", magazaDegisti);
  ["fiyat", "yayinci", "yil", "tur"].forEach((ad) => el(ad).addEventListener("change", goster));
  magazaDegisti();
}})();
</script>
"""
