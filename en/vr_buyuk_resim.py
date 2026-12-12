"""The big picture: catalogue treemap and success-flow Sankey.

Functions:
- buyuk_compute(mq, sv) -> dictionary of results
- buyuk_figures(mq, sv, r) -> [treemap_fig, sankey_fig]
- buyuk_text(r) -> [(finding, how to read, caveat), (finding, how to read, caveat)]

Meta Quest and Steam rows are never merged; each store is computed on its own
and drawn as a separate trace.
"""

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from vr_lib import FIYAT_KATMANLARI
from vr_style import NOTR, PLATFORM_RENK, VURGU, baslik, fmt_sayi, tr_tur

QUEST, STEAM = "Meta Quest", "Steam"
PLATFORMLAR = (QUEST, STEAM)
STEAM_NOTU = "The Steam data is not the whole store but 2,000 non-VR games drawn at random from its most visible part."

TREEMAP_ILK_N = 12
SANKEY_ILK_TUR = 6
SANKEY_MIN_YOL = 30

SONUC_ONE_CIKTI = "Stood out in its year"
SONUC_CIKMADI = "Did not stand out"
DIGER_TUR = "Other"

_RENK_ONE_CIKTI = "rgba(22, 163, 74, 0.36)"
_RENK_CIKMADI = "rgba(148, 163, 184, 0.28)"

_KALITE_RENK_OLCEGI = [
    [0.00, "#DC2626"],
    [0.25, "#F59E0B"],
    [0.50, "#E2E8F0"],
    [0.75, "#4ADE80"],
    [1.00, "#15803D"],
]


def _veriler(mq, sv):
    return ((QUEST, mq), (STEAM, sv))


def _yer(platform):
    return "on Meta Quest" if platform == QUEST else "on Steam"


def _sayi(deger, basamak=1):
    """Formats a number with thousands separators."""
    if deger is None or not np.isfinite(float(deger)):
        return "—"
    metin = f"{float(deger):,.{basamak}f}"
    if basamak > 0:
        metin = metin.rstrip("0").rstrip(".")
    return metin


def _temiz_ad(ad):
    return " ".join(str(ad).split())


def _tur_tr(deger):
    if pd.isna(deger) or not str(deger).strip():
        return "Unknown"
    return tr_tur(str(deger).strip())


def _kalite_metni(platform, deger, ortalama=False):
    if deger is None or not np.isfinite(float(deger)):
        return "—"
    val = float(deger)
    ek = " (weighted mean)" if ortalama else ""
    if platform == QUEST:
        return f"{_sayi(val, 2)} stars{ek}"
    return f"{_sayi(val * 100.0, 1)}% positive{ek}"


def _kalite_sirasi_0_100(seri):
    """Scales the quality rank within a store to 0–100 (100 = best)."""
    n = len(seri)
    if n <= 1:
        return pd.Series(np.full(n, 100.0), index=seri.index, dtype=float)
    sira = seri.rank(method="average")
    alt, ust = float(sira.min()), float(sira.max())
    if ust <= alt:
        return pd.Series(np.full(n, 50.0), index=seri.index, dtype=float)
    return ((sira - alt) / (ust - alt) * 100.0).astype(float)


def _agirlikli_ort(degerler, agirliklar):
    toplam = float(np.sum(agirliklar))
    if toplam <= 0:
        return float(np.mean(degerler)) if len(degerler) else 0.0
    return float(np.average(degerler, weights=agirliklar))


def _baslik_json(sonuc_cumlesi, alt_baslik):
    temiz = sonuc_cumlesi.replace("<b>", "").replace("</b>", "")
    return baslik(go.Figure(), temiz, alt_baslik).layout.title.to_plotly_json()


def _treemap_platform_hesapla(platform, veri):
    """Computes the treemap nodes and summary figures for one store."""
    pop_var = veri["populerlik"].notna() & veri["populerlik"].gt(0)
    dislanan_pop = int((~pop_var).sum())

    gecerli_maske = pop_var & veri["kalite"].notna()
    dislanan_kalite = int((pop_var & veri["kalite"].isna()).sum())
    tablo = veri.loc[gecerli_maske, ["baslik", "ana_tur", "populerlik", "kalite"]].copy()
    tablo["populerlik"] = tablo["populerlik"].astype(float)
    tablo["kalite"] = tablo["kalite"].astype(float)
    tablo["tur_tr"] = tablo["ana_tur"].map(_tur_tr)
    tablo["ad"] = tablo["baslik"].map(_temiz_ad)
    tablo["kalite_sira"] = _kalite_sirasi_0_100(tablo["kalite"])

    toplam_pop = float(tablo["populerlik"].sum())
    toplam_oyun = int(len(tablo))
    kok_sira = _agirlikli_ort(tablo["kalite_sira"].to_numpy(), tablo["populerlik"].to_numpy())
    kok_kalite = _agirlikli_ort(tablo["kalite"].to_numpy(), tablo["populerlik"].to_numpy())

    dugumler = [dict(
        id=platform,
        label=platform,
        parent="",
        value=toplam_pop,
        color=kok_sira,
        duzey="kok",
        ad=platform,
        tur="All genres",
        pop_metin=fmt_sayi(toplam_pop),
        kalite_metin=_kalite_metni(platform, kok_kalite, ortalama=True),
        sira_metin=_sayi(kok_sira, 0),
        oyun_sayisi=toplam_oyun,
    )]

    tur_ozetleri = []
    gruplar = sorted(
        tablo.groupby("tur_tr", sort=False),
        key=lambda oge: float(oge[1]["populerlik"].sum()),
        reverse=True,
    )

    for tur_tr, alt in gruplar:
        alt_sirali = alt.sort_values(
            ["populerlik", "kalite", "ad"], ascending=[False, False, True],
        ).reset_index(drop=True)
        tur_pop = float(alt_sirali["populerlik"].sum())
        tur_n = int(len(alt_sirali))
        tur_sira = _agirlikli_ort(
            alt_sirali["kalite_sira"].to_numpy(), alt_sirali["populerlik"].to_numpy(),
        )
        tur_kalite = _agirlikli_ort(
            alt_sirali["kalite"].to_numpy(), alt_sirali["populerlik"].to_numpy(),
        )
        tur_id = f"{platform}||{tur_tr}"
        tur_pay = (100.0 * tur_pop / toplam_pop) if toplam_pop > 0 else 0.0
        tur_ozetleri.append(dict(
            tur=tur_tr,
            oyun_sayisi=tur_n,
            populerlik=tur_pop,
            pay=tur_pay,
            kalite_sira=tur_sira,
        ))
        dugumler.append(dict(
            id=tur_id,
            label=tur_tr,
            parent=platform,
            value=tur_pop,
            color=tur_sira,
            duzey="tur",
            ad=f"{tur_tr} ({fmt_sayi(tur_n, 0)} games)",
            tur=tur_tr,
            pop_metin=fmt_sayi(tur_pop),
            kalite_metin=_kalite_metni(platform, tur_kalite, ortalama=True),
            sira_metin=_sayi(tur_sira, 0),
            oyun_sayisi=tur_n,
        ))

        ilk_oyunlar = alt_sirali.iloc[:TREEMAP_ILK_N]
        for sira_no, satir in ilk_oyunlar.iterrows():
            dugumler.append(dict(
                id=f"{tur_id}||g{sira_no}",
                label=satir["ad"],
                parent=tur_id,
                value=float(satir["populerlik"]),
                color=float(satir["kalite_sira"]),
                duzey="oyun",
                ad=satir["ad"],
                tur=tur_tr,
                pop_metin=fmt_sayi(satir["populerlik"]),
                kalite_metin=_kalite_metni(platform, satir["kalite"]),
                sira_metin=_sayi(satir["kalite_sira"], 0),
                oyun_sayisi=1,
            ))

        kalan = alt_sirali.iloc[TREEMAP_ILK_N:]
        if len(kalan) > 0:
            kalan_n = int(len(kalan))
            kalan_pop = float(kalan["populerlik"].sum())
            kalan_sira = _agirlikli_ort(
                kalan["kalite_sira"].to_numpy(), kalan["populerlik"].to_numpy(),
            )
            kalan_kalite = _agirlikli_ort(
                kalan["kalite"].to_numpy(), kalan["populerlik"].to_numpy(),
            )
            kalan_ad = f"Other {fmt_sayi(kalan_n, 0)} games"
            dugumler.append(dict(
                id=f"{tur_id}||diger",
                label=kalan_ad,
                parent=tur_id,
                value=kalan_pop,
                color=kalan_sira,
                duzey="diger",
                ad=kalan_ad,
                tur=tur_tr,
                pop_metin=fmt_sayi(kalan_pop),
                kalite_metin=_kalite_metni(platform, kalan_kalite, ortalama=True),
                sira_metin=_sayi(kalan_sira, 0),
                oyun_sayisi=kalan_n,
            ))

    en_buyuk_oyun = None
    if toplam_oyun > 0:
        ust_satir = tablo.sort_values(
            ["populerlik", "kalite", "ad"], ascending=[False, False, True],
        ).iloc[0]
        en_buyuk_oyun = dict(
            ad=ust_satir["ad"],
            tur=ust_satir["tur_tr"],
            populerlik=float(ust_satir["populerlik"]),
            pay=(100.0 * float(ust_satir["populerlik"]) / toplam_pop) if toplam_pop > 0 else 0.0,
            kalite=float(ust_satir["kalite"]),
            kalite_sira=float(ust_satir["kalite_sira"]),
        )

    return dict(
        dugumler=dugumler,
        tur_ozetleri=tur_ozetleri,
        en_buyuk_tur=tur_ozetleri[0] if tur_ozetleri else None,
        en_buyuk_oyun=en_buyuk_oyun,
        toplam_oyun=toplam_oyun,
        toplam_pop=toplam_pop,
        dislanan_pop=dislanan_pop,
        dislanan_kalite=dislanan_kalite,
    )


def _sankey_platform_hesapla(platform, veri):
    """Computes the price tier -> main genre -> outcome flow for one store."""
    gecerli = (
        veri["fiyat_katmani"].notna()
        & veri["ana_tur"].notna()
        & veri["kohort_ust25"].notna()
    )
    dislanan = int((~gecerli).sum())
    tablo = veri.loc[gecerli, ["fiyat_katmani", "ana_tur", "kohort_ust25"]].copy()
    tablo["fiyat_str"] = tablo["fiyat_katmani"].astype(str)
    tablo["tur_tr"] = tablo["ana_tur"].map(_tur_tr)
    tablo["ust25"] = tablo["kohort_ust25"].astype(bool)

    toplam_oyun = int(len(tablo))
    tur_sayim = tablo["tur_tr"].value_counts()
    ilk_turler = tur_sayim.head(SANKEY_ILK_TUR).index.tolist()
    tablo["tur_grubu"] = np.where(tablo["tur_tr"].isin(ilk_turler), tablo["tur_tr"], DIGER_TUR)

    fiyat_dugumleri = [k for k in FIYAT_KATMANLARI if (tablo["fiyat_str"] == k).any()]
    tur_dugumleri = list(ilk_turler)
    if (tablo["tur_grubu"] == DIGER_TUR).any():
        tur_dugumleri.append(DIGER_TUR)
    sonuc_dugumleri = [SONUC_ONE_CIKTI, SONUC_CIKMADI]

    etiketler = [*fiyat_dugumleri, *tur_dugumleri, *sonuc_dugumleri]
    indeks = {ad: i for i, ad in enumerate(etiketler)}

    # Node statistics
    dugum_bilgi = []
    for f in fiyat_dugumleri:
        alt = tablo.loc[tablo["fiyat_str"] == f]
        n = int(len(alt))
        ust = int(alt["ust25"].sum())
        oran = (100.0 * ust / n) if n else 0.0
        dugum_bilgi.append(dict(
            ad=f, sutun="Price tier", n=n,
            pay=(100.0 * n / toplam_oyun) if toplam_oyun else 0.0,
            oran=oran,
            ek_metin=f"Stand-out rate: {_sayi(oran, 1)}%",
            renk=PLATFORM_RENK[platform],
        ))
    for t in tur_dugumleri:
        alt = tablo.loc[tablo["tur_grubu"] == t]
        n = int(len(alt))
        ust = int(alt["ust25"].sum())
        oran = (100.0 * ust / n) if n else 0.0
        dugum_bilgi.append(dict(
            ad=t, sutun="Main genre", n=n,
            pay=(100.0 * n / toplam_oyun) if toplam_oyun else 0.0,
            oran=oran,
            ek_metin=f"Stand-out rate: {_sayi(oran, 1)}%",
            renk="#475569",
        ))
    for s_ad, s_deger, s_renk, s_not in (
        (SONUC_ONE_CIKTI, True, VURGU, "Top 25% by monthly interest among games released the same year"),
        (SONUC_CIKMADI, False, NOTR, "Outside the top 25% among games released the same year"),
    ):
        n = int((tablo["ust25"] == s_deger).sum())
        dugum_bilgi.append(dict(
            ad=s_ad, sutun="Result within release year", n=n,
            pay=(100.0 * n / toplam_oyun) if toplam_oyun else 0.0,
            oran=100.0 if s_deger else 0.0,
            ek_metin=s_not,
            renk=s_renk,
        ))

    # Price tier + genre routes (to find the best one with at least SANKEY_MIN_YOL games)
    yol_ozet = (
        tablo.groupby(["fiyat_str", "tur_grubu"], observed=True)
        .agg(oyun=("ust25", "size"), one_cikan=("ust25", "sum"))
        .reset_index()
    )
    yol_ozet["oran"] = 100.0 * yol_ozet["one_cikan"] / yol_ozet["oyun"]
    yollar = [
        dict(
            fiyat=satir["fiyat_str"],
            tur=satir["tur_grubu"],
            oyun=int(satir["oyun"]),
            one_cikan=int(satir["one_cikan"]),
            cikmayan=int(satir["oyun"] - satir["one_cikan"]),
            oran=float(satir["oran"]),
        )
        for _, satir in yol_ozet.iterrows()
    ]
    yol_harita = {(y["fiyat"], y["tur"]): y for y in yollar}
    yeterli_yollar = [y for y in yollar if y["oyun"] >= SANKEY_MIN_YOL]
    en_iyi_yol = max(
        yeterli_yollar,
        key=lambda y: (y["oran"], y["oyun"]),
        default=None,
    )

    # Links take the colour of their final node (stood out = green, did not = grey)
    baglantilar = []
    for ust25, sonuc_ad, renk in (
        (True, SONUC_ONE_CIKTI, _RENK_ONE_CIKTI),
        (False, SONUC_CIKMADI, _RENK_CIKMADI),
    ):
        for f in fiyat_dugumleri:
            for t in tur_dugumleri:
                yol = yol_harita.get((f, t))
                if not yol:
                    continue
                adet = yol["one_cikan"] if ust25 else yol["cikmayan"]
                if adet <= 0:
                    continue
                oran = 100.0 * adet / yol["oyun"]
                baglantilar.append(dict(
                    source=indeks[f],
                    target=indeks[t],
                    value=int(adet),
                    color=renk,
                    kaynak_ad=f,
                    hedef_ad=t,
                    sonuc_ad=sonuc_ad,
                    toplam=int(yol["oyun"]),
                    oran=float(oran),
                    asama=1,
                ))

    for ust25, sonuc_ad, renk in (
        (True, SONUC_ONE_CIKTI, _RENK_ONE_CIKTI),
        (False, SONUC_CIKMADI, _RENK_CIKMADI),
    ):
        for t in tur_dugumleri:
            alt = tablo.loc[tablo["tur_grubu"] == t]
            tur_toplam = int(len(alt))
            adet = int((alt["ust25"] == ust25).sum())
            if adet <= 0:
                continue
            oran = 100.0 * adet / tur_toplam
            baglantilar.append(dict(
                source=indeks[t],
                target=indeks[sonuc_ad],
                value=int(adet),
                color=renk,
                kaynak_ad=t,
                hedef_ad=sonuc_ad,
                sonuc_ad=sonuc_ad,
                toplam=tur_toplam,
                oran=float(oran),
                asama=2,
            ))

    # Column x positions (0.01 -> 0.50 -> 0.99) and evenly spaced y positions
    def _sutun_y(adet):
        if adet <= 1:
            return [0.5]
        return np.linspace(0.06, 0.94, adet).tolist()

    dugum_x = (
        [0.01] * len(fiyat_dugumleri)
        + [0.50] * len(tur_dugumleri)
        + [0.99] * len(sonuc_dugumleri)
    )
    dugum_y = (
        _sutun_y(len(fiyat_dugumleri))
        + _sutun_y(len(tur_dugumleri))
        + [0.24, 0.72]
    )

    return dict(
        etiketler=etiketler,
        dugum_bilgi=dugum_bilgi,
        dugum_x=dugum_x,
        dugum_y=dugum_y,
        baglantilar=baglantilar,
        fiyat_dugumleri=fiyat_dugumleri,
        tur_dugumleri=tur_dugumleri,
        sonuc_dugumleri=sonuc_dugumleri,
        yollar=yollar,
        en_iyi_yol=en_iyi_yol,
        toplam_oyun=toplam_oyun,
        dislanan=dislanan,
    )


def buyuk_compute(mq, sv):
    """Computes every number behind the treemap and the Sankey, separately for each store."""
    treemap = {p: _treemap_platform_hesapla(p, veri) for p, veri in _veriler(mq, sv)}
    sankey = {p: _sankey_platform_hesapla(p, veri) for p, veri in _veriler(mq, sv)}
    return dict(treemap=treemap, sankey=sankey)


def _treemap_text(r):
    tm = r["treemap"]
    mq_tur = tm[QUEST]["en_buyuk_tur"]
    sv_tur = tm[STEAM]["en_buyuk_tur"]

    if mq_tur and sv_tur:
        if mq_tur["tur"] == sv_tur["tur"]:
            bulgu = (
                f"{mq_tur['tur']} takes the largest share of interest in both catalogues: "
                f"<b>{_sayi(mq_tur['pay'], 1)}%</b> on Meta Quest and "
                f"<b>{_sayi(sv_tur['pay'], 1)}%</b> on Steam."
            )
            if mq_tur["pay"] >= sv_tur["pay"] + 15:
                yani = (
                    "Interest in the VR store is packed into one genre, "
                    "while the Steam sample spreads it more evenly. Click the boxes to compare "
                    "the well-rated games inside a genre."
                )
            else:
                yani = (
                    "In both stores interest gathers in the leading genre and a few of its biggest "
                    "games. Open the boxes to compare the well-rated games inside a genre."
                )
        else:
            bulgu = (
                f"The genre with the largest share of interest is {mq_tur['tur']} on Meta Quest "
                f"(<b>{_sayi(mq_tur['pay'], 1)}%</b>) and {sv_tur['tur']} on Steam "
                f"(<b>{_sayi(sv_tur['pay'], 1)}%</b>)."
            )
            yani = (
                "Interest gathers in different genres in the two stores. "
                "Open the boxes to see the well-rated games inside each genre."
            )
        mesaj = f"{bulgu} <b>In practice:</b> {yani}"
    else:
        mesaj = (
            "No popularity data was found for the catalogue map. "
            "<b>In practice:</b> We cannot compare genres by interest with this data."
        )

    okuma = (
        "Box area is the number of people who rated the game; colour is its quality rank (0–100) within its own store. "
        "Click a genre or a game to zoom in, and use the strip at the top to go back."
    )

    dislananlar = [
        f"{fmt_sayi(tm[p]['dislanan_pop'], 0)} games {_yer(p)}"
        for p in PLATFORMLAR
        if tm[p]["dislanan_pop"] > 0
    ]
    if dislananlar:
        dis_metin = f"Games without popularity data ({' and '.join(dislananlar)}) were left out. "
    else:
        dis_metin = ""
    dikkat = (
        f"{dis_metin}The colour rank is relative to each store. {STEAM_NOTU}"
    )
    return mesaj, okuma, dikkat


def _sankey_platform_baslik(platform, en_iyi):
    if not en_iyi:
        return f"No price and genre route with at least {SANKEY_MIN_YOL} games {_yer(platform)}"
    return (
        f"Route with the highest stand-out rate {_yer(platform)}: "
        f"{en_iyi['fiyat']} · {en_iyi['tur']} ({_sayi(en_iyi['oran'], 1)}%)"
    )


def _yol_adi(sk):
    """Turns the best route of each store into a short readable phrase."""
    yollar = []
    for p in PLATFORMLAR:
        y = sk[p]["en_iyi_yol"]
        if y:
            fiyat_ifade = "free" if y["fiyat"] == "Free" else y["fiyat"]
            ad = f"{fiyat_ifade} {y['tur'].lower()}"
            if ad not in yollar:
                yollar.append(ad)
    return " and ".join(yollar)


def _sankey_text(r):
    sk = r["sankey"]
    parcalar = []
    for p in PLATFORMLAR:
        en_iyi = sk[p]["en_iyi_yol"]
        if en_iyi:
            parcalar.append(
                f"{en_iyi['fiyat']} · {en_iyi['tur']} {_yer(p)} "
                f"(<b>{_sayi(en_iyi['oran'], 1)}%</b>, "
                f"{fmt_sayi(en_iyi['one_cikan'], 0)} of {fmt_sayi(en_iyi['oyun'], 0)} games)"
            )
    if parcalar:
        genel = []
        for p in PLATFORMLAR:
            yollar = sk[p]["yollar"]
            toplam = sum(y["oyun"] for y in yollar)
            cikan = sum(y["one_cikan"] for y in yollar)
            if toplam:
                genel.append(f"<b>{_sayi(100.0 * cikan / toplam, 0)}%</b> {_yer(p)}")
        mesaj = (
            f"Across all games, the share that stands out among same-year releases is {' and '.join(genel)}. "
            f"Among routes with at least {SANKEY_MIN_YOL} games, the highest rates belong to {' and '.join(parcalar)}. "
            f"<b>In practice:</b> Games that stand out are found most often among {_yol_adi(sk)} titles. "
            "The price itself may not be the reason: big productions tend to sit on these routes."
        )
    else:
        mesaj = (
            f"No price and genre route has at least {SANKEY_MIN_YOL} games. "
            "<b>In practice:</b> Stand-out rates cannot be compared at this threshold."
        )

    okuma = (
        "Follow the flow from price tier to main genre to the result within the release year. "
        "Band width is the number of games. Green bands are games that stood out, grey bands are the rest."
    )

    eksik_parcalar = [
        f"{fmt_sayi(sk[p]['dislanan'], 0)} {_yer(p)}"
        for p in PLATFORMLAR
        if sk[p]["dislanan"] > 0
    ]
    eksik_not = (
        f"Games with missing details ({', '.join(eksik_parcalar)}) are not in the flow. "
        if eksik_parcalar else ""
    )
    dikkat = (
        f"{eksik_not}A high price may be a sign of a big production rather than a cause of success. {STEAM_NOTU}"
    )
    return mesaj, okuma, dikkat


def buyuk_text(r):
    """Returns [(finding, how to read, caveat), ...] for the treemap and the Sankey."""
    return [_treemap_text(r), _sankey_text(r)]


def _treemap_figure(r):
    tm = r["treemap"]
    fig = go.Figure()
    domainler = {QUEST: [0.0, 0.49], STEAM: [0.51, 1.0]}
    kok_renkler = {QUEST: "#EFF6FF", STEAM: "#FFF7ED"}

    for platform in PLATFORMLAR:
        dugumler = tm[platform]["dugumler"]
        custom = [
            [
                escape(d["ad"]),
                d["pop_metin"],
                d["kalite_metin"],
                escape(d["tur"]),
                d["sira_metin"],
            ]
            for d in dugumler
        ]
        fig.add_trace(go.Treemap(
            name=platform,
            ids=[d["id"] for d in dugumler],
            labels=[escape(d["label"]) for d in dugumler],
            parents=[d["parent"] for d in dugumler],
            values=[d["value"] for d in dugumler],
            branchvalues="total",
            domain=dict(x=domainler[platform], y=[0.0, 0.92]),
            root_color=kok_renkler[platform],
            marker=dict(
                colors=[d["color"] for d in dugumler],
                coloraxis="coloraxis",
                line=dict(width=1, color="white"),
            ),
            pathbar=dict(visible=True, thickness=22, edgeshape=">"),
            textinfo="label",
            customdata=custom,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                f"Store: {platform}<br>"
                "Genre: %{customdata[3]}<br>"
                "Popularity: %{customdata[1]} people<br>"
                "Quality: %{customdata[2]} · Rank: %{customdata[4]}/100"
                "<extra></extra>"
            ),
        ))

    mq_tur = tm[QUEST]["en_buyuk_tur"]
    sv_tur = tm[STEAM]["en_buyuk_tur"]
    if mq_tur and sv_tur:
        if mq_tur["tur"] == sv_tur["tur"]:
            sonuc_baslik = (
                f"{mq_tur['tur']} takes the largest share of interest in both stores "
                f"(Quest {_sayi(mq_tur['pay'], 1)}%, Steam {_sayi(sv_tur['pay'], 1)}%)"
            )
        else:
            sonuc_baslik = (
                f"Interest gathers in {mq_tur['tur']} on Meta Quest ({_sayi(mq_tur['pay'], 1)}%) "
                f"and {sv_tur['tur']} on Steam ({_sayi(sv_tur['pay'], 1)}%)"
            )
    else:
        sonuc_baslik = "Genres and games in the Meta Quest and Steam catalogues"

    baslik(
        fig,
        sonuc_baslik,
        f"Area = people who rated the game · Colour = quality rank within the store (0–100) · Top {TREEMAP_ILK_N} games per genre + Other",
    )

    annotations = []
    for platform, x_ort in ((QUEST, 0.245), (STEAM, 0.755)):
        en_oyun = tm[platform]["en_buyuk_oyun"]
        alt_not = (
            f" · Most popular: {escape(en_oyun['ad'])} ({fmt_sayi(en_oyun['populerlik'])})"
            if en_oyun else ""
        )
        annotations.append(dict(
            x=x_ort,
            y=0.985,
            xref="paper",
            yref="paper",
            xanchor="center",
            yanchor="top",
            showarrow=False,
            text=(
                f"<b style='color:{PLATFORM_RENK[platform]};font-size:14px'>{platform}</b>"
                f"<span style='font-size:12px;color:#475569'>{alt_not}</span>"
            ),
        ))

    fig.update_layout(
        height=590,
        margin=dict(l=16, r=92, t=96, b=24),
        annotations=annotations,
        coloraxis=dict(
            cmin=0,
            cmax=100,
            colorscale=_KALITE_RENK_OLCEGI,
            colorbar=dict(
                title=dict(text="Quality rank", side="right", font=dict(size=12)),
                tickmode="array",
                tickvals=[0, 25, 50, 75, 100],
                ticktext=["0", "25", "50", "75", "100"],
                thickness=16,
                len=0.86,
                x=1.015,
                y=0.46,
            ),
        ),
    )
    return fig


def _sankey_annotations(platform, veri):
    ortak = [
        dict(
            x=0.0, y=1.05, xref="paper", yref="paper",
            xanchor="left", yanchor="bottom", showarrow=False,
            text="<b>Price tier</b>", font=dict(size=12.5, color="#334155"),
        ),
        dict(
            x=0.5, y=1.05, xref="paper", yref="paper",
            xanchor="center", yanchor="bottom", showarrow=False,
            text=f"<b>Main genre (top {SANKEY_ILK_TUR} + {DIGER_TUR})</b>",
            font=dict(size=12.5, color="#334155"),
        ),
        dict(
            x=1.0, y=1.05, xref="paper", yref="paper",
            xanchor="right", yanchor="bottom", showarrow=False,
            text="<b>Result within year</b>", font=dict(size=12.5, color="#334155"),
        ),
    ]
    en_iyi = veri["en_iyi_yol"]
    if en_iyi:
        ortak.append(dict(
            x=0.5, y=-0.09, xref="paper", yref="paper",
            xanchor="center", yanchor="top", showarrow=False,
            bgcolor="#F0FDF4", bordercolor=VURGU, borderwidth=1, borderpad=5,
            font=dict(size=12, color="#14532D"),
            text=(
                f"Highest stand-out rate (≥{SANKEY_MIN_YOL} games · {platform}): "
                f"<b>{escape(en_iyi['fiyat'])} → {escape(en_iyi['tur'])}</b> · "
                f"<b>{_sayi(en_iyi['oran'], 1)}%</b> "
                f"({fmt_sayi(en_iyi['one_cikan'], 0)} / {fmt_sayi(en_iyi['oyun'], 0)} games)"
            ),
        ))
    return ortak


def _sankey_figure(r):
    sk = r["sankey"]
    fig = go.Figure()
    alt_baslik = (
        f"Price tier → main genre (top {SANKEY_ILK_TUR} + {DIGER_TUR}) → "
        "top 25% by monthly interest among same-year releases · Width = number of games"
    )

    basliklar = {}
    annotlar = {}

    for i, platform in enumerate(PLATFORMLAR):
        veri = sk[platform]
        dugum_custom = [
            [
                platform,
                escape(d["ad"]),
                d["sutun"],
                fmt_sayi(d["n"], 0),
                f"{_sayi(d['pay'], 1)}%",
                d["ek_metin"],
            ]
            for d in veri["dugum_bilgi"]
        ]
        bag_custom = [
            [
                platform,
                escape(b["kaynak_ad"]),
                escape(b["hedef_ad"]),
                escape(b["sonuc_ad"]),
                fmt_sayi(b["value"], 0),
                fmt_sayi(b["toplam"], 0),
                f"{_sayi(b['oran'], 1)}%",
            ]
            for b in veri["baglantilar"]
        ]
        fig.add_trace(go.Sankey(
            name=platform,
            visible=(i == 0),
            arrangement="snap",
            domain=dict(x=[0.0, 1.0], y=[0.04, 0.96]),
            node=dict(
                pad=14,
                thickness=18,
                line=dict(color="white", width=0.8),
                label=veri["etiketler"],
                color=[d["renk"] for d in veri["dugum_bilgi"]],
                x=veri["dugum_x"],
                y=veri["dugum_y"],
                customdata=dugum_custom,
                hovertemplate=(
                    "<b>%{customdata[1]}</b> (%{customdata[0]})<br>"
                    "Stage: %{customdata[2]}<br>"
                    "Games: %{customdata[3]} (%{customdata[4]})<br>"
                    "%{customdata[5]}"
                    "<extra></extra>"
                ),
            ),
            link=dict(
                source=[b["source"] for b in veri["baglantilar"]],
                target=[b["target"] for b in veri["baglantilar"]],
                value=[b["value"] for b in veri["baglantilar"]],
                color=[b["color"] for b in veri["baglantilar"]],
                customdata=bag_custom,
                hovertemplate=(
                    "<b>%{customdata[1]} → %{customdata[2]}</b> (%{customdata[0]})<br>"
                    "Result: %{customdata[3]}<br>"
                    "Games: %{customdata[4]} / %{customdata[5]} (%{customdata[6]})"
                    "<extra></extra>"
                ),
            ),
        ))
        basliklar[platform] = _baslik_json(
            _sankey_platform_baslik(platform, veri["en_iyi_yol"]),
            alt_baslik,
        )
        annotlar[platform] = _sankey_annotations(platform, veri)

    butonlar = [
        dict(
            label=platform,
            method="update",
            args=[
                {"visible": [p == platform for p in PLATFORMLAR]},
                {
                    "title": basliklar[platform],
                    "annotations": annotlar[platform],
                },
            ],
        )
        for platform in PLATFORMLAR
    ]

    fig.update_layout(
        height=590,
        title=basliklar[QUEST],
        annotations=annotlar[QUEST],
        margin=dict(l=24, r=24, t=122, b=72),
        updatemenus=[dict(
            buttons=butonlar,
            direction="down",
            showactive=True,
            x=1.0,
            xanchor="right",
            y=1.18,
            yanchor="top",
            bgcolor="#F8FAFC",
            bordercolor="#CBD5E1",
            font=dict(size=12, color="#0F172A"),
        )],
    )
    return fig


def buyuk_figures(mq, sv, r):
    """Returns [treemap_fig, sankey_fig]."""
    return [_treemap_figure(r), _sankey_figure(r)]
