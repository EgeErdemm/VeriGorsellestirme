"""World maps of language support and over-represented genres on Steam."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative

from vr_lib import _find_csv
from vr_style import PLATFORM_RENK, VURGU, baslik, fmt_sayi, tr_tur

# Each ISO-3 code appears under one language only. Choices are explained in README_languages.md.
DIL_ULKELER = {
    "English": {
        "USA": "United States", "GBR": "United Kingdom", "CAN": "Canada",
        "AUS": "Australia", "NZL": "New Zealand", "IRL": "Ireland", "ZAF": "South Africa",
        "NGA": "Nigeria", "PAK": "Pakistan", "TZA": "Tanzania", "GHA": "Ghana", "KEN": "Kenya", "UGA": "Uganda", "ZMB": "Zambia",
        "ZWE": "Zimbabwe", "BWA": "Botswana", "NAM": "Namibia", "MWI": "Malawi",
        "SLE": "Sierra Leone", "LBR": "Liberia", "GMB": "Gambia", "SSD": "South Sudan",
        "LSO": "Lesotho", "SWZ": "Eswatini", "JAM": "Jamaica", "TTO": "Trinidad and Tobago",
        "BHS": "Bahamas", "BRB": "Barbados", "ATG": "Antigua and Barbuda", "DMA": "Dominica",
        "GRD": "Grenada", "KNA": "Saint Kitts and Nevis", "LCA": "Saint Lucia",
        "VCT": "Saint Vincent and the Grenadines", "BLZ": "Belize", "GUY": "Guyana",
        "SGP": "Singapore", "MLT": "Malta", "PHL": "Philippines", "FJI": "Fiji",
        "PNG": "Papua New Guinea", "SLB": "Solomon Islands", "VUT": "Vanuatu",
        "WSM": "Samoa", "TON": "Tonga", "KIR": "Kiribati", "NRU": "Nauru",
        "TUV": "Tuvalu", "FSM": "Micronesia", "MHL": "Marshall Islands", "PLW": "Palau",
    },
    "German": {"DEU": "Germany", "AUT": "Austria", "CHE": "Switzerland",
               "LIE": "Liechtenstein", "LUX": "Luxembourg"},
    "French": {
        "FRA": "France", "MCO": "Monaco", "BEN": "Benin", "BFA": "Burkina Faso",
        "BDI": "Burundi", "CMR": "Cameroon", "CAF": "Central African Republic",
        "TCD": "Chad", "COM": "Comoros", "COG": "Republic of the Congo",
        "COD": "Democratic Republic of the Congo", "CIV": "Côte d'Ivoire",
        "GAB": "Gabon", "GIN": "Guinea", "HTI": "Haiti", "MDG": "Madagascar",
        "MLI": "Mali", "NER": "Niger", "RWA": "Rwanda", "SEN": "Senegal",
        "SYC": "Seychelles", "TGO": "Togo", "MUS": "Mauritius",
    },
    "Italian": {"ITA": "Italy", "SMR": "San Marino", "VAT": "Vatican City"},
    "Korean": {"KOR": "South Korea", "PRK": "North Korea"},
    "Spanish (Spain)": {"ESP": "Spain", "GNQ": "Equatorial Guinea"},
    "Simplified Chinese": {"CHN": "China"},
    "Traditional Chinese": {"TWN": "Taiwan", "HKG": "Hong Kong", "MAC": "Macao"},
    "Russian": {"RUS": "Russia", "BLR": "Belarus", "KAZ": "Kazakhstan", "KGZ": "Kyrgyzstan"},
    "Thai": {"THA": "Thailand"},
    "Japanese": {"JPN": "Japan"},
    "Portuguese (Portugal)": {
        "PRT": "Portugal", "AGO": "Angola", "MOZ": "Mozambique", "CPV": "Cabo Verde",
        "GNB": "Guinea-Bissau", "STP": "São Tomé and Príncipe", "TLS": "Timor-Leste",
    },
    "Polish": {"POL": "Poland"},
    "Danish": {"DNK": "Denmark"},
    "Dutch": {"NLD": "Netherlands", "BEL": "Belgium", "SUR": "Suriname"},
    "Finnish": {"FIN": "Finland"},
    "Norwegian": {"NOR": "Norway"},
    "Swedish": {"SWE": "Sweden"},
    "Hungarian": {"HUN": "Hungary"},
    "Czech": {"CZE": "Czechia"},
    "Romanian": {"ROU": "Romania", "MDA": "Moldova"},
    "Turkish": {"TUR": "Türkiye"},
    "Portuguese (Brazil)": {"BRA": "Brazil"},
    "Bulgarian": {"BGR": "Bulgaria"},
    "Greek": {"GRC": "Greece", "CYP": "Cyprus"},
    "Arabic": {
        "DZA": "Algeria", "BHR": "Bahrain", "DJI": "Djibouti", "EGY": "Egypt",
        "IRQ": "Iraq", "JOR": "Jordan", "KWT": "Kuwait", "LBN": "Lebanon",
        "LBY": "Libya", "MRT": "Mauritania", "MAR": "Morocco", "OMN": "Oman",
        "PSE": "Palestine", "QAT": "Qatar", "SAU": "Saudi Arabia", "SOM": "Somalia",
        "SDN": "Sudan", "SYR": "Syria", "TUN": "Tunisia",
        "ARE": "United Arab Emirates", "YEM": "Yemen",
    },
    "Ukrainian": {"UKR": "Ukraine"},
    "Spanish (Latin America)": {
        "ARG": "Argentina", "BOL": "Bolivia", "CHL": "Chile", "COL": "Colombia",
        "CRI": "Costa Rica", "CUB": "Cuba", "DOM": "Dominican Republic",
        "ECU": "Ecuador", "SLV": "El Salvador", "GTM": "Guatemala", "HND": "Honduras",
        "MEX": "Mexico", "NIC": "Nicaragua", "PAN": "Panama", "PRY": "Paraguay",
        "PER": "Peru", "PRI": "Puerto Rico", "URY": "Uruguay", "VEN": "Venezuela",
    },
    "Vietnamese": {"VNM": "Vietnam"},
    "Indonesian": {"IDN": "Indonesia"},
    "Catalan": {"AND": "Andorra"},
    "Hebrew": {"ISR": "Israel"},
    "Hindi": {"IND": "India"},
    "Lithuanian": {"LTU": "Lithuania"},
}
# The data file stores language names in Turkish; they are translated while loading.
_DIL_CEVIRI = dict(zip((
    "İngilizce", "Almanca", "Fransızca", "İtalyanca", "Korece", "İspanya İspanyolcası",
    "Basitleştirilmiş Çince", "Geleneksel Çince", "Rusça", "Tayca", "Japonca",
    "Portekiz Portekizcesi", "Lehçe", "Danca", "Felemenkçe", "Fince", "Norveççe",
    "İsveççe", "Macarca", "Çekçe", "Rumence", "Türkçe", "Brezilya Portekizcesi",
    "Bulgarca", "Yunanca", "Arapça", "Ukraynaca", "Latin Amerika İspanyolcası",
    "Vietnamca", "Endonezce", "Katalanca", "İbranice", "Hintçe", "Litvanca",
), DIL_ULKELER, strict=True))
_ULKELER = [(iso, ulke, dil) for dil, ulkeler in DIL_ULKELER.items()
            for iso, ulke in ulkeler.items()]
_MIN_DIL = 30
_MIN_TUR = 10
_ILK_YIL = 2016


def load_languages():
    """Loads the language table of the Steam sample."""
    yol = _find_csv(Path("data/steam_genel/SteamGenel_Languages_2026.csv"))
    veri = pd.read_csv(yol, dtype={"dil_kodu": "string", "dil": "string",
                                  "tam_ses": "boolean", "altyazi": "boolean"})
    return veri.assign(dil=veri["dil"].replace(_DIL_CEVIRI))



def _dil_turleri_hesapla(turler, destek):
    """For each language, finds the main genre most over-represented among games translated into it."""
    genel_adet = turler.value_counts()
    oyun_sayisi = len(turler)
    dil_turleri = {}
    for dil, grup in destek.groupby("dil"):
        dil_toplam = len(grup)
        # Nearly every game has English, so its ratio is about 1.0 and says nothing.
        # Codes without a confirmed name (not on the map) are skipped too.
        if (
            dil_toplam < _MIN_DIL
            or dil == "English"
            or dil not in DIL_ULKELER
            or (oyun_sayisi > 0 and dil_toplam / oyun_sayisi >= 0.95)
        ):
            continue
        adet = turler.reindex(grup["appid"]).value_counts()
        adaylar = adet[adet.ge(_MIN_TUR)]
        oranlar = (adaylar / dil_toplam) / (genel_adet.reindex(adaylar.index) / oyun_sayisi)
        sirali = sorted(oranlar[oranlar.gt(1)].index,
                        key=lambda tur: (-oranlar[tur], -adaylar[tur], tur))
        if sirali:
            tur = sirali[0]
            dil_turleri[dil] = (tur, float(oranlar[tur]), int(adaylar[tur]), dil_toplam)
    return dil_turleri


def harita_compute(sv, diller):
    """Computes language support by year and the most over-represented genre per language."""
    oyunlar = sv.drop_duplicates("appid").set_index("appid")
    destek = diller.loc[diller["appid"].isin(oyunlar.index), ["appid", "dil"]]
    destek = destek.drop_duplicates()
    yillar = oyunlar["cikis_yili"]
    toplama_tarihi = pd.to_datetime(oyunlar["collected_at"], utc=True).max()
    son_tam_yil = toplama_tarihi.year - 1 if pd.notna(toplama_tarihi) else _ILK_YIL - 1

    dil_yillari = destek.assign(yil=destek["appid"].map(yillar))
    kareler = {}
    for yil in range(_ILK_YIL, son_tam_yil + 1):
        toplam = int(yillar.le(yil).sum())
        if toplam:
            adet = dil_yillari.loc[dil_yillari["yil"].le(yil), "dil"].value_counts()
            kareler[yil] = (toplam, adet.to_dict())

    turler = oyunlar["ana_tur"].map(tr_tur, na_action="ignore")
    tur_kareler = {}
    for yil in kareler:
        secili = yillar.index[yillar.le(yil)]
        tur_kareler[yil] = _dil_turleri_hesapla(
            turler.reindex(secili), destek.loc[destek["appid"].isin(secili)]
        )
    # The default frame is the last full year; the text describes that same frame.
    dil_turleri = (tur_kareler[max(tur_kareler)] if tur_kareler
                   else _dil_turleri_hesapla(turler, destek))

    haritadaki_ornekler = DIL_ULKELER.keys() & dil_turleri.keys()
    ornek = max(sorted(haritadaki_ornekler), key=lambda dil: dil_turleri[dil][1],
                default=None)
    return {"kareler": kareler, "dil_turleri": dil_turleri, "tur_kareler": tur_kareler,
            "ornek_dil": ornek}


def _turkiye(kare):
    toplam, adetler = kare
    adet = int(adetler.get("Turkish", 0))
    return adet, f"{fmt_sayi(100 * adet / toplam, 1)}%"


def harita_text(r):
    """Returns (finding, how to read, caveat) for each map."""
    kareler = r["kareler"]
    if kareler:
        ilk, son = min(kareler), max(kareler)
        toplam, adetler = kareler[son]
        ilk_toplam, ilk_adetler = kareler[ilk]
        ingilizce_disi = sorted(
            (d for d in adetler if d != "English" and d in DIL_ULKELER),
            key=lambda d: (-adetler[d], d),
        )
        lider = ingilizce_disi[0]
        lider_son = 100 * adetler[lider] / toplam
        lider_ilk = 100 * ilk_adetler.get(lider, 0) / ilk_toplam
        lider_son_s = fmt_sayi(lider_son, 0)
        tr_adet, tr_yuzde = _turkiye(kareler[son])
        dil_bulgusu = (
            f"By the end of <b>{son}</b> almost every Steam game in the sample supported English. "
            f"<b>{lider}</b> came second with <b>{lider_son_s}%</b> of games, "
            f"up from {fmt_sayi(lider_ilk, 0)}% at the end of <b>{ilk}</b>. Turkish was supported by "
            f"<b>{tr_yuzde}</b> (<b>{fmt_sayi(tr_adet, 0)}</b> games)."
        )
        dil_anlami = (
            "Most Steam games speak English to the world. A game translated into a less common language such as "
            "Turkish meets fewer rivals in that language within this sample."
        )
    else:
        dil_bulgusu = "No full release year was found for Steam."
        dil_anlami = "This map cannot show how language support changed over time."

    dil_turleri = {d: v for d, v in r["dil_turleri"].items() if d != "English"}
    if dil_turleri:
        sayac = {}
        for tur, *_ in dil_turleri.values():
            sayac[tur] = sayac.get(tur, 0) + 1
        bas_tur = max(sorted(sayac), key=lambda t: sayac[t])
        bas_sayi = fmt_sayi(sayac[bas_tur], 0)
        tur_bulgusu = (
            f"At the end of <b>{max(r['tur_kareler'], default='')}</b>, <b>{fmt_sayi(len(dil_turleri), 0)}</b> languages on Steam had a clearly over-represented genre. "
            f"In <b>{bas_sayi}</b> of them that genre was "
            f"<b>{bas_tur}</b>."
        )
        tur_anlami = (
            f"Among general PC games, {bas_tur} titles are the ones most consistently translated. "
            "If you make this kind of game, check whether your rivals already offer the languages you are aiming for."
        )
    else:
        tur_bulgusu = "No genre on Steam stood out with enough games."
        tur_anlami = "This map gives no genre example to guide language choice."

    dikkat = (
        "The map shows which languages Steam games are translated into, not where players live. "
        "There is no language data for Meta Quest. The Steam data is not the whole store but 2,000 non-VR games "
        "drawn at random from its most visible part."
    )
    return [
        (f"{dil_bulgusu} <b>In practice:</b> {dil_anlami}",
         "Press ▶ Play to move through the years. Each year counts every Steam game released up to the end of that year. "
         "The darker a country, the larger the share of games that support its language.",
         dikkat),
        (f"{tur_bulgusu} <b>In practice:</b> {tur_anlami}",
         "Press ▶ Play to move through the years. Each year counts every Steam game released up to the end of that year. "
         "A country's colour is the genre that appears more often than average among games translated into its language; hover to see "
         "by how much. Grey means too few games, or English (which almost every game supports).",
         dikkat),
    ]


def _dil_izi(kare):
    toplam, adetler = kare
    adet = [int(adetler.get(dil, 0)) for _, _, dil in _ULKELER]
    pay = [100 * sayi / toplam for sayi in adet]
    return go.Choropleth(
        locationmode="ISO-3", locations=[iso for iso, _, _ in _ULKELER], z=pay,
        zmin=0, zmax=100, colorscale=["#FFF1E6", PLATFORM_RENK["Steam"], "#9A3412"],
        colorbar=dict(title=dict(text="Language support"), ticksuffix="%"),
        marker_line_color=[VURGU if iso == "TUR" else "#94A3B8" for iso, _, _ in _ULKELER],
        marker_line_width=[1.6 if iso == "TUR" else 0.35 for iso, _, _ in _ULKELER],
        customdata=[[ulke, dil, f"{fmt_sayi(yuzde, 1)}%", fmt_sayi(sayi, 0), fmt_sayi(toplam, 0)]
                    for (_, ulke, dil), yuzde, sayi in zip(_ULKELER, pay, adet)],
        hovertemplate=("<b>%{customdata[0]}</b><br>Language: %{customdata[1]}<br>"
                       "Language support: %{customdata[2]}<br>"
                       "Games: %{customdata[3]} / %{customdata[4]}<extra></extra>"),
    )


def _dil_basligi(yil, kare):
    _, yuzde = _turkiye(kare)
    return f"{yuzde} of Steam games supported Turkish by the end of {yil}"


def _animasyonlu_harita(kareler):
    alt_baslik = "Language support among Steam games released up to the end of the selected year"
    if not kareler:
        return baslik(go.Figure(), "No full-year data found for Steam", alt_baslik)
    yillar = sorted(kareler)
    son = yillar[-1]
    fig = baslik(go.Figure(_dil_izi(kareler[son])), _dil_basligi(son, kareler[son]), alt_baslik)
    # The title is part of each frame, so the slider shows the figure for that year.
    fig.frames = [
        go.Frame(
            name=str(yil), traces=[0], data=[_dil_izi(kareler[yil])],
            layout=dict(title=baslik(go.Figure(), _dil_basligi(yil, kareler[yil]), alt_baslik).layout.title),
        )
        for yil in yillar
    ]
    anlik = dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))
    oynat = dict(mode="immediate", fromcurrent=False, frame=dict(duration=650, redraw=True),
                 transition=dict(duration=0))
    fig.update_layout(
        updatemenus=[dict(type="buttons", direction="right", x=0, xanchor="left",
                          y=0, yanchor="top", showactive=False, buttons=[
                              dict(label="▶ Play", method="animate", args=[None, oynat]),
                              dict(label="⏸ Pause", method="animate", args=[[None], anlik]),
                          ])],
        sliders=[dict(active=len(yillar) - 1, x=0.24, len=0.76, y=0, yanchor="top",
                      currentvalue=dict(prefix="Year: "), steps=[
                          dict(label=str(yil), method="animate", args=[[str(yil)], anlik])
                          for yil in yillar
                      ])],
    )
    return fig


def _tur_renkleri(tur_kareler):
    tum_turler = sorted({tur for kare in tur_kareler.values() for tur, *_ in kare.values()})
    renkler = dict.fromkeys([PLATFORM_RENK["Steam"], VURGU, "#7C3AED", "#0891B2", "#DB2777",
                             "#CA8A04", "#475569", *qualitative.Safe, *qualitative.Pastel])
    return dict(zip(tum_turler, renkler))


def _tur_izleri(dil_turleri, tur_renk, yil):
    """One trace per genre; a genre with no match in that year keeps an empty trace so frames line up."""
    ulke_turleri = {tur: [] for tur in tur_renk}
    for iso, ulke, dil in _ULKELER:
        if dil not in dil_turleri:
            continue
        tur, oran, adet, toplam = dil_turleri[dil]
        ulke_turleri[tur].append(
            (iso, [ulke, dil, fmt_sayi(oran, 1), fmt_sayi(adet, 0), fmt_sayi(toplam, 0)])
        )
    izler = []
    for tur, renk in tur_renk.items():
        konumlar, bilgiler = zip(*ulke_turleri[tur]) if ulke_turleri[tur] else ((), ())
        izler.append(go.Choropleth(
            name=tur, locationmode="ISO-3", locations=list(konumlar), z=[0] * len(konumlar),
            zmin=0, zmax=1, colorscale=[[0, renk], [1, renk]], showscale=False, showlegend=True,
            marker_line_color="#94A3B8", marker_line_width=0.35, customdata=list(bilgiler),
            hovertemplate=("<b>%{customdata[0]}</b><br>Language: %{customdata[1]}<br>"
                           f"Over-represented genre: {tur}<br>"
                           "Compared with overall share: %{customdata[2]}×<br>"
                           f"Games in this genre up to {yil}: "
                           "%{customdata[3]} / %{customdata[4]}<extra></extra>"),
        ))
    return izler


def _tur_basligi(dil_turleri, yil):
    if not dil_turleri:
        return f"No genre stood out with enough games on Steam by the end of {yil}"
    sayac = {}
    for tur, *_ in dil_turleri.values():
        sayac[tur] = sayac.get(tur, 0) + 1
    bas_tur = max(sorted(sayac), key=lambda t: sayac[t])
    sayi = fmt_sayi(sayac[bas_tur], 0)
    return (f"{bas_tur} was the genre most often over-represented in translations by {yil} "
            f"({sayi} of {fmt_sayi(len(dil_turleri), 0)} languages)")


def _tur_haritasi(r):
    alt_baslik = "Most over-represented genre per language, among Steam games released up to the end of the selected year"
    tur_kareler = r.get("tur_kareler") or {}
    if not tur_kareler:
        return baslik(go.Figure(), "No genre stood out with enough games on Steam", alt_baslik)
    yillar = sorted(tur_kareler)
    son = yillar[-1]
    tur_renk = _tur_renkleri(tur_kareler)
    fig = baslik(go.Figure(_tur_izleri(tur_kareler[son], tur_renk, son)),
                 _tur_basligi(tur_kareler[son], son), alt_baslik)
    izler = list(range(len(tur_renk)))
    fig.frames = [
        go.Frame(
            name=str(yil), traces=izler, data=_tur_izleri(tur_kareler[yil], tur_renk, yil),
            layout=dict(title=baslik(go.Figure(), _tur_basligi(tur_kareler[yil], yil), alt_baslik).layout.title),
        )
        for yil in yillar
    ]
    anlik = dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))
    oynat = dict(mode="immediate", fromcurrent=False, frame=dict(duration=900, redraw=True),
                 transition=dict(duration=0))
    fig.update_layout(
        legend=dict(title_text="Over-represented genre", orientation="h", y=1.0, yanchor="bottom"),
        updatemenus=[dict(type="buttons", direction="right", x=0, xanchor="left",
                          y=0, yanchor="top", showactive=False, buttons=[
                              dict(label="▶ Play", method="animate", args=[None, oynat]),
                              dict(label="⏸ Pause", method="animate", args=[[None], anlik]),
                          ])],
        sliders=[dict(active=len(yillar) - 1, x=0.24, len=0.76, y=0, yanchor="top",
                      currentvalue=dict(prefix="Year: "), steps=[
                          dict(label=str(yil), method="animate", args=[[str(yil)], anlik])
                          for yil in yillar
                      ])],
    )
    return fig


def harita_figures(sv, diller, r):
    """Builds the two Plotly world maps from the computed Steam results."""
    fig1, fig2 = _animasyonlu_harita(r["kareler"]), _tur_haritasi(r)
    for fig in (fig1, fig2):
        fig.update_geos(
            projection_type="natural earth", resolution=50, showframe=False,
            showland=True, landcolor="#E5E7EB", showcountries=True, countrycolor="#94A3B8",
            countrywidth=0.45, showcoastlines=True, coastlinecolor="#94A3B8", coastlinewidth=0.45,
            bgcolor="white",
        )
        fig.update_layout(height=560, margin=dict(l=15, r=15, t=90, b=80))
    fig2.update_layout(height=600, margin=dict(l=15, r=15, t=120, b=90))
    return [fig1, fig2]
