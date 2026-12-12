"""Chart styling and notebook display helpers.

Importing this module makes "vr" the default Plotly template. PLATFORM_RENK maps
each store to its colour. VURGU is the green accent, NOTR the neutral grey. ETIKET
maps raw and derived column names to readable chart labels.

fmt_sayi(deger, basamak=None): number as text, e.g. 1,234, 12.5k, 1.2M.
log_ticks(alt, ust, eksen_adi=None): axis settings built from real-value limits,
for use with fig.update_xaxes(**...) or fig.update_yaxes(**...).
baslik(fig, sonuc_cumlesi, alt_baslik): adds title and subtitle, returns the figure.
show_takeaway(mesaj, okuma, dikkat), show_glossary(), show_source_cards(mq, sv):
display in IPython and return an IPython.display.HTML object (use .data for the
markup). Text is HTML-escaped; only <b> is allowed in the main finding.
"""

from html import escape
from math import ceil, floor, isfinite, log10

import plotly.graph_objects as go
import plotly.io as pio
from IPython import get_ipython
from IPython.display import HTML, display

PLATFORM_RENK = {"Meta Quest": "#2563EB", "Steam": "#EA580C", "Steam VR": "#EA580C"}
VURGU = "#16A34A"
NOTR = "#94A3B8"

ETIKET = {
    "platform": "Platform",
    "baslik": "Game title",
    "yayinci": "Publisher",
    "cikis_tarihi": "Release date",
    "cikis_yili": "Release year",
    "ay_yasi": "Months in the store",
    "populerlik": "Popularity (number of ratings or reviews)",
    "aylik_populerlik": "Monthly popularity (ratings or reviews / month)",
    "kalite": "Quality",
    "fiyat": "Price (US dollars)",
    "ucretsiz": "Free game",
    "fiyat_katmani": "Price tier",
    "is_modeli": "Business model",
    "ana_tur": "Main genre",
    "turler": "Genres",
    "yayinci_portfoy": "Publisher catalogue (number of games)",
    "yayinci_grup": "Publisher size",
    "kohort_ust25": "Top 25% of its release year by monthly popularity",
    "vr_tipi": "VR support",
    "mr": "Mixed reality (MR)",
    "horizon_plus": "Horizon+ subscription",
    "Meta_App_ID": "Meta Quest game ID",
    "appid": "Steam game ID",
    "developer": "Developer",
    "Base_Price_USD": "List price (US dollars)",
    "initial_price_usd": "List price (US dollars)",
    "On_Sale_Now": "On sale now",
    "Has_Sale_History": "Sale history",
    "discount_pct": "Discount (%)",
    "Has_IAP": "In-app purchases",
    "Gamepad_Support": "Gamepad support",
    "Screenshot_Count": "Number of screenshots",
    "screenshot_count": "Number of screenshots",
    "QDB_Page": "Quest database page",
    "Installed_Size_GB": "Installed size (GB)",
    "Has_Free_Trial": "Free trial",
    "Has_Website": "Has a website",
    "has_website": "Has a website",
    "Desc_Chars": "Description length (characters)",
    "desc_chars": "Description length (characters)",
    "Promo_Videos_Count": "Number of trailers",
    "movie_count": "Number of videos",
    "Headsets_Count": "Supported headsets",
    "has_in_app_ads": "In-app ads",
    "SideQuest_Downloads": "SideQuest downloads",
    "SideQuest_Reviews": "SideQuest reviews",
    "SideQuest_EarlyAccess": "SideQuest early access",
    "Supports_Pico": "Pico support",
    "language_count": "Supported languages",
    "dlc_count": "Number of DLCs",
    "positive": "Positive reviews",
    "negative": "Negative reviews",
    "review_score_desc": "Review summary",
    "owners_low": "Estimated owners (low)",
    "owners_high": "Estimated owners (high)",
    "owners_mid": "Estimated owners (midpoint)",
    "ccu": "Concurrent players",
    "avg_playtime_min": "Mean playtime (minutes)",
    "median_playtime_min": "Median playtime (minutes)",
    "metacritic": "Metacritic score",
    "source": "Data source",
    "collected_at": "Collection time",
    "Star_Rating": "Star rating (1–5)",
    "positive_ratio": "Share of positive reviews",
}
for _etiket, _sutunlar in {
    "baslik": ("Title", "title"),
    "yayinci": ("publisher_name", "publisher"),
    "cikis_tarihi": ("Release_Date_Str", "release_date"),
    "cikis_yili": ("release_year",),
    "populerlik": ("Rating_Count", "total_reviews"),
    "fiyat": ("Price_USD", "price_usd"),
    "ucretsiz": ("is_free",),
    "turler": ("Genres_Raw", "genres"),
    "vr_tipi": ("vr_support",),
    "mr": ("Mixed_Reality",),
    "horizon_plus": ("In_Horizon_Plus",),
}.items():
    ETIKET.update(dict.fromkeys(_sutunlar, ETIKET[_etiket]))

_FONT = "Arial, Helvetica, sans-serif"
_GRID = "#E2E8F0"
_TEXT = "#0F172A"
_MUTED = "#475569"
_AXIS = dict(
    showgrid=True, gridcolor=_GRID, gridwidth=1, zerolinecolor=_GRID,
    tickfont=dict(size=13), title=dict(font=dict(size=13)), automargin=True,
)

pio.templates["vr"] = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor="white", plot_bgcolor="white", height=560, autosize=True,
        font=dict(family=_FONT, size=13, color=_TEXT),
        title=dict(font=dict(size=20), x=0, xanchor="left", xref="paper"),
        margin=dict(l=70, r=35, t=85, b=65),
        colorway=[*PLATFORM_RENK.values(), VURGU, NOTR],
        separators=".,", xaxis=_AXIS, yaxis=_AXIS,
    )
)
pio.templates.default = "vr"


def fmt_sayi(deger, basamak=None):
    """Formats a number. Scaled numbers keep one decimal unless told otherwise."""
    try:
        sayi = float(deger)
    except (TypeError, ValueError):
        return "—"
    if not isfinite(sayi):
        return "—"

    mutlak = abs(sayi)
    if mutlak >= 1_000_000:
        sayi, ek = sayi / 1_000_000, "M"
    elif mutlak >= 10_000:
        sayi, ek = sayi / 1_000, "k"
    else:
        ek = ""

    hassasiyet = (1 if ek else 2) if basamak is None else basamak
    if round(sayi, hassasiyet) == 0:
        sayi = 0
    metin = f"{sayi:,.{hassasiyet}f}"
    if basamak is None and "." in metin:
        metin = metin.rstrip("0").rstrip(".")
    return metin + ek


def log_ticks(alt, ust, eksen_adi=None):
    """Labels the powers of ten between two positive limits with their real values."""
    if not (isfinite(alt) and isfinite(ust) and 0 < alt <= ust):
        raise ValueError("Log axis limits must be positive, finite and in ascending order.")

    tikler = [10.0 ** kuvvet for kuvvet in range(ceil(log10(alt)), floor(log10(ust)) + 1)]
    if not tikler:
        tikler = sorted({alt, ust})
    etiketler = []
    for deger in tikler:
        if 1_000 <= deger < 10_000:
            etiket = f"{deger / 1_000:g}k"
        elif deger < 0.01:
            basamak = 1 - floor(log10(deger))
            etiket = fmt_sayi(deger, basamak).rstrip("0").rstrip(".")
        else:
            etiket = fmt_sayi(deger)
        etiketler.append(etiket)
    ayar = dict(type="log", tickmode="array", tickvals=tikler, ticktext=etiketler)
    if eksen_adi is not None:
        ek = " (log scale)"
        ayar["title_text"] = eksen_adi if eksen_adi.endswith(ek) else eksen_adi + ek
    return ayar


def baslik(fig, sonuc_cumlesi, alt_baslik):
    """Adds the headline and a smaller grey subtitle."""
    metin = (
        f"<b>{escape(sonuc_cumlesi)}</b><br>"
        f"<span style='font-size:13px;color:{_MUTED}'>{escape(alt_baslik)}</span>"
    )
    # Colab reads text between two $ signs as a formula and breaks the title
    return fig.update_layout(title_text=metin.replace("$", "&#36;"))


def basari_grafigi(seriler, etiketler, sonuc_cumlesi, alt_baslik, vurgulu):
    """Plots each method's success rate in both stores; the highlighted method is drawn darker."""
    fig = go.Figure()
    for platform, degerler in seriler.items():
        fig.add_bar(
            name=platform, x=etiketler, y=[100 * v for v in degerler],
            marker=dict(color=PLATFORM_RENK[platform], opacity=[1 if i == vurgulu else 0.4 for i in range(len(degerler))]),
            text=[f"<b>{fmt_sayi(100 * v, 0)}%</b>" for v in degerler],
            textposition="outside", textfont=dict(size=16, color=_TEXT), cliponaxis=False,
            hovertemplate=f"<b>%{{x}}</b> · {platform}: %{{text}}<extra></extra>",
        )
    baslik(fig, sonuc_cumlesi, alt_baslik)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(visible=False, range=[0, 100])
    return fig.update_layout(
        barmode="group", bargap=0.4, height=430, margin_b=100,
        legend=dict(orientation="h", yanchor="top", y=-0.2, x=0),
    )


def model_etiketi(fig, metin):
    """Writes the model behind a chart underneath it; the plot area keeps its size."""
    pay = 34
    alt = (80 if fig.layout.margin.b is None else fig.layout.margin.b) + pay
    fig.update_layout(height=(fig.layout.height or 450) + pay, margin_b=alt)
    etiket = dict(
        text=f"<b>Model:</b> {escape(metin)}", x=0, xref="paper", xanchor="left",
        y=0, yref="paper", yanchor="bottom", yshift=6 - alt, showarrow=False,
        font=dict(size=12, color="#334155"), bgcolor="#F1F5F9", borderpad=4,
    )
    fig.add_annotation(etiket)
    # Keep the label when a button swaps the whole annotation list
    for menu in fig.layout.updatemenus:
        for dugme in menu.buttons:
            for arg in dugme.args or ():
                if isinstance(arg, dict) and "annotations" in arg:
                    arg["annotations"] = [*arg["annotations"], etiket]
    return fig


def _goster(metin):
    nesne = HTML(metin)
    if get_ipython() is not None:
        display(nesne)
    return nesne


def takeaway_html(mesaj):
    """Escapes the main finding for HTML but keeps the bold numbers."""
    return escape(mesaj).replace("&lt;b&gt;", "<strong>").replace("&lt;/b&gt;", "</strong>")


def show_takeaway(mesaj, okuma, dikkat):
    """Shows the finding, how to read the chart, and the caveat in one HTML block."""
    kutular = (
        ("sonuc", "Finding:", takeaway_html(mesaj), "#DCFCE7", "#166534"),
        ("okuma", "How to read it:", escape(okuma), "#F1F5F9", None),
        ("dikkat", "Keep in mind:", escape(dikkat), "#FEF9C3", None),
    )
    html = []
    for sinif, etiket, icerik, zemin, sol_cizgi in kutular:
        kenar = f"border-left:4px solid {sol_cizgi};" if sol_cizgi else ""
        html.append(
            f'<div class="{sinif}" style="background:{zemin};{kenar}padding:10px 14px;'
            f'margin:6px 0;border-radius:6px"><strong>{etiket}</strong> {icerik}</div>'
        )
    return _goster(f'<div style="font-family:{_FONT};color:{_TEXT}">{"".join(html)}</div>')


def show_glossary():
    """Shows the four terms used throughout the project."""
    return _goster(f"""
<section style="font-family:{_FONT};color:{_TEXT};background:#F8FAFC;
padding:14px;border:1px solid {_GRID};border-radius:8px;overflow-x:auto">
<h3 style="margin:0 0 8px;color:#0F172A">Glossary</h3>
<table>
<thead><tr><th>Term</th><th>What it means</th>
<th>Meta Quest · VR store</th><th>Steam · general PC store</th></tr></thead>
<tbody>
<tr><th scope="row">Popularity</th><td>How many people rated or reviewed the game.
It stands in for player interest. It is not a sales figure.</td>
<td>Number of store ratings</td><td>Number of user reviews</td></tr>
<tr><th scope="row">Monthly popularity</th><td>Popularity divided by the number of months the
game has been on sale. This makes games from different years easier to compare.</td>
<td>Ratings per month</td><td>Reviews per month</td></tr>
<tr><th scope="row">Quality</th><td>The score players gave. <strong>Each store
is judged on its own scale.</strong></td><td>Average of 1–5 stars</td>
<td>Percentage of positive reviews</td></tr>
<tr><th scope="row">Release year (cohort)</th><td>The year the game reached the store.
Games released in the same year form one cohort.</td><td>Meta Quest release year</td>
<td>Steam release year</td></tr>
</tbody></table></section>""")


def show_source_cards(mq, sv):
    """Shows game counts, year ranges and data sources."""
    steam_orneklem = fmt_sayi(len(sv) + sv.attrs.get("tarihsiz_satir", 0), 0)
    kaynaklar = (
        (
            "Meta Quest", mq,
            f"{fmt_sayi(len(mq), 0)} games with at least {fmt_sayi(mq['populerlik'].min(), 0)} ratings, "
            "taken from the most-rated entries on QuestStoreDB. Games with no ratings, or only a "
            "handful, are not covered. Extra app details come from OculusDB.",
        ),
        (
            "Steam", sv,
            f"We collected {steam_orneklem} games that do not list VR support from the general PC store and dropped "
            f"{fmt_sayi(sv.attrs.get('tarihsiz_satir', 0), 0)} with no release date, which leaves {fmt_sayi(len(sv), 0)}. "
            "Pages were drawn at random from the most visible part of Steam's default search "
            "order. Game details come from Store Browse and US prices mostly "
            "from appdetails. "
            '<a style="color:#1D4ED8" href="https://github.com/EgeErdemm/VeriGorsellestirme/blob/main/data/steam_genel/README_steam_genel.md">How the sample was drawn</a> (in Turkish).',
        ),
    )
    kartlar = []
    for platform, veri, kaynak in kaynaklar:
        yillar = veri["cikis_yili"].dropna()
        aralik = f"{yillar.min():.0f}–{yillar.max():.0f}" if len(yillar) else "Year unknown"
        renk = PLATFORM_RENK[platform]
        kartlar.append(
            f'<section style="flex:1 1 230px;padding:12px;background:#F8FAFC;'
            f'border:1px solid {_GRID};border-top:4px solid {renk};border-radius:8px">'
            f'<h3 style="margin:0 0 4px;color:{_TEXT}">{platform}</h3>'
            f'<p><strong>{fmt_sayi(len(veri), 0)} games analysed · {aralik}</strong></p>'
            f'<p style="margin-bottom:0">{kaynak}</p></section>'
        )
    return _goster(
        f'<div style="display:flex;flex-wrap:wrap;gap:12px;font-family:{_FONT};color:{_TEXT}">'
        f'{"".join(kartlar)}</div>'
    )


# Genre names shared by every module; anything not listed keeps its store name
TUR_TR = {
    "Free To Play": "Free to play",
    "RPG": "Role-playing",
    "Role Playing": "Role-playing",
    "Massively Multiplayer": "Massively multiplayer",
    "Party Game": "Party game",
    "Music/Rhythm": "Music/rhythm",
}
VR_TIPI_TR = {"VR Only": "VR only", "VR Supported": "VR supported"}


def tr_tur(ad):
    """Returns the display name of a genre; unknown names pass through unchanged."""
    return TUR_TR.get(ad, ad)


def ozet_kartlari_html(baslik, maddeler, alt_baslik=None):
    """Returns the question summaries as an HTML grid of cards.

    maddeler: [(question_title, finding_html), ...]. The finding is split at
    "<b>In practice:</b>"; colours are explicit so the cards stay readable in dark mode.
    """
    kartlar = []
    for n, (soru_basligi, mesaj) in enumerate(maddeler, 1):
        bulgu, _, yani = mesaj.partition("<b>In practice:</b>")
        yani_html = (
            f'<div style="margin-top:auto;padding:10px 12px;background:#F0FDF4;'
            f'border-radius:6px;color:#14532D;font-size:14px;line-height:1.5">'
            f'<strong>In practice:</strong> {takeaway_html(yani.strip())}</div>'
        ) if yani.strip() else ""
        kartlar.append(
            f'<div style="flex:1 1 300px;max-width:100%;display:flex;flex-direction:column;gap:10px;'
            f'background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:14px 16px;'
            f'box-shadow:0 1px 2px rgba(15,23,42,.06)">'
            f'<div style="display:flex;align-items:center;gap:10px">'
            f'<span style="flex:none;width:28px;height:28px;border-radius:50%;background:#0F172A;'
            f'color:#FFFFFF;display:inline-flex;align-items:center;justify-content:center;'
            f'font-weight:700;font-size:14px">{n}</span>'
            f'<span style="font-weight:700;font-size:16px;color:#0F172A">{escape(soru_basligi)}</span></div>'
            f'<div style="color:#334155;font-size:14px;line-height:1.55">{takeaway_html(bulgu.strip())}</div>'
            f'{yani_html}</div>'
        )
    alt = (f'<p style="margin:2px 0 14px;color:#475569;font-size:14px">{escape(alt_baslik)}</p>'
           if alt_baslik else "")
    return (
        f'<section style="font-family:{_FONT};background:#F8FAFC;border:1px solid #E2E8F0;'
        f'border-radius:12px;padding:18px 20px;margin:12px 0;color:#0F172A">'
        f'<h2 style="margin:0 0 4px;color:#0F172A;font-size:22px">{escape(baslik)}</h2>{alt}'
        f'<div style="display:flex;flex-wrap:wrap;gap:12px">{"".join(kartlar)}</div></section>'
    )
