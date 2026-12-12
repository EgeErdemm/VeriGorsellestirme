"""V3 grafik ve notebook arayüzü.

İçe aktarılınca Plotly'nin varsayılan şablonu "vr" olur. PLATFORM_RENK, platform
adlarını renklere eşler. VURGU yeşil, NOTR gri renktir. ETIKET, ham ve türetilmiş
sütun adlarını Türkçe grafik etiketlerine eşler.

fmt_sayi(deger, basamak=None): Türkçe sayı metni, ör. 1.234, 12,5 bin, 1,2 Mn.
log_ticks(alt, ust, eksen_adi=None): fig.update_xaxes(**...) veya
fig.update_yaxes(**...) için gerçek sayı sınırlarından eksen ayarları üretir.
baslik(fig, sonuc_cumlesi, alt_baslik): başlığı ekler ve aynı figürü döndürür.
show_takeaway(mesaj, okuma, dikkat), show_glossary(), show_source_cards(mq, sv):
IPython'da gösterir ve IPython.display.HTML nesnesi döndürür. Betikte .data ile
HTML alınabilir. Metinler HTML için kaçışlanır, ana mesajda <b> vurgusu desteklenir.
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
    "baslik": "Oyun adı",
    "yayinci": "Yayıncı",
    "cikis_tarihi": "Çıkış tarihi",
    "cikis_yili": "Çıkış yılı",
    "ay_yasi": "Mağazada geçirdiği süre (ay)",
    "populerlik": "Popülerlik (puan veya yorum sayısı)",
    "aylik_populerlik": "Aylık popülerlik (puan veya yorum / ay)",
    "kalite": "Kalite",
    "fiyat": "Fiyat (ABD doları)",
    "ucretsiz": "Ücretsiz oyun",
    "fiyat_katmani": "Fiyat katmanı",
    "is_modeli": "İş modeli",
    "ana_tur": "Ana tür",
    "turler": "Oyun türleri",
    "yayinci_portfoy": "Yayıncı portföyü (oyun sayısı)",
    "yayinci_grup": "Yayıncı büyüklüğü",
    "kohort_ust25": "Çıkış yılında aylık popülerlikte ilk %25",
    "vr_tipi": "VR desteği",
    "mr": "Karma gerçeklik (MR)",
    "horizon_plus": "Horizon+ aboneliği",
    "Meta_App_ID": "Meta Quest oyun kimliği",
    "appid": "Steam oyun kimliği",
    "developer": "Geliştirici",
    "Base_Price_USD": "Liste fiyatı (ABD doları)",
    "initial_price_usd": "Liste fiyatı (ABD doları)",
    "On_Sale_Now": "İndirimde",
    "Has_Sale_History": "İndirim geçmişi",
    "discount_pct": "İndirim yüzdesi",
    "Has_IAP": "Uygulama içi satın alma",
    "Gamepad_Support": "Oyun kumandası desteği",
    "Screenshot_Count": "Ekran görüntüsü sayısı",
    "screenshot_count": "Ekran görüntüsü sayısı",
    "QDB_Page": "Quest veritabanı sayfası",
    "Installed_Size_GB": "Kurulum boyutu (GB)",
    "Has_Free_Trial": "Ücretsiz deneme",
    "Has_Website": "Web sitesi var",
    "has_website": "Web sitesi var",
    "Desc_Chars": "Açıklama uzunluğu (karakter)",
    "desc_chars": "Açıklama uzunluğu (karakter)",
    "Promo_Videos_Count": "Tanıtım videosu sayısı",
    "movie_count": "Video sayısı",
    "Headsets_Count": "Desteklenen başlık sayısı",
    "has_in_app_ads": "Uygulama içi reklam",
    "SideQuest_Downloads": "SideQuest indirme sayısı",
    "SideQuest_Reviews": "SideQuest yorum sayısı",
    "SideQuest_EarlyAccess": "SideQuest erken erişim",
    "Supports_Pico": "Pico desteği",
    "language_count": "Desteklenen dil sayısı",
    "dlc_count": "İndirilebilir içerik sayısı",
    "positive": "Olumlu yorum sayısı",
    "negative": "Olumsuz yorum sayısı",
    "review_score_desc": "Yorum değerlendirmesi",
    "owners_low": "Tahmini sahip sayısı (alt sınır)",
    "owners_high": "Tahmini sahip sayısı (üst sınır)",
    "owners_mid": "Tahmini sahip sayısı (orta değer)",
    "ccu": "Eşzamanlı oyuncu sayısı",
    "avg_playtime_min": "Ortalama oynama süresi (dakika)",
    "median_playtime_min": "Ortanca oynama süresi (dakika)",
    "metacritic": "Metacritic puanı",
    "source": "Veri kaynağı",
    "collected_at": "Veri toplama zamanı",
    "Star_Rating": "Yıldız puanı (1–5)",
    "positive_ratio": "Olumlu yorum oranı",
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

_FONT = "Inter, Segoe UI, sans-serif"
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
        separators=",.", xaxis=_AXIS, yaxis=_AXIS,
    )
)
pio.templates.default = "vr"


def fmt_sayi(deger, basamak=None):
    """Sayıyı Türkçe biçimlendir. Ölçekli sayılarda basamak varsayılanı 1'dir."""
    try:
        sayi = float(deger)
    except (TypeError, ValueError):
        return "—"
    if not isfinite(sayi):
        return "—"

    mutlak = abs(sayi)
    if mutlak >= 1_000_000:
        sayi, ek = sayi / 1_000_000, " Mn"
    elif mutlak >= 10_000:
        sayi, ek = sayi / 1_000, " bin"
    else:
        ek = ""

    hassasiyet = (1 if ek else 2) if basamak is None else basamak
    if round(sayi, hassasiyet) == 0:
        sayi = 0
    metin = f"{sayi:,.{hassasiyet}f}"
    if basamak is None and "." in metin:
        metin = metin.rstrip("0").rstrip(".")
    return metin.translate(str.maketrans(",.", ".,")) + ek


def log_ticks(alt, ust, eksen_adi=None):
    """Pozitif sınırlar arasındaki 10 kuvvetlerini gerçek değerleriyle etiketle."""
    if not (isfinite(alt) and isfinite(ust) and 0 < alt <= ust):
        raise ValueError("Log eksen sınırları artan sırada, pozitif ve sonlu olmalı.")

    tikler = [10.0 ** kuvvet for kuvvet in range(ceil(log10(alt)), floor(log10(ust)) + 1)]
    if not tikler:
        tikler = sorted({alt, ust})
    etiketler = []
    for deger in tikler:
        if 1_000 <= deger < 10_000:
            etiket = f"{deger / 1_000:g}".replace(".", ",") + " bin"
        elif deger < 0.01:
            basamak = 1 - floor(log10(deger))
            etiket = fmt_sayi(deger, basamak).rstrip("0").rstrip(",")
        else:
            etiket = fmt_sayi(deger)
        etiketler.append(etiket)
    ayar = dict(type="log", tickmode="array", tickvals=tikler, ticktext=etiketler)
    if eksen_adi is not None:
        ek = " (log ölçek)"
        ayar["title_text"] = eksen_adi if eksen_adi.endswith(ek) else eksen_adi + ek
    return ayar


def baslik(fig, sonuc_cumlesi, alt_baslik):
    """Sonuç başlığı ve küçük gri alt başlığı ekle."""
    metin = (
        f"<b>{escape(sonuc_cumlesi)}</b><br>"
        f"<span style='font-size:13px;color:{_MUTED}'>{escape(alt_baslik)}</span>"
    )
    # Colab iki $ arasını formül sanıp başlığı bozuyor
    return fig.update_layout(title_text=metin.replace("$", "&#36;"))


def basari_grafigi(seriler, etiketler, sonuc_cumlesi, alt_baslik, vurgulu):
    """Yöntemlerin yüzde başarısını iki mağaza için çizer; vurgulu sıradaki yöntem koyu görünür."""
    fig = go.Figure()
    for platform, degerler in seriler.items():
        fig.add_bar(
            name=platform, x=etiketler, y=[100 * v for v in degerler],
            marker=dict(color=PLATFORM_RENK[platform], opacity=[1 if i == vurgulu else 0.4 for i in range(len(degerler))]),
            text=[f"<b>%{fmt_sayi(100 * v, 0)}</b>" for v in degerler],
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
    """Grafiğin en altına hangi modelle üretildiğini yazar; çizim alanının boyu değişmez."""
    pay = 34
    alt = (80 if fig.layout.margin.b is None else fig.layout.margin.b) + pay
    fig.update_layout(height=(fig.layout.height or 450) + pay, margin_b=alt)
    etiket = dict(
        text=f"<b>Model:</b> {escape(metin)}", x=0, xref="paper", xanchor="left",
        y=0, yref="paper", yanchor="bottom", yshift=6 - alt, showarrow=False,
        font=dict(size=12, color="#334155"), bgcolor="#F1F5F9", borderpad=4,
    )
    fig.add_annotation(etiket)
    # Düğmeler not listesini tümden değiştiriyorsa etiket kaybolmasın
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
    """Ana mesajı HTML için kaçışla ve sayı vurgularını koru."""
    return escape(mesaj).replace("&lt;b&gt;", "<strong>").replace("&lt;/b&gt;", "</strong>")


def show_takeaway(mesaj, okuma, dikkat):
    """Ana mesaj, okuma ve dikkat kutularını aynı HTML çıktısında göster."""
    kutular = (
        ("sonuc", "🎯 Ana mesaj", takeaway_html(mesaj), "#DCFCE7", "#166534"),
        ("okuma", "👀 Nasıl okunur?", escape(okuma), "#F1F5F9", None),
        ("dikkat", "⚠️ Dikkat", escape(dikkat), "#FEF9C3", None),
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
    """Tasarımın birinci bölümündeki dört kavramı kutu içinde göster."""
    return _goster(f"""
<section style="font-family:{_FONT};color:{_TEXT};background:#F8FAFC;
padding:14px;border:1px solid {_GRID};border-radius:8px;overflow-x:auto">
<h3 style="margin:0 0 8px;color:#0F172A">Sözlük</h3>
<table>
<thead><tr><th>Kavram</th><th>Ne demek?</th>
<th>Meta Quest · VR mağazası</th><th>Steam · Genel PC oyun mağazası</th></tr></thead>
<tbody>
<tr><th scope="row">Popülerlik</th><td>Oyunu mağazada puanlayan veya yorumlayan kişi
sayısı. Oyuncu ilgisini dolaylı olarak gösterir. Satış adedi ayrı bir ölçüttür.</td>
<td>Mağazadaki puan sayısı</td><td>Mağazadaki kullanıcı yorumu sayısı</td></tr>
<tr><th scope="row">Aylık popülerlik</th><td>Popülerliğin oyunun mağazada geçirdiği
ay sayısına bölünmesi. Farklı yıllarda çıkan oyunları karşılaştırmayı kolaylaştırır.</td>
<td>Aylık puan sayısı</td><td>Aylık yorum sayısı</td></tr>
<tr><th scope="row">Kalite</th><td>Oyuncuların verdiği not. <strong>Her platform
kendi ölçeğinde değerlendirilir.</strong></td><td>1–5 yıldız ortalaması</td>
<td>Olumlu yorum yüzdesi</td></tr>
<tr><th scope="row">Çıkış yılı (kohort)</th><td>Oyunun mağazaya çıktığı yıl.
Aynı yıl çıkan oyunlar bir kohort oluşturur.</td><td>Meta Quest çıkış yılı</td>
<td>Steam çıkış yılı</td></tr>
</tbody></table></section>""")


def show_source_cards(mq, sv):
    """Analizdeki oyun sayılarını, yıl aralıklarını ve kaynakları göster."""
    steam_orneklem = fmt_sayi(len(sv) + sv.attrs.get("tarihsiz_satir", 0), 0)
    kaynaklar = (
        (
            "Meta Quest", mq,
            "QuestStoreDB’de en çok puan alan kayıtlardan derlenen, en az "
            f"{fmt_sayi(mq['populerlik'].min(), 0)} puanlı {fmt_sayi(len(mq), 0)} oyun. Hiç puan almamış veya "
            "çok az puanlı oyunlar kapsam dışında. Ek uygulama bilgileri OculusDB’den geliyor.",
        ),
        (
            "Steam", sv,
            f"Genel PC oyun mağazasından VR desteği bildirmeyen {steam_orneklem} oyun toplandı; çıkış tarihi bilinmeyen "
            f"{fmt_sayi(sv.attrs.get('tarihsiz_satir', 0), 0)} oyun çıkarıldı, analizde {fmt_sayi(len(sv), 0)} oyun kaldı. "
            "Steam Store aramasının varsayılan sıralamasında öne çıkan dilimden rastgele "
            "sayfalar seçildi. Oyun bilgileri Store Browse’dan, ABD fiyatları ağırlıklı "
            "olarak appdetails üzerinden alındı. "
            '<a style="color:#1D4ED8" href="https://github.com/EgeErdemm/VeriGorsellestirme/blob/main/data/steam_genel/README_steam_genel.md">Örneklem tasarımı</a>.',
        ),
    )
    kartlar = []
    for platform, veri, kaynak in kaynaklar:
        yillar = veri["cikis_yili"].dropna()
        aralik = f"{yillar.min():.0f}–{yillar.max():.0f}" if len(yillar) else "Yıl bilgisi yok"
        renk = PLATFORM_RENK[platform]
        kartlar.append(
            f'<section style="flex:1 1 230px;padding:12px;background:#F8FAFC;'
            f'border:1px solid {_GRID};border-top:4px solid {renk};border-radius:8px">'
            f'<h3 style="margin:0 0 4px;color:{_TEXT}">{platform}</h3>'
            f'<p><strong>Analizde {fmt_sayi(len(veri), 0)} oyun · {aralik}</strong></p>'
            f'<p style="margin-bottom:0">{kaynak}</p></section>'
        )
    return _goster(
        f'<div style="display:flex;flex-wrap:wrap;gap:12px;font-family:{_FONT};color:{_TEXT}">'
        f'{"".join(kartlar)}</div>'
    )


# Ortak Türkçe çeviriler (lider ekledi; iki soru modülü de buradan kullanır)
TUR_TR = {
    "Action": "Aksiyon",
    "Adventure": "Macera",
    "Animation & Modeling": "Animasyon ve modelleme",
    "Arcade": "Atari",
    "Audio Production": "Ses üretimi",
    "Casual": "Gündelik",
    "Design & Illustration": "Tasarım ve çizim",
    "Early Access": "Erken erişim",
    "Education": "Eğitim",
    "Fighting": "Dövüş",
    "Fitness": "Fitness",
    "Free To Play": "Ücretsiz oynanan",
    "Game Development": "Oyun geliştirme",
    "Hangout": "Sosyal buluşma",
    "Horror": "Korku",
    "Indie": "Bağımsız",
    "Massively Multiplayer": "Devasa çok oyunculu",
    "Music": "Müzik",
    "Music/Rhythm": "Müzik/Ritim",
    "Narrative": "Hikâye",
    "Nudity": "Çıplaklık",
    "Party Game": "Parti oyunu",
    "Photo Editing": "Fotoğraf düzenleme",
    "Platformer": "Platform",
    "Puzzle": "Bulmaca",
    "RPG": "Rol yapma",
    "Racing": "Yarış",
    "Rhythm": "Ritim",
    "Role Playing": "Rol yapma",
    "Sandbox": "Serbest dünya",
    "Shooter": "Nişancı",
    "Simulation": "Simülasyon",
    "Social": "Sosyal",
    "Software Training": "Yazılım eğitimi",
    "Sports": "Spor",
    "Strategy": "Strateji",
    "Survival": "Hayatta kalma",
    "Tabletop": "Masa oyunu",
    "Utilities": "Araçlar",
    "Video Production": "Video üretimi",
    "World Creation": "Dünya kurma",
    "Bilinmiyor": "Bilinmiyor",
}
VR_TIPI_TR = {"VR Only": "Yalnız VR", "VR Supported": "VR destekli"}


def tr_tur(ad):
    """Tür adını Türkçeye çevirir; bilinmeyen adı aynen döndürür."""
    return TUR_TR.get(ad, ad)


def ozet_kartlari_html(baslik, maddeler, alt_baslik=None):
    """Soru özetlerini okunur kart ızgarası olarak HTML döndürür.

    maddeler: [(soru_basligi, ana_mesaj_html), ...]. Ana mesaj "<b>Yani:</b>" ile
    iki parçaya ayrılır; renkler açıkça verildiği için koyu temada da okunur.
    """
    kartlar = []
    for n, (soru_basligi, mesaj) in enumerate(maddeler, 1):
        bulgu, _, yani = mesaj.partition("<b>Yani:</b>")
        yani_html = (
            f'<div style="margin-top:auto;padding:10px 12px;background:#F0FDF4;'
            f'border-radius:6px;color:#14532D;font-size:14px;line-height:1.5">'
            f'<strong>Yani:</strong> {takeaway_html(yani.strip())}</div>'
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
