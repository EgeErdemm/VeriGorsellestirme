"""Steam oyunları için dil desteği ve öne çıkan tür haritaları."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative

from vr_lib import _find_csv
from vr_style import PLATFORM_RENK, VURGU, baslik, fmt_sayi, tr_tur

# Her ISO-3 kodu yalnızca bir dil altında yer alır. Seçimler README_languages.md'de.
DIL_ULKELER = {
    "İngilizce": {
        "USA": "Amerika Birleşik Devletleri", "GBR": "Birleşik Krallık", "CAN": "Kanada",
        "AUS": "Avustralya", "NZL": "Yeni Zelanda", "IRL": "İrlanda", "ZAF": "Güney Afrika",
        "NGA": "Nijerya", "PAK": "Pakistan", "TZA": "Tanzanya", "GHA": "Gana", "KEN": "Kenya", "UGA": "Uganda", "ZMB": "Zambiya",
        "ZWE": "Zimbabve", "BWA": "Botsvana", "NAM": "Namibya", "MWI": "Malavi",
        "SLE": "Sierra Leone", "LBR": "Liberya", "GMB": "Gambiya", "SSD": "Güney Sudan",
        "LSO": "Lesotho", "SWZ": "Esvatini", "JAM": "Jamaika", "TTO": "Trinidad ve Tobago",
        "BHS": "Bahamalar", "BRB": "Barbados", "ATG": "Antigua ve Barbuda", "DMA": "Dominika",
        "GRD": "Grenada", "KNA": "Saint Kitts ve Nevis", "LCA": "Saint Lucia",
        "VCT": "Saint Vincent ve Grenadinler", "BLZ": "Belize", "GUY": "Guyana",
        "SGP": "Singapur", "MLT": "Malta", "PHL": "Filipinler", "FJI": "Fiji",
        "PNG": "Papua Yeni Gine", "SLB": "Solomon Adaları", "VUT": "Vanuatu",
        "WSM": "Samoa", "TON": "Tonga", "KIR": "Kiribati", "NRU": "Nauru",
        "TUV": "Tuvalu", "FSM": "Mikronezya", "MHL": "Marshall Adaları", "PLW": "Palau",
    },
    "Almanca": {"DEU": "Almanya", "AUT": "Avusturya", "CHE": "İsviçre",
                "LIE": "Lihtenştayn", "LUX": "Lüksemburg"},
    "Fransızca": {
        "FRA": "Fransa", "MCO": "Monako", "BEN": "Benin", "BFA": "Burkina Faso",
        "BDI": "Burundi", "CMR": "Kamerun", "CAF": "Orta Afrika Cumhuriyeti",
        "TCD": "Çad", "COM": "Komorlar", "COG": "Kongo Cumhuriyeti",
        "COD": "Kongo Demokratik Cumhuriyeti", "CIV": "Fildişi Sahili",
        "GAB": "Gabon", "GIN": "Gine", "HTI": "Haiti", "MDG": "Madagaskar",
        "MLI": "Mali", "NER": "Nijer", "RWA": "Ruanda", "SEN": "Senegal",
        "SYC": "Seyşeller", "TGO": "Togo", "MUS": "Mauritius",
    },
    "İtalyanca": {"ITA": "İtalya", "SMR": "San Marino", "VAT": "Vatikan"},
    "Korece": {"KOR": "Güney Kore", "PRK": "Kuzey Kore"},
    "İspanya İspanyolcası": {"ESP": "İspanya", "GNQ": "Ekvator Ginesi"},
    "Basitleştirilmiş Çince": {"CHN": "Çin"},
    "Geleneksel Çince": {"TWN": "Tayvan", "HKG": "Hong Kong", "MAC": "Makao"},
    "Rusça": {"RUS": "Rusya", "BLR": "Belarus", "KAZ": "Kazakistan", "KGZ": "Kırgızistan"},
    "Tayca": {"THA": "Tayland"},
    "Japonca": {"JPN": "Japonya"},
    "Portekiz Portekizcesi": {
        "PRT": "Portekiz", "AGO": "Angola", "MOZ": "Mozambik", "CPV": "Cabo Verde",
        "GNB": "Gine-Bissau", "STP": "São Tomé ve Príncipe", "TLS": "Doğu Timor",
    },
    "Lehçe": {"POL": "Polonya"},
    "Danca": {"DNK": "Danimarka"},
    "Felemenkçe": {"NLD": "Hollanda", "BEL": "Belçika", "SUR": "Surinam"},
    "Fince": {"FIN": "Finlandiya"},
    "Norveççe": {"NOR": "Norveç"},
    "İsveççe": {"SWE": "İsveç"},
    "Macarca": {"HUN": "Macaristan"},
    "Çekçe": {"CZE": "Çekya"},
    "Rumence": {"ROU": "Romanya", "MDA": "Moldova"},
    "Türkçe": {"TUR": "Türkiye"},
    "Brezilya Portekizcesi": {"BRA": "Brezilya"},
    "Bulgarca": {"BGR": "Bulgaristan"},
    "Yunanca": {"GRC": "Yunanistan", "CYP": "Kıbrıs"},
    "Arapça": {
        "DZA": "Cezayir", "BHR": "Bahreyn", "DJI": "Cibuti", "EGY": "Mısır",
        "IRQ": "Irak", "JOR": "Ürdün", "KWT": "Kuveyt", "LBN": "Lübnan",
        "LBY": "Libya", "MRT": "Moritanya", "MAR": "Fas", "OMN": "Umman",
        "PSE": "Filistin", "QAT": "Katar", "SAU": "Suudi Arabistan", "SOM": "Somali",
        "SDN": "Sudan", "SYR": "Suriye", "TUN": "Tunus",
        "ARE": "Birleşik Arap Emirlikleri", "YEM": "Yemen",
    },
    "Ukraynaca": {"UKR": "Ukrayna"},
    "Latin Amerika İspanyolcası": {
        "ARG": "Arjantin", "BOL": "Bolivya", "CHL": "Şili", "COL": "Kolombiya",
        "CRI": "Kosta Rika", "CUB": "Küba", "DOM": "Dominik Cumhuriyeti",
        "ECU": "Ekvador", "SLV": "El Salvador", "GTM": "Guatemala", "HND": "Honduras",
        "MEX": "Meksika", "NIC": "Nikaragua", "PAN": "Panama", "PRY": "Paraguay",
        "PER": "Peru", "PRI": "Porto Riko", "URY": "Uruguay", "VEN": "Venezuela",
    },
    "Vietnamca": {"VNM": "Vietnam"},
    "Endonezce": {"IDN": "Endonezya"},
    "Katalanca": {"AND": "Andorra"},
    "İbranice": {"ISR": "İsrail"},
    "Hintçe": {"IND": "Hindistan"},
    "Litvanca": {"LTU": "Litvanya"},
}
_ULKELER = [(iso, ulke, dil) for dil, ulkeler in DIL_ULKELER.items()
            for iso, ulke in ulkeler.items()]
_MIN_DIL = 30
_MIN_TUR = 10
_ILK_YIL = 2016


def load_languages():
    """Steam genel oyunları dil tablosunu yükler."""
    yol = _find_csv(Path("data/steam_genel/SteamGenel_Languages_2026.csv"))
    return pd.read_csv(yol, dtype={"dil_kodu": "string", "dil": "string",
                                  "tam_ses": "boolean", "altyazi": "boolean"})


def _tr_inde(sayi_metni):
    """Türkçe biçimli sayı sonuna doğru '-inde' (iyelik + bulunma) ekini döndürür."""
    metin = str(sayi_metni)
    parca = metin.split(",")[-1]
    rakamlar = [c for c in parca if c.isdigit()]
    if not rakamlar:
        return "’inde"
    son = rakamlar[-1]
    if "," not in metin and son == "0" and len(rakamlar) >= 2:
        return {
            "1": "’unda", "2": "’sinde", "3": "’unda", "4": "’ında", "5": "’sinde",
            "6": "’ında", "7": "’inde", "8": "’inde", "9": "’ında", "0": "’ünde",
        }.get(rakamlar[-2], "’ında")
    return {
        "0": "’ında", "1": "’inde", "2": "’sinde", "3": "’ünde", "4": "’ünde",
        "5": "’inde", "6": "’sında", "7": "’sinde", "8": "’inde", "9": "’unda",
    }[son]


def _dil_turleri_hesapla(turler, destek):
    """Her dil için, o dile çevrilen oyunlarda genele göre en çok öne çıkan ana türü bulur."""
    genel_adet = turler.value_counts()
    oyun_sayisi = len(turler)
    dil_turleri = {}
    for dil, grup in destek.groupby("dil"):
        dil_toplam = len(grup)
        # İngilizce neredeyse tüm oyunlarda var; oranı ~1,0 olduğu için karşılaştırma anlamsız.
        # Adı doğrulanmamış (haritada karşılığı olmayan) kodlar da dışlanır.
        if (
            dil_toplam < _MIN_DIL
            or dil == "İngilizce"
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
    """Yıllara göre dil desteğini ve her dilde en çok öne çıkan ana türü hesaplar."""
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
    # Haritanın varsayılan karesi son tam yıl; metin de aynı kareyi anlatır.
    dil_turleri = (tur_kareler[max(tur_kareler)] if tur_kareler
                   else _dil_turleri_hesapla(turler, destek))

    haritadaki_ornekler = DIL_ULKELER.keys() & dil_turleri.keys()
    ornek = max(sorted(haritadaki_ornekler), key=lambda dil: dil_turleri[dil][1],
                default=None)
    return {"kareler": kareler, "dil_turleri": dil_turleri, "tur_kareler": tur_kareler,
            "ornek_dil": ornek}


def _turkiye(kare):
    toplam, adetler = kare
    adet = int(adetler.get("Türkçe", 0))
    return adet, f"%{fmt_sayi(100 * adet / toplam, 1)}"


def harita_text(r):
    """Her harita için (ana mesaj, nasıl okunur, dikkat) döndürür."""
    kareler = r["kareler"]
    if kareler:
        ilk, son = min(kareler), max(kareler)
        toplam, adetler = kareler[son]
        ilk_toplam, ilk_adetler = kareler[ilk]
        ingilizce_disi = sorted(
            (d for d in adetler if d != "İngilizce" and d in DIL_ULKELER),
            key=lambda d: (-adetler[d], d),
        )
        lider = ingilizce_disi[0]
        lider_son = 100 * adetler[lider] / toplam
        lider_ilk = 100 * ilk_adetler.get(lider, 0) / ilk_toplam
        lider_son_s = fmt_sayi(lider_son, 0)
        tr_adet, tr_yuzde = _turkiye(kareler[son])
        dil_bulgusu = (
            f"<b>{son}</b> sonunda Steam oyunlarının neredeyse hepsi İngilizce; ikinci sıradaki "
            f"<b>{lider}</b> desteği oyunların <b>%{lider_son_s}</b>{_tr_inde(lider_son_s)} var "
            f"(<b>{ilk}</b> sonunda %{fmt_sayi(lider_ilk, 0)}). Türkçe destekleyen oyunların payı "
            f"<b>{tr_yuzde}</b> (<b>{fmt_sayi(tr_adet, 0)}</b> oyun)."
        )
        dil_anlami = (
            "Steam oyunlarının çoğu dünyaya İngilizce konuşuyor; Türkçe gibi daha az çevrilen "
            "bir dile çeviri yapan oyun, genel PC pazarında o dilde daha az rakiple karşılaşır."
        )
    else:
        dil_bulgusu = "Steam’de tam bir yıla ait çıkış verisi bulunamadı."
        dil_anlami = "Dil desteğinin yıllara göre değişimi bu haritadan okunamıyor."

    dil_turleri = {d: v for d, v in r["dil_turleri"].items() if d != "İngilizce"}
    if dil_turleri:
        sayac = {}
        for tur, *_ in dil_turleri.values():
            sayac[tur] = sayac.get(tur, 0) + 1
        bas_tur = max(sorted(sayac), key=lambda t: sayac[t])
        bas_sayi = fmt_sayi(sayac[bas_tur], 0)
        tur_bulgusu = (
            f"<b>{max(r['tur_kareler'], default='')}</b> sonunda Steam’de belirgin biçimde öne çıkan bir türü olan <b>{fmt_sayi(len(dil_turleri), 0)}</b> dilin "
            f"<b>{bas_sayi}</b>{_tr_inde(bas_sayi)}, o dile çevrilen oyunlar arasında genele göre en fazla "
            f"görülen tür <b>{bas_tur}</b>."
        )
        tur_anlami = (
            f"Genel PC oyunlarında başka dillere çeviri en tutarlı biçimde {bas_tur} oyunlarında karşımıza çıkıyor; "
            "bu türde oyun yapıyorsanız hedeflediğiniz dillerde rakiplerinizin çeviri sunup sunmadığına bakın."
        )
    else:
        tur_bulgusu = "Steam’de yeterli sayıda oyunla öne çıkan bir tür bulunamadı."
        tur_anlami = "Dil seçimi için bu haritadan bir tür örneği çıkarılamıyor."

    dikkat = (
        "Harita oyuncuların hangi ülkeden olduğunu değil, Steam oyunlarının hangi dillere çevrildiğini "
        "gösterir; Meta Quest için dil verisi yoktur ve Steam verisi tüm mağaza değil, en görünür "
        "dilimden rastgele seçilen 2.000 VR dışı oyundur."
    )
    return [
        (f"{dil_bulgusu} <b>Yani:</b> {dil_anlami}",
         "▶ Oynat düğmesiyle yılları izleyin: her yıl, o yılın sonuna kadar çıkan Steam oyunları sayılır. "
         "Ülke ne kadar koyuysa o ülkenin dilini destekleyen oyunların payı o kadar yüksek.",
         dikkat),
        (f"{tur_bulgusu} <b>Yani:</b> {tur_anlami}",
         "▶ Oynat düğmesiyle yılları izleyin: her yıl, o yılın sonuna kadar çıkan Steam oyunları sayılır. "
         "Ülkenin rengi, o dile çevrilen oyunlarda ortalamadan fazla görülen türdür; üzerine gelince kaç kat "
         "olduğu görünür. Gri: yeterli oyun yok ya da İngilizce (oyunların neredeyse hepsi İngilizce).",
         dikkat),
    ]


def _dil_izi(kare):
    toplam, adetler = kare
    adet = [int(adetler.get(dil, 0)) for _, _, dil in _ULKELER]
    pay = [100 * sayi / toplam for sayi in adet]
    return go.Choropleth(
        locationmode="ISO-3", locations=[iso for iso, _, _ in _ULKELER], z=pay,
        zmin=0, zmax=100, colorscale=["#FFF1E6", PLATFORM_RENK["Steam"], "#9A3412"],
        colorbar=dict(title=dict(text="Dil desteği"), ticksuffix="%"),
        marker_line_color=[VURGU if iso == "TUR" else "#94A3B8" for iso, _, _ in _ULKELER],
        marker_line_width=[1.6 if iso == "TUR" else 0.35 for iso, _, _ in _ULKELER],
        customdata=[[ulke, dil, f"%{fmt_sayi(yuzde, 1)}", fmt_sayi(sayi, 0), fmt_sayi(toplam, 0)]
                    for (_, ulke, dil), yuzde, sayi in zip(_ULKELER, pay, adet)],
        hovertemplate=("<b>%{customdata[0]}</b><br>Dil: %{customdata[1]}<br>"
                       "Dil desteği: %{customdata[2]}<br>"
                       "Oyun: %{customdata[3]} / %{customdata[4]}<extra></extra>"),
    )


def _dil_basligi(yil, kare):
    _, yuzde = _turkiye(kare)
    return f"Steam’de Türkçe destekli oyunların payı {yil} sonunda {yuzde}"


def _animasyonlu_harita(kareler):
    alt_baslik = "Seçilen yılın sonuna kadar çıkan Steam oyunlarında dil desteği"
    if not kareler:
        return baslik(go.Figure(), "Steam için tam yıl verisi bulunamadı", alt_baslik)
    yillar = sorted(kareler)
    son = yillar[-1]
    fig = baslik(go.Figure(_dil_izi(kareler[son])), _dil_basligi(son, kareler[son]), alt_baslik)
    # Başlığı da kareye al, böylece kaydırıcı eski yılın gerçek sonucunu gösterir.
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
                              dict(label="▶ Oynat", method="animate", args=[None, oynat]),
                              dict(label="⏸ Durdur", method="animate", args=[[None], anlik]),
                          ])],
        sliders=[dict(active=len(yillar) - 1, x=0.24, len=0.76, y=0, yanchor="top",
                      currentvalue=dict(prefix="Yıl: "), steps=[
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
    """Her tür için bir iz; o yıl karşılığı olmayan türlerin izi boş kalır (kareler arası sabit iz)."""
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
            hovertemplate=("<b>%{customdata[0]}</b><br>Dil: %{customdata[1]}<br>"
                           f"Öne çıkan tür: {tur}<br>"
                           "Genel paya göre: %{customdata[2]} kat<br>"
                           f"{yil} sonuna kadar bu türde oyun: "
                           "%{customdata[3]} / %{customdata[4]}<extra></extra>"),
        ))
    return izler


def _tur_basligi(dil_turleri, yil):
    if not dil_turleri:
        return f"{yil} sonunda Steam’de yeterli oyunla öne çıkan bir tür yok"
    sayac = {}
    for tur, *_ in dil_turleri.values():
        sayac[tur] = sayac.get(tur, 0) + 1
    bas_tur = max(sorted(sayac), key=lambda t: sayac[t])
    sayi = fmt_sayi(sayac[bas_tur], 0)
    return (f"{yil} sonunda çevrilen oyunlarda en sık öne çıkan tür {bas_tur} "
            f"({fmt_sayi(len(dil_turleri), 0)} dilin {sayi}{_tr_inde(sayi)})")


def _tur_haritasi(r):
    alt_baslik = "Seçilen yılın sonuna kadar çıkan Steam oyunlarında her dil için genele göre en çok öne çıkan tür"
    tur_kareler = r.get("tur_kareler") or {}
    if not tur_kareler:
        return baslik(go.Figure(), "Steam’de yeterli oyunla öne çıkan bir tür bulunamadı", alt_baslik)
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
        legend=dict(title_text="Öne çıkan tür", orientation="h", y=-0.16, yanchor="top"),
        updatemenus=[dict(type="buttons", direction="right", x=0, xanchor="left",
                          y=0, yanchor="top", showactive=False, buttons=[
                              dict(label="▶ Oynat", method="animate", args=[None, oynat]),
                              dict(label="⏸ Durdur", method="animate", args=[[None], anlik]),
                          ])],
        sliders=[dict(active=len(yillar) - 1, x=0.24, len=0.76, y=0, yanchor="top",
                      currentvalue=dict(prefix="Yıl: "), steps=[
                          dict(label=str(yil), method="animate", args=[[str(yil)], anlik])
                          for yil in yillar
                      ])],
    )
    return fig


def harita_figures(sv, diller, r):
    """Hesaplanmış Steam sonuçlarından iki Plotly dünya haritası üretir."""
    fig1, fig2 = _animasyonlu_harita(r["kareler"]), _tur_haritasi(r)
    for fig in (fig1, fig2):
        fig.update_geos(
            projection_type="natural earth", resolution=50, showframe=False,
            showland=True, landcolor="#E5E7EB", showcountries=True, countrycolor="#94A3B8",
            countrywidth=0.45, showcoastlines=True, coastlinecolor="#94A3B8", coastlinewidth=0.45,
            bgcolor="white",
        )
        fig.update_layout(height=560, margin=dict(l=15, r=15, t=90, b=80))
    fig2.update_layout(height=640, margin=dict(l=15, r=15, t=90, b=160))
    return [fig1, fig2]
