"""Mağaza başına oyun tiplerini hesaplar, görselleştirir ve Türkçe özetler."""

from collections import Counter
from html import escape
from math import ceil

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, pairwise_distances, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from vr_style import ETIKET, NOTR, PLATFORM_RENK, VURGU, baslik, fmt_sayi, model_etiketi, tr_tur

PLATFORMLAR = ("Meta Quest", "Steam")
_TOHUM = 42
_K_ADAYLARI = range(3, 8)
_EN_AZ_OYUN = 20
_EN_AZ_PAY = 0.02
_TEKRAR = 20
_VITRIN_SUTUNLARI = {
    "Meta Quest": ("Screenshot_Count", "Promo_Videos_Count", "Desc_Chars"),
    "Steam": ("screenshot_count", "movie_count", "desc_chars"),
}
_SAYISAL = ("fiyat", "ekran_goruntusu", "video", "aciklama", "ay_yasi")
_LOG = ("fiyat", "aciklama", "ay_yasi")
_IKILI = ("ucretsiz", "ek_satis")
_KUME_RENKLERI = ("#2563EB", "#C2410C", "#0F766E", "#7E22CE", "#A16207", "#BE185D", "#475569")


def _gecerli_sayi(seri):
    sayi = pd.to_numeric(seri, errors="coerce").astype(float)
    return sayi.where(np.isfinite(sayi) & sayi.ge(0))


def _ozellikler(veri, platform):
    ekran, video, aciklama = _VITRIN_SUTUNLARI[platform]
    if platform == "Meta Quest":
        ek_satis = veri["Has_IAP"].astype("boolean").astype(float)
    else:
        dlc = _gecerli_sayi(veri["dlc_count"])
        ek_satis = dlc.gt(0).astype(float).where(dlc.notna())

    ham = pd.DataFrame({
        "fiyat": _gecerli_sayi(veri["fiyat"]),
        "ekran_goruntusu": _gecerli_sayi(veri[ekran]),
        "video": _gecerli_sayi(veri[video]),
        "aciklama": _gecerli_sayi(veri[aciklama]),
        "ay_yasi": _gecerli_sayi(veri["ay_yasi"]),
        "ek_satis": ek_satis,
    })
    tur = veri["ana_tur"].replace("", pd.NA).map(tr_tur, na_action="ignore")
    eksik = ham.isna().any(axis=1) | tur.isna()
    tur_sayilari = tur[tur.ne("Diğer")].value_counts()
    ilk_turler = sorted(tur_sayilari.index, key=lambda ad: (-tur_sayilari[ad], ad))[:8]
    tur_kategorileri = [*ilk_turler, "Diğer"]
    tur = tur.where(tur.isin(ilk_turler), "Diğer")
    tur_gostergeleri = pd.get_dummies(
        pd.Categorical(tur, categories=tur_kategorileri), prefix="tur", dtype=float,
    )
    tur_gostergeleri.index = veri.index

    # Mağazanın ortadaki gözlemi sayısal boşlukları, en sık değer ek satış boşluğunu doldurur.
    sayisal = ham[list(_SAYISAL)]
    sayisal = sayisal.fillna(sayisal.median().fillna(0))
    ikili = pd.DataFrame({
        "ucretsiz": sayisal["fiyat"].eq(0).astype(float),
        "ek_satis": ek_satis.fillna(float(ek_satis.mean() > 0.5)),
    })
    donusmus = sayisal.copy()
    donusmus[list(_LOG)] = np.log1p(donusmus[list(_LOG)])
    gostergeler = {ad: ikili[ad].to_numpy() for ad in _IKILI}
    gostergeler.update({ad: tur_gostergeleri[ad].to_numpy() for ad in tur_gostergeleri})
    return sayisal.assign(**gostergeler), donusmus.assign(**gostergeler), tur_kategorileri, eksik


def _model(k):
    return KMeans(n_clusters=k, n_init=20, random_state=_TOHUM)


def _k_sec(siluetler, en_kucuk_kumeler, alt_sinir):
    uygun = [k for k in siluetler if en_kucuk_kumeler[k] >= alt_sinir]
    if uygun:
        return max(uygun, key=lambda k: (siluetler[k], -k))
    return max(siluetler, key=lambda k: (en_kucuk_kumeler[k], -k))


def _tr_kucuk(metin):
    return metin.translate(str.maketrans("Iİ", "ıi")).casefold()


# Ölçeklenmiş değerler ±3 standart sapmada kırpılır. Neredeyse sabit bir özellikte (ör. Meta Quest
# kaynağı ekran görüntüsünü 5'te kestiği için 3.663 oyunun 3.662'sinde değer 5) tek bir farklı oyun
# onlarca standart sapma uzağa düşüp kendi başına küme oluşturmasın.
_KIRPMA = 3.0


def _kirp(z):
    return np.clip(z, -_KIRPMA, _KIRPMA)


def _kararlilik(sayisal, gostergeler, k, etiketler):
    rng = np.random.default_rng(_TOHUM)
    ari = []
    for _ in range(_TEKRAR):
        secim = rng.integers(len(sayisal), size=len(sayisal))
        olcek = StandardScaler().fit(sayisal[secim])
        ornek = np.column_stack((_kirp(olcek.transform(sayisal[secim])), gostergeler[secim]))
        tum_oyunlar = np.column_stack((_kirp(olcek.transform(sayisal)), gostergeler))
        tahmin = _model(k).fit(ornek).predict(tum_oyunlar)
        ari.append(adjusted_rand_score(etiketler, tahmin))
    return ari


def _kume_adlari(merkezler, genel, ortalamalar, turler):
    """Aynı eşiklerle fiyat, tür ve vitrin özelliklerinden okunur adlar türetir."""
    sapma = merkezler - genel
    fiyatlar, adlar = [], []
    for i, fark in sapma.iterrows():
        # İki mağazada aynı mutlak eşikler (liste fiyatı, ABD doları): adlar karşılaştırılabilir olsun.
        ortalama_fiyat = ortalamalar.at[i, "fiyat"]
        if ortalamalar.at[i, "ucretsiz"] >= 0.5:
            fiyat = "Ücretsiz ağırlıklı"
        elif ortalama_fiyat < 10:
            fiyat = "Ucuz (<$10)"
        elif ortalama_fiyat < 20:
            fiyat = "Orta fiyatlı ($10–20)"
        else:
            fiyat = "Pahalı ($20+)"
        fiyatlar.append(fiyat)

        tur = max(turler, key=lambda ad: (merkezler.at[i, f"tur_{ad}"], fark[f"tur_{ad}"]))
        tur_adi = tur if tur != "Diğer" and fark[f"tur_{tur}"] >= 0.05 else "Karışık türler"
        vitrin = (fark["ekran_goruntusu"] + fark["video"]) / 2
        vitrin_adi = "Dengeli vitrin"
        if vitrin >= 0.35:
            vitrin_adi = "Zengin vitrin"
        elif vitrin <= -0.35:
            vitrin_adi = "Sade vitrin"
        adlar.append(f"{fiyat} · {tur_adi} · {vitrin_adi}")

    # Aynı adı alan oyun tiplerini merkezlerin en çok ayrıştığı özellikle, sözel bir ekle ayır.
    sozel = {
        "fiyat": ("daha ucuz", "orta fiyat", "daha pahalı"),
        "ekran_goruntusu": ("az görselli", "orta görselli", "çok görselli"),
        "video": ("az videolu", "orta videolu", "çok videolu"),
        "aciklama": ("kısa tanıtımlı", "orta tanıtımlı", "uzun tanıtımlı"),
        "ay_yasi": ("yeni", "orta yaşta", "eski"),
        "ucretsiz": ("çoğu ücretli", "karışık fiyatlı", "çoğu ücretsiz"),
        "ek_satis": ("ek satışsız", "kısmen ek satışlı", "ek satışlı"),
    }
    for ad, adet in Counter(adlar).items():
        if adet == 1:
            continue
        grup = [i for i, aday in enumerate(adlar) if aday == ad]
        farklar = sapma.loc[grup]
        ayirici = (farklar.max() - farklar.min()).idxmax()
        if ayirici.startswith("tur_"):
            tur_adi = _tr_kucuk(ayirici[4:])
            etiketler = (f"az {tur_adi}", f"orta {tur_adi}", f"{tur_adi} ağırlıklı")
        else:
            etiketler = sozel[ayirici]
        sirali = list(ortalamalar.loc[grup, ayirici].sort_values(kind="stable").index)
        for sira, i in enumerate(sirali):
            if sira == 0:
                ek = etiketler[0]
            elif sira == len(sirali) - 1:
                ek = etiketler[2]
            else:
                ek = etiketler[1] + (f" {sira}" if len(sirali) > 3 else "")
            adlar[i] = f"{ad} · {ek}"
    return adlar, fiyatlar


def _magaza_compute(veri, platform):
    doldurulmus, donusmus, turler, eksik = _ozellikler(veri, platform)
    sayisal = donusmus[list(_SAYISAL)].to_numpy()
    gostergeler = donusmus.iloc[:, len(_SAYISAL):].to_numpy()
    x = np.column_stack((_kirp(StandardScaler().fit_transform(sayisal)), gostergeler))
    mesafeler = pairwise_distances(x)
    modeller = {k: _model(k).fit(x) for k in _K_ADAYLARI}
    siluetler = {k: silhouette_score(mesafeler, model.labels_, metric="precomputed")
                 for k, model in modeller.items()}
    en_kucuk_kumeler = {k: int(np.bincount(model.labels_, minlength=k).min())
                        for k, model in modeller.items()}
    alt_sinir = max(_EN_AZ_OYUN, ceil(_EN_AZ_PAY * len(veri)))
    k = _k_sec(siluetler, en_kucuk_kumeler, alt_sinir)
    model = modeller[k]
    etiketler = model.labels_
    ari = _kararlilik(sayisal, gostergeler, k, etiketler)

    pca = PCA(n_components=2, svd_solver="full")
    konum = pca.fit_transform(x)
    aylik = _gecerli_sayi(veri["aylik_populerlik"])
    noktalar = pd.DataFrame({
        "kume": etiketler, "x": konum[:, 0], "y": konum[:, 1],
        "aylik_ilgi": aylik.fillna(0), "eksik_ozellik": eksik,
    }, index=veri.index)

    merkezler = pd.DataFrame(model.cluster_centers_, columns=donusmus.columns)
    genel = pd.Series(x.mean(axis=0), index=donusmus.columns)
    ortalamalar = doldurulmus.groupby(etiketler).mean()
    adlar, fiyat_gruplari = _kume_adlari(merkezler, genel, ortalamalar, turler)
    profil = pd.DataFrame({
        "oyun_sayisi": noktalar.groupby("kume").size(),
        "aylik_ilgi": aylik.groupby(etiketler).sum(),
    })
    profil["ad"] = adlar
    profil["fiyat_grubu"] = fiyat_gruplari
    profil["oyun_payi"] = profil["oyun_sayisi"] / len(veri)
    toplam_ilgi = profil["aylik_ilgi"].sum()
    profil["ilgi_payi"] = profil["aylik_ilgi"] / toplam_ilgi if toplam_ilgi else 0.0
    profil["ilgi_orani"] = profil["ilgi_payi"] / profil["oyun_payi"]
    profil = profil.join(ortalamalar[["fiyat", "ucretsiz", "ek_satis", "ekran_goruntusu", "video"]])
    tur = veri["ana_tur"].replace("", pd.NA).map(tr_tur, na_action="ignore")
    baskin_tur = tur.groupby(etiketler).agg(lambda grup: next(iter(grup.mode()), "Bilinmiyor"))
    profil["baskin_tur"] = baskin_tur
    return {
        "k": k,
        "siluet": siluetler[k],
        "siluetler": siluetler,
        "en_kucuk_kumeler": en_kucuk_kumeler,
        "kume_alt_siniri": alt_sinir,
        "ari": float(np.mean(ari)),
        "ari_degerleri": ari,
        "ozellikler": list(donusmus.columns),
        "eksik_ozellik_sayisi": int(eksik.sum()),
        "eksik_ilgi_sayisi": int(aylik.isna().sum()),
        "eksen_paylari": pca.explained_variance_ratio_,
        "noktalar": noktalar,
        "profil": profil,
        "one_cikan": int(profil["ilgi_orani"].idxmax()),
    }


def kume_compute(mq, sv):
    """Her mağazanın özelliklerini, oyun tiplerini ve ilgi dağılımını ayrı hesaplar."""
    # Küçük modellerde paralel iş parçacığı maliyetini sınırlayıp süreyi öngörülebilir tut.
    with threadpool_limits(limits=1):
        platformlar = {
            platform: _magaza_compute(veri, platform)
            for platform, veri in zip(PLATFORMLAR, (mq, sv))
        }
    return {
        "platformlar": platformlar,
        "steam_orneklemi": len(sv) + sv.attrs.get("tarihsiz_satir", 0),
    }


def _yuzde(pay):
    return f"%{fmt_sayi(100 * pay, 1)}"


def _yuzde_iyelik(yuzde_metni):
    tam, *ondalik = yuzde_metni.removeprefix("%").split(",")
    son = int(ondalik[-1] if ondalik else tam)
    if son == 0:
        ek = "ı"
    elif son % 10:
        ek = ("", "i", "si", "ü", "ü", "i", "sı", "si", "i", "u")[son % 10]
    else:
        ek = ("ü", "u", "si", "u", "ı", "si", "ı", "i", "i", "ı")[son // 10 % 10]
    return f"{yuzde_metni}’{ek}"


def kume_tablo(r):
    """Doldurulmuş özelliklerle küme profili döndürür. Yüzdeler 0–100 ölçeğindedir."""
    sutunlar = {
        "ad": "Küme adı",
        "oyun_sayisi": "Oyun sayısı",
        "oyun_payi": "Oyun payı (%)",
        "ilgi_payi": "İlgi payı (%)",
        "fiyat": "Ortalama liste fiyatı ($)",
        "ucretsiz": "Ücretsiz (%)",
        "ek_satis": "Ek satış (%)",
        "ekran_goruntusu": "Ortalama ekran görüntüsü",
        "video": "Ortalama video",
        "baskin_tur": "Baskın tür",
    }
    tablolar = {}
    for platform, sonuc in r["platformlar"].items():
        tablo = sonuc["profil"][list(sutunlar)].rename(columns=sutunlar).reset_index(drop=True)
        yuzdeler = [ad for ad in tablo if ad.endswith("(%)")]
        tablo[yuzdeler] *= 100
        tablolar[platform] = tablo
    return tablolar


def kume_tablo_html(r):
    """Küme profillerini ilgi payına göre sıralı, Türkçe biçimli ve koyu temada da okunur HTML tablo yapar."""
    basamak = {"Oyun sayısı": 0, "Ortalama liste fiyatı ($)": 2}
    hucre = "padding:6px 10px;border-bottom:1px solid #E5E7EB;text-align:{};color:#111827"
    parcalar = []
    for platform, tablo in kume_tablo(r).items():
        tablo = tablo.rename(columns={"Baskın tür": "En sık tür"}).sort_values("İlgi payı (%)", ascending=False)
        renk = PLATFORM_RENK[platform]
        bas = "".join(
            f'<th style="{hucre.format("left" if i == 0 else "right")};background:#F3F4F6;font-weight:600">'
            f"{escape(ad)}</th>"
            for i, ad in enumerate(tablo.columns)
        )
        satirlar = []
        for _, satir in tablo.iterrows():
            hucreler = []
            for i, (ad, deger) in enumerate(satir.items()):
                if isinstance(deger, str):
                    metin, hiza = escape(deger), "left"
                else:
                    metin, hiza = fmt_sayi(deger, basamak.get(ad, 1)), "right"
                hucreler.append(f'<td style="{hucre.format("left" if i == 0 else hiza)}">{metin}</td>')
            satirlar.append("<tr>" + "".join(hucreler) + "</tr>")
        parcalar.append(
            f'<div style="background:#FFFFFF;border:1px solid #E5E7EB;border-left:4px solid {renk};'
            f'border-radius:8px;padding:12px 14px;margin:10px 0;overflow-x:auto;color:#111827">'
            f'<div style="font-weight:700;margin-bottom:8px;color:{renk}">{escape(platform)} · oyun tipleri '
            f"(ilgi payına göre sıralı)</div>"
            f'<table style="border-collapse:collapse;font-size:13px;width:100%">'
            f"<thead><tr>{bas}</tr></thead><tbody>{''.join(satirlar)}</tbody></table></div>"
        )
    return "".join(parcalar)


def _fiyat_farki(platformlar):
    quest, steam = (platformlar[p]["profil"] for p in PLATFORMLAR)
    quest_pay = quest.groupby("fiyat_grubu")["oyun_payi"].sum()
    steam_pay = steam.groupby("fiyat_grubu")["oyun_payi"].sum()
    fark = quest_pay.subtract(steam_pay, fill_value=0).abs()
    grup = fark.idxmax()
    return grup, quest_pay.get(grup, 0), steam_pay.get(grup, 0)


def _ayrisma_notu(q_siluet, s_siluet):
    zayif = [ad for ad, deger in (("Meta Quest", q_siluet), ("Steam", s_siluet)) if deger < 0.25]
    if not zayif:
        return ""
    yer = " ve ".join(zayif)
    return f" ({yer} için ayrışma zayıf, tipler iç içe geçiyor)"


def _ortak_yani(q_tip, s_tip):
    q_ad, s_ad = q_tip["ad"], s_tip["ad"]
    ortak = [parca for parca in q_ad.split(" · ") if parca in s_ad.split(" · ")
             and parca not in ("Karışık türler", "Dengeli vitrin")]
    if min(q_tip["ilgi_orani"], s_tip["ilgi_orani"]) > 1:
        if "Zengin vitrin" in ortak:
            return ("İki mağazada da vitrini zengin olan bu tiplerin ilgi payı oyun payından yüksek, "
                    "popüler oyunlar sonradan daha çok görsel eklemiş de olabilir.")
        if ortak:
            return (f"İlgi payı oyun payını aşan bu iki tipin ortak özelliği “{' · '.join(ortak)}”, "
                    "ilgi farkının nedenini bu karşılaştırmadan çıkaramayız.")
    return ("Bir oyunun ne kadar ilgi gördüğünü değerlendirirken kendi "
            "mağazasındaki tip dağılımına bakın.")


def kume_text(r):
    """Harita, profil ve tip sayısı seçimi için (mesaj, okuma, dikkat) döndürür."""
    platformlar = r["platformlar"]
    quest, steam = (platformlar[p] for p in PLATFORMLAR)
    grup, quest_pay, steam_pay = _fiyat_farki(platformlar)
    pay_yorumu = "iki mağazada aynı paya sahip"
    if quest_pay != steam_pay:
        buyuk_pay = "Meta Quest’te" if quest_pay > steam_pay else "Steam’de"
        pay_yorumu = f"{buyuk_pay} kataloğun daha büyük bir bölümünü oluşturuyor"
    harita = (
        f"Meta Quest’te <b>{quest['k']}</b>, Steam’de <b>{steam['k']}</b> oyun tipi seçildi ve "
        f"fiyat grupları arasında en büyük fark “{grup}” tiplerdeki oyunların payında "
        f"(Meta Quest’te <b>{_yuzde(quest_pay)}</b>, Steam’de <b>{_yuzde(steam_pay)}</b>). "
        f"<b>Yani:</b> Bu tiplerdeki oyunlar {pay_yorumu}."
    )
    harita_okuma = (
        "Renk oyun tipini, nokta boyutu aylık ilgiyi gösterir. "
        f"Ayrışma / tekrar uyumu puanı: Meta Quest {fmt_sayi(quest['siluet'], 2)} / {fmt_sayi(quest['ari'], 2)}, "
        f"Steam {fmt_sayi(steam['siluet'], 2)} / {fmt_sayi(steam['ari'], 2)}"
        + _ayrisma_notu(quest["siluet"], steam["siluet"]) + "."
    )
    steam_notu = (
        f"Steam örneklemi mağazanın en görünür diliminden rastgele seçilen "
        f"{fmt_sayi(r['steam_orneklemi'], 0)} VR dışı oyunu kapsar"
    )
    harita_dikkat = (
        f"Meta Quest’te {fmt_sayi(quest['eksik_ozellik_sayisi'], 0)}, Steam’de "
        f"{fmt_sayi(steam['eksik_ozellik_sayisi'], 0)} oyun eksik özellikleri tamamlanarak haritada tutuldu "
        f"ve {steam_notu}."
    )

    q_tip = quest["profil"].loc[quest["one_cikan"]]
    s_tip = steam["profil"].loc[steam["one_cikan"]]
    profil = (
        "Katalogdaki payına göre en çok ilgiyi Meta Quest’te "
        f"<b>{q_tip['ad']}</b> tipi ({fmt_sayi(q_tip['ilgi_orani'], 1)} kat), Steam’de "
        f"<b>{s_tip['ad']}</b> tipi ({fmt_sayi(s_tip['ilgi_orani'], 1)} kat) topluyor. "
        f"<b>Yani:</b> {_ortak_yani(q_tip, s_tip)}"
    )
    profil_okuma = (
        "Çubuklar oyun ve ilgi paylarını, yıldız ilgi payının oyun payına oranı en yüksek tipi gösterir. "
        "Zengin ve sade vitrin, mağazanın kendi ekran görüntüsü ve video ortalamasına göredir."
    )
    q_eksik, s_eksik = (p["eksik_ilgi_sayisi"] for p in (quest, steam))
    ilgi_notu = "iki örneklemde de her oyunun aylık ilgisi biliniyor"
    if q_eksik or s_eksik:
        ilgi_notu = (f"aylık ilgisi bilinmeyen Meta Quest’teki {fmt_sayi(q_eksik, 0)} ve "
                     f"Steam’deki {fmt_sayi(s_eksik, 0)} oyun yalnızca oyun payına katıldı")
    profil_dikkat = f"{steam_notu} ve {ilgi_notu}."

    secimler = []
    for platform, p in platformlar.items():
        k = p["k"]
        boyutlar = p["en_kucuk_kumeler"]
        alt_sinir = p["kume_alt_siniri"]
        gerekce = "boyut sınırını karşılayanlar arasında en iyi ayrışma"
        if boyutlar[k] < alt_sinir:
            gerekce = (f"{alt_sinir} oyunluk sınırı karşılayan aday yok, "
                       f"en küçük tip en fazla {boyutlar[k]} oyun içeriyor")
            if list(boyutlar.values()).count(boyutlar[k]) > 1:
                gerekce += ", eşitlikte daha az tip seçildi"
        secimler.append(f"{platform} için <b>{k}</b> tip ({gerekce})")
    secim = (
        f"{' ve '.join(secimler)} seçildi. "
        "<b>Yani:</b> Tipleri karşılaştırırken hem birbirlerinden ne kadar ayrıldıklarına "
        "hem de her tipte kaç oyun olduğuna bakın."
    )
    secim_okuma = (
        "Ayrışma puanı (siluet) −1 ile 1 arasındadır, yüksek değer daha net ayrışmayı gösterir. "
        "Tekrar örneklemedeki uyum (ARI) 0’dan 1’e yükseldikçe aynı gruplama daha sık çıkar."
    )
    alt_pay = _yuzde_iyelik(f"%{fmt_sayi(100 * _EN_AZ_PAY)}")
    secim_dikkat = (
        f"Alt sınır {_EN_AZ_OYUN} oyun ile mağazadaki oyunların {alt_pay} arasındaki büyük değerdir "
        "ve bu sınırın altında tip üreten seçenekler grafikte soluk gösterilir."
    )
    return [
        (harita, harita_okuma, harita_dikkat),
        (profil, profil_okuma, profil_dikkat),
        (secim, secim_okuma, secim_dikkat),
    ]


def _panel_adi(platform):
    return f"<b style='color:{PLATFORM_RENK[platform]}'>{platform}</b>"


def _harita_fig(mq, sv, platformlar):
    fig = make_subplots(rows=1, cols=2, subplot_titles=list(map(_panel_adi, PLATFORMLAR)),
                        horizontal_spacing=0.10)
    ust_ilgi = max(p["noktalar"]["aylik_ilgi"].max() for p in platformlar.values())
    boyut_olcegi = 14 / (np.log1p(ust_ilgi) or 1)
    for col, (platform, veri) in enumerate(zip(PLATFORMLAR, (mq, sv)), 1):
        p = platformlar[platform]
        noktalar = p["noktalar"]
        fiyat = _gecerli_sayi(veri["fiyat"])
        fiyat_metni = fiyat.map(lambda d: f"&#36;{fmt_sayi(d)}" if np.isfinite(d) else "Bilinmiyor")
        oyun_adi = veri["baslik"].fillna("Bilinmiyor").map(escape)
        tur_adi = veri["ana_tur"].fillna("Bilinmiyor").map(tr_tur).map(escape)
        boyut = 5 + boyut_olcegi * np.log1p(noktalar["aylik_ilgi"].to_numpy())
        lejant = "legend" if col == 1 else "legend2"
        for i, profil in p["profil"].iterrows():
            secim = noktalar["kume"].eq(i).to_numpy()
            nokta = noktalar.iloc[secim]
            fig.add_trace(go.Scatter(
                x=nokta["x"], y=nokta["y"], mode="markers",
                name=profil["ad"], legend=lejant,
                marker=dict(color=_KUME_RENKLERI[i], size=boyut[secim], opacity=0.68),
                text=oyun_adi.iloc[secim].tolist(),
                customdata=list(zip(fiyat_metni.iloc[secim], tur_adi.iloc[secim])),
                hovertemplate=(
                    f"<b>%{{text}}</b><br>{escape(profil['ad']).replace('$', '&#36;')}<br>"
                    f"{ETIKET['fiyat']} %{{customdata[0]}}<br>"
                    f"{ETIKET['ana_tur']} %{{customdata[1]}}<extra></extra>"
                ),
            ), row=1, col=col)
        yatay, dikey = p["eksen_paylari"]
        fig.update_xaxes(title_text=f"Yatay özet ({_yuzde(yatay)})", row=1, col=col)
        fig.update_yaxes(title_text=f"Dikey özet ({_yuzde(dikey)})", row=1, col=col)
        fig.update_layout(**{lejant: dict(x=0 if col == 1 else 0.55, y=-0.23, xanchor="left",
                                          yanchor="top", itemsizing="constant", font_size=11)})

    fig.update_layout(height=650, margin=dict(t=115, b=200))
    q_k, s_k = (platformlar[p]["k"] for p in PLATFORMLAR)
    return baslik(
        fig, f"K-Means oyunları Meta Quest’te {q_k}, Steam’de {s_k} tipe ayırıyor",
        "Eksen yüzdeleri, her mağazada oyunlar arasındaki farkların ne kadarının göründüğünü belirtir.",
    )


def _profil_fig(platformlar):
    fig = make_subplots(rows=2, cols=1, subplot_titles=list(map(_panel_adi, PLATFORMLAR)),
                        shared_xaxes=True, vertical_spacing=0.14)
    for row, platform in enumerate(PLATFORMLAR, 1):
        p = platformlar[platform]
        profil = p["profil"].sort_values("ilgi_orani", ascending=False, kind="stable")
        adlar = profil["ad"].tolist()
        for sutun, ad, renk in (("oyun_payi", "Oyun payı", NOTR), ("ilgi_payi", "İlgi payı", "#334155")):
            fig.add_trace(go.Bar(
                x=profil[sutun].mul(100), y=adlar, orientation="h",
                name=ad, legendgroup=sutun, showlegend=row == 1,
                marker=dict(color=renk, line=dict(
                    color=VURGU, width=[2.5 if i == p["one_cikan"] else 0 for i in profil.index],
                )),
                customdata=[_yuzde(pay) for pay in profil[sutun]],
                hovertemplate=f"%{{y}}<br>{ad} %{{customdata}}<extra></extra>",
            ), row=row, col=1)
        fig.update_yaxes(
            categoryorder="array", categoryarray=adlar, autorange="reversed",
            tickvals=adlar, automargin=True,
            ticktext=[f"★ {ad}" if i == p["one_cikan"] else ad for i, ad in zip(profil.index, adlar)],
            row=row, col=1,
        )

    fig.update_xaxes(tickprefix="%", rangemode="tozero")
    fig.update_layout(
        barmode="group", height=310 + 52 * sum(p["k"] for p in platformlar.values()),
        legend=dict(orientation="h", y=-0.08), margin=dict(t=115, b=80),
    )
    q_oran, s_oran = (platformlar[p]["profil"].loc[platformlar[p]["one_cikan"], "ilgi_orani"]
                       for p in PLATFORMLAR)
    return baslik(
        fig, f"En yüksek ilgi payı oyun payının Meta Quest’te {fmt_sayi(q_oran, 1)} katı, "
        f"Steam’de {fmt_sayi(s_oran, 1)} katı",
        "Yıldız ve yeşil çerçeve, her mağazada oyun payına göre en çok ilgi gören tipi işaretler.",
    )


def _siluet_fig(platformlar):
    fig = go.Figure()
    for platform, p in platformlar.items():
        adaylar = list(p["siluetler"])
        secilen = p["k"]
        renk = PLATFORM_RENK[platform]
        boyutlar = [p["en_kucuk_kumeler"][k] for k in adaylar]
        uygun = [boyut >= p["kume_alt_siniri"] for boyut in boyutlar]
        fig.add_trace(go.Scatter(
            x=adaylar, y=list(p["siluetler"].values()), mode="lines+markers",
            name=platform, line=dict(color=renk),
            marker=dict(
                color=renk, opacity=[1 if geciyor else 0.25 for geciyor in uygun],
                size=[17 if k == secilen else 9 for k in adaylar],
                symbol=["star" if k == secilen else "circle" for k in adaylar],
            ),
            customdata=[
                (fmt_sayi(boyut, 0), fmt_sayi(p["kume_alt_siniri"], 0), "Seçildi" if k == secilen else "")
                for k, boyut in zip(adaylar, boyutlar)
            ],
            hovertemplate=(
                "%{x} tip · Ayrışma puanı %{y:.2f}<br>En küçük tip %{customdata[0]} oyun"
                "<br>Alt sınır %{customdata[1]} oyun<br>%{customdata[2]}<extra>%{fullData.name}</extra>"
            ),
        ))
    fig.update_xaxes(title_text="Oyun tipi sayısı", tickmode="array", tickvals=list(_K_ADAYLARI))
    fig.update_yaxes(title_text="Ayrışma puanı (siluet)")
    fig.update_layout(legend=dict(orientation="h"))
    q_k, s_k = (platformlar[p]["k"] for p in PLATFORMLAR)
    return baslik(
        fig, f"Meta Quest için {q_k}, Steam için {s_k} oyun tipi seçildi",
        "Yıldız seçilen sayıyı, soluk noktalar en az oyun koşulunu karşılamayan seçenekleri gösterir.",
    )


def kume_figures(mq, sv, r):
    """Oyun haritasını, pay grafiğini ve tip sayısı seçimi eğrisini döndürür."""
    platformlar = r["platformlar"]
    return [
        model_etiketi(_harita_fig(mq, sv, platformlar), "K-Means kümeleme · harita eksenleri PCA (2 bileşen)"),
        model_etiketi(_profil_fig(platformlar), "K-Means kümeleme"),
        model_etiketi(_siluet_fig(platformlar), f"K-Means kümeleme · {min(_K_ADAYLARI)}–{max(_K_ADAYLARI)} küme denendi · ölçü: siluet puanı"),
    ]
