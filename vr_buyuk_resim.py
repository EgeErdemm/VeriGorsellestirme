"""Büyük resim bölümü: Katalog treemap ve başarı akışı Sankey modülü.

İşlevler:
- buyuk_compute(mq, sv) -> hesaplanan sonuç sözlüğü
- buyuk_figures(mq, sv, r) -> [treemap_fig, sankey_fig]
- buyuk_text(r) -> [(mesaj, okuma, dikkat), (mesaj, okuma, dikkat)]

Meta Quest ve Steam verileri satır düzeyinde birleştirilmez; her platform
kendi içinde hesaplanır ve ayrı iz olarak çizilir.
"""

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from vr_lib import FIYAT_KATMANLARI
from vr_style import NOTR, PLATFORM_RENK, VURGU, baslik, fmt_sayi, tr_tur

QUEST, STEAM = "Meta Quest", "Steam"
PLATFORMLAR = (QUEST, STEAM)
STEAM_NOTU = "Steam verisi tüm mağaza değil, en görünür dilimden rastgele seçilen 2.000 VR dışı oyundur."

TREEMAP_ILK_N = 12
SANKEY_ILK_TUR = 6
SANKEY_MIN_YOL = 30

SONUC_ONE_CIKTI = "Yılında öne çıktı"
SONUC_CIKMADI = "Öne çıkmadı"
DIGER_TUR = "Diğer"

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
    return "Meta Quest’te" if platform == QUEST else "Steam’de"


def _sayi(deger, basamak=1):
    """Türkçe binlik ve ondalık ayırıcılı sayı biçimi."""
    if deger is None or not np.isfinite(float(deger)):
        return "—"
    metin = f"{float(deger):,.{basamak}f}"
    if basamak > 0:
        metin = metin.rstrip("0").rstrip(".")
    return metin.translate(str.maketrans(",.", ".,"))


def _temiz_ad(ad):
    return " ".join(str(ad).split())


def _tur_tr(deger):
    if pd.isna(deger) or not str(deger).strip():
        return "Bilinmiyor"
    return tr_tur(str(deger).strip())


def _kalite_metni(platform, deger, ortalama=False):
    if deger is None or not np.isfinite(float(deger)):
        return "—"
    val = float(deger)
    ek = " (ağırlıklı ort.)" if ortalama else ""
    if platform == QUEST:
        return f"{_sayi(val, 2)} yıldız{ek}"
    return f"%{_sayi(val * 100.0, 1)} olumlu{ek}"


def _kalite_sirasi_0_100(seri):
    """Platform içi kalite sırasını 0–100 aralığına ölçekler (100 = en iyi)."""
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
    """Tek platform için treemap düğümlerini ve özet metriklerini hesaplar."""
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
        tur="Tüm türler",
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
            ad=f"{tur_tr} ({fmt_sayi(tur_n, 0)} oyun)",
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
            kalan_ad = f"Diğer {fmt_sayi(kalan_n, 0)} oyun"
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
    """Tek platform için fiyat katmanı -> ana tür -> öne çıkma akışını hesaplar."""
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

    # Düğüm istatistikleri
    dugum_bilgi = []
    for f in fiyat_dugumleri:
        alt = tablo.loc[tablo["fiyat_str"] == f]
        n = int(len(alt))
        ust = int(alt["ust25"].sum())
        oran = (100.0 * ust / n) if n else 0.0
        dugum_bilgi.append(dict(
            ad=f, sutun="Fiyat katmanı", n=n,
            pay=(100.0 * n / toplam_oyun) if toplam_oyun else 0.0,
            oran=oran,
            ek_metin=f"Öne çıkma oranı: %{_sayi(oran, 1)}",
            renk=PLATFORM_RENK[platform],
        ))
    for t in tur_dugumleri:
        alt = tablo.loc[tablo["tur_grubu"] == t]
        n = int(len(alt))
        ust = int(alt["ust25"].sum())
        oran = (100.0 * ust / n) if n else 0.0
        dugum_bilgi.append(dict(
            ad=t, sutun="Ana tür", n=n,
            pay=(100.0 * n / toplam_oyun) if toplam_oyun else 0.0,
            oran=oran,
            ek_metin=f"Öne çıkma oranı: %{_sayi(oran, 1)}",
            renk="#475569",
        ))
    for s_ad, s_deger, s_renk, s_not in (
        (SONUC_ONE_CIKTI, True, VURGU, "Çıkış yılında aylık ilgide ilk %25 içinde"),
        (SONUC_CIKMADI, False, NOTR, "Çıkış yılında aylık ilgide ilk %25 dışında"),
    ):
        n = int((tablo["ust25"] == s_deger).sum())
        dugum_bilgi.append(dict(
            ad=s_ad, sutun="Çıkış yılı sonucu", n=n,
            pay=(100.0 * n / toplam_oyun) if toplam_oyun else 0.0,
            oran=100.0 if s_deger else 0.0,
            ek_metin=s_not,
            renk=s_renk,
        ))

    # Fiyat katmanı + tür yolları (en az SANKEY_MIN_YOL oyunlu en iyi yol için)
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

    # Bağlantılar: her bağlantı son düğümüne göre renklendirilir (öne çıktı = yeşil, çıkmadı = gri)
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

    # Düğüm sütun x konumları (0.01 -> 0.50 -> 0.99) ve dengeli y konumları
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
    """Katalog treemap ve başarı akışı Sankey için tüm sayıları iki platformda ayrı hesaplar."""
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
                f"İki katalogda da toplam ilginin en büyük payı {mq_tur['tur']} türünde toplanıyor: "
                f"Meta Quest’te <b>%{_sayi(mq_tur['pay'], 1)}</b>, "
                f"Steam’de <b>%{_sayi(sv_tur['pay'], 1)}</b>."
            )
            if mq_tur["pay"] >= sv_tur["pay"] + 15:
                yani = (
                    "VR mağazasında ilgi tek bir baskın türde çok daha keskin yoğunlaşırken, "
                    "genel PC pazarında türler arasında daha dengeli dağılıyor; kutulara tıklayıp "
                    "tür içindeki kaliteli oyunları karşılaştırabilirsiniz."
                )
            else:
                yani = (
                    "Hem VR mağazasında hem genel PC pazarında ilgi baskın türde ve onun en popüler "
                    "birkaç oyununda yoğunlaşıyor; tür içindeki kaliteli oyunları karşılaştırmak için kutulara yakından bakın."
                )
        else:
            bulgu = (
                f"Katalogdaki toplam ilginin en büyük payı Meta Quest’te {mq_tur['tur']} "
                f"(<b>%{_sayi(mq_tur['pay'], 1)}</b>), Steam’de {sv_tur['tur']} "
                f"(<b>%{_sayi(sv_tur['pay'], 1)}</b>) türünde toplanıyor."
            )
            yani = (
                "VR mağazası ile genel PC pazarının ilgi odağı farklı türlerde yoğunlaşıyor; "
                "her iki tarafta da tür içindeki kaliteli oyunları görmek için kutulara yakından bakın."
            )
        mesaj = f"{bulgu} <b>Yani:</b> {yani}"
    else:
        mesaj = (
            "Katalog haritası için popülerlik verisi bulunamadı. "
            "<b>Yani:</b> Türlere göre ilgi dağılımını bu veriyle karşılaştıramıyoruz."
        )

    okuma = (
        "Kutu alanı puan veren kişi sayısını, renk oyunun kendi mağazasındaki 0–100 kalite sırasını gösterir. "
        "Bir türe veya oyuna tıklayarak yakınlaştırabilir, üst şeritten geri dönebilirsiniz."
    )

    dislananlar = [
        f"{_yer(p)} {fmt_sayi(tm[p]['dislanan_pop'], 0)} oyun"
        for p in PLATFORMLAR
        if tm[p]["dislanan_pop"] > 0
    ]
    if dislananlar:
        dis_metin = f"Popülerliği olmayan oyunlar ({' ve '.join(dislananlar)}) dışarıda bırakıldı; "
    else:
        dis_metin = ""
    dikkat = (
        f"{dis_metin}{'r' if dis_metin else 'R'}enk sırası her platformun kendi içindedir; {STEAM_NOTU}"
    )
    return mesaj, okuma, dikkat


def _sankey_platform_baslik(platform, en_iyi):
    if not en_iyi:
        return f"{_yer(platform)} en az {SANKEY_MIN_YOL} oyunlu fiyat-tür yolu bulunamadı"
    return (
        f"{_yer(platform)} öne çıkma oranı en yüksek yol "
        f"{en_iyi['fiyat']} · {en_iyi['tur']} (%{_sayi(en_iyi['oran'], 1)})"
    )


def _yol_adi(sk):
    """İki platformun en iyi yollarını kısa, okunur bir ifadeye çevirir."""
    yollar = []
    for p in PLATFORMLAR:
        y = sk[p]["en_iyi_yol"]
        if y:
            fiyat_ifade = "ücretsiz" if y["fiyat"] == "Ücretsiz" else f"{y['fiyat']} fiyatlı"
            ad = f"{fiyat_ifade} {y['tur'].replace('I', 'ı').replace('İ', 'i').lower()}"
            if ad not in yollar:
                yollar.append(ad)
    return " ve ".join(yollar)


def _sankey_text(r):
    sk = r["sankey"]
    parcalar = []
    for p in PLATFORMLAR:
        en_iyi = sk[p]["en_iyi_yol"]
        if en_iyi:
            parcalar.append(
                f"{_yer(p)} {en_iyi['fiyat']} · {en_iyi['tur']} "
                f"(<b>%{_sayi(en_iyi['oran'], 1)}</b>, "
                f"{fmt_sayi(en_iyi['one_cikan'], 0)}/{fmt_sayi(en_iyi['oyun'], 0)} oyun)"
            )
    if parcalar:
        genel = []
        for p in PLATFORMLAR:
            yollar = sk[p]["yollar"]
            toplam = sum(y["oyun"] for y in yollar)
            cikan = sum(y["one_cikan"] for y in yollar)
            if toplam:
                genel.append(f"{_yer(p)} <b>%{_sayi(100.0 * cikan / toplam, 0)}</b>")
        mesaj = (
            f"Tüm oyunlarda kendi yılında öne çıkma oranı {' ve '.join(genel)}; "
            f"en az {SANKEY_MIN_YOL} oyunlu yollar içinde en yükseği {' ve '.join(parcalar)}. "
            f"<b>Yani:</b> Çıkış yılında öne çıkan oyunlar en sık {_yol_adi(sk)} yollarında; bunun nedeni "
            "fiyatın kendisi değil, bu yollarda büyük yapımların toplanması olabilir."
        )
    else:
        mesaj = (
            f"En az {SANKEY_MIN_YOL} oyunlu fiyat ve tür yolu bulunamadı. "
            "<b>Yani:</b> Öne çıkma oranlarını bu eşikte karşılaştıramıyoruz."
        )

    okuma = (
        "Soldan sağa fiyat katmanı, ana tür ve çıkış yılında öne çıkma sonucu izlenir; "
        "şerit kalınlığı oyun sayısını gösterir. Yeşil şeritler öne çıkan, gri şeritler öne çıkmayan oyunlardır."
    )

    eksik_parcalar = [
        f"{_yer(p)} {fmt_sayi(sk[p]['dislanan'], 0)}"
        for p in PLATFORMLAR
        if sk[p]["dislanan"] > 0
    ]
    eksik_not = (
        f"Eksik bilgili oyunlar ({', '.join(eksik_parcalar)} oyun) akış dışı bırakıldı; "
        if eksik_parcalar else ""
    )
    dikkat = (
        f"{eksik_not}yüksek fiyat başarı nedeni değil büyük yapım işareti olabilir; {STEAM_NOTU}"
    )
    return mesaj, okuma, dikkat


def buyuk_text(r):
    """Treemap ve Sankey için [(mesaj, okuma, dikkat), (mesaj, okuma, dikkat)] döndürür."""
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
                f"Platform: {platform}<br>"
                "Tür: %{customdata[3]}<br>"
                "Popülerlik: %{customdata[1]} kişi<br>"
                "Kalite: %{customdata[2]} · Sıra: %{customdata[4]}/100"
                "<extra></extra>"
            ),
        ))

    mq_tur = tm[QUEST]["en_buyuk_tur"]
    sv_tur = tm[STEAM]["en_buyuk_tur"]
    if mq_tur and sv_tur:
        if mq_tur["tur"] == sv_tur["tur"]:
            sonuc_baslik = (
                f"İki katalogda da en büyük ilgi payı {mq_tur['tur']} türünde "
                f"(Quest %{_sayi(mq_tur['pay'], 1)}, Steam %{_sayi(sv_tur['pay'], 1)})"
            )
        else:
            sonuc_baslik = (
                f"İlgi en çok Meta Quest’te {mq_tur['tur']} (%{_sayi(mq_tur['pay'], 1)}), "
                f"Steam’de {sv_tur['tur']} (%{_sayi(sv_tur['pay'], 1)}) türünde toplanıyor"
            )
    else:
        sonuc_baslik = "Meta Quest ve Steam kataloglarının tür ve oyun haritası"

    baslik(
        fig,
        sonuc_baslik,
        f"Alan = puan veren kişi sayısı · Renk = platform içi kalite sırası (0–100) · Her türde ilk {TREEMAP_ILK_N} oyun + Diğer",
    )

    annotations = []
    for platform, x_ort in ((QUEST, 0.245), (STEAM, 0.755)):
        en_oyun = tm[platform]["en_buyuk_oyun"]
        alt_not = (
            f" · En popüler: {escape(en_oyun['ad'])} ({fmt_sayi(en_oyun['populerlik'])})"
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
                title=dict(text="Kalite sırası", side="right", font=dict(size=12)),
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
            text="<b>Fiyat katmanı</b>", font=dict(size=12.5, color="#334155"),
        ),
        dict(
            x=0.5, y=1.05, xref="paper", yref="paper",
            xanchor="center", yanchor="bottom", showarrow=False,
            text=f"<b>Ana tür (ilk {SANKEY_ILK_TUR} + {DIGER_TUR})</b>",
            font=dict(size=12.5, color="#334155"),
        ),
        dict(
            x=1.0, y=1.05, xref="paper", yref="paper",
            xanchor="right", yanchor="bottom", showarrow=False,
            text="<b>Çıkış yılı sonucu</b>", font=dict(size=12.5, color="#334155"),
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
                f"En yüksek öne çıkma oranı (≥{SANKEY_MIN_YOL} oyun · {platform}): "
                f"<b>{escape(en_iyi['fiyat'])} → {escape(en_iyi['tur'])}</b> · "
                f"<b>%{_sayi(en_iyi['oran'], 1)}</b> "
                f"({fmt_sayi(en_iyi['one_cikan'], 0)} / {fmt_sayi(en_iyi['oyun'], 0)} oyun)"
            ),
        ))
    return ortak


def _sankey_figure(r):
    sk = r["sankey"]
    fig = go.Figure()
    alt_baslik = (
        f"Fiyat katmanı → ana tür (ilk {SANKEY_ILK_TUR} + {DIGER_TUR}) → çıkış yılında "
        "aylık ilgide ilk %25’e girme akışı · Kalınlık = oyun sayısı"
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
                f"%{_sayi(d['pay'], 1)}",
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
                f"%{_sayi(b['oran'], 1)}",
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
                    "Aşama: %{customdata[2]}<br>"
                    "Oyun sayısı: %{customdata[3]} (%{customdata[4]})<br>"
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
                    "Sonuç: %{customdata[3]}<br>"
                    "Oyun sayısı: %{customdata[4]} / %{customdata[5]} (%{customdata[6]})"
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
    """[treemap_fig, sankey_fig] listesini döndürür."""
    return [_treemap_figure(r), _sankey_figure(r)]
