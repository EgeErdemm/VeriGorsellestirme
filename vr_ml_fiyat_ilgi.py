"""ML-2: Ücretli oyunlarda dört etkenle beklenen aylık ilgi (çok değişkenli gözetimli regresyon).

Etkenler: liste fiyatı, yayıncı büyüklüğü, çıkış yılı ve oyunun bütün türleri.

İşlevler:
- fiyat_ilgi_compute(mq, sv) -> çapraz doğrulama, etki eğrileri, tahmin ızgarası,
  pazar bölünmesi (toplam vs oyun başına ilgi), tür×fiyat toplam ilgisi, yapım ölçeği ve mağaza kazancı
- fiyat_ilgi_figures(mq, sv, r) -> [etki_fig, ucuz_pahali_fig, bolunme_fig, tur_fiyat_fig, olcek_fig, kazanc_fig, kiyas_fig]
- fiyat_ilgi_text(r) -> yedi grafik için (mesaj, okuma, dikkat) üçlüleri
- fiyat_ilgi_hesaplayici_html(r) -> dört seçimle beklenen ilgiyi gösteren tahmin aracı (HTML)

Meta Quest ve Steam ayrı ayrı modellenir. Satış adedi bulunmadığından hedef, satışın dolaylı
göstergesi olan aylık ilgidir (aylık puan/yorum sayısı, log1p ölçeğinde).
Sınama yayıncıya göre bölünür: bir yayıncının oyunları aynı anda hem eğitimde hem sınamada olmaz.
"""

from html import escape
from itertools import product
import json
from uuid import uuid4

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_predict, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from vr_style import NOTR, PLATFORM_RENK, VURGU, baslik, fmt_sayi, model_etiketi, tr_tur

QUEST, STEAM = "Meta Quest", "Steam"
PLATFORMLAR = (QUEST, STEAM)
ETKENLER = {"fiyat": "Fiyat", "yayinci": "Yayıncı büyüklüğü", "yil": "Çıkış yılı", "tur": "Tür"}
FIYATLAR = (5, 10, 15, 20, 25, 30)
FIYAT_KATMAN_UCRETLI = ("<$10", "$10–20", "$20+")
FIYAT_KATMAN_TUMU = ("Ücretsiz", "<$10", "$10–20", "$20+")
YAYINCI_GRUPLARI = ("1", "2–3", "4–9", "10+")
_KATMAN_RENK = {"<$10": "#94A3B8", "$10–20": "#3B82F6", "$20+": "#1E3A8A"}
_KATMAN_RENK_STEAM = {"<$10": "#CBD5E1", "$10–20": "#FB923C", "$20+": "#9A3412"}
_ILK_YIL = {QUEST: 2019, STEAM: 2014}  # Steam'de 2014 öncesi az oyun var; tek grupta toplanır
_MIN_TUR_OYUN = 30
# Mağaza kazancı varsayımları: 1 puan/yorum = 100 satış, mağaza satıştan %30 alır
SATIS_CARPANI = 100
MAGAZA_PAYI = 0.30
KAZANC_GRUPLARI = ("$5 ve altı", "$10", "$15", "$20", "$25", "$30", "$35+")
# İkinci senaryo: pahalı oyunda alıcıların daha büyük kısmı yorum yazar, yani yorum başına satış
# fiyatla azalır. Bu sayılar ölçüm değil, varsayımdır.
KADEMELI_CARPAN = dict(zip(KAZANC_GRUPLARI, (150, 120, 110, 100, 90, 80, 70)))
KAZANC_SENARYOLARI = (("kazanc", "Her fiyatta 100 satış"), ("kazanc_kademeli", "Pahalı oyunda yorum oranı daha yüksek"))
_TUM_TURLER = "Tüm türler"
_TOHUM = 42
_SECILEN = "Gradyan artırma (seçilen)"
_TEKRAR = 3  # sınama bölmeleri üç farklı karıştırmayla tekrarlanır


def _agac(quantile=None):
    ek = dict(loss="quantile", quantile=quantile) if quantile is not None else {}
    return HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=20,
        l2_regularization=1.5, random_state=_TOHUM, **ek,
    )


def _hazirla(veri, platform):
    """Ücretli oyunları ve dört etkenin sayısal bloklarını döndürür."""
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
    # Yayıncısı bilinmeyen her oyun kendi başına bir grup sayılır
    yayinci = d["yayinci"].astype("string").fillna(pd.Series(d.index, index=d.index).map("bilinmiyor-{}".format))
    y = np.log1p(d["aylik_populerlik"].astype(float)).to_numpy()
    return bloklar, bilgi, list(tur.columns), yayinci.to_numpy(dtype=str), y


def _magaza_kazanci(veri, carpanlar):
    """Varsayımsal mağaza geliri: aylık ilgi × fiyat grubunun çarpanı × liste fiyatı × MAGAZA_PAYI.

    Her ücretli oyun tek bir fiyat grubunda sayılır. Çok türlü oyunun satışı ve kazancı
    türleri arasında eşit bölünür; böylece türlerin toplamı mağaza toplamını aşmaz.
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
    """Fiyat-ilgi paradoksu: oyun sayısına bağlı ilgi bölünmesi, tür×fiyat toplam ilgisi ve yapım ölçeği."""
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

    # Oyun sayısından bağımsız tür × fiyat toplam aylık ilgisi.
    # Çok türlü oyunlar çift sayılmasın diye oyunun aylık ilgisi türleri arasında eşit bölünür.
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

    # Fiyatın yapım ölçeği ve görünürlükle ilişkisi (% oranları, 0–100 ölçeğinde)
    if platform == QUEST:
        gostergeler = [
            ("Büyük yapım (≥2 GB)", lambda d: float(d["Installed_Size_GB"].dropna().ge(2.0).mean() * 100)),
            ("Uygulama içi satın alma", lambda d: float(d["Has_IAP"].astype("boolean").fillna(False).mean() * 100)),
            ("Horizon+ vitrini", lambda d: float(d["In_Horizon_Plus"].astype("boolean").fillna(False).mean() * 100)),
            ("İndirim geçmişi", lambda d: float(d["Has_Sale_History"].astype("boolean").fillna(False).mean() * 100)),
            ("<10 puanlı küçük oyun", lambda d: float(d["populerlik"].lt(10).mean() * 100)),
        ]
    else:
        gostergeler = [
            ("DLC (ek paket) var", lambda d: float(d["dlc_count"].astype("Float64").gt(0).fillna(False).mean() * 100)),
            ("2+ tanıtım videosu", lambda d: float(d["movie_count"].astype("Float64").ge(2).fillna(False).mean() * 100)),
            ("Resmî web sitesi", lambda d: float(d["has_website"].astype("boolean").fillna(False).mean() * 100)),
            ("5+ dil desteği", lambda d: float(d["language_count"].astype("Float64").ge(5).fillna(False).mean() * 100)),
            ("Büyük yayıncı (4+ oyun)", lambda d: float(d["yayinci_portfoy"].astype("Float64").ge(4).fillna(False).mean() * 100)),
        ]

    olcek = []
    for etiket, fn in gostergeler:
        degerler = {}
        for k in FIYAT_KATMAN_UCRETLI:
            alt = ucretli.loc[ucretli["fiyat_katmani"].astype(str).eq(k)]
            degerler[k] = round(fn(alt), 1) if len(alt) else 0.0
        olcek.append(dict(etiket=etiket, degerler=degerler))

    return pazar, tur_fiyat, olcek


def _platform_hesapla(veri, platform):
    bloklar, bilgi, turler, yayinci, y = _hazirla(veri, platform)
    X = np.hstack(list(bloklar.values()))  # sütunlar: fiyat, yayıncı, yıl, türler...
    bolmeler = [
        b for t in range(_TEKRAR)
        for b in GroupKFold(n_splits=5, shuffle=True, random_state=_TOHUM + t).split(X, y, yayinci)
    ]

    # Dört yöntem aynı bölmelerde sınanır; "mae" log1p ölçeğindedir
    kiyas = {}
    for ad, model in (
        ("Ortalama tahmini", DummyRegressor()),
        ("Doğrusal model (Ridge)", make_pipeline(StandardScaler(), Ridge())),
        ("Rastgele orman (Random Forest)", RandomForestRegressor(
            n_estimators=100, min_samples_leaf=5, random_state=_TOHUM, n_jobs=-1,
        )),
        (_SECILEN, _agac()),
    ):
        s = cross_validate(model, X, y, cv=bolmeler, scoring=("r2", "neg_mean_absolute_error"))
        kiyas[ad] = dict(
            r2=float(s["test_r2"].mean()), sapma=float(s["test_r2"].std()),
            mae=float(-s["test_neg_mean_absolute_error"].mean()),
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

    # Etki: tek etken değişir, diğer üçü gerçek oyunlardaki değerlerinde kalır
    def degistir(sutun, deger):
        Z = X.copy()
        Z[:, sutun] = deger
        return tipik(Z)

    rng = np.random.default_rng(_TOHUM)
    etki = {
        "fiyat": [(f"${f}", degistir(0, np.log1p(f)), int(bilgi["fiyat"].between(f - 2.5, f + 2.5).sum())) for f in FIYATLAR],
        "yayinci": [(f"{g} oyun", degistir(1, log_portfoy[g]), int(bilgi["grup"].eq(g).sum())) for g in YAYINCI_GRUPLARI],
        "yil": [
            (f"{yil} ve öncesi" if platform == STEAM and yil == yillar[0] else str(yil),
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

    # Tahmin aracı ızgarası: tür × yayıncı × yıl × fiyat. Seçilen türü taşıyan gerçek
    # oyunların tür bileşimleri üzerinden ortalama alınır.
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

    # Gerçek oyunlar: her fiyat bandındaki (±$2,5) toplam ve oyun başına aylık ilgi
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
    """İki mağaza için dört etkenli modelleri ayrı ayrı kurar."""
    with threadpool_limits(1):
        return {p: _platform_hesapla(veri, p) for p, veri in ((QUEST, mq), (STEAM, sv))}


def _tam(v):
    """Binlik ayraçlı tam sayı (14.108); toplamları kısaltmadan yazmak için."""
    return f"{v:,.0f}".replace(",", ".")


def _yuzde(v):
    return f"%{fmt_sayi(v * 100, 0)}"


def _etki_figuru(r):
    """Grafik 1: Seçilen etken değişince tipik ilgi; diğer üç etken sabit."""
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.2,
        subplot_titles=("<b>Meta Quest</b> · puan / ay", "<b>Steam</b> · yorum / ay"),
    )
    for etken in ETKENLER:
        for col, p in enumerate(PLATFORMLAR, 1):
            satirlar = r[p]["etki"][etken]
            tipik = [fmt_sayi(s[1], 1) for s in satirlar]
            if etken == "fiyat":
                # Fiyat görünümünde bantlardaki bütün oyunların toplam ilgisi de yazılır
                toplam = [_tam(r[p]["bant"][f]["toplam"]) for f in FIYATLAR]
                yazi = [f"<b>{t}</b> / oyun  ·  Σ {top}" for t, top in zip(tipik, toplam)]
                ek = "Banttaki bütün oyunların toplamı: %{customdata[1]} / ay<br>"
            else:
                toplam, yazi, ek = [""] * len(satirlar), tipik, ""
            fig.add_trace(go.Bar(
                y=[s[0] for s in satirlar], x=[s[1] for s in satirlar], orientation="h",
                visible=etken == "fiyat", marker_color=PLATFORM_RENK[p], showlegend=False,
                text=yazi, textposition="outside",
                textfont=dict(size=13), cliponaxis=False,
                customdata=[[fmt_sayi(s[2], 0), top, t] for s, top, t in zip(satirlar, toplam, tipik)],
                hovertemplate=f"<b>%{{y}}</b> · {p}<br>Beklenen tipik ilgi: %{{customdata[2]}} / ay<br>"
                              f"{ek}Verideki oyun: %{{customdata[0]}}<extra></extra>",
            ), row=1, col=col)
    def alt_baslik(etken):
        temel = "Çubuk: diğer üç etken aynı kalırken modelin tipik bir oyundan beklediği aylık ilgi"
        if etken == "fiyat":
            return temel + " · Σ: o fiyattaki (±$2,5) bütün gerçek oyunların toplam aylık ilgisi"
        return temel

    def ana_baslik(etken):
        return f"{ETKENLER[etken]} değişince beklenen ilgi nasıl değişiyor?"

    def eksenler(etken):
        # Her görünümün kendi satır sırası ve ölçeği var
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
    """Grafik 2: $5 ve $30 bantları; toplam ilgi ile başarılı ucuz oyun–tipik pahalı oyun kıyası."""
    # İki "$" aynı metinde LaTeX sanılmasın diye HTML karakteriyle yazılır
    ucuz_ad, pahali_ad = f"&#36;{FIYATLAR[0]}", f"&#36;{FIYATLAR[-1]}"
    fig = make_subplots(
        rows=2, cols=2, horizontal_spacing=0.2, vertical_spacing=0.2,
        subplot_titles=(
            f"<b>Meta Quest</b> · banttaki bütün oyunların toplamı (puan / ay)",
            f"<b>Steam</b> · banttaki bütün oyunların toplamı (yorum / ay)",
            f"<b>Meta Quest</b> · tek bir oyun (puan / ay)",
            f"<b>Steam</b> · tek bir oyun (yorum / ay)",
        ),
    )
    for col, p in enumerate(PLATFORMLAR, 1):
        ucuz, pahali, oran = _ucuz_pahali_ozet(r, p)
        acik, orta, koyu = _UCUZ_PAHALI_RENK[p]
        # Üst: toplam ilgi
        etiketler = [f"{ucuz_ad} oyunlar ({fmt_sayi(ucuz['n'], 0)} oyun)", f"{pahali_ad} oyunlar ({fmt_sayi(pahali['n'], 0)} oyun)"]
        degerler = [ucuz["toplam"], pahali["toplam"]]
        fig.add_trace(go.Bar(
            y=etiketler, x=degerler, orientation="h", marker_color=[orta, koyu], showlegend=False,
            text=[f"<b>{_tam(v)}</b>" for v in degerler], textposition="outside",
            textfont=dict(size=14), cliponaxis=False,
            hovertemplate=f"{p} · %{{y}}<br>Toplam aylık ilgi: %{{text}}<extra></extra>",
        ), row=1, col=col)
        fig.update_xaxes(range=[0, max(degerler) * 1.35], row=1, col=col)
        kat = oran if oran >= 1 else 1 / oran
        kim = ucuz_ad if oran >= 1 else pahali_ad
        fig.add_annotation(
            xref=f"x{col if col > 1 else ''} domain", yref=f"y{col if col > 1 else ''} domain",
            x=1, y=-0.18, xanchor="right", yanchor="top", showarrow=False, align="right",
            text=f"<b>{kim} oyunlar toplamda {fmt_sayi(kat, 1)} kat fazla ilgi alıyor</b>",
            font=dict(size=13, color=PLATFORM_RENK[p]),
        )
        # Alt: tek oyun
        etiketler = [
            f"Tipik {ucuz_ad} oyun (ortanca)",
            f"Başarılı {ucuz_ad} oyun (ilk %10)",
            f"Tipik {pahali_ad} oyun (ortanca)",
        ]
        degerler = [ucuz["medyan"], ucuz["p90"], pahali["medyan"]]
        fig.add_trace(go.Bar(
            y=etiketler, x=degerler, orientation="h", marker_color=[acik, orta, koyu], showlegend=False,
            text=[f"<b>{fmt_sayi(v, 1)}</b>" for v in degerler], textposition="outside",
            textfont=dict(size=14), cliponaxis=False,
            hovertemplate=f"{p} · %{{y}}<br>Aylık ilgi: %{{x:.1f}}<extra></extra>",
        ), row=2, col=col)
        fig.update_xaxes(range=[0, max(degerler) * 1.35], row=2, col=col)
        eks = col + 2
        fig.add_annotation(
            xref=f"x{eks} domain", yref=f"y{eks} domain",
            x=1, y=-0.18, xanchor="right", yanchor="top", showarrow=False, align="right",
            text=(
                f"<b>{fmt_sayi(ucuz['gecen'], 0)} / {fmt_sayi(ucuz['n'], 0)} {ucuz_ad} oyun "
                f"(%{fmt_sayi(100 * ucuz['gecen'] / ucuz['n'], 0)})</b> tipik bir {pahali_ad} oyunu geçiyor"
            ),
            font=dict(size=13, color=PLATFORM_RENK[p]),
        )
    q_oran, s_oran = (_ucuz_pahali_ozet(r, p)[2] for p in PLATFORMLAR)
    if (q_oran >= 1) == (s_oran >= 1):
        ana = f"{ucuz_ad} oyunlar toplamda iki mağazada da {pahali_ad} oyunlardan {'fazla' if q_oran >= 1 else 'az'} ilgi alıyor"
    else:
        fazla, az = (STEAM, "Meta Quest’te") if s_oran >= 1 else (QUEST, "Steam’de")
        ana = f"{ucuz_ad} oyunlar toplamda {fazla}’de {pahali_ad} oyunlardan fazla, {az} az ilgi alıyor"
    alt = f"Ücretli oyunlar · {ucuz_ad} ve {pahali_ad} bantları ±&#36;2,5 · gerçek veri, model tahmini değil"
    fig.update_layout(title_text=(
        f"<b>{ana}</b><br><span style='font-size:13px;color:#475569'>{alt}</span>"
    ))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, automargin=True)
    fig.update_layout(height=660, bargap=0.3, margin=dict(l=40, r=40, t=120, b=80))
    return fig


def _pazar_bolunme_figuru(r):
    """Grafik 3: Oyun sayısı payı vs toplam aylık ilgi payı (ilgi bölünmesi ve ücretsiz baskısı)."""
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.14,
        subplot_titles=("<b>Meta Quest</b> · puan / ay", "<b>Steam</b> · yorum / ay"),
    )
    modlar = (("ucretli", "Yalnız ücretli oyunlar"), ("tumu", "Ücretsiz oyunlar dahil"))
    for mod, _ in modlar:
        gorunur = mod == "ucretli"
        for col, p in enumerate(PLATFORMLAR, 1):
            satirlar = r[p]["pazar"][mod]
            x = [s["katman"] for s in satirlar]
            birim = "puan/ay" if p == QUEST else "yorum/ay"
            fig.add_trace(go.Bar(
                x=x, y=[s["oyun_payi"] for s in satirlar],
                name="Oyun sayısı payı (%)", legendgroup="oyun", showlegend=(col == 1 and gorunur),
                visible=gorunur, marker_color=NOTR,
                text=[f"%{fmt_sayi(s['oyun_payi'], 0)}" for s in satirlar], textposition="outside",
                textfont=dict(size=12), cliponaxis=False,
                customdata=[[fmt_sayi(s["oyun"], 0), fmt_sayi(s["medyan_ilgi"], 1)] for s in satirlar],
                hovertemplate=(
                    f"<b>%{{x}}</b> · {p}<br>Oyun sayısı: %{{customdata[0]}} (%{{y:.1f}})<br>"
                    f"Oyun başı ortanca ilgi: %{{customdata[1]}} {birim}<extra></extra>"
                ),
            ), row=1, col=col)
            fig.add_trace(go.Bar(
                x=x, y=[s["ilgi_payi"] for s in satirlar],
                name="Toplam aylık ilgi payı (%)", legendgroup="ilgi", showlegend=(col == 1 and gorunur),
                visible=gorunur, marker_color=PLATFORM_RENK[p],
                text=[f"<b>%{fmt_sayi(s['ilgi_payi'], 0)}</b>" for s in satirlar], textposition="outside",
                textfont=dict(size=12), cliponaxis=False,
                customdata=[[fmt_sayi(s["toplam_ilgi"], 0), fmt_sayi(s["medyan_ilgi"], 1)] for s in satirlar],
                hovertemplate=(
                    f"<b>%{{x}}</b> · {p}<br>Toplam aylık ilgi: %{{customdata[0]}} {birim} (%{{y:.1f}})<br>"
                    f"Oyun başı ortanca ilgi: %{{customdata[1]}} {birim}<extra></extra>"
                ),
            ), row=1, col=col)

    def _y_ust(mod):
        return max(
            max(s["oyun_payi"], s["ilgi_payi"])
            for p in PLATFORMLAR for s in r[p]["pazar"][mod]
        ) * 1.18

    ana_baslik = {
        "ucretli": "Ucuz oyunlar çok kalabalık: toplam ilgi daha fazla oyuna dağılıyor",
        "tumu": "Ücretsiz oyunlar dahil edilince Meta Quest’te toplam ilginin %80’i ücretsizde toplanıyor",
    }
    alt_baslik = "Gri çubuk: fiyattaki oyunların payı · Renkli çubuk: toplam aylık ilginin payı"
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
    """Grafik 4: Oyun sayısından bağımsız tür × fiyat toplam aylık ilgisi vs oyun başına ortanca ilgi."""
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.22,
        subplot_titles=("<b>Meta Quest</b> · puan / ay", "<b>Steam</b> · yorum / ay"),
    )
    renkler = {QUEST: "Blues", STEAM: "Oranges"}
    modlar = (
        ("toplam", "Toplam aylık ilgi (pazar büyüklüğü)"),
        ("medyan", "Oyun başına tipik ilgi (ortanca)"),
    )
    for mod, _ in modlar:
        gorunur = mod == "toplam"
        for col, p in enumerate(PLATFORMLAR, 1):
            tf = r[p]["tur_fiyat"]
            z = tf[mod]
            birim = "puan/ay" if p == QUEST else "yorum/ay"
            if mod == "toplam":
                metin = [
                    [f"<b>{fmt_sayi(v, 0)}</b><br>({fmt_sayi(o, 0)} oyun)" for v, o in zip(sat_z, sat_o)]
                    for sat_z, sat_o in zip(z, tf["oyun"])
                ]
                hover = (
                    f"<b>%{{y}} · %{{x}}</b> ({p})<br>"
                    f"Toplam aylık ilgi: %{{z:,.0f}} {birim} (%{{customdata[0]:.1f}})<br>"
                    f"Oyun sayısı: %{{customdata[1]}}<br>"
                    f"Oyun başı ortanca: %{{customdata[2]}} {birim}<extra></extra>"
                )
            else:
                metin = [
                    [f"<b>{fmt_sayi(v, 1)}</b><br>({fmt_sayi(o, 0)} oyun)" for v, o in zip(sat_z, sat_o)]
                    for sat_z, sat_o in zip(z, tf["oyun"])
                ]
                hover = (
                    f"<b>%{{y}} · %{{x}}</b> ({p})<br>"
                    f"Oyun başı ortanca: %{{z:.1f}} {birim}<br>"
                    f"Oyun sayısı: %{{customdata[1]}}<br>"
                    f"Toplam aylık ilgi: %{{customdata[3]}} {birim}<extra></extra>"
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
        "toplam": "Toplam aylık ilgi: Steam’de <$10, Quest’te $10–20 önde",
        "medyan": "Oyun başına ortancaya geçince tablo tersine dönüyor: en yüksek değerler $20+ bandında",
    }
    alt_baslik = "En çok toplam ilgi çeken 8 tür · çok türlü oyunların ilgisi türleri arasında eşit bölüştürüldü"
    baslik(fig, ana_baslik["toplam"], alt_baslik)
    fig.update_annotations(yshift=26)  # mağaza adı fiyat etiketlerinin üstünde dursun
    fig.update_xaxes(showgrid=False, side="top")
    fig.update_yaxes(autorange="reversed", showgrid=False, automargin=True)
    fig.update_layout(
        height=560, margin=dict(l=115, r=30, t=185, b=25),
        title=dict(y=0.98, yanchor="top"),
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
    """Grafik 5: Fiyat arttıkça yapım ölçeği, pazarlama ve mağaza görünürlüğü nasıl değişiyor?"""
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.26,
        subplot_titles=("<b>Meta Quest</b> · fiyat katmanına göre (%)", "<b>Steam</b> · fiyat katmanına göre (%)"),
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
                text=[f"%{fmt_sayi(v, 0)}" for v in x], textposition="outside",
                textfont=dict(size=11.5), cliponaxis=False,
                hovertemplate=f"<b>%{{y}}</b> · {p} ({k}): %{{x:.1f}}%<extra></extra>",
            ), row=1, col=col)

    baslik(
        fig,
        "Fiyat yalnızca etiket değil: pahalı oyunlar daha büyük, daha çok tanıtılan yapımlar",
        "Ücretli oyunlarda fiyat katmanına göre yapım ölçeği, pazarlama ve görünürlük göstergelerinin oranı (%)",
    )
    fig.update_xaxes(visible=False, range=[0, 108])
    fig.update_yaxes(autorange="reversed", showgrid=False, automargin=True)
    fig.update_layout(
        barmode="group", bargap=0.22, bargroupgap=0.06, height=520,
        margin=dict(l=155, r=40, t=118, b=65),
        legend=dict(
            orientation="h", yanchor="top", y=-0.1, xanchor="left", x=0.0, font=dict(size=13),
            title=dict(text="Fiyat katmanı (solda mavi, sağda turuncu tonlar): "),
        ),
    )
    return fig


def _para(v):
    """Dolar tutarını kısa yazar: $15,6 mn / $734 bin."""
    return f"${fmt_sayi(v / 1e6, 1)} mn" if v >= 1e6 else f"${fmt_sayi(v / 1e3, 0)} bin"


def _adet(v):
    """Satış adedini kısa yazar: 1,6 mn / 387 bin."""
    return f"{fmt_sayi(v / 1e6, 1)} mn" if v >= 1e6 else f"{fmt_sayi(v / 1e3, 0)} bin"


def _magaza_kazanc_figuru(r):
    """Grafik 6: Mağaza gözünden fiyat gruplarının satış–kazanç payı ve en çok kazandıran türler."""
    fig = make_subplots(
        rows=2, cols=2, horizontal_spacing=0.13, vertical_spacing=0.08, row_heights=[0.58, 0.42],
        subplot_titles=(
            "<b>Meta Quest</b> · fiyata göre aylık satış ve ciro", "<b>Steam</b> · fiyata göre aylık satış ve ciro",
            "<b>Meta Quest</b> · türe göre mağazaya kalan / ay", "<b>Steam</b> · türe göre mağazaya kalan / ay",
        ),
    )
    eksen = {anahtar: {} for anahtar, _ in KAZANC_SENARYOLARI}
    for (anahtar, _), (col, p) in product(KAZANC_SENARYOLARI, enumerate(PLATFORMLAR, 1)):
        k, renk, gorunur = r[p][anahtar], PLATFORM_RENK[p], anahtar == "kazanc"
        gruplar = list(k["gruplar"].values())
        # Çubuk boyu pay, yazı ise doğrudan satış adedi ve ciro
        for alan, dolgu, yazi in (
            ("satis", NOTR, [
                f"<b>{_adet(g['satis'])}</b> satış" + ("" if gorunur else f" · yorum × {KADEMELI_CARPAN[ad]}")
                for ad, g in k["gruplar"].items()
            ]),
            ("kazanc", renk, [f"<b>{_para(g['kazanc'] / MAGAZA_PAYI)}</b> ciro · mağazaya {_para(g['kazanc'])}" for g in gruplar]),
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
                hovertemplate=f"<b>%{{y}}</b> · {p} (%{{customdata[0]}} oyun)<br>"
                              "Satış: %{customdata[1]} / ay (toplamın %%{customdata[2]} kadarı)<br>"
                              "Ciro: %{customdata[3]} / ay (toplamın %%{customdata[4]} kadarı)<br>"
                              "Mağazaya kalan: %{customdata[5]}<br>En çok kazandıran oyun: %{customdata[6]}<extra></extra>",
            ), row=1, col=col)
        ek = "" if col == 1 else "2"
        ust = max(max(g["satis_payi"], g["kazanc_payi"]) for g in gruplar)
        eksen[anahtar][f"xaxis{ek}.range"] = [0, ust * 2.1]
        fig.update_yaxes(type="category", autorange="reversed", showgrid=False, automargin=True, row=1, col=col)
        # Türler: tek bir dev oyunun katkısı açık renkle ayrılır
        adlar, satirlar = list(k["turler"]), list(k["turler"].values())
        bilgi = [[_tam(t["n"]), _para(t["kazanc"]), escape(t["lider"]), _para(t["lider_kazanc"])] for t in satirlar]
        ipucu = (f"<b>%{{y}}</b> · {p}<br>Mağaza kazancı: %{{customdata[1]}} / ay (%{{customdata[0]}} oyun)<br>"
                 "En çok kazandıran oyun: %{customdata[2]} (%{customdata[3]})<extra></extra>")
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
        ana = f"Senaryo: mağazaya en çok kazandıran fiyat Quest’te {en_iyi[QUEST]}, Steam’de {en_iyi[STEAM]}"
        if anahtar == "kazanc":
            varsayim = f"Varsayım: her fiyatta 1 puan/yorum = {SATIS_CARPANI} satış"
        else:
            c = list(KADEMELI_CARPAN.values())
            varsayim = f"Varsayım: 1 puan/yorum = $5’te {c[0]}, $20’de {c[3]}, $35+’da {c[-1]} satış"
        alt = (
            f"{varsayim} · mağaza payı {_yuzde(MAGAZA_PAYI)}<br>"
            f"Üstte <b style='color:{NOTR}'>gri</b>: satış adedi, <b>renkli</b>: ciro · "
            "Altta <b>açık renk</b>: türün en çok kazandıran tek oyunu"
        )
        # "$" işaretleri LaTeX sanılmasın diye HTML karakteriyle yazılır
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
    """Mağaza kazancı grafiğinin (ana mesaj, nasıl okunur, dikkat) üçlüsü."""
    ucuz_ad, on_ad = KAZANC_GRUPLARI[:2]
    cumleler = []
    for p, ad in ((QUEST, "Meta Quest’te"), (STEAM, "Steam’de")):
        k = r[p]["kazanc"]
        g, turler = k["gruplar"], list(k["turler"].items())
        satis_ad = max(g, key=lambda x: g[x]["satis"])
        kazanc_ad = max(g, key=lambda x: g[x]["kazanc"])
        dev = max(k["turler"].values(), key=lambda t: t["lider_kazanc"])["lider"]
        devsiz = sorted(
            ((t, v["kazanc"] - (v["lider_kazanc"] if v["lider"] == dev else 0)) for t, v in turler), key=lambda x: -x[1],
        )[0][0]
        cumle = (
            f"{ad} {ucuz_ad} oyunlar ayda <b>{_adet(g[ucuz_ad]['satis'])}</b> satışla <b>{_para(g[ucuz_ad]['kazanc'] / MAGAZA_PAYI)}</b>, "
            f"{on_ad} oyunlar <b>{_adet(g[on_ad]['satis'])}</b> satışla <b>{_para(g[on_ad]['kazanc'] / MAGAZA_PAYI)}</b> ciro yapıyor. "
            f"{ucuz_ad} oyunlar satışların <b>%{fmt_sayi(g[ucuz_ad]['satis_payi'], 0)}</b> kadarını ama mağaza kazancının yalnız "
            f"<b>%{fmt_sayi(g[ucuz_ad]['kazanc_payi'], 0)}</b> kadarını getiriyor; {on_ad} oyunlar mağazaya bunun "
            f"<b>{fmt_sayi(g[on_ad]['kazanc'] / g[ucuz_ad]['kazanc'], 1)} katını</b> kazandırıyor. En çok satış <b>{satis_ad}</b>, "
            f"en çok kazanç <b>{kazanc_ad}</b> grubunda (bu grubun kazancının "
            f"%{fmt_sayi(100 * g[kazanc_ad]['lider_kazanc'] / g[kazanc_ad]['kazanc'], 0)} kadarı tek oyundan: "
            f"{escape(g[kazanc_ad]['lider'])}). En çok kazandıran tür <b>{turler[0][0]}</b> "
            f"(ayda {_para(turler[0][1]['kazanc'])})"
        )
        if devsiz != turler[0][0]:
            cumle += f"; ama birincilik tek bir oyuna bağlı: {escape(dev)} çıkarılınca birinci <b>{devsiz}</b> oluyor"
        cumleler.append(cumle + ".")
    q, s = (r[p]["kazanc"]["gruplar"] for p in PLATFORMLAR)
    enler = [max(g, key=lambda x: g[x]["satis"]) == ucuz_ad for g in (q, s)]
    yani = {
        (False, True): f"{ucuz_ad} oyunların bu senaryoda Steam’de satış adedindeki payı büyük, kazançtaki payı küçük; "
                       "Quest’te ise ucuz oyunlar ne satışta ne kazançta önde.",
    }.get(tuple(enler), f"{ucuz_ad} oyunlarda satış payı kazanç payından yüksek.")
    # İkinci senaryo: sıralama ve $5 payı ne kadar değişiyor?
    degisim = []
    for p, ad in ((QUEST, "Quest’te"), (STEAM, "Steam’de")):
        once, sonra = r[p]["kazanc"]["gruplar"], r[p]["kazanc_kademeli"]["gruplar"]
        lider_once, lider_sonra = (max(x, key=lambda a: x[a]["kazanc"]) for x in (once, sonra))
        degisim.append(
            f"{ad} {ucuz_ad} cirosu {_para(once[ucuz_ad]['kazanc'] / MAGAZA_PAYI)} yerine "
            f"<b>{_para(sonra[ucuz_ad]['kazanc'] / MAGAZA_PAYI)}</b> oluyor, en çok kazandıran grup "
            + (f"yine <b>{lider_sonra}</b>" if lider_once == lider_sonra else f"<b>{lider_sonra}</b> oluyor")
        )
    gercekci = (
        " <b>Daha gerçekçi senaryo:</b> Pahalı oyun alan kişi oyuna daha çok zaman ayırıp daha sık yorum yazabilir; ucuz oyunlar ise "
        "çoğu zaman indirimde veya paketle alınıp hiç yorum almayabilir. Bu yüzden ucuz oyunda bir yorumun daha çok satışı temsil "
        "ettiğini varsayan ikinci düğmeyi daha gerçekçi buluyoruz. Bu görünümde " + "; ".join(degisim) + "."
    )
    okuma = (
        "Üstteki düğmeyle iki varsayım arasında geçiş yapın: ilki her fiyatta aynı, ikincisi ucuz oyunda daha yüksek yorum başına satış kullanır. "
        "Üstte her oyun kendisine en yakın fiyat grubunda bir kez sayılır. Çubukların boyu o grubun mağaza toplamındaki payıdır; "
        "yanında aylık satış adedi, ciro ve mağazaya kalan tutar yazar. Gri çubuk renkliden uzunsa o grup çok satıyor ama az "
        "kazandırıyor demektir. Altta çubuğun tamamı o türden mağazaya kalan aylık tutardır; açık renkli uç tek bir oyundan gelir. "
        "Birden çok türü olan oyunun kazancı türleri arasında eşit bölünür."
    )
    dikkat = (
        f"Bu bir senaryo, gerçek satış verisi değil. İlk görünümde her puan veya yorumun {SATIS_CARPANI} satışa denk geldiği ve mağazanın "
        f"{_yuzde(MAGAZA_PAYI)} aldığı varsayıldı. Bu iki sayı değişirse dolar tutarları değişir, paylar ve sıralama değişmez; ama "
        "oran fiyata veya türe göre farklıysa sıralama da değişebilir. İkinci görünümdeki çarpanlar ("
        + ", ".join(f"{a}: {c}" for a, c in KADEMELI_CARPAN.items())
        + ") bizim varsayımımızdır; yorum oranının fiyatla arttığını verimizle ölçemiyoruz. Liste fiyatı kullanıldı; indirimler, ücretsiz oyunlar ve "
        "uygulama içi satın almalar yok. Satış adedi farklı kullanıcı sayısı demek değildir: aynı kişi birkaç oyun alabilir. "
        "Öne çıkarmanın satışı ne kadar artıracağı da bu veriden ölçülemez."
    )
    return " ".join(cumleler) + gercekci + " <b>Yani:</b> " + yani, okuma, dikkat


def _kiyas_figuru(r):
    """Grafik 7: Tahminleri yapan model neden seçildi? Dört yöntemin aynı sınamadaki başarısı (R²)."""
    etiketler = (
        "Herkese aynı<br>ortalamayı söyle", "Ridge<br>(düz çizgi)",
        "Random Forest<br>(ağaçların ortalaması)", "<b>Gradyan artırma<br>(bizim modelimiz)</b>",
    )
    fig = go.Figure()
    for p in PLATFORMLAR:
        k = r[p]["kiyas"]
        fig.add_bar(
            name=p, x=etiketler, y=[max(100 * v["r2"], 0) for v in k.values()],
            marker=dict(color=PLATFORM_RENK[p], opacity=[1 if ad == _SECILEN else 0.4 for ad in k]),
            customdata=[[fmt_sayi(100 * v["r2"], 1), fmt_sayi(100 * v["sapma"], 1), fmt_sayi(v["mae"], 2)] for v in k.values()],
            text=[f"<b>{_yuzde(max(v['r2'], 0))}</b>" for v in k.values()],
            textposition="outside", textfont=dict(size=16, color="#0F172A"), cliponaxis=False,
            hovertemplate=f"<b>%{{x}}</b> · {p}<br>Tahmin başarısı (R²): %%{{customdata[0]}} ± %{{customdata[1]}}<br>"
                          "Ortalama mutlak hata (log ölçek): %{customdata[2]}<extra></extra>",
        )
    en_iyi = all(max(r[p]["kiyas"], key=lambda ad: r[p]["kiyas"][ad]["r2"]) == _SECILEN for p in PLATFORMLAR)
    baslik(
        fig,
        "Neden bu modeli kullandık? Dört yöntem içinde en iyi tahmin eden o" if en_iyi
        else "Dört tahmin yöntemi aynı sınamada ne kadar başarılı?",
        "Tahmin başarısı (R²) · %0: herkese aynı ortalamayı söylemek kadar · %100: her oyunun ilgisini tam bilmek",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(
        barmode="group", bargap=0.35, height=470, margin_b=110,
        legend=dict(orientation="h", yanchor="top", y=-0.2, x=0),
    )
    return fig


def _kiyas_metni(r):
    """Yöntem karşılaştırması grafiğinin (ana mesaj, nasıl okunur, dikkat) üçlüsü."""
    _, q_ridge, q_orman, q_agac = r[QUEST]["kiyas"].values()
    _, s_ridge, s_orman, s_agac = r[STEAM]["kiyas"].values()
    mesaj = (
        "Yukarıdaki tahmin aracını ve fiyat grafiğini çalıştıracak modeli seçmek için dört yöntemi aynı sınava soktuk: "
        "hiç görmedikleri yayıncıların oyunlarında aylık ilgiyi tahmin ettiler. Seçtiğimiz model, oyunlar arasındaki "
        f"ilgi farkının Meta Quest’te <b>{_yuzde(q_agac['r2'])}</b>, Steam’de <b>{_yuzde(s_agac['r2'])}</b> kadarını açıkladı. "
        f"Ridge {_yuzde(q_ridge['r2'])} ve {_yuzde(s_ridge['r2'])}, Random Forest {_yuzde(q_orman['r2'])} ve "
        f"{_yuzde(s_orman['r2'])} düzeyinde kaldı. "
        "<b>Yani:</b> Fiyat, yayıncı büyüklüğü, yıl ve tür ilgi hakkında ipucu veriyor, ama ilginin büyük kısmı bu dört "
        "bilgide olmayan şeylere bağlı. Tahminleri kesin sayı değil, kabaca beklenti olarak kullanın."
    )
    okuma = (
        "Çubuk ne kadar uzunsa yöntem o kadar iyi tahmin ediyor. Koyu çubuklar kullandığımız model, "
        "soluk çubuklar denediğimiz diğer yöntemler."
    )
    dikkat = (
        "Random Forest ile farkımız küçük. Tahmin edilen şey bir sınıf değil sayı olduğu için precision, recall ve ROC yerine R² ve "
        f"ortalama mutlak hata kullanıldı (modelimizde hata Quest’te {fmt_sayi(q_agac['mae'], 2)}, Steam’de {fmt_sayi(s_agac['mae'], 2)}; "
        "ilginin log(1 + değer) ölçeğinde). Birkaç dev oyunun tam ilgisini bu model tutturamaz."
    )
    return mesaj, okuma, dikkat


_MODELSIZ = "yok · gerçek verinin özeti"


def fiyat_ilgi_figures(mq, sv, r):
    """[etki_fig, ucuz_pahali_fig, bolunme_fig, tur_fiyat_fig, olcek_fig, kazanc_fig, kiyas_fig] figür listesini döndürür."""
    return [
        model_etiketi(_etki_figuru(r), "Gradyan artırma (HistGradientBoostingRegressor) · ortanca tahmini"),
        model_etiketi(_ucuz_pahali_figuru(r), _MODELSIZ),
        model_etiketi(_pazar_bolunme_figuru(r), _MODELSIZ),
        model_etiketi(_tur_fiyat_toplam_figuru(r), _MODELSIZ),
        model_etiketi(_olcek_figuru(r), _MODELSIZ),
        model_etiketi(_magaza_kazanc_figuru(r), "yok · varsayıma dayalı senaryo"),
        model_etiketi(_kiyas_figuru(r), "Ridge, Random Forest ve gradyan artırma · temel: ortalama tahmini"),
    ]


def _ucuz_pahali_metni(r):
    ucuz_ad, pahali_ad = f"${FIYATLAR[0]}", f"${FIYATLAR[-1]}"
    cumleler = []
    for p, ad, birim in ((QUEST, "Meta Quest’te", "puan"), (STEAM, "Steam’de", "yorum")):
        ucuz, pahali, oran = _ucuz_pahali_ozet(r, p)
        yon = f"{fmt_sayi(oran, 1)} kat fazla" if oran >= 1 else f"yaklaşık yarısı kadar" if 0.4 <= oran <= 0.6 else f"{fmt_sayi(1 / oran, 1)} kat az"
        basari = (
            f"ilk %10’a giren başarılı bir {ucuz_ad} oyun ({fmt_sayi(ucuz['p90'], 1)}) tipik bir {pahali_ad} oyunu "
            f"({fmt_sayi(pahali['medyan'], 1)}) {'geçiyor' if ucuz['p90'] > pahali['medyan'] else 'geçemiyor'}"
        )
        cumleler.append(
            f"{ad} {fmt_sayi(ucuz['n'], 0)} tane {ucuz_ad} oyun toplamda ayda <b>{_tam(ucuz['toplam'])}</b> {birim}, "
            f"{fmt_sayi(pahali['n'], 0)} tane {pahali_ad} oyun <b>{_tam(pahali['toplam'])}</b> {birim} alıyor; "
            f"ucuz bant toplamda <b>{yon}</b>. Tek tek bakınca {basari}; "
            f"{ucuz_ad} oyunların <b>%{fmt_sayi(100 * ucuz['gecen'] / ucuz['n'], 0)}</b>’i tipik {pahali_ad} oyundan fazla ilgi görüyor."
        )
    paylar = [
        f"{ad} %{fmt_sayi(100 * r[p]['bant'][FIYATLAR[0]]['gecen'] / r[p]['bant'][FIYATLAR[0]]['n'], 0)}"
        for p, ad in ((QUEST, "Quest"), (STEAM, "Steam"))
    ]
    mesaj = (
        " ".join(cumleler)
        + f" <b>Yani:</b> Başarılı bir ucuz oyun tipik bir {pahali_ad} oyundan fazla ilgi alabilir, ama bunu ucuz oyunların "
        f"azı başarıyor ({', '.join(paylar)}); tipik ucuz oyun tipik pahalı oyunun çok gerisinde kalıyor."
    )
    okuma = (
        f"Üstte o fiyattaki bütün oyunların aylık ilgisi toplanmıştır: pazarda {ucuz_ad} ve {pahali_ad} oyunlara giden toplam ilgi. "
        f"Altta tek bir oyun düzeyine inilir: ortadaki çubuk {ucuz_ad} oyunların ilk %10’unun alt sınırıdır, yani "
        "‘başarılı ucuz oyun’ en az bu kadar ilgi alır. İki mağazanın birimi farklıdır; çubukları mağaza içinde karşılaştırın."
    )
    dikkat = (
        f"Bu grafik model tahmini değil, gerçek oyunların ilgisidir; {pahali_ad} bandında az oyun olduğu için "
        "tek bir çok başarılı oyun toplamı belirgin biçimde yükseltebilir. Satış adedi verimizde yok; "
        "aylık puan veya yorum sayısı satışın dolaylı göstergesidir."
    )
    return mesaj, okuma, dikkat


def fiyat_ilgi_text(r):
    """Yedi grafik için (ana mesaj, nasıl okunur, dikkat) üçlülerini döndürür."""
    q, s = r[QUEST], r[STEAM]

    def deger(p, etken, ad):
        return fmt_sayi(next(x[1] for x in r[p]["etki"][etken] if x[0] == ad), 1)

    mesaj_2 = (
        f"Diğer üç etken aynıyken fiyat $10’dan $25’e çıkınca beklenen ilgi Meta Quest’te ayda "
        f"<b>{deger(QUEST, 'fiyat', '$10')}</b> puandan <b>{deger(QUEST, 'fiyat', '$25')}</b> puana, Steam’de "
        f"<b>{deger(STEAM, 'fiyat', '$10')}</b> yorumdan <b>{deger(STEAM, 'fiyat', '$25')}</b> yoruma gidiyor. "
        f"Tek oyunlu yayıncıdan 10 ve üzeri oyunlu yayıncıya geçince Quest’te {deger(QUEST, 'yayinci', '1 oyun')} → "
        f"{deger(QUEST, 'yayinci', '10+ oyun')}, Steam’de {deger(STEAM, 'yayinci', '1 oyun')} → "
        f"{deger(STEAM, 'yayinci', '10+ oyun')}. En yüksek beklenen ilgi Quest’te <b>{q['etki']['tur'][0][0]}</b>, "
        f"Steam’de <b>{s['etki']['tur'][0][0]}</b> türünde. "
        "<b>Yani:</b> Oyununuzu aynı fiyat, yıl, tür ve yayıncı büyüklüğündeki oyunlarla kıyaslayın."
    )
    okuma_2 = (
        "Üstteki düğmelerden bir etken seçin. Çubuklar, yalnız o etken değişseydi modelin tipik bir oyundan "
        "bekleyeceği aylık ilgiyi gösterir. Fiyat görünümünde Σ ile yazılan sayı, o fiyattaki bütün gerçek oyunların "
        "toplam aylık ilgisidir: oyun başına ilgi düşük olsa da kalabalık bir fiyat bandı toplamda çok ilgi çekebilir. "
        "İki mağazanın birimi farklıdır; çubukları mağaza içinde karşılaştırın."
    )
    dikkat_2 = (
        "Bunlar neden-sonuç değildir: fiyatı yükseltmenin ilgiyi artıracağı anlamına gelmez, büyük yapımlar zaten pahalı çıkar. "
        f"Dört etken, hiç görülmemiş yayıncıların oyunlarında log ölçekteki ilgi farkının Quest’te {_yuzde(q['r2'])}, Steam’de {_yuzde(s['r2'])} "
        "kadarını açıklıyor; gerisi bu bilgilerin dışında. "
        "Yeni oyunlar ilk aylarında daha çok puan ve yorum topladığı için son yıllar yüksek görünür. "
        "Yayıncı büyüklüğü 2026’daki oyun sayısıdır; oyun çıktığında yayıncı daha küçük olabilir. "
        "Steam verisi tüm mağaza değil, en görünür dilimden rastgele seçilen 2.000 VR dışı oyundur."
    )
    def _pazar_satir(p, mod, katman):
        return next(s for s in r[p]["pazar"][mod] if s["katman"] == katman)

    q_u10 = _pazar_satir(QUEST, "ucretli", "<$10")
    q_u20 = _pazar_satir(QUEST, "ucretli", "$10–20")
    q_u20p = _pazar_satir(QUEST, "ucretli", "$20+")
    q_ucr = _pazar_satir(QUEST, "tumu", "Ücretsiz")
    s_u10 = _pazar_satir(STEAM, "ucretli", "<$10")
    s_u20p = _pazar_satir(STEAM, "ucretli", "$20+")

    mesaj_3 = (
        f"Düz mantık aslında kısmen doğru: Steam’de ücretli oyunların <b>en yüksek toplam ilgisi</b> "
        f"ucuz (<$10) katmanda (<b>%{fmt_sayi(s_u10['ilgi_payi'], 0)}</b>); ama bu katmanda oyunların "
        f"<b>%{fmt_sayi(s_u10['oyun_payi'], 0)}</b>’i yığıldığı için ilgi çok fazla oyuna bölünüyor ve oyun başına "
        f"ortanca {fmt_sayi(s_u10['medyan_ilgi'], 1)} yoruma düşüyor ($20+’da oyun payı %{fmt_sayi(s_u20p['oyun_payi'], 0)}, "
        f"ilgi payı %{fmt_sayi(s_u20p['ilgi_payi'], 0)}). Meta Quest’te ise buna bir de <b>ücretsiz oyun baskısı</b> ekleniyor: "
        f"verideki toplam ilginin <b>%{fmt_sayi(q_ucr['ilgi_payi'], 0)}</b>’i ücretsiz oyunlarda; ücretlide en büyük "
        f"pasta $10–20 katmanında (%{fmt_sayi(q_u20['ilgi_payi'], 0)}); <$10’daki oyunların %{fmt_sayi(q_u10['oyun_payi'], 0)}’i "
        f"toplam ilginin yalnız %{fmt_sayi(q_u10['ilgi_payi'], 0)} kadarını bölüşüyor. "
        "<b>Yani:</b> Ucuz bantta toplam ilgi yüksek olsa da çok daha fazla oyuna dağılıyor; bu, oyun başına ilginin düşük görünmesiyle uyumlu."
    )
    okuma_3 = (
        "Her fiyat katmanında gri çubuk oyun sayısının payını, renkli çubuk toplam aylık ilginin payını gösterir. "
        "Gri çubuk renkliden uzunsa o katmanda oyun bolluğu ilgiyi bölüyor demektir. Üstteki düğmeyle ücretsiz oyunları da ekleyebilirsiniz."
    )
    dikkat_3 = (
        "ML-2 regresyon modeli tek bir oyunun beklenen ilgisini tahmin eder; pazarın toplam büyüklüğünü değil. "
        "Bu yüzden kalabalık bir fiyat katmanı toplamda çok ilgi çekse bile oyun başına düşük görünebilir."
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
        f"Oyun başına değil toplam aylık ilgiye bakınca tablo değişiyor: en büyük toplam ilgi "
        f"Meta Quest’te <b>{q_t_tur} · {q_t_kat}</b> ({fmt_sayi(q_t_val, 0)} puan/ay, {fmt_sayi(q_t_n, 0)} oyun), "
        f"Steam’de <b>{s_t_tur} · {s_t_kat}</b> ({fmt_sayi(s_t_val, 0)} yorum/ay, {fmt_sayi(s_t_n, 0)} oyun) hücresinde. "
        f"Oysa oyun başına ortancaya geçince zirve Meta Quest’te <b>{q_m_tur} · {q_m_kat}</b> ({fmt_sayi(q_m_val, 1)}), "
        f"Steam’de <b>{s_m_tur} · {s_m_kat}</b> ({fmt_sayi(s_m_val, 1)}) hücresine kayıyor. "
        "<b>Yani:</b> Pazar talebinin nerede toplandığını görmek için toplam ilgiye, tek bir oyunun rekabet sonrası payını görmek için ortancaya bakın."
    )
    okuma_4 = (
        "Isı haritasında koyu renk daha yüksek değeri gösterir. Her hücrede değerin altında o hücredeki oyun sayısı yazar. "
        "Üstteki düğmeyle 'Toplam aylık ilgi' ve 'Oyun başına tipik ilgi' görünümleri arasında geçiş yapıp sıcak noktaların nasıl kaydığını izleyin."
    )
    dikkat_4 = (
        "Bir oyun birden fazla tür taşıyabilir; toplam ilgide çift sayımı önlemek için her oyunun aylık ilgisi kendi türleri arasında eşit bölüştürüldü."
    )

    def _olcek_val(p, etiket, katman):
        return next(s["degerler"][katman] for s in r[p]["olcek"] if s["etiket"] == etiket)

    mesaj_5 = (
        f"Fark yalnız oyun kalabalığıyla açıklanmıyor: pahalı oyunlarla ucuz oyunlar aynı kalibrede ürünler değil. "
        f"Meta Quest’te 2 GB üzeri büyük yapımların payı <$10’da <b>%{fmt_sayi(_olcek_val(QUEST, 'Büyük yapım (≥2 GB)', '<$10'), 0)}</b> "
        f"iken $20+’da <b>%{fmt_sayi(_olcek_val(QUEST, 'Büyük yapım (≥2 GB)', '$20+'), 0)}</b> düzeyine çıkıyor; Horizon+ vitrinine girme "
        f"ve indirim geçmişi de üst katmanda belirgin biçimde yüksek. Buna karşılık 10 puana bile ulaşamayan küçük projeler "
        f"<$10’da <b>%{fmt_sayi(_olcek_val(QUEST, '<10 puanlı küçük oyun', '<$10'), 0)}</b>, $20+’da yalnız "
        f"<b>%{fmt_sayi(_olcek_val(QUEST, '<10 puanlı küçük oyun', '$20+'), 0)}</b>. "
        f"Steam’de de $20+ oyunlarda DLC (%{fmt_sayi(_olcek_val(STEAM, 'DLC (ek paket) var', '<$10'), 0)} → "
        f"%{fmt_sayi(_olcek_val(STEAM, 'DLC (ek paket) var', '$20+'), 0)}), çoklu video ve büyük yayıncı payı 2–3 kat daha yüksek. "
        "<b>Yani:</b> Bu tablo yüksek fiyatın ilgiyi artırdığını göstermez; büyük bütçeli, çok tanıtılan ve sonradan indirime giren yapımlar yüksek liste fiyatıyla çıktığı için fiyat yüksek ilgiyle birlikte görünüyor."
    )
    okuma_5 = (
        "Her satır bir yapım ölçeği veya görünürlük göstergesini, üç çubuk ise <$10, $10–20 ve $20+ fiyat katmanlarındaki oranını (%) gösterir. "
        "Çubuklar aşağıdan yukarıya değil, fiyattan fiyata nasıl açıldığına göre okunur."
    )
    dikkat_5 = (
        "Büyük yapım oranı, kurulum boyutu bilinen oyunlar üzerinden hesaplandı. "
        "Verideki fiyat, indirim öncesi liste fiyatıdır. Pahalı oyunlar daha sık indirime girdiği için oyuncuların bir bölümü bu büyük yapımları aslında daha düşük fiyattan satın alır."
    )
    return [
        (mesaj_2, okuma_2, dikkat_2),
        _ucuz_pahali_metni(r),
        (mesaj_3, okuma_3, dikkat_3),
        (mesaj_4, okuma_4, dikkat_4),
        (mesaj_5, okuma_5, dikkat_5),
        _magaza_kazanc_metni(r),
        _kiyas_metni(r),
    ]


def fiyat_ilgi_hesaplayici_html(r):
    """Mağaza, fiyat, yayıncı büyüklüğü, yıl ve tür seçilince beklenen ilgiyi gösteren araç.

    Bütün tahminler önceden hesaplanmıştır; Colab'de Python'a geri dönmeden çalışır.
    """
    kok = f"vr-tahmin-{uuid4().hex[:8]}"
    veri = {
        p: dict(
            renk=PLATFORM_RENK[p], birim="puan" if p == QUEST else "yorum",
            turler=[_TUM_TURLER, *r[p]["turler"]],
            yillar=[f"{y} ve öncesi" if p == STEAM and y == r[p]["yillar"][0] else str(y) for y in r[p]["yillar"]],
            izgara=r[p]["izgara"], benzer=r[p]["benzer"],
        ) for p in PLATFORMLAR
    }
    veri_json = json.dumps(veri, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    kapsama = " ve ".join(f"{ad} {_yuzde(r[p]['kapsama'])}" for ad, p in (("Quest’te", QUEST), ("Steam’de", STEAM)))

    def secim(ad, etiket, secenekler=()):
        ic = "".join(f'<option value="{i}">{escape(s)}</option>' for i, s in enumerate(secenekler))
        return (
            f'<label style="flex:1 1 150px;font-size:12.5px;font-weight:600;color:#475569">{etiket}'
            f'<select data-s="{ad}" style="display:block;width:100%;margin-top:4px;padding:8px;border:1px solid #cbd5e1;'
            f'border-radius:6px;background:#fff;color:#0f172a;font-size:14px">{ic}</select></label>'
        )

    secimler = (
        secim("magaza", "Mağaza", PLATFORMLAR) + secim("fiyat", "Fiyat", [f"${f}" for f in FIYATLAR])
        + secim("yayinci", "Yayıncının oyun sayısı", YAYINCI_GRUPLARI) + secim("yil", "Çıkış yılı") + secim("tur", "Tür")
    )
    return f"""
<div id="{kok}" style="margin:10px 0 16px;padding:14px 16px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;font:14px/1.45 Inter,'Segoe UI',sans-serif;color:#0f172a;">
  <div style="font-weight:700;font-size:15px;">Oyununuzu tarif edin, beklenen ilgiyi görün</div>
  <div style="font-size:12.5px;color:#475569;margin-bottom:10px;"><b>Model:</b> Gradyan artırma (HistGradientBoostingRegressor). Fiyatı, yayıncı büyüklüğünü, çıkış yılını ve türü birlikte kullanır.</div>
  <div style="display:flex;flex-wrap:wrap;gap:10px;">{secimler}</div>
  <div data-s="sonuc" style="margin-top:12px;padding:12px 14px;background:#fff;border:1px solid #e2e8f0;border-radius:8px;"></div>
  <div style="font-size:12px;color:#475569;margin-top:8px;">Modelin tek tek oyunlar için verdiği aralıklara, sınamada gerçek oyunların {kapsama} kadarı düştü (hedef %50). Çok yeni oyunlar ilk aylarında daha fazla ilgi topladığı için son yılın tahminleri yüksektir.</div>
</div>
<script>
(function() {{
  const kok = document.getElementById("{kok}");
  if (!kok) return;
  const V = {veri_json};
  const MAGAZA = {json.dumps(PLATFORMLAR)}, NF = {len(FIYATLAR)};
  const el = (ad) => kok.querySelector('[data-s="' + ad + '"]');
  const sayi = (v) => Number(v).toLocaleString("tr-TR", {{maximumFractionDigits: v < 100 ? 1 : 0}});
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
      ? '<span style="color:#b45309;font-weight:600;">Verimizde buna benzer oyun yok; bu sayı yalnız kaba bir tahmin.</span>'
      : n < 10
      ? '<span style="color:#b45309;font-weight:600;">Verimizde buna benzer yalnız ' + n + ' oyun var; tahmine az güvenin.</span>'
      : 'Verimizde buna benzer ' + sayi(n) + ' oyun var.';
    el("sonuc").innerHTML =
      '<div style="font-size:12.5px;color:#475569;">Beklenen tipik ilgi</div>' +
      '<div style="font-size:26px;font-weight:700;color:' + m.renk + ';">ayda ' + sayi(d[1]) + ' ' + m.birim + '</div>' +
      (n ? '<div>Modelin beklediği orta aralık: <b>' + sayi(d[0]) + ' – ' + sayi(d[2]) + '</b></div>' : '') +
      '<div style="font-size:12.5px;color:#475569;margin-top:4px;">' + uyari + ' (aynı tür ve yayıncı grubu, ±1 yıl, ±$5)</div>';
  }}
  el("fiyat").value = {FIYATLAR.index(20)};
  el("magaza").addEventListener("change", magazaDegisti);
  ["fiyat", "yayinci", "yil", "tur"].forEach((ad) => el(ad).addEventListener("change", goster));
  magazaDegisti();
}})();
</script>
"""
