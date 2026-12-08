"""ML-2: Ücretli oyunlarda dört etkenle beklenen aylık ilgi (çok değişkenli gözetimli regresyon).

Etkenler: liste fiyatı, yayıncı büyüklüğü, çıkış yılı ve oyunun bütün türleri.

İşlevler:
- fiyat_ilgi_compute(mq, sv) -> çapraz doğrulama, etken katkıları, etki eğrileri ve tahmin ızgarası
- fiyat_ilgi_figures(mq, sv, r) -> [katki_fig, etki_fig]
- fiyat_ilgi_text(r) -> [(mesaj, okuma, dikkat), (mesaj, okuma, dikkat)]
- fiyat_ilgi_hesaplayici_html(r) -> dört seçimle beklenen ilgiyi gösteren tahmin aracı (HTML)

Meta Quest ve Steam ayrı ayrı modellenir. Satış adedi bulunmadığından hedef, satışın dolaylı
göstergesi olan aylık ilgidir (aylık puan/yorum sayısı, log1p ölçeğinde).
Sınama yayıncıya göre bölünür: bir yayıncının oyunları aynı anda hem eğitimde hem sınamada olmaz.
"""

from html import escape
from itertools import combinations
import json
from math import factorial
from uuid import uuid4

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from vr_style import NOTR, PLATFORM_RENK, VURGU, baslik, fmt_sayi, tr_tur

QUEST, STEAM = "Meta Quest", "Steam"
PLATFORMLAR = (QUEST, STEAM)
ETKENLER = {"fiyat": "Fiyat", "yayinci": "Yayıncı büyüklüğü", "yil": "Çıkış yılı", "tur": "Tür"}
FIYATLAR = (5, 10, 15, 20, 25, 30)
YAYINCI_GRUPLARI = ("1", "2–3", "4–9", "10+")
_ILK_YIL = {QUEST: 2019, STEAM: 2014}  # Steam'de 2014 öncesi az oyun var; tek grupta toplanır
_MIN_TUR_OYUN = 30
_TUM_TURLER = "Tüm türler"
_TOHUM = 42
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


def _katkilar(bloklar, y, bolmeler):
    """16 etken bileşiminin R²'sinden her etkenin sıradan bağımsız (Shapley) katkısını hesaplar."""
    adlar = tuple(bloklar)
    r2 = {(): 0.0}
    for k in range(1, len(adlar) + 1):
        for secim in combinations(adlar, k):
            X = np.hstack([bloklar[a] for a in secim])
            r2[secim] = float(cross_val_score(_agac(), X, y, cv=bolmeler, scoring="r2").mean())
    n = len(adlar)
    katki = {
        a: sum(
            factorial(len(s)) * factorial(n - len(s) - 1) / factorial(n)
            * (r2[tuple(x for x in adlar if x in s or x == a)] - deger)
            for s, deger in r2.items() if a not in s
        )
        for a in adlar
    }
    return r2, katki


def _platform_hesapla(veri, platform):
    bloklar, bilgi, turler, yayinci, y = _hazirla(veri, platform)
    X = np.hstack(list(bloklar.values()))  # sütunlar: fiyat, yayıncı, yıl, türler...
    bolmeler = [
        b for t in range(_TEKRAR)
        for b in GroupKFold(n_splits=5, shuffle=True, random_state=_TOHUM + t).split(X, y, yayinci)
    ]

    r2, katki = _katkilar(bloklar, y, bolmeler)
    r2_dogrusal = float(cross_val_score(
        make_pipeline(StandardScaler(), Ridge(alpha=5.0)), X, y, cv=bolmeler, scoring="r2",
    ).mean())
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

    return dict(
        n=len(y), turler=turler, yillar=yillar, etki=etki, katki=katki,
        r2_fiyat=r2[("fiyat",)], r2_tam=r2[tuple(ETKENLER)], r2_dogrusal=r2_dogrusal,
        kapsama=kapsama, izgara=izgara, benzer=benzer,
    )


def fiyat_ilgi_compute(mq, sv):
    """İki mağaza için dört etkenli modelleri ayrı ayrı kurar."""
    with threadpool_limits(1):
        return {p: _platform_hesapla(veri, p) for p, veri in ((QUEST, mq), (STEAM, sv))}


def _yuzde(v):
    return f"%{fmt_sayi(v * 100, 0)}"


def _katki_figuru(r):
    """Grafik 1: Yalnız fiyat ile dört etkenin karşılaştırması ve her etkenin payı."""
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.16, column_widths=[0.42, 0.58],
        subplot_titles=("<b>İlgideki farkın ne kadarını açıklıyor?</b>", "<b>Hangi etken ne kadar katkı veriyor?</b>"),
    )
    for ad, anahtar, renk in (("Yalnız fiyat", "r2_fiyat", NOTR), ("Dört etken birlikte", "r2_tam", VURGU)):
        degerler = [r[p][anahtar] * 100 for p in PLATFORMLAR]
        fig.add_trace(go.Bar(
            x=list(PLATFORMLAR), y=degerler, name=ad, marker_color=renk, legend="legend",
            text=[f"<b>%{fmt_sayi(v, 0)}</b>" for v in degerler], textposition="outside",
            textfont=dict(size=15), cliponaxis=False,
            hovertemplate=f"%{{x}} · {ad}: %{{text}}<extra></extra>",
        ), row=1, col=1)
    for p in PLATFORMLAR:
        degerler = [r[p]["katki"][e] * 100 for e in ETKENLER]
        fig.add_trace(go.Bar(
            y=list(ETKENLER.values()), x=[max(v, 0) for v in degerler], name=p, orientation="h",
            marker_color=PLATFORM_RENK[p], legend="legend2",
            text=["yaklaşık 0" if v < 0.5 else f"%{fmt_sayi(v, 1)}" for v in degerler], textposition="outside",
            textfont=dict(size=13), cliponaxis=False,
            hovertemplate=f"{p} · %{{y}}: %{{text}}<extra></extra>",
        ), row=1, col=2)
    baslik(
        fig,
        f"Dört etken birlikte, yalnız fiyattan çok daha iyi tahmin ediyor "
        f"(Quest {_yuzde(r[QUEST]['r2_tam'])}, Steam {_yuzde(r[STEAM]['r2_tam'])})",
        "Ücretli oyunlar · model, hiç görmediği yayıncıların oyunlarında sınandı",
    )
    fig.update_xaxes(showgrid=False, row=1, col=1)
    fig.update_yaxes(visible=False, range=[0, max(r[p]["r2_tam"] for p in PLATFORMLAR) * 118], row=1, col=1)
    fig.update_xaxes(
        visible=False, range=[0, max(v for p in PLATFORMLAR for v in r[p]["katki"].values()) * 130], row=1, col=2,
    )
    fig.update_yaxes(autorange="reversed", showgrid=False, row=1, col=2)
    alt = dict(orientation="h", yanchor="top", y=-0.1, xanchor="left", font=dict(size=13))
    fig.update_layout(
        barmode="group", bargap=0.3, bargroupgap=0.06, height=480, margin=dict(l=30, r=40, t=118, b=70),
        legend=dict(x=0.0, **alt), legend2=dict(x=0.52, **alt),
    )
    return fig


def _etki_figuru(r):
    """Grafik 2: Seçilen etken değişince tipik ilgi; diğer üç etken sabit."""
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.2,
        subplot_titles=("<b>Meta Quest</b> · puan / ay", "<b>Steam</b> · yorum / ay"),
    )
    for etken in ETKENLER:
        for col, p in enumerate(PLATFORMLAR, 1):
            satirlar = r[p]["etki"][etken]
            fig.add_trace(go.Bar(
                y=[s[0] for s in satirlar], x=[s[1] for s in satirlar], orientation="h",
                visible=etken == "fiyat", marker_color=PLATFORM_RENK[p], showlegend=False,
                text=[fmt_sayi(s[1], 1) for s in satirlar], textposition="outside",
                textfont=dict(size=13), cliponaxis=False,
                customdata=[fmt_sayi(s[2], 0) for s in satirlar],
                hovertemplate=f"<b>%{{y}}</b> · {p}<br>Beklenen tipik ilgi: %{{text}} / ay<br>"
                              "Verideki oyun: %{customdata}<extra></extra>",
            ), row=1, col=col)
    alt_baslik = "Diğer üç etken aynı kalırken modelin beklediği tipik aylık ilgi"

    def ana_baslik(etken):
        return f"{ETKENLER[etken]} değişince beklenen ilgi nasıl değişiyor?"

    def eksenler(etken):
        # Her görünümün kendi satır sırası ve ölçeği var
        ayar = {}
        for ek, p in (("", QUEST), ("2", STEAM)):
            satirlar = r[p]["etki"][etken]
            ayar[f"yaxis{ek}.categoryarray"] = [s[0] for s in satirlar]
            ayar[f"yaxis{ek}.range"] = [len(satirlar) - 0.5, -0.5]
            ayar[f"xaxis{ek}.range"] = [0, max(s[1] for s in satirlar) * 1.2]
        return ayar

    baslik(fig, ana_baslik("fiyat"), alt_baslik)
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
                                      f"<span style='font-size:13px;color:#475569'>{alt_baslik}</span>",
                        **eksenler(etken),
                    },
                ],
            ) for etken, ad in ETKENLER.items()],
        )],
    )
    fig.update_layout({k.replace(".", "_"): v for k, v in eksenler("fiyat").items()})
    return fig


def fiyat_ilgi_figures(mq, sv, r):
    """[katki_fig, etki_fig] figür listesini döndürür."""
    return [_katki_figuru(r), _etki_figuru(r)]


def fiyat_ilgi_text(r):
    """İki grafik için (ana mesaj, nasıl okunur, dikkat) üçlülerini döndürür."""
    q, s = r[QUEST], r[STEAM]

    def en_guclu(p):
        return ETKENLER[max(r[p]["katki"], key=r[p]["katki"].get)].lower()

    def en_zayif(p):
        return min(r[p]["katki"], key=r[p]["katki"].get)

    zayif = (
        " Yayıncı büyüklüğü iki mağazada da en az katkı veren etken; oyunların çoğu zaten küçük yayıncılardan."
        if en_zayif(QUEST) == en_zayif(STEAM) == "yayinci" else ""
    )
    mesaj_1 = (
        f"Yalnız fiyata bakınca oyunların aylık ilgisindeki farkın Meta Quest’te <b>{_yuzde(q['r2_fiyat'])}</b>, "
        f"Steam’de <b>{_yuzde(s['r2_fiyat'])}</b> kadarı açıklanıyor. Yayıncı büyüklüğü, çıkış yılı ve türler eklenince "
        f"bu pay <b>{_yuzde(q['r2_tam'])}</b> ve <b>{_yuzde(s['r2_tam'])}</b> oluyor. En çok katkı veren etken "
        f"Quest’te {en_guclu(QUEST)}, Steam’de {en_guclu(STEAM)}.{zayif} "
        "<b>Yani:</b> Bir oyunun ilgisini tahmin ederken yalnız fiyata değil, dört etkene birlikte bakın; "
        "yine de farkın çoğu bu dört bilginin dışında kalıyor."
    )
    okuma_1 = (
        "Solda gri çubuk yalnız fiyatı, yeşil çubuk dört etkeni birlikte kullanan modeldir; yüksek olan daha iyi tahmin eder. "
        "Sağda yeşil çubuğun etkenlere nasıl dağıldığı görülür; aynı mağazanın dört değeri toplanınca yaklaşık olarak yeşil çubuğu verir."
    )
    dikkat_1 = (
        f"Sonuçlar ağaç tabanlı modele ait; aynı dört etkenle basit doğrusal model Quest’te {_yuzde(q['r2_dogrusal'])}, "
        f"Steam’de {_yuzde(s['r2_dogrusal'])} açıklıyor. Satış adedi verimizde yok; aylık puan veya yorum sayısı "
        "satışın dolaylı göstergesidir."
    )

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
        "bekleyeceği aylık ilgiyi gösterir. İki mağazanın birimi farklıdır; çubukları mağaza içinde karşılaştırın."
    )
    dikkat_2 = (
        "Bunlar neden-sonuç değildir: fiyatı yükseltmenin ilgiyi artıracağı anlamına gelmez, büyük yapımlar zaten pahalı çıkar. "
        "Yeni oyunlar ilk aylarında daha çok puan ve yorum topladığı için son yıllar yüksek görünür. "
        "Steam verisi tüm mağaza değil, en görünür dilimden rastgele seçilen 2.000 VR dışı oyundur."
    )
    return [(mesaj_1, okuma_1, dikkat_1), (mesaj_2, okuma_2, dikkat_2)]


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
  <div style="font-size:12.5px;color:#475569;margin-bottom:10px;">Model fiyatı, yayıncı büyüklüğünü, çıkış yılını ve türü birlikte kullanır.</div>
  <div style="display:flex;flex-wrap:wrap;gap:10px;">{secimler}</div>
  <div data-s="sonuc" style="margin-top:12px;padding:12px 14px;background:#fff;border:1px solid #e2e8f0;border-radius:8px;"></div>
  <div style="font-size:12px;color:#475569;margin-top:8px;">Sınamada gerçek oyunların {kapsama} kadarı verilen aralığa düştü (hedef %50). Çok yeni oyunlar ilk aylarında daha fazla ilgi topladığı için son yılın tahminleri yüksektir.</div>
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
    const uyari = n < 10
      ? '<span style="color:#b45309;font-weight:600;">Verimizde buna benzer yalnız ' + n + ' oyun var; tahmine az güvenin.</span>'
      : 'Verimizde buna benzer ' + sayi(n) + ' oyun var.';
    el("sonuc").innerHTML =
      '<div style="font-size:12.5px;color:#475569;">Beklenen tipik ilgi</div>' +
      '<div style="font-size:26px;font-weight:700;color:' + m.renk + ';">ayda ' + sayi(d[1]) + ' ' + m.birim + '</div>' +
      '<div>Benzer oyunların yaklaşık yarısı şu aralıkta: <b>' + sayi(d[0]) + ' – ' + sayi(d[2]) + '</b></div>' +
      '<div style="font-size:12.5px;color:#475569;margin-top:4px;">' + uyari + ' (aynı tür ve yayıncı grubu, ±1 yıl, ±$5)</div>';
  }}
  el("fiyat").value = {FIYATLAR.index(20)};
  el("magaza").addEventListener("change", magazaDegisti);
  ["fiyat", "yayinci", "yil", "tur"].forEach((ad) => el(ad).addEventListener("change", goster));
  magazaDegisti();
}})();
</script>
"""
