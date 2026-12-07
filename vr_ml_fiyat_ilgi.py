"""ML-3: Ücretli oyunlarda fiyat ve tür bazlı beklenen aylık ilgi (gözetimli regresyon).

İşlevler:
- fiyat_ilgi_compute(mq, sv) -> model karşılaştırmaları, fiyat-ilgi eğrileri ve tür tabloları
- fiyat_ilgi_figures(mq, sv, r) -> [egri_fig, karsilastirma_fig]
- fiyat_ilgi_text(r) -> [(mesaj, okuma, dikkat), (mesaj, okuma, dikkat)]
- fiyat_ilgi_tablo_html(r) -> özet HTML tablosu

Meta Quest ve Steam verileri ayrı ayrı modellenir; satır düzeyinde birleştirilmez.
İki veri setinde de doğrudan satış adedi bulunmadığından, satışın dolaylı göstergesi
olan aylık oyuncu ilgisi (aylık puan/yorum sayısı) hedeflenir.
"""

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from vr_style import NOTR, PLATFORM_RENK, VURGU, baslik, fmt_sayi, log_ticks, tr_tur

PLATFORMLAR = ("Meta Quest", "Steam")
_TOHUM = 42
_MIN_TUR_OYUN = 40
_FIYAT_IZGARASI = np.array([0.99, 2, 3, 5, 7, 9.99, 12, 15, 18, 20, 25, 30, 35, 40], dtype=float)
_UCUZ_BANT_FIYATLARI = np.array([0.99, 2.99, 4.99, 7.99, 9.99], dtype=float)
_UCUZ_BANT_ETIKET = "$0.99–$9.99"
_TABLO_FIYATLARI = (5, 10, 15, 20, 30)
_MAKS_GRAFIK_FIYAT = 40.0

_VITRIN_SUTUNLARI = {
    "Meta Quest": ("Screenshot_Count", "Promo_Videos_Count", "Desc_Chars"),
    "Steam": ("screenshot_count", "movie_count", "desc_chars"),
}
_GENEL_ETIKET = "Genel (tüm ücretli)"


def _gecerli_sayi(seri):
    sayi = pd.to_numeric(seri, errors="coerce").astype(float)
    return sayi.where(np.isfinite(sayi) & sayi.ge(0))


def _ucretli_hazirla(veri, platform):
    ekran, video, aciklama = _VITRIN_SUTUNLARI[platform]
    if platform == "Meta Quest":
        ek_satis = veri["Has_IAP"].astype("boolean").fillna(False).astype(float)
    else:
        dlc = _gecerli_sayi(veri["dlc_count"]).fillna(0.0)
        ek_satis = dlc.gt(0).astype(float)

    fiyat = _gecerli_sayi(veri["fiyat"])
    aylik = _gecerli_sayi(veri["aylik_populerlik"])
    ay_yasi = _gecerli_sayi(veri["ay_yasi"])
    tur_tr = veri["ana_tur"].replace("", pd.NA).map(tr_tur, na_action="ignore")

    tablo = pd.DataFrame({
        "baslik": veri["baslik"].astype(str),
        "fiyat": fiyat,
        "log_fiyat": np.log1p(fiyat),
        "aylik_populerlik": aylik,
        "y_log": np.log1p(aylik),
        "tur": tur_tr,
        "log_yas": np.log1p(ay_yasi),
        "log_portfoy": np.log1p(_gecerli_sayi(veri["yayinci_portfoy"]).fillna(1.0)),
        "ek_satis": ek_satis,
        "ekran_goruntusu": _gecerli_sayi(veri[ekran]).fillna(0.0),
        "video": _gecerli_sayi(veri[video]).fillna(0.0),
        "log_aciklama": np.log1p(_gecerli_sayi(veri[aciklama]).fillna(0.0)),
    })

    gecerli = tablo["fiyat"].gt(0) & tablo["aylik_populerlik"].notna() & tablo["tur"].notna() & tablo["log_yas"].notna()
    tablo = tablo.loc[gecerli].copy().reset_index(drop=True)

    sayilar = tablo["tur"].value_counts()
    ana_turler = [
        ad for ad, adet in sayilar.items()
        if ad != "Diğer" and adet >= _MIN_TUR_OYUN
    ]
    ana_turler.sort(key=lambda ad: (-int(sayilar[ad]), ad))
    tablo["tur_grubu"] = tablo["tur"].where(tablo["tur"].isin(ana_turler), "Diğer")
    return tablo, ana_turler


def _dogrusal_boru(sayisal_sutunlar, kategorik_sutunlar):
    parcalar = [
        ("fiyat_spline", Pipeline([
            ("spline", SplineTransformer(n_knots=4, degree=2, include_bias=False)),
            ("olcek", StandardScaler()),
        ]), ["log_fiyat"]),
        ("tur", OneHotEncoder(handle_unknown="ignore", sparse_output=False), kategorik_sutunlar),
    ]
    ek_sayisal = [s for s in sayisal_sutunlar if s != "log_fiyat"]
    if ek_sayisal:
        parcalar.append(("ek", StandardScaler(), ek_sayisal))
    return Pipeline([
        ("on", ColumnTransformer(parcalar)),
        ("model", Ridge(alpha=15.0)),
    ])


def _agac_boru(sayisal_sutunlar, kategorik_sutunlar, loss="squared_error", quantile=None):
    parcalar = [
        ("sayisal", "passthrough", sayisal_sutunlar),
        ("tur", OneHotEncoder(handle_unknown="ignore", sparse_output=False), kategorik_sutunlar),
    ]
    param = dict(
        loss=loss,
        max_depth=3,
        learning_rate=0.05,
        max_iter=150,
        min_samples_leaf=20,
        l2_regularization=1.5,
        random_state=_TOHUM,
    )
    if quantile is not None:
        param["quantile"] = quantile
    return Pipeline([
        ("on", ColumnTransformer(parcalar)),
        ("model", HistGradientBoostingRegressor(**param)),
    ])


def _cv_olcum(boru, X, y):
    kf = KFold(n_splits=5, shuffle=True, random_state=_TOHUM)
    sonuc = cross_validate(
        boru, X, y, cv=kf,
        scoring={"r2": "r2", "mae": "neg_mean_absolute_error"},
        n_jobs=1,
    )
    r2 = float(np.mean(sonuc["test_r2"]))
    mae_log = float(-np.mean(sonuc["test_mae"]))
    return {
        "r2": r2,
        "r2_yuzde": max(0.0, r2 * 100.0),
        "mae_log": mae_log,
        "kat_hatasi": float(np.exp(mae_log)),
    }


def _fiyat_araligi(fiyatlar):
    alt = float(np.quantile(fiyatlar, 0.05))
    ust = min(float(np.quantile(fiyatlar, 0.95)), _MAKS_GRAFIK_FIYAT)
    if ust <= alt + 2.0:
        alt = float(np.min(fiyatlar))
        ust = min(float(np.max(fiyatlar)), _MAKS_GRAFIK_FIYAT)
    return alt, ust


def _platform_hesapla(veri, platform):
    tablo, ana_turler = _ucretli_hazirla(veri, platform)
    y = tablo["y_log"].to_numpy()

    sade_sayisal = ["log_fiyat"]
    tam_sayisal = ["log_fiyat", "log_yas", "log_portfoy", "ek_satis", "ekran_goruntusu", "video", "log_aciklama"]
    kat = ["tur_grubu"]

    X_sade = tablo[[*sade_sayisal, *kat]]
    X_tam = tablo[[*tam_sayisal, *kat]]

    cv = {
        "sade_dogrusal": _cv_olcum(_dogrusal_boru(sade_sayisal, kat), X_sade, y),
        "sade_agac": _cv_olcum(_agac_boru(sade_sayisal, kat), X_sade, y),
        "tam_dogrusal": _cv_olcum(_dogrusal_boru(tam_sayisal, kat), X_tam, y),
        "tam_agac": _cv_olcum(_agac_boru(tam_sayisal, kat), X_tam, y),
    }

    # Fiyat -> beklenen aylık ilgi eğrileri (yalnız fiyat + tür modeliyle, tüm ücretli veride eğitilir)
    m_dogrusal = _dogrusal_boru(sade_sayisal, kat).fit(X_sade, y)
    m_q25 = _agac_boru(sade_sayisal, kat, loss="quantile", quantile=0.25).fit(X_sade, y)
    m_q50 = _agac_boru(sade_sayisal, kat, loss="quantile", quantile=0.50).fit(X_sade, y)
    m_q75 = _agac_boru(sade_sayisal, kat, loss="quantile", quantile=0.75).fit(X_sade, y)

    tur_agirliklari = tablo["tur_grubu"].value_counts(normalize=True)

    def _genel_tahmin(fiyat_dizisi):
        # Tür dağılımına göre ağırlıklı kısmi bağımlılık (genel bakış)
        log_f = np.log1p(fiyat_dizisi)
        toplam_d = np.zeros_like(log_f)
        toplam_25 = np.zeros_like(log_f)
        toplam_50 = np.zeros_like(log_f)
        toplam_75 = np.zeros_like(log_f)
        for tur_adi, agirlik in tur_agirliklari.items():
            xg = pd.DataFrame({"log_fiyat": log_f, "tur_grubu": tur_adi})
            toplam_d += agirlik * m_dogrusal.predict(xg)
            toplam_25 += agirlik * m_q25.predict(xg)
            toplam_50 += agirlik * m_q50.predict(xg)
            toplam_75 += agirlik * m_q75.predict(xg)
        return (
            np.maximum(np.expm1(toplam_d), 0.0),
            np.maximum(np.expm1(toplam_25), 0.0),
            np.maximum(np.expm1(toplam_50), 0.0),
            np.maximum(np.expm1(toplam_75), 0.0),
        )

    def _tur_tahmin(tur_adi, fiyat_dizisi):
        xg = pd.DataFrame({"log_fiyat": np.log1p(fiyat_dizisi), "tur_grubu": tur_adi})
        return (
            np.maximum(np.expm1(m_dogrusal.predict(xg)), 0.0),
            np.maximum(np.expm1(m_q25.predict(xg)), 0.0),
            np.maximum(np.expm1(m_q50.predict(xg)), 0.0),
            np.maximum(np.expm1(m_q75.predict(xg)), 0.0),
        )

    egriler = {}
    alt_g, ust_g = _fiyat_araligi(tablo["fiyat"].to_numpy())
    izg_g = _FIYAT_IZGARASI[(_FIYAT_IZGARASI >= max(0.99, alt_g - 1.0)) & (_FIYAT_IZGARASI <= ust_g + 1.0)]
    if len(izg_g) < 4:
        izg_g = _FIYAT_IZGARASI.copy()
    d_g, q25_g, q50_g, q75_g = _genel_tahmin(izg_g)
    egriler[_GENEL_ETIKET] = {
        "n": int(len(tablo)),
        "fiyatlar": izg_g.tolist(),
        "dogrusal": d_g.tolist(),
        "q25": q25_g.tolist(),
        "q50": q50_g.tolist(),
        "q75": q75_g.tolist(),
        "fiyat_alt": alt_g,
        "fiyat_ust": ust_g,
    }

    for tur_adi in ana_turler:
        alt_tablo = tablo.loc[tablo["tur_grubu"].eq(tur_adi)]
        alt_t, ust_t = _fiyat_araligi(alt_tablo["fiyat"].to_numpy())
        izg_t = _FIYAT_IZGARASI[(_FIYAT_IZGARASI >= max(0.99, alt_t - 1.0)) & (_FIYAT_IZGARASI <= ust_t + 1.0)]
        if len(izg_t) < 3:
            izg_t = np.linspace(max(0.99, alt_t), max(alt_t + 2.0, ust_t), 6)
        d_t, q25_t, q50_t, q75_t = _tur_tahmin(tur_adi, izg_t)
        egriler[tur_adi] = {
            "n": int(len(alt_tablo)),
            "fiyatlar": izg_t.tolist(),
            "dogrusal": d_t.tolist(),
            "q25": q25_t.tolist(),
            "q50": q50_t.tolist(),
            "q75": q75_t.tolist(),
            "fiyat_alt": alt_t,
            "fiyat_ust": ust_t,
        }

    # Sabit fiyat noktaları ($5, $10, $15, $20, $30) ve Ucuz ($0.99–$9.99) bandı için özet tablo
    tablo_satirlari = []
    fiyat_noktalari = np.array(_TABLO_FIYATLARI, dtype=float)
    for etiket in (_GENEL_ETIKET, *ana_turler):
        bilgi = egriler[etiket]
        alt_tablo = tablo if etiket == _GENEL_ETIKET else tablo.loc[tablo["tur_grubu"].eq(etiket)]
        ucuz_sayisi = int(((alt_tablo["fiyat"] >= 0.99) & (alt_tablo["fiyat"] <= 9.99)).sum())
        if etiket == _GENEL_ETIKET:
            _, t25, t50, t75 = _genel_tahmin(fiyat_noktalari)
            _, u25, u50, u75 = _genel_tahmin(_UCUZ_BANT_FIYATLARI)
        else:
            _, t25, t50, t75 = _tur_tahmin(etiket, fiyat_noktalari)
            _, u25, u50, u75 = _tur_tahmin(etiket, _UCUZ_BANT_FIYATLARI)
        degerler = {}
        if ucuz_sayisi >= 3 or bilgi["fiyat_alt"] <= 9.99:
            degerler[_UCUZ_BANT_ETIKET] = {
                "q25": float(np.median(u25)),
                "q50": float(np.median(u50)),
                "q75": float(np.median(u75)),
            }
        else:
            degerler[_UCUZ_BANT_ETIKET] = None
        for f, v25, v50, v75 in zip(_TABLO_FIYATLARI, t25, t50, t75):
            if bilgi["fiyat_alt"] - 1.5 <= f <= bilgi["fiyat_ust"] + 2.0:
                degerler[f] = {"q25": float(v25), "q50": float(v50), "q75": float(v75)}
            else:
                degerler[f] = None
        tablo_satirlari.append({
            "tur": etiket,
            "n": bilgi["n"],
            "degerler": degerler,
        })

    # Saçılım noktaları (gerçek ücretli oyunlar, grafikte arka plan için)
    noktalar = tablo.loc[tablo["fiyat"].le(_MAKS_GRAFIK_FIYAT), [
        "baslik", "fiyat", "aylik_populerlik", "tur_grubu",
    ]].copy()

    return {
        "n_ucretli": int(len(tablo)),
        "ana_turler": ana_turler,
        "cv": cv,
        "egriler": egriler,
        "tablo": tablo_satirlari,
        "noktalar": noktalar,
        "tipik_10": float(_genel_tahmin(np.array([10.0]))[2][0]),
        "tipik_25": float(_genel_tahmin(np.array([25.0]))[2][0]),
    }


def fiyat_ilgi_compute(mq, sv):
    """Her iki mağaza için fiyat -> beklenen aylık ilgi modellerini ayrı ayrı kurar."""
    with threadpool_limits(1):
        sonuc = {
            "Meta Quest": _platform_hesapla(mq, "Meta Quest"),
            "Steam": _platform_hesapla(sv, "Steam"),
        }
    mq_turler = sonuc["Meta Quest"]["ana_turler"]
    sv_turler = sonuc["Steam"]["ana_turler"]
    ortak = [t for t in mq_turler if t in sv_turler]
    sadece_mq = [t for t in mq_turler if t not in ortak]
    sadece_sv = [t for t in sv_turler if t not in ortak]
    sonuc["secenekler"] = [_GENEL_ETIKET, *ortak, *sadece_mq, *sadece_sv]
    sonuc["ortak_turler"] = ortak
    return sonuc


def _egri_basligi(r, secenek):
    mq_egri = r["Meta Quest"]["egriler"].get(secenek)
    sv_egri = r["Steam"]["egriler"].get(secenek)
    if secenek == _GENEL_ETIKET:
        mq10, mq25 = r["Meta Quest"]["tipik_10"], r["Meta Quest"]["tipik_25"]
        sv10, sv25 = r["Steam"]["tipik_10"], r["Steam"]["tipik_25"]
        return (
            f"Fiyat $10’dan $25’e çıkınca beklenen aylık ilgi Quest’te {fmt_sayi(mq10, 1)}→{fmt_sayi(mq25, 1)}, "
            f"Steam’de {fmt_sayi(sv10, 1)}→{fmt_sayi(sv25, 1)}",
            "Ücretli oyunlarda liste fiyatına göre modelin beklediği tipik aylık ilgi ve %25–%75 aralığı",
        )
    parcalar = []
    for p, bilgi in (("Quest’te", mq_egri), ("Steam’de", sv_egri)):
        if bilgi is not None:
            f_ilk, f_son = bilgi["fiyatlar"][0], bilgi["fiyatlar"][-1]
            v_ilk, v_son = bilgi["q50"][0], bilgi["q50"][-1]
            parcalar.append(f"{p} ${fmt_sayi(f_ilk, 0)}→${fmt_sayi(f_son, 0)} bandında {fmt_sayi(v_ilk, 1)}→{fmt_sayi(v_son, 1)}/ay")
    ozet = " · ".join(parcalar)
    return (
        f"{secenek} türünde fiyat–ilgi beklentisi: {ozet}",
        f"{secenek} ücretli oyunları için iki modelin tahmini ve %25–%75 belirsizlik bandı",
    )


def _egri_figuru(r):
    secenekler = r["secenekler"]
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Meta Quest · VR mağazası", "Steam · Genel PC oyun mağazası"),
        horizontal_spacing=0.09,
    )

    iz_gruplari = []  # her seçenek için eklenen iz indeksleri
    y_max = 10.0

    for s_idx, secenek in enumerate(secenekler):
        gorunur = s_idx == 0
        grup_indeksleri = []
        for col, platform in enumerate(PLATFORMLAR, 1):
            p_veri = r[platform]
            renk = PLATFORM_RENK[platform]
            egri = p_veri["egriler"].get(secenek)
            referans_mi = egri is None
            if referans_mi:
                egri = p_veri["egriler"][_GENEL_ETIKET]

            noktalar = p_veri["noktalar"]
            if secenek != _GENEL_ETIKET and not referans_mi:
                noktalar = noktalar.loc[noktalar["tur_grubu"].eq(secenek)]
            if len(noktalar) > 350:
                noktalar = noktalar.sample(n=350, random_state=_TOHUM)

            y_nokta = noktalar["aylik_populerlik"].clip(lower=0.08).to_numpy()
            if len(y_nokta):
                y_max = max(y_max, float(np.quantile(y_nokta, 0.99)))

            # 1. Arka plan gerçek oyun noktaları
            fig.add_trace(
                go.Scatter(
                    x=noktalar["fiyat"].to_numpy(),
                    y=y_nokta,
                    mode="markers",
                    name="Gerçek oyunlar",
                    showlegend=(col == 1 and s_idx == 0),
                    visible=gorunur,
                    marker=dict(
                        color=NOTR if referans_mi else renk,
                        size=5,
                        opacity=0.14 if referans_mi else 0.22,
                    ),
                    customdata=np.column_stack([
                        noktalar["baslik"].to_numpy(),
                        noktalar["tur_grubu"].to_numpy(),
                        [f"{fmt_sayi(v, 1)} / ay" for v in noktalar["aylik_populerlik"]],
                    ]),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        f"{platform} · %{{customdata[1]}}<br>"
                        "Fiyat: $%{x:.2f}<br>"
                        "Aylık ilgi: %{customdata[2]}<extra></extra>"
                    ),
                ),
                row=1, col=col,
            )
            grup_indeksleri.append(len(fig.data) - 1)

            f_x = np.array(egri["fiyatlar"], dtype=float)
            q25 = np.clip(np.array(egri["q25"], dtype=float), 0.08, None)
            q50 = np.clip(np.array(egri["q50"], dtype=float), 0.08, None)
            q75 = np.clip(np.array(egri["q75"], dtype=float), 0.08, None)
            dogrusal = np.clip(np.array(egri["dogrusal"], dtype=float), 0.08, None)

            band_renk = "rgba(148,163,184,0.18)" if referans_mi else (
                "rgba(37,99,235,0.18)" if platform == "Meta Quest" else "rgba(234,88,12,0.18)"
            )
            cizgi_renk = NOTR if referans_mi else renk

            # 2. %25-%75 tahmin bandı (üst sınır görünmez, alt sınır tonery)
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([f_x, f_x[::-1]]),
                    y=np.concatenate([q75, q25[::-1]]),
                    fill="toself",
                    fillcolor=band_renk,
                    line=dict(width=0),
                    name="Tipik aralık (%25–%75)",
                    showlegend=(col == 1 and s_idx == 0),
                    visible=gorunur,
                    hoverinfo="skip",
                ),
                row=1, col=col,
            )
            grup_indeksleri.append(len(fig.data) - 1)

            # 3. Ağaç topluluğu tipik beklenti eğrisi (q50)
            etiket_ana = "Referans: Genel beklenti" if referans_mi else "Beklenen tipik ilgi (ağaç modeli)"
            fig.add_trace(
                go.Scatter(
                    x=f_x,
                    y=q50,
                    mode="lines+markers",
                    name=etiket_ana,
                    showlegend=(col == 1 and s_idx == 0),
                    visible=gorunur,
                    line=dict(color=cizgi_renk, width=3.2, dash="dot" if referans_mi else "solid"),
                    marker=dict(size=6, color=cizgi_renk),
                    customdata=np.column_stack([
                        [fmt_sayi(v, 1) for v in q25],
                        [fmt_sayi(v, 1) for v in q50],
                        [fmt_sayi(v, 1) for v in q75],
                    ]),
                    hovertemplate=(
                        f"<b>{platform} · {'Genel (referans — bu türde oyun az)' if referans_mi else secenek}</b><br>"
                        "Liste fiyatı: $%{x:.2f}<br>"
                        "Beklenen tipik ilgi: <b>%{customdata[1]} / ay</b><br>"
                        "Tipik aralık (%25–%75): %{customdata[0]} – %{customdata[2]} / ay<extra></extra>"
                    ),
                ),
                row=1, col=col,
            )
            grup_indeksleri.append(len(fig.data) - 1)

            # 4. Doğrusal esnek model karşılaştırma eğrisi
            fig.add_trace(
                go.Scatter(
                    x=f_x,
                    y=dogrusal,
                    mode="lines",
                    name="Doğrusal esnek model",
                    showlegend=(col == 1 and s_idx == 0),
                    visible=gorunur,
                    line=dict(color="#0F172A", width=1.8, dash="dash"),
                    opacity=0.65 if not referans_mi else 0.35,
                    customdata=[fmt_sayi(v, 1) for v in dogrusal],
                    hovertemplate=(
                        f"{platform} · Doğrusal esnek model<br>"
                        "Liste fiyatı: $%{x:.2f}<br>"
                        "Tahmin: %{customdata} / ay<extra></extra>"
                    ),
                ),
                row=1, col=col,
            )
            grup_indeksleri.append(len(fig.data) - 1)

        iz_gruplari.append(grup_indeksleri)

    toplam_iz = len(fig.data)
    dugmeler = []
    for s_idx, secenek in enumerate(secenekler):
        vis = [False] * toplam_iz
        for idx in iz_gruplari[s_idx]:
            vis[idx] = True
        b_ana, b_alt = _egri_basligi(r, secenek)
        baslik_html = (
            f"<b>{escape(b_ana)}</b><br>"
            f"<span style='font-size:13px;color:#475569'>{escape(b_alt)}</span>"
        )
        mq_var = secenek in r["Meta Quest"]["egriler"]
        sv_var = secenek in r["Steam"]["egriler"]
        if secenek == _GENEL_ETIKET:
            etiket = secenek
        elif mq_var and sv_var:
            etiket = f"{secenek} (iki mağaza)"
        elif mq_var:
            etiket = f"{secenek} (Meta Quest)"
        else:
            etiket = f"{secenek} (Steam)"
        dugmeler.append(dict(
            label=etiket,
            method="update",
            args=[{"visible": vis}, {"title.text": baslik_html}],
        ))

    ilk_ana, ilk_alt = _egri_basligi(r, secenekler[0])
    baslik(fig, ilk_ana, ilk_alt)

    y_ayar = log_ticks(0.1, max(100.0, y_max * 1.3), "Aylık ilgi · puan veya yorum / ay")
    fig.update_yaxes(**y_ayar, row=1, col=1)
    fig.update_yaxes(**{**y_ayar, "title_text": ""}, row=1, col=2)
    fig.update_xaxes(title_text="Liste fiyatı (ABD doları)", tickprefix="$", range=[0, 42])
    for col in (1, 2):
        fig.add_vrect(
            x0=0.99, x1=9.99,
            fillcolor="rgba(16,185,129,0.06)", line_width=0, layer="below",
            annotation_text="Ucuz ($0.99–$9.99)", annotation_position="top left",
            annotation_font=dict(size=10.5, color="#047857"),
            row=1, col=col,
        )
    fig.update_layout(
        height=570,
        margin=dict(l=72, r=30, t=122, b=72),
        legend=dict(orientation="h", y=-0.16, x=0),
        updatemenus=[dict(
            type="dropdown",
            direction="down",
            x=0.0, xanchor="left",
            y=1.15, yanchor="top",
            bgcolor="#F8FAFC",
            bordercolor="#CBD5E1",
            font=dict(size=12),
            buttons=dugmeler,
        )],
    )
    return fig


def _karsilastirma_figuru(r):
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            "Modeller aylık ilgi farkının ne kadarını açıklıyor?",
            "Türlere göre $10 ve $25 fiyatta beklenen aylık ilgi",
        ),
        horizontal_spacing=0.14,
        column_widths=[0.46, 0.54],
    )

    # Sol panel: 2 model x 2 özellik seti x 2 mağaza CV açıklanan oran (%)
    kategoriler = [
        "Yalnız fiyat + tür<br>(Doğrusal model)",
        "Yalnız fiyat + tür<br>(Ağaç modeli)",
        "Fiyat + tür + vitrin/yaş<br>(Doğrusal model)",
        "Fiyat + tür + vitrin/yaş<br>(Ağaç modeli)",
    ]
    anahtarlar = ("sade_dogrusal", "sade_agac", "tam_dogrusal", "tam_agac")

    for platform in PLATFORMLAR:
        cv = r[platform]["cv"]
        degerler = [cv[k]["r2_yuzde"] for k in anahtarlar]
        katlar = [cv[k]["kat_hatasi"] for k in anahtarlar]
        fig.add_trace(
            go.Bar(
                name=platform,
                x=degerler,
                y=kategoriler,
                orientation="h",
                marker_color=PLATFORM_RENK[platform],
                text=[f"%{fmt_sayi(v, 1)}" for v in degerler],
                textposition="outside",
                customdata=[fmt_sayi(k, 1) for k in katlar],
                hovertemplate=(
                    f"<b>{platform}</b><br>%{{y}}<br>"
                    "Açıklanan pay: <b>%{text}</b><br>"
                    "Ortalama sapma: ~%{customdata} kat<extra></extra>"
                ),
            ),
            row=1, col=1,
        )

    # Sağ panel: Tür bazlı $10 vs $25 beklenen aylık ilgi (dumbbell)
    satirlar = []
    for platform in PLATFORMLAR:
        for s in r[platform]["tablo"]:
            if s["tur"] == _GENEL_ETIKET:
                continue
            v10 = s["degerler"].get(10)
            v25 = s["degerler"].get(20) if s["degerler"].get(30) is None else s["degerler"].get(30)
            f_ust = 20 if s["degerler"].get(30) is None else 30
            if v10 is not None and v25 is not None:
                satirlar.append({
                    "etiket": f"{s['tur']} ({'Quest' if platform == 'Meta Quest' else 'Steam'})",
                    "platform": platform,
                    "v10": v10["q50"],
                    "v_ust": v25["q50"],
                    "f_ust": f_ust,
                    "n": s["n"],
                })
    satirlar.sort(key=lambda x: x["v_ust"])

    for s in satirlar:
        renk = PLATFORM_RENK[s["platform"]]
        fig.add_trace(
            go.Scatter(
                x=[s["v10"], s["v_ust"]],
                y=[s["etiket"], s["etiket"]],
                mode="lines",
                line=dict(color=renk, width=2.5),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1, col=2,
        )

    fig.add_trace(
        go.Scatter(
            x=[s["v10"] for s in satirlar],
            y=[s["etiket"] for s in satirlar],
            mode="markers",
            name="$10 liste fiyatı",
            marker=dict(color="white", size=9, line=dict(color="#0F172A", width=2)),
            customdata=[[s["n"], fmt_sayi(s["v10"], 1)] for s in satirlar],
            hovertemplate="<b>%{y}</b> (%{customdata[0]} oyun)<br>$10 beklenen ilgi: <b>%{customdata[1]} / ay</b><extra></extra>",
        ),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[s["v_ust"] for s in satirlar],
            y=[s["etiket"] for s in satirlar],
            mode="markers",
            name="Üst fiyat ($20–$30)",
            marker=dict(color=[PLATFORM_RENK[s["platform"]] for s in satirlar], size=10),
            customdata=[[s["n"], s["f_ust"], fmt_sayi(s["v_ust"], 1)] for s in satirlar],
            hovertemplate="<b>%{y}</b> (%{customdata[0]} oyun)<br>$%{customdata[1]} beklenen ilgi: <b>%{customdata[2]} / ay</b><extra></extra>",
        ),
        row=1, col=2,
    )

    mq_sade = r["Meta Quest"]["cv"]["sade_agac"]["r2_yuzde"]
    mq_tam = r["Meta Quest"]["cv"]["tam_agac"]["r2_yuzde"]
    sv_sade = r["Steam"]["cv"]["sade_agac"]["r2_yuzde"]
    sv_tam = r["Steam"]["cv"]["tam_agac"]["r2_yuzde"]
    baslik(
        fig,
        f"Fiyat ve tür tek başına ilginin Quest’te %{fmt_sayi(mq_sade, 0)}, Steam’de %{fmt_sayi(sv_sade, 0)} payını açıklıyor",
        f"Yaş, vitrin ve yayıncı eklenince açıklanan pay Quest’te %{fmt_sayi(mq_tam, 0)}, Steam’de %{fmt_sayi(sv_tam, 0)} düzeyine çıkıyor",
    )

    maks_x = max([s["v_ust"] for s in satirlar] + [10.0])
    fig.update_xaxes(title_text="Açıklanan pay (%)", range=[0, 58], row=1, col=1)
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_xaxes(title_text="Beklenen tipik aylık ilgi (puan veya yorum / ay)", range=[0, maks_x * 1.18], row=1, col=2)
    fig.update_layout(
        height=550,
        barmode="group",
        margin=dict(l=155, r=30, t=95, b=70),
        legend=dict(orientation="h", y=-0.16, x=0),
    )
    return fig


def fiyat_ilgi_figures(mq, sv, r):
    """ML-3 için iki etkileşimli Plotly figürü döndürür."""
    return [_egri_figuru(r), _karsilastirma_figuru(r)]


def fiyat_ilgi_text(r):
    """İki grafik için (ana mesaj, nasıl okunur, dikkat) üçlülerini döndürür."""
    mq10, mq25 = r["Meta Quest"]["tipik_10"], r["Meta Quest"]["tipik_25"]
    sv10, sv25 = r["Steam"]["tipik_10"], r["Steam"]["tipik_25"]
    mq_kat = mq25 / mq10 if mq10 > 0 else 0.0
    sv_kat = sv25 / sv10 if sv10 > 0 else 0.0

    mesaj_1 = (
        f"Ücretli oyunlarda liste fiyatı $10’dan $25’e çıktığında tipik oyunun beklenen aylık ilgisi "
        f"Meta Quest’te aylık <b>{fmt_sayi(mq10, 1)}</b> puandan <b>{fmt_sayi(mq25, 1)}</b> puana "
        f"(<b>{fmt_sayi(mq_kat, 1)} kat</b>), Steam’de ise aylık <b>{fmt_sayi(sv10, 1)}</b> yorumdan "
        f"<b>{fmt_sayi(sv25, 1)}</b> yoruma (<b>{fmt_sayi(sv_kat, 1)} kat</b>) çıkıyor. "
        f"<b>Yani:</b> iki mağazada da üst fiyat bandındaki oyunlar daha çok ilgi topluyor; "
        f"ancak her fiyattaki geniş aralık, tek başına fiyatın başarıyı garantilemediğini gösteriyor."
    )
    okuma_1 = (
        "Üstteki menüden genel bakış veya tek tek ana türler seçilebilir; kalın çizgi ağaç modelinin "
        "(HistGradientBoosting), kesikli çizgi doğrusal esnek modelin (Ridge) tahminidir. "
        "Gölgeli şerit benzer fiyattaki oyunların ortadaki yarısını (%25–%75) gösterir."
    )
    dikkat_1 = (
        "İki veri setinde de doğrudan satış adedi yoktur; aylık puan/yorum sayısı satışın dolaylı "
        "göstergesidir ve yüksek fiyat yüksek ilgiye neden olmaz, büyük yapımlar zaten pahalı çıkar."
    )

    mq_sade = r["Meta Quest"]["cv"]["sade_agac"]["r2_yuzde"]
    mq_tam = r["Meta Quest"]["cv"]["tam_agac"]["r2_yuzde"]
    sv_sade = r["Steam"]["cv"]["sade_agac"]["r2_yuzde"]
    sv_tam = r["Steam"]["cv"]["tam_agac"]["r2_yuzde"]
    mq_hata = r["Meta Quest"]["cv"]["tam_agac"]["kat_hatasi"]
    sv_hata = r["Steam"]["cv"]["tam_agac"]["kat_hatasi"]

    mesaj_2 = (
        f"Yalnız fiyat ve tür, aylık ilgi farklarının Meta Quest’te <b>%{fmt_sayi(mq_sade, 1)}</b>, "
        f"Steam’de <b>%{fmt_sayi(sv_sade, 1)}</b> payını açıklıyor; vitrin, yaş ve yayıncı büyüklüğü eklenince "
        f"bu oran Quest’te <b>%{fmt_sayi(mq_tam, 1)}</b>, Steam’de <b>%{fmt_sayi(sv_tam, 1)}</b> düzeyine yükseliyor "
        f"(ortalama sapma <b>{fmt_sayi(mq_hata, 1)}–{fmt_sayi(sv_hata, 1)} kat</b>). "
        f"<b>Yani:</b> bir oyunun ne kadar ilgi göreceğini yalnızca fiyat etiketi değil, yayıncı gücü, "
        f"tür ve mağaza vitrini birlikte belirliyor."
    )
    okuma_2 = (
        "Solda iki modelin 5 katlı çapraz doğrulama (CV) başarısı (R² yüzdesi), sağda ise her türde "
        "$10 ile üst fiyat bandı ($20–$30) arasındaki beklenen aylık ilgi artışı görülüyor."
    )
    dikkat_2 = (
        "Steam verisi tüm mağaza değil, en görünür dilimden rastgele seçilen 2.000 VR dışı oyundur; "
        "az oyunlu türler ve $40 üstü uç fiyatlar dışarıda bırakıldı."
    )
    return [(mesaj_1, okuma_1, dikkat_1), (mesaj_2, okuma_2, dikkat_2)]


def fiyat_ilgi_tablo_html(r):
    """Genel ve ana türler için sabit fiyat noktalarında beklenen aylık ilgi tablosu."""
    kolonlar = (_UCUZ_BANT_ETIKET, *_TABLO_FIYATLARI)
    basliklar = "".join(
        f"<th>{f}</th>" if isinstance(f, str) else f"<th>${f}</th>"
        for f in kolonlar
    )
    bolumler = []
    for platform in PLATFORMLAR:
        renk = PLATFORM_RENK[platform]
        birim = "puan/ay" if platform == "Meta Quest" else "yorum/ay"
        satir_html = []
        for s in r[platform]["tablo"]:
            kalin = s["tur"] == _GENEL_ETIKET
            hucreler = []
            for f in kolonlar:
                d = s["degerler"][f]
                if d is None:
                    hucreler.append('<td style="color:#94A3B8">—</td>')
                else:
                    hucreler.append(
                        f'<td><strong>{fmt_sayi(d["q50"], 1)}</strong> '
                        f'<span style="color:#64748B;font-size:12px">'
                        f'({fmt_sayi(d["q25"], 1)}–{fmt_sayi(d["q75"], 1)})</span></td>'
                    )
            arka = "background:#F8FAFC;font-weight:600;" if kalin else ""
            satir_html.append(
                f'<tr style="{arka}"><td>{escape(s["tur"])}</td>'
                f'<td>{fmt_sayi(s["n"], 0)}</td>{"".join(hucreler)}</tr>'
            )
        bolumler.append(
            f'<div style="margin:12px 0;overflow-x:auto">'
            f'<h4 style="margin:0 0 6px;color:{renk}">{platform} · Beklenen tipik aylık ilgi ({birim}, parantez içi %25–%75 aralığı)</h4>'
            f'<table style="width:100%;border-collapse:collapse;font-size:13.5px">'
            f'<thead><tr style="background:#F1F5F9;text-align:left">'
            f'<th>Tür</th><th>Ücretli oyun</th>{basliklar}</tr></thead>'
            f'<tbody>{"".join(satir_html)}</tbody></table></div>'
        )
    return (
        '<section style="font-family:Inter, Segoe UI, sans-serif;color:#0F172A;'
        'background:#FFFFFF;border:1px solid #E2E8F0;border-radius:8px;padding:14px 16px;margin:10px 0">'
        '<h3 style="margin:0 0 4px;font-size:17px">Fiyat noktalarına göre beklenen aylık ilgi özeti</h3>'
        '<p style="margin:0 0 8px;color:#475569;font-size:13px">'
        'Değerler ağaç topluluğu modelinin (Quantile Gradient Boosting) tahminidir. '
        'Bir türde yeterli veri bulunmayan fiyat aralıkları “—” ile gösterilmiştir.</p>'
        f'{"".join(bolumler)}</section>'
    )
