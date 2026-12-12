"""VR notebook'u için Soru 1–5 hesapları, Plotly figürleri ve Türkçe anlatım."""

from html import escape
import json
from math import erfc, log10, sqrt
from uuid import uuid4

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from vr_lib import FIYAT_KATMANLARI, bootstrap_ci
from vr_style import ETIKET, NOTR, PLATFORM_RENK, VURGU, baslik, log_ticks, tr_tur

QUEST, STEAM = "Meta Quest", "Steam"
PLATFORMLAR = (QUEST, STEAM)
STEAM_NOTU = "Meta Quest verisi en az 7 puan almış oyunları, Steam örneklemi ise aramada öne çıkan oyunların bir bölümünü kapsar."
KALITE_ADI = {QUEST: "Yıldız puanı (1–5)", STEAM: "Olumlu yorum oranı (%)"}
ILGI_ADI = {QUEST: "Puan sayısı", STEAM: "Yorum sayısı"}
Q3_GRUPLAR = ("ucretsiz_tumu", "ucretsiz_ilk10", "ucretli_tumu", "ucretli_ilk10")
Q3_GRUP_ADI = {
    "ucretsiz_tumu": "Tipik ücretsiz oyunlar",
    "ucretsiz_ilk10": "İlk %10’daki ücretsiz oyunlar",
    "ucretli_tumu": "Ücretli oyunlar (genel)",
    "ucretli_ilk10": "İlk %10’daki ücretli oyunlar",
}
Q3_EKSEN_ADI = {
    "ucretsiz_tumu": "Tipik ücretsiz<br>oyunlar",
    "ucretsiz_ilk10": "İlk %10’daki<br>ücretsiz oyunlar",
    "ucretli_tumu": "Ücretli oyunlar<br>(genel · tümü)",
    "ucretli_ilk10": "İlk %10’daki<br>ücretli oyunlar",
}
Q3_EN_AZ_OYUN = 10
ILK_ON = 10


def _sayi(deger, basamak=2):
    """Hover için kısaltmasız, Türkçe binlik ve ondalık ayırıcı."""
    metin = f"{deger:,.{basamak}f}"
    if basamak:
        metin = metin.rstrip("0").rstrip(".")
    return metin.translate(str.maketrans(",.", ".,"))


def _kisa_sayi(deger):
    if abs(deger) >= 1_000_000:
        return f"{_sayi(deger / 1_000_000, 1)} milyon"
    if abs(deger) >= 1_000:
        return f"{_sayi(deger / 1_000, 1)} bin"
    return _sayi(deger, 0)


def _kalite_degeri(platform, deger):
    return deger if platform == QUEST else deger * 100


def _kalite_metni(platform, deger, basamak=2):
    metin = _sayi(_kalite_degeri(platform, deger), basamak)
    return metin if platform == QUEST else f"%{metin}"


def _veriler(mq, sv):
    return ((QUEST, mq), (STEAM, sv))


def _yer(platform):
    return "Meta Quest’te" if platform == QUEST else "Steam’de"


def _fig_baslik(fig, mesaj, alt):
    sonuc = mesaj.split(" <b>Yani:</b>", 1)[0]
    return baslik(fig, sonuc.replace("<b>", "").replace("</b>", ""), alt)


def _ok(fig, x, y, metin, **ayar):
    fig.add_annotation(**dict(
        dict(x=x, y=y, text=metin, showarrow=True, arrowhead=2, arrowcolor=NOTR,
             ax=45, ay=-35, bgcolor="rgba(255,255,255,0.94)", borderpad=3),
        **ayar,
    ))


def _menu(fig, secenekler):
    fig.update_layout(updatemenus=[dict(
        buttons=secenekler, x=1, xanchor="right", y=1.02, yanchor="bottom",
    )])


def q1_compute(mq, sv):
    """Eşiklere ulaşan oyun sayısını ve dört grubun Lorenz eğrisini hesaplar."""
    esikler = (50, 80)
    adetler, egriler = {}, {}
    for platform, veri in _veriler(mq, sv):
        deger = np.sort(veri["populerlik"].dropna().to_numpy(dtype=float))
        adetler[platform] = {
            pay: int(np.searchsorted(np.cumsum(deger[::-1]), deger.sum() * pay / 100) + 1)
            if deger.sum() else 0
            for pay in esikler
        }
        for grup, ucretsiz in (("Ücretsiz", True), ("Ücretli", False)):
            maske = veri["ucretsiz"].eq(ucretsiz)
            deger = np.sort(veri.loc[maske.fillna(False), "populerlik"].dropna().to_numpy(dtype=float))
            n, toplam = len(deger), deger.sum()
            if not n or not toplam:
                continue
            x = np.linspace(0, 100, n + 1)
            y = np.r_[0, np.cumsum(deger) * 100 / toplam]
            gini = 2 * np.dot(np.arange(1, n + 1), deger) / (n * toplam) - (n + 1) / n
            egriler[platform, grup] = dict(x=x.tolist(), y=y.tolist(), gini=float(gini), n=n)
    katalog_adetleri = {platform: len(veri) for platform, veri in _veriler(mq, sv)}
    return dict(esikler=esikler, adetler=adetler, egriler=egriler, katalog_adetleri=katalog_adetleri)


def q1_text(r):
    esik = r["esikler"][0]
    q, s = (r["adetler"][p][esik] for p in PLATFORMLAR)
    q_toplam, s_toplam = (r["katalog_adetleri"][p] for p in PLATFORMLAR)
    q_pay, s_pay = (100 * adet / toplam if toplam else 0
                   for adet, toplam in ((q, q_toplam), (s, s_toplam)))
    yorum = (
        "Meta Quest’te rakip analizine en çok puanlanan oyunlarla başlayın, çünkü ilgi Steam örneklemine göre "
        "kataloğun daha küçük bir bölümünde toplanıyor."
        if 0 < q_pay < s_pay else
        "Rakipleri incelerken toplam ilginin katalogdaki oyunların ne kadarına yayıldığına bakın."
    )
    return (
        f"Toplam ilginin <b>%{esik}</b>’si Meta Quest’te <b>{_sayi(q, 0)} oyunda (%{_sayi(q_pay, 1)})</b>, "
        f"Steam örnekleminde <b>{_sayi(s, 0)} oyunda (%{_sayi(s_pay, 1)})</b> toplanıyor. "
        f"<b>Yani:</b> {yorum}",
        "Çubuklar belirli bir ilgi payına ulaşmak için gereken oyun sayısını gösterir. "
        "Eğri eşitlik çizgisinden uzaklaştıkça ilgi daha az oyunda toplanır.",
        STEAM_NOTU,
    )


def q1_figures(mq, sv, r):
    fig = go.Figure()
    etiketler = [f"İlginin %{pay}’{'si' if pay == 50 else 'i'}" for pay in r["esikler"]]
    for platform in PLATFORMLAR:
        adetler = [r["adetler"][platform][pay] for pay in r["esikler"]]
        fig.add_bar(
            x=adetler, y=etiketler, orientation="h", name=platform,
            marker_color=PLATFORM_RENK[platform],
            customdata=[_sayi(n) for n in adetler], text=[_sayi(n) for n in adetler],
            textposition="outside", cliponaxis=False,
            hovertemplate=f"<b>{platform}</b><br>%{{y}}<br>%{{customdata}} oyun<extra></extra>",
        )
    _ok(fig, max(r["adetler"][p][50] for p in PLATFORMLAR), etiketler[0],
        "İlginin yarısı", ax=48, ay=-49)
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=-0.22),
                      xaxis_title="Gereken oyun sayısı", margin=dict(b=100))
    fig.update_yaxes(autorange="reversed")
    en_cok = max(n for adetler in r["adetler"].values() for n in adetler.values())
    fig.update_xaxes(tickformat=",.0f", range=[0, max(1, en_cok * 1.15)])
    _fig_baslik(fig, q1_text(r)[0], "Meta Quest’te puan sayısı, Steam’de yorum sayısı")

    lorenz = go.Figure(go.Scatter(
        x=[0, 100], y=[0, 100], mode="lines", name="Tam eşitlik",
        line=dict(color=NOTR, dash="dot"), hoverinfo="skip",
    ))
    ucretli_renk = {"Meta Quest": "#7C3AED", "Steam": "#16A34A"}
    for (platform, grup), deger in r["egriler"].items():
        renk = PLATFORM_RENK[platform] if grup == "Ücretsiz" else ucretli_renk.get(platform, PLATFORM_RENK[platform])
        lorenz.add_scatter(
            x=deger["x"], y=deger["y"], mode="lines", name=f"{platform} · {grup}",
            line=dict(color=renk, width=3, dash="solid" if grup == "Ücretsiz" else "dash"),
            meta=f"{platform} · {grup}",
            hovertemplate="<b>%{meta}</b><br>Oyun payı: %{x:.1f}%"
                          "<br>İlgi payı: %{y:.1f}%<extra></extra>",
        )
    mesaj = "Oyun gruplarında ilgi eşit dağılmıyor."
    if r["egriler"]:
        (platform, grup), deger = max(r["egriler"].items(), key=lambda oge: oge[1]["gini"])
        grup_ifadesi = {"Ücretsiz": "ücretsiz", "Ücretli": "ücretli"}
        yakin = [
            f"{_yer(p)} {grup_ifadesi[g]}"
            for (p, g), v in sorted(r["egriler"].items(), key=lambda oge: -oge[1]["gini"])
            if round(v["gini"], 2) == round(deger["gini"], 2)
        ]
        yogunlasma = "benzer düzeyde yoğunlaşıyor" if len(yakin) > 1 else "yoğunlaşıyor"
        mesaj = f"İlgi en çok {' ve '.join(yakin)} oyunlarda {yogunlasma}."
        orta = deger["n"] // 2
        _ok(lorenz, deger["x"][orta], deger["y"][orta], f"{platform} · {grup}")
    lorenz.update_xaxes(title_text="En az ilgi görenden başlayarak oyunların toplam payı (%)", range=[0, 100])
    lorenz.update_yaxes(title_text="Toplam ilginin birikimli payı (%)", range=[0, 100])
    lorenz.update_layout(legend=dict(orientation="h", y=-0.23), margin=dict(b=105))
    _fig_baslik(lorenz, mesaj, "Her mağazada ücretsiz ve ücretli oyunların ilgi dağılımı")
    return [fig, lorenz]


def _huni_sinirlari(platform, merkez, n):
    """Ortak ortalama varsayımı altında sınırlı puanlar için Hoeffding bandı."""
    alt, ust = (1, 5) if platform == QUEST else (0, 1)
    yaricap = (ust - alt) * np.sqrt(np.log(2 / 0.05) / (2 * n))
    return np.maximum(alt, merkez - yaricap), np.minimum(ust, merkez + yaricap)


def q2_compute(mq, sv):
    """Referans hunisi ve platform ortalamasına yaklaştırılmış ilk on sıralama."""
    sonuc = {}
    for platform, veri in _veriler(mq, sv):
        tablo = veri.loc[veri["populerlik"].gt(0), ["baslik", "populerlik", "kalite"]]
        tablo = tablo.dropna(subset=["kalite"]).reset_index(drop=True)
        if tablo.empty:
            continue
        n = tablo["populerlik"].to_numpy(dtype=int)
        merkez = float(tablo["kalite"].mean())
        agirlik = float(veri["populerlik"].median())
        kalite = tablo["kalite"].to_numpy(dtype=float)
        tablo["duzeltilmis"] = (n * kalite + agirlik * merkez) / (n + agirlik)
        alt, ust = _huni_sinirlari(platform, merkez, n)
        tablo["konum"] = np.select(
            [kalite < alt - 1e-9, kalite > ust + 1e-9],
            ["Altında", "Üstünde"], default="İçinde",
        )
        ham = tablo.sort_values(["kalite", "populerlik", "baslik"], ascending=[False, False, True])
        yeni = tablo.sort_values(["duzeltilmis", "populerlik", "baslik"], ascending=[False, False, True])
        ham_sira = {i: j for j, i in enumerate(ham.head(ILK_ON).index, 1)}
        yeni_sira = {i: j for j, i in enumerate(yeni.head(ILK_ON).index, 1)}
        ilk_on = [
            dict(tablo.loc[i], ham_sira=ham_sira.get(i), yeni_sira=yeni_sira.get(i))
            for i in dict.fromkeys([*ham_sira, *yeni_sira])
        ]
        iz = np.unique(np.r_[np.geomspace(n.min(), n.max(), 350).round().astype(int), n])
        alt, ust = _huni_sinirlari(platform, merkez, iz)
        disarida = tablo["konum"].ne("İçinde")
        en_belirgin = int(tablo.loc[disarida, "populerlik"].idxmax()) if disarida.any() else None
        sonuc[platform] = dict(
            oyunlar=tablo.to_dict("records"), ilk_on=ilk_on,
            degisen=len(yeni_sira.keys() - ham_sira.keys()), merkez=merkez, agirlik=agirlik,
            ham_ortalama=float(ham.head(ILK_ON)["populerlik"].mean()),
            yeni_ortalama=float(yeni.head(ILK_ON)["populerlik"].mean()),
            bant=dict(n=iz.tolist(), alt=alt.tolist(), ust=ust.tolist()),
            disarida=int(disarida.sum()), en_belirgin=en_belirgin,
        )
    return sonuc


def q2_text(r):
    ortalamalar = [
        f"{_yer(p)} <b>{_kisa_sayi(r[p]['ham_ortalama'])}</b> yerine <b>{_kisa_sayi(r[p]['yeni_ortalama'])}</b>"
        for p in PLATFORMLAR if p in r
    ]
    return (
        (f"Değerlendirme sayısı da hesaba katılınca ilk <b>{ILK_ON}</b> oyunun ortalama değerlendirme sayısı "
         f"{' ve '.join(ortalamalar)} oluyor. "
         "<b>Yani:</b> Oyun seçerken Meta Quest’te yıldızların yanında puan sayısına, Steam’de olumlu yorum oranının yanında yorum sayısına da bakın.")
        if ortalamalar else "Sıralama için puan verisi bulunamadı. <b>Yani:</b> İki mağazada da puanları karşılaştırmak için oyuncu değerlendirmesi gerekir.",
        "Değerlendirme sayısı arttıkça puan grafiğindeki bant daralır. "
        f"Sıralama grafiği az değerlendirmeli oyunların puanı mağaza ortalamasına yaklaştırılınca ilk {ILK_ON} sıranın nasıl değiştiğini gösterir.",
        "Meta Quest’te yıldız ortalamasına, Steam’de ise örneklemdeki oyunların olumlu yorum oranına bakıyoruz.",
    )


def _q2_huni(r):
    fig = go.Figure()
    secimler = []
    for platform, veri in r.items():
        baslangic = len(fig.data)
        gorunur = not secimler
        renk = PLATFORM_RENK[platform]
        ilgi = ILGI_ADI[platform]
        b = veri["bant"]
        for sinir in ("alt", "ust"):
            fig.add_scatter(
                x=b["n"], y=[_kalite_degeri(platform, deger) for deger in b[sinir]],
                mode="lines", name="%95 referans bandı", visible=gorunur,
                line=dict(color=renk, width=1), fill="tonexty" if sinir == "ust" else None,
                fillcolor="rgba(148,163,184,0.23)", showlegend=sinir == "ust", hoverinfo="skip",
            )
        for konum, ad, nokta_renk, boyut in (
            ("İçinde", "Bandın içinde", NOTR, 5),
            ("Altında", "Bandın altında", "#7C3AED", 7),
            ("Üstünde", "Bandın üstünde", VURGU, 7),
        ):
            oyunlar = [o for o in veri["oyunlar"] if o["konum"] == konum]
            fig.add_scattergl(
                x=[o["populerlik"] for o in oyunlar],
                y=[_kalite_degeri(platform, o["kalite"]) for o in oyunlar],
                text=[escape(str(o["baslik"])) for o in oyunlar],
                customdata=[[_sayi(o["populerlik"]), _kalite_metni(platform, o["kalite"])] for o in oyunlar],
                mode="markers", name=ad, visible=gorunur,
                marker=dict(color=nokta_renk, size=boyut, opacity=0.66),
                hovertemplate=f"<b>%{{text}}</b><br>{platform}"
                              f"<br>{ilgi}: %{{customdata[0]}}<br>{KALITE_ADI[platform]}: %{{customdata[1]}}<extra></extra>",
            )
        xaxis = log_ticks(b["n"][0], b["n"][-1], ilgi)
        xaxis["range"] = [log10(b["n"][0]) - 0.05, log10(b["n"][-1]) + 0.05]
        xaxis["title"] = dict(text=xaxis.pop("title_text"))
        yaxis = dict(title=dict(text=KALITE_ADI[platform]), range=[0.9, 5.1] if platform == QUEST else [-2, 102])
        merkez = _kalite_degeri(platform, veri["merkez"])
        annotation = go.Figure()
        i = veri["en_belirgin"]
        if i is not None:
            o = veri["oyunlar"][i]
            _ok(annotation, log10(o["populerlik"]), _kalite_degeri(platform, o["kalite"]),
                escape(str(o["baslik"])), ax=-86, ay=36)
        yuksek = [o for o in veri["oyunlar"] if o["kalite"] == (5 if platform == QUEST else 1)]
        if yuksek:
            o = min(yuksek, key=lambda oyun: oyun["populerlik"])
            _ok(annotation, log10(o["populerlik"]), _kalite_degeri(platform, o["kalite"]),
                f"Tam puan · {ilgi} {_sayi(o['populerlik'])}", ax=62, ay=33)
        if yuksek:
            adet = _sayi(o["populerlik"])
            mesaj = (
                f"{_yer(platform)} {adet} değerlendirmeyle tam yıldız puanı alan oyun var."
                if platform == QUEST else f"{_yer(platform)} aldığı {adet} yorumun tamamı olumlu olan oyun var."
            )
        else:
            mesaj = f"{_yer(platform)} {_kisa_sayi(veri['disarida'])} oyun bandın dışında kalıyor."
        title = _fig_baslik(go.Figure(), mesaj, "Değerlendirme sayısına göre oyun puanları").layout.title
        secimler.append((platform, baslangic, len(fig.data), dict(
            xaxis=xaxis, yaxis=yaxis, title=title.to_plotly_json(),
            annotations=[a.to_plotly_json() for a in annotation.layout.annotations],
            shapes=[dict(type="line", xref="paper", x0=0, x1=1, y0=merkez, y1=merkez,
                         line=dict(color=renk, dash="dot"))],
        )))
    if secimler:
        fig.update_layout(**secimler[0][3])
        _menu(fig, [dict(label=p, method="update", args=[
            dict(visible=[a <= j < b for j in range(len(fig.data))]), layout,
        ]) for p, a, b, layout in secimler])
    else:
        _fig_baslik(fig, q2_text(r)[0], "Kişi sayısına göre oyun puanları")
    return fig


def _q2_egim(r):
    fig = go.Figure()
    secimler = []
    alt_baslik = "İki listede de yer alan oyunları çizgiler birbirine bağlar"
    for platform, veri in r.items():
        baslangic = len(fig.data)
        for oyun in veri["ilk_on"]:
            ham, yeni = oyun["ham_sira"], oyun["yeni_sira"]
            renk = PLATFORM_RENK[platform] if ham and yeni else VURGU if yeni else NOTR
            ad = str(oyun["baslik"])
            kisa_ad = escape(ad if len(ad) <= 24 else ad[:23].rstrip() + "…")
            bilgi = [escape(ad), _sayi(oyun["populerlik"]), _kalite_metni(platform, oyun["kalite"]),
                     _kalite_metni(platform, oyun["duzeltilmis"])]
            if ham and yeni:
                x, y, etiket = [0, 1], [ham, yeni], [kisa_ad, kisa_ad]
            elif ham:
                x, y, etiket = [0, 0.23], [ham, ham], [kisa_ad, ""]
            else:
                x, y, etiket = [0.77, 1], [yeni, yeni], ["", kisa_ad]
            fig.add_scatter(
                x=x, y=y,
                mode="lines+markers+text", showlegend=False, visible=not secimler,
                text=etiket, cliponaxis=False,
                textposition=["middle left", "middle right"], textfont=dict(size=10),
                line=dict(color=renk, width=1.6), marker=dict(size=6),
                customdata=[bilgi, bilgi],
                hovertemplate=f"<b>%{{customdata[0]}}</b><br>{platform}<br>{ILGI_ADI[platform]}: %{{customdata[1]}}"
                              "<br>Ham puan: %{customdata[2]}"
                              "<br>Düzeltilmiş puan: %{customdata[3]}<extra></extra>",
            )
        ham_oy = _kisa_sayi(veri["ham_ortalama"])
        yeni_oy = _kisa_sayi(veri["yeni_ortalama"])
        annotation = dict(x=0.5, y=1.09, xref="paper", yref="paper", showarrow=False,
                          text=f"Ortalama değerlendirme sayısı {ham_oy} → {yeni_oy}")
        mesaj = (
            f"{_yer(platform)} değerlendirme sayısı hesaba katılınca ilk {ILK_ON} sıraya {veri['degisen']} yeni oyun giriyor."
            if veri["degisen"] else f"{_yer(platform)} ilk {ILK_ON} sırada aynı oyunlar kalıyor."
        )
        title = _fig_baslik(go.Figure(), mesaj, alt_baslik).layout.title.to_plotly_json()
        secimler.append((platform, baslangic, len(fig.data), dict(title=title, annotations=[annotation])))
    fig.update_layout(
        xaxis=dict(tickvals=[0, 1], ticktext=["Ham puan sırası", "Düzeltilmiş puan sırası"], range=[-0.87, 1.87]),
        yaxis=dict(title="Sıra", range=[ILK_ON + 0.7, 0.3], dtick=1),
        margin=dict(t=140),
    )
    if secimler:
        fig.update_layout(**secimler[0][3])
        _menu(fig, [dict(label=p, method="update", args=[
            dict(visible=[a <= j < b for j in range(len(fig.data))]), layout,
        ]) for p, a, b, layout in secimler])
        return fig
    return _fig_baslik(fig, "Sıralama için puan verisi bulunamadı.", alt_baslik)


def q2_figures(mq, sv, r):
    return [_q2_huni(r), _q2_egim(r)]


def q2_oyun_arama_html(hedef_id=None):
    """Soru 2 dağılım grafiğinde oyun adına göre mevcut noktayı bulup hover açan arama kutusu."""
    kok_id = f"vr-q2-arama-{uuid4().hex[:8]}"
    hedef_js = json.dumps(hedef_id)
    return f"""
<div id="{kok_id}" style="position:relative;margin:10px 0 12px;padding:12px 14px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;font:14px/1.45 Inter,'Segoe UI',sans-serif;color:#0f172a;">
  <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
    <label for="{kok_id}-girdi" style="font-weight:600;color:#1e293b;">Grafikte oyun ara:</label>
    <div style="position:relative;flex:1 1 260px;min-width:200px;">
      <input id="{kok_id}-girdi" type="text" autocomplete="off" placeholder="Oyun adı yazın (ör. Beat Saber)..."
             style="width:100%;box-sizing:border-box;padding:7px 10px;border:1px solid #cbd5e1;border-radius:6px;font:14px/1.3 inherit;background:#fff;color:#0f172a;outline:none;">
      <div id="{kok_id}-liste" style="display:none;position:absolute;left:0;right:0;top:100%;margin-top:4px;background:#fff;border:1px solid #cbd5e1;border-radius:6px;box-shadow:0 8px 20px rgba(15,23,42,0.12);z-index:999;max-height:240px;overflow-y:auto;"></div>
    </div>
    <button id="{kok_id}-bul" type="button" style="padding:7px 14px;border:none;border-radius:6px;background:#2563EB;color:#fff;font:600 13px/1.3 inherit;cursor:pointer;">Bul</button>
    <button id="{kok_id}-temizle" type="button" style="padding:7px 12px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;color:#475569;font:500 13px/1.3 inherit;cursor:pointer;">Temizle</button>
  </div>
  <div id="{kok_id}-durum" style="margin-top:8px;font-size:13px;color:#475569;min-height:18px;"></div>
  <div id="{kok_id}-diger" style="display:none;margin-top:6px;font-size:12px;color:#475569;flex-wrap:wrap;gap:6px;align-items:center;"></div>
</div>
<script>
(function() {{
  const kok = document.getElementById({json.dumps(kok_id)});
  if (!kok) return;
  const girdi = document.getElementById({json.dumps(kok_id + "-girdi")});
  const liste = document.getElementById({json.dumps(kok_id + "-liste")});
  const bulBtn = document.getElementById({json.dumps(kok_id + "-bul")});
  const temizleBtn = document.getElementById({json.dumps(kok_id + "-temizle")});
  const durum = document.getElementById({json.dumps(kok_id + "-durum")});
  const diger = document.getElementById({json.dumps(kok_id + "-diger")});
  const hedefId = {hedef_js};

  const cozuci = document.createElement("textarea");
  function htmlCoz(metin) {{
    cozuci.innerHTML = metin == null ? "" : String(metin);
    return cozuci.value;
  }}
  function norm(metin) {{
    return String(metin || "").trim().replace(/\\s+/g, " ").toLocaleLowerCase("tr");
  }}
  function grafikBul() {{
    if (hedefId) {{
      const el = document.getElementById(hedefId);
      if (el) return el;
    }}
    const adaylar = document.querySelectorAll(".plotly-graph-div, .js-plotly-plot");
    for (const el of adaylar) {{
      if (kok.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING) return el;
    }}
    return null;
  }}
  function plotlyNesnesi() {{
    return window.Plotly || (typeof Plotly !== "undefined" ? Plotly : null);
  }}
  function indeksle(gd) {{
    if (!gd || !Array.isArray(gd.data)) return null;
    const menus = (gd.layout && gd.layout.updatemenus && gd.layout.updatemenus[0] && gd.layout.updatemenus[0].buttons) || [];
    const tracePlatform = new Map();
    const traceBtn = new Map();
    menus.forEach((btn, btnIdx) => {{
      const vis = btn && btn.args && btn.args[0] && btn.args[0].visible;
      if (Array.isArray(vis)) {{
        vis.forEach((v, tIdx) => {{
          if (v) {{
            tracePlatform.set(tIdx, btn.label || "");
            traceBtn.set(tIdx, btnIdx);
          }}
        }});
      }}
    }});
    let aktifPlatform = null;
    const kayitlar = [];
    gd.data.forEach((tr, cIdx) => {{
      if (!tr || tr.type !== "scattergl" || !Array.isArray(tr.text)) return;
      const gorunur = tr.visible !== false;
      const platform = tracePlatform.get(cIdx) || "Meta Quest";
      if (gorunur && aktifPlatform === null) aktifPlatform = platform;
      const btnIdx = traceBtn.has(cIdx) ? traceBtn.get(cIdx) : 0;
      const konum = tr.name || "";
      for (let pIdx = 0; pIdx < tr.text.length; pIdx++) {{
        const ad = htmlCoz(tr.text[pIdx]);
        const cd = Array.isArray(tr.customdata) && Array.isArray(tr.customdata[pIdx]) ? tr.customdata[pIdx] : ["", ""];
        kayitlar.push({{
          ad,
          normAd: norm(ad),
          platform,
          btnIdx,
          konum,
          sayi: cd[0] || "",
          puan: cd[1] || "",
          x: Array.isArray(tr.x) ? tr.x[pIdx] : null,
          y: Array.isArray(tr.y) ? tr.y[pIdx] : null,
          curveNumber: cIdx,
          pointNumber: pIdx,
        }});
      }}
    }});
    return {{ kayitlar, aktifPlatform, menus }};
  }}
  function ara(indeks, sorgu) {{
    const q = norm(sorgu);
    if (!q || !indeks) return [];
    const eslesenler = [];
    for (const k of indeks.kayitlar) {{
      const idx = k.normAd.indexOf(q);
      if (idx === -1) continue;
      let oncelik = 3;
      if (k.normAd === q) oncelik = 0;
      else if (idx === 0) oncelik = 1;
      else oncelik = 2;
      const aktifBonus = k.platform === indeks.aktifPlatform ? 0 : 1;
      eslesenler.push({{ k, oncelik, aktifBonus, xVal: Number(k.x) || 0 }});
    }}
    eslesenler.sort((a, b) =>
      a.oncelik - b.oncelik ||
      a.aktifBonus - b.aktifBonus ||
      b.xVal - a.xVal ||
      a.k.ad.localeCompare(b.k.ad, "tr")
    );
    return eslesenler.map((e) => e.k);
  }}
  function noktaHoverGoster(gd, P, m) {{
    const hedef = [{{ curveNumber: m.curveNumber, pointNumber: m.pointNumber }}];
    P.Fx.hover(gd, hedef);
    requestAnimationFrame(() => {{
      if (gd.querySelectorAll(".hoverlayer .hovertext").length === 0 && m.x != null && m.y != null) {{
        P.Fx.hover(gd, {{ xval: m.x, yval: m.y }});
      }}
    }});
  }}
  function secVeGoster(m, tumEslesenler) {{
    const gd = grafikBul();
    const P = plotlyNesnesi();
    if (!gd || !P || !P.Fx) {{
      durum.innerHTML = '<span style="color:#b45309;">Grafik henüz yüklenmedi; birkaç saniye sonra tekrar deneyin.</span>';
      return;
    }}
    const indeks = indeksle(gd);
    liste.style.display = "none";
    const etiket = m.platform === "Meta Quest" ? "Yıldız puanı" : "Olumlu oran";
    const sayiAdi = m.platform === "Meta Quest" ? "Puan sayısı" : "Yorum sayısı";
    durum.innerHTML =
      '<span style="color:#15803d;font-weight:600;">&#10003; "' + htmlKacis(m.ad) + '" bulundu</span>' +
      ' &mdash; <strong>' + htmlKacis(m.platform) + '</strong>' +
      ' &middot; ' + sayiAdi + ': <strong>' + htmlKacis(m.sayi) + '</strong>' +
      ' &middot; ' + etiket + ': <strong>' + htmlKacis(m.puan) + '</strong>' +
      ' &middot; ' + htmlKacis(m.konum);

    const digerleri = (tumEslesenler || []).filter((x) => x !== m).slice(0, 6);
    if (digerleri.length) {{
      diger.style.display = "flex";
      diger.innerHTML = "<span>Diğer eşleşmeler:</span>";
      digerleri.forEach((d) => {{
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = d.ad + " (" + d.platform + ")";
        b.style.cssText = "padding:3px 8px;border:1px solid #cbd5e1;border-radius:999px;background:#fff;color:#1e293b;font:12px/1.3 inherit;cursor:pointer;";
        b.addEventListener("click", () => {{
          girdi.value = d.ad;
          secVeGoster(d, tumEslesenler);
        }});
        diger.appendChild(b);
      }});
    }} else {{
      diger.style.display = "none";
      diger.innerHTML = "";
    }}

    if (indeks && m.platform !== indeks.aktifPlatform && indeks.menus[m.btnIdx]) {{
      const btn = indeks.menus[m.btnIdx];
      const yeniLayout = Object.assign({{}}, btn.args[1], {{ "updatemenus[0].active": m.btnIdx }});
      Promise.resolve(P.update(gd, btn.args[0], yeniLayout)).then(() => {{
        noktaHoverGoster(gd, P, m);
      }});
    }} else {{
      noktaHoverGoster(gd, P, m);
    }}
  }}
  function htmlKacis(s) {{
    return String(s || "").replace(/[&<>"']/g, (c) => (
      {{"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}}[c]
    ));
  }}
  function onerileriCiz(sorgu) {{
    const gd = grafikBul();
    const indeks = indeksle(gd);
    const sonuclar = ara(indeks, sorgu).slice(0, 8);
    if (!sonuclar.length) {{
      liste.style.display = "none";
      liste.innerHTML = "";
      return;
    }}
    liste.innerHTML = "";
    sonuclar.forEach((m) => {{
      const satir = document.createElement("div");
      satir.style.cssText = "padding:7px 10px;cursor:pointer;border-bottom:1px solid #f1f5f9;display:flex;justify-content:space-between;gap:8px;align-items:center;";
      satir.innerHTML =
        '<span style="font-weight:500;color:#0f172a;">' + htmlKacis(m.ad) + '</span>' +
        '<span style="font-size:12px;color:#64748b;white-space:nowrap;">' + htmlKacis(m.platform) + ' &middot; ' + htmlKacis(m.puan) + ' (' + htmlKacis(m.sayi) + ')</span>';
      satir.addEventListener("mouseenter", () => {{ satir.style.background = "#eff6ff"; }});
      satir.addEventListener("mouseleave", () => {{ satir.style.background = "#fff"; }});
      satir.addEventListener("mousedown", (ev) => {{
        ev.preventDefault();
        girdi.value = m.ad;
        secVeGoster(m, sonuclar);
      }});
      liste.appendChild(satir);
    }});
    liste.style.display = "block";
  }}
  function calistir() {{
    const sorgu = girdi.value;
    if (!norm(sorgu)) {{
      temizle();
      return;
    }}
    const gd = grafikBul();
    const P = plotlyNesnesi();
    if (!gd || !P) {{
      durum.innerHTML = '<span style="color:#b45309;">Grafik henüz hazır değil; lütfen birkaç saniye sonra tekrar deneyin.</span>';
      return;
    }}
    const indeks = indeksle(gd);
    const sonuclar = ara(indeks, sorgu);
    if (!sonuclar.length) {{
      liste.style.display = "none";
      diger.style.display = "none";
      diger.innerHTML = "";
      durum.innerHTML = '<span style="color:#dc2626;font-weight:600;">&#10007; "' + htmlKacis(sorgu.trim()) + '"</span> bu grafikte bulunamadı.';
      if (P.Fx && P.Fx.unhover) P.Fx.unhover(gd);
      return;
    }}
    secVeGoster(sonuclar[0], sonuclar);
  }}
  function temizle() {{
    girdi.value = "";
    liste.style.display = "none";
    liste.innerHTML = "";
    durum.innerHTML = "";
    diger.style.display = "none";
    diger.innerHTML = "";
    const gd = grafikBul();
    const P = plotlyNesnesi();
    if (gd && P && P.Fx && P.Fx.unhover) P.Fx.unhover(gd);
  }}

  girdi.addEventListener("input", () => onerileriCiz(girdi.value));
  girdi.addEventListener("focus", () => {{ if (norm(girdi.value)) onerileriCiz(girdi.value); }});
  girdi.addEventListener("blur", () => {{ setTimeout(() => {{ liste.style.display = "none"; }}, 150); }});
  girdi.addEventListener("keydown", (ev) => {{
    if (ev.key === "Enter") {{
      ev.preventDefault();
      calistir();
    }} else if (ev.key === "Escape") {{
      temizle();
    }}
  }});
  bulBtn.addEventListener("click", calistir);
  temizleBtn.addEventListener("click", temizle);
}})();
</script>
""".strip()


Q3_ILK_YIL = 2019  # Meta Quest kataloğunun başladığı yıl; animasyon buradan başlar


def _q3_gruplar(veri):
    """Ücretsiz/ücretli tüm oyunlar ve ilk %10 için iki metrikte medyan ve %95 bootstrap aralığı."""
    alt_kumeler = {}
    for on_ek, ucretsiz in (("ucretsiz", True), ("ucretli", False)):
        parca = veri.loc[veri["ucretsiz"].eq(ucretsiz).fillna(False)]
        alt_kumeler[f"{on_ek}_tumu"] = parca
        pop = parca["aylik_populerlik"]
        esik = pop.quantile(0.90)
        alt_kumeler[f"{on_ek}_ilk10"] = parca.loc[pop.ge(esik).fillna(False)]

    sonuc = {}
    for metrik in ("aylik_populerlik", "kalite"):
        gruplar = {}
        for grup in Q3_GRUPLAR:
            seri = alt_kumeler[grup][metrik].dropna().to_numpy(dtype=float)
            if len(seri):
                alt, ust = bootstrap_ci(seri, np.median)
                gruplar[grup] = dict(n=len(seri), medyan=float(np.median(seri)), alt=alt, ust=ust)
        sonuc[metrik] = gruplar
    return sonuc


def q3_compute(mq, sv):
    """Ücretsiz/ücretli tüm oyunlar ve ilk %10 için medyan ve %95 bootstrap aralığı.

    Ek olarak `anim` altında her yıl için o yıla kadar çıkan oyunlarla (kümülatif) aynı hesap yer alır;
    son kare tüm verinin sonucudur.
    """
    sonuc = {platform: _q3_gruplar(veri) for platform, veri in _veriler(mq, sv)}
    son_yil = max(int(v["cikis_yili"].max()) for _, v in _veriler(mq, sv))
    yillar = list(range(Q3_ILK_YIL, son_yil + 1))
    kareler = {}
    for yil in yillar:
        kareler[yil] = {}
        for platform, veri in _veriler(mq, sv):
            if yil == son_yil and veri["cikis_yili"].notna().all():
                kareler[yil][platform] = sonuc[platform]
            else:
                kareler[yil][platform] = _q3_gruplar(veri.loc[veri["cikis_yili"].le(yil).fillna(False)])
    sonuc["anim"] = dict(yillar=yillar, kareler=kareler)
    return sonuc


def _q3_liderler(gruplar):
    yeterli = {m: g for m, g in gruplar.items() if g["n"] >= Q3_EN_AZ_OYUN}
    en_yuksek = max((g["medyan"] for g in yeterli.values()), default=None)
    return [m for m, g in yeterli.items() if g["medyan"] == en_yuksek]


def _q3_deger(platform, metrik, deger, basamak=1):
    return _sayi(deger, basamak) if metrik == "aylik_populerlik" else _kalite_metni(platform, deger, basamak)


def _q3_mesaj(r, metrik):
    mq_g = r[QUEST][metrik]
    sv_g = r[STEAM][metrik]
    mq_u10 = _q3_deger(QUEST, metrik, mq_g["ucretsiz_ilk10"]["medyan"])
    mq_p10 = _q3_deger(QUEST, metrik, mq_g["ucretli_ilk10"]["medyan"])
    sv_u10 = _q3_deger(STEAM, metrik, sv_g["ucretsiz_ilk10"]["medyan"])
    sv_p10 = _q3_deger(STEAM, metrik, sv_g["ucretli_ilk10"]["medyan"])
    if metrik == "aylik_populerlik":
        return (
            f"İlk %10’da ücretsizler önde: Meta Quest’te <b>{mq_u10}</b> (ücretli <b>{mq_p10}</b>), "
            f"Steam’de <b>{sv_u10}</b> (ücretli <b>{sv_p10}</b>) kişi/ay."
        )
    return (
        f"İlk %10’da puanlarda Meta Quest’te ücretsizler (<b>{mq_u10}</b>; ücretli <b>{mq_p10}</b>), "
        f"Steam’de ücretliler (<b>{sv_p10}</b>; ücretsiz <b>{sv_u10}</b>) önde."
    )


def q3_text(r):
    mesaj = _q3_mesaj(r, "aylik_populerlik")
    mq_g = r[QUEST]["aylik_populerlik"]
    sv_g = r[STEAM]["aylik_populerlik"]
    mq_ut = _q3_deger(QUEST, "aylik_populerlik", mq_g["ucretsiz_tumu"]["medyan"])
    mq_pt = _q3_deger(QUEST, "aylik_populerlik", mq_g["ucretli_tumu"]["medyan"])
    sv_ut = _q3_deger(STEAM, "aylik_populerlik", sv_g["ucretsiz_tumu"]["medyan"])
    sv_pt = _q3_deger(STEAM, "aylik_populerlik", sv_g["ucretli_tumu"]["medyan"])
    sv_u10_n = sv_g["ucretsiz_ilk10"]["n"]
    yani = (
        "Ücretsiz model en üst %10’a girildiğinde çok daha yüksek aylık ilgi çekiyor; "
        "ancak Meta Quest’te genel düzeyde ücretli oyunlar daha önde, Steam’de ise en çok ilgi gören ücretliler "
        "daha yüksek memnuniyet koruyor."
    )
    return (
        f"{mesaj} Genel düzeyde Meta Quest’te ücretliler (<b>{mq_pt}</b>; ücretsiz <b>{mq_ut}</b>), "
        f"Steam’de ücretsizler (<b>{sv_ut}</b>; ücretli <b>{sv_pt}</b>) önde. <b>Yani:</b> {yani}",
        "Nokta gruptaki tipik oyunu, yatay çizgi bu değerin olası aralığını gösterir. "
        "Oynat düğmesi ve yıl kaydırıcısıyla o yıla kadar çıkan oyunlarda grupların nasıl değiştiğini izleyebilirsiniz; son yıl tüm veridir. "
        "İlk %10, kendi fiyat grubunda aylık ilgisi en yüksek %10’luk dilimdeki oyunlardır.",
        "Geçmiş yıllar da oyunların 2026’daki puan ve yorum sayılarıyla hesaplanır; o yılki ilgi ölçülmemiştir. Erken yıllarda çok geniş aralıklar grafiğin dışına taşabilir. "
        f"Steam sonuçları örneklemden gelir ve ilk %10’daki ücretsiz grupta {sv_u10_n} oyun bulunduğu için belirsizlik aralığı daha geniştir.",
    )


def _q3_izler(gruplar, platform, metrik, gorunur=None):
    """Bir platform ve metrik için iki iz döndürür: yeterli oyunlu gruplar ve az oyunlu (gri) gruplar.

    İz sayısı ve nokta konumları her yıl karesinde sabittir; eksik grup x=None ile boş kalır.
    """
    aylik = metrik == "aylik_populerlik"
    liderler = set(_q3_liderler(gruplar))
    olcek = 100 if not aylik and platform == STEAM else 1
    metin = _sayi if aylik else (lambda deger: _kalite_metni(platform, deger))
    izler = []
    for az_oyun in (False, True):
        renk = "#CBD5E1" if az_oyun else PLATFORM_RENK[platform]
        x, etiket, arti, eksi, custom = [], [], [], [], []
        for m in Q3_GRUPLAR:
            g = gruplar.get(m)
            if g is None or (g["n"] < Q3_EN_AZ_OYUN) != az_oyun:
                x.append(None); etiket.append(""); arti.append(0); eksi.append(0)
                custom.append(["", "", "", "", ""])
                continue
            deger = _q3_deger(platform, metrik, g["medyan"], 1)
            x.append(g["medyan"] * olcek)
            etiket.append(f"<b>{deger}</b>" if m in liderler else deger)
            arti.append(max(0, g["ust"] - g["medyan"]) * olcek)
            eksi.append(max(0, g["medyan"] - g["alt"]) * olcek)
            custom.append([Q3_GRUP_ADI[m], metin(g["medyan"]), metin(g["alt"]), metin(g["ust"]),
                           _sayi(g["n"], 0) + (" · az oyun" if az_oyun else "")])
        izler.append(go.Scatter(
            x=x, y=list(range(len(Q3_GRUPLAR))),
            mode="markers+text", showlegend=False,
            text=etiket, textposition="top center",
            textfont=dict(size=11, color="#0F172A"),
            marker=dict(
                color=renk,
                size=[13 if m.endswith("_ilk10") else 11 for m in Q3_GRUPLAR],
                symbol=["diamond" if m.endswith("_ilk10") else "circle" for m in Q3_GRUPLAR],
            ),
            error_x=dict(type="data", symmetric=False, color=renk, array=arti, arrayminus=eksi),
            customdata=custom,
            hovertemplate=f"<b>{platform} · %{{customdata[0]}}</b><br>Tipik oyun: %{{customdata[1]}}"
                          "<br>%95 güven aralığı: %{customdata[2]} – %{customdata[3]}"
                          "<br>Oyun sayısı: %{customdata[4]}<extra></extra>",
        ))
        if gorunur is not None:  # kareler görünürlüğü değiştirmesin; menü seçimi korunur
            izler[-1].visible = gorunur
    return izler


def _q3_kare(kare):
    """Bir yıl karesindeki tüm izler (metrik × platform × [yeterli, az oyun]) — sabit sırada."""
    izler = []
    for metrik in ("aylik_populerlik", "kalite"):
        for platform in PLATFORMLAR:
            izler.extend(_q3_izler(kare[platform][metrik], platform, metrik))
    return izler


def q3_figures(mq, sv, r):
    fig = make_subplots(rows=1, cols=2, subplot_titles=PLATFORMLAR, horizontal_spacing=0.29)
    panel_adlari = [a.to_plotly_json() for a in fig.layout.annotations]
    anim = r.get("anim") or dict(yillar=[], kareler={})
    yillar = anim["yillar"]
    tum_kareler = [anim["kareler"][y] for y in yillar] or [r]
    secimler = []
    alt_baslik = (
        "Ücretsiz ve ücretli oyunlarda genel (tipik) düzey ile ilk %10 karşılaştırması · "
        "kaydırıcı: o yıla kadar çıkan oyunlar · gri: 10’dan az oyun"
    )
    for metrik, menu_adi in (("aylik_populerlik", "Aylık popülerlik"), ("kalite", "Kalite")):
        baslangic = len(fig.data)
        eksenler = {}
        aylik = metrik == "aylik_populerlik"
        for kolon, platform in enumerate(PLATFORMLAR, 1):
            for iz in _q3_izler(r[platform][metrik], platform, metrik, gorunur=aylik):
                fig.add_trace(iz, row=1, col=kolon)
            ek = "" if kolon == 1 else str(kolon)
            # Eksen tüm yıllarda sabit: son yılın güven aralığı ve her yılın medyan noktası sığar.
            # Erken yıllarda az oyunlu grupların çok geniş aralıkları eksenin dışına taşabilir.
            ust = max(
                max((g["ust"] for g in r[platform][metrik].values()), default=1),
                1.1 * max((g["medyan"] for k in tum_kareler for g in k[platform][metrik].values()), default=1),
            )
            aralik = [-ust * 0.04, max(ust * 1.18, 0.1)] if aylik else (
                [3.5, 5.1] if platform == QUEST else [60, 102]
            )
            eksenler[f"xaxis{ek}.range"] = aralik
            eksenler[f"xaxis{ek}.title.text"] = ETIKET["aylik_populerlik"] if aylik else KALITE_ADI[platform]
        title = _fig_baslik(go.Figure(), _q3_mesaj(r, metrik), alt_baslik).layout.title
        layout = dict(eksenler, title=title.to_plotly_json(), annotations=panel_adlari)
        secimler.append((menu_adi, baslangic, len(fig.data), layout))
    ilk = secimler[0][3]
    for kolon, ek in enumerate(("", "2"), 1):
        fig.update_xaxes(range=ilk[f"xaxis{ek}.range"], title_text=ilk[f"xaxis{ek}.title.text"], row=1, col=kolon)
        fig.update_yaxes(
            range=[len(Q3_GRUPLAR) - 0.4, -0.6], tickmode="array",
            tickvals=list(range(len(Q3_GRUPLAR))), ticktext=[Q3_EKSEN_ADI[m] for m in Q3_GRUPLAR],
            tickfont=dict(size=11), automargin=True, row=1, col=kolon,
        )
        fig.add_hline(y=1.5, line_dash="dot", line_color="#CBD5E1", line_width=1, row=1, col=kolon)
    fig.update_layout(title=ilk["title"], annotations=ilk["annotations"], margin=dict(t=125), height=600)

    metrik_menusu = dict(
        buttons=[
            dict(label=ad, method="update",
                 args=[dict(visible=[a <= j < b for j in range(len(fig.data))]), layout])
            for ad, a, b, layout in secimler
        ],
        x=1, xanchor="right", y=1.02, yanchor="bottom",
    )
    frames = [
        go.Frame(name=str(yil), data=_q3_kare(anim["kareler"][yil]), traces=list(range(len(fig.data))))
        for yil in yillar
    ]
    if frames:
        _animasyon(fig, frames, platform_menusu=metrik_menusu)
        fig.update_layout(sliders=[dict(
            fig.layout.sliders[0].to_plotly_json(),
            currentvalue=dict(prefix="O yıla kadar çıkan oyunlar: "),
        )])
    else:
        fig.update_layout(updatemenus=[metrik_menusu])
    return [fig]


def _yillar(mq, sv):
    mevcut = {int(yil) for _, veri in _veriler(mq, sv) for yil in veri["cikis_yili"].dropna().unique()}
    return list(range(min(mevcut), max(mevcut) + 1)) if mevcut else []


def _animasyon(fig, frames, platform_menusu=None):
    if not frames:
        return
    fig.frames = frames
    hareket = dict(mode="immediate", frame=dict(duration=700, redraw=True),
                   transition=dict(duration=700))
    bekle = dict(mode="immediate", frame=dict(duration=0, redraw=False),
                 transition=dict(duration=0))
    dugmeler = dict(
        type="buttons", direction="right", showactive=False, x=0, y=-0.22,
        xanchor="left", yanchor="top",
        buttons=[
            dict(label="▶ Oynat", method="animate", args=[None, dict(hareket, fromcurrent=False)]),
            dict(label="⏸ Durdur", method="animate", args=[[None], bekle]),
        ],
    )
    menu = [dugmeler] if platform_menusu is None else [dugmeler, platform_menusu]
    fig.update_layout(
        updatemenus=menu,
        sliders=[dict(
            active=len(frames) - 1, currentvalue=dict(prefix="Yıl: "),
            x=0, len=1, y=-0.11, yanchor="top", pad=dict(t=14), transition=dict(duration=700),
            steps=[dict(label=kare.name, method="animate", args=[[kare.name], hareket]) for kare in frames],
        )],
        margin=dict(b=155),
    )


def _q4_p_degeri(ilk, son):
    """Ücretsiz payları için çift yönlü, ortak oranlı iki örneklem z testi."""
    x1, x2 = ilk["adetler"]["Ücretsiz"], son["adetler"]["Ücretsiz"]
    n1, n2 = ilk["toplam"], son["toplam"]
    ortak_pay = (x1 + x2) / (n1 + n2)
    hata = sqrt(ortak_pay * (1 - ortak_pay) * (1 / n1 + 1 / n2))
    return erfc(abs(x2 / n2 - x1 / n1) / (hata * sqrt(2))) if hata else 1.0


def q4_compute(mq, sv):
    """Aynı yıl çıkan ve fiyatı bilinen oyunların fiyat katmanlarını sayar."""
    yillar = _yillar(mq, sv)
    kismi_yil = None
    if "collected_at" in sv:
        toplama = pd.to_datetime(sv["collected_at"], utc=True).max()
        if pd.notna(toplama) and (toplama.month, toplama.day) != (12, 31):
            kismi_yil = toplama.year
    paylar = {}
    for platform, veri in _veriler(mq, sv):
        sayim = veri.groupby(["cikis_yili", "fiyat_katmani"], observed=True).size()
        paylar[platform] = {}
        for yil in yillar:
            adetler = {katman: int(sayim.get((yil, katman), 0)) for katman in FIYAT_KATMANLARI}
            toplam = sum(adetler.values())
            if toplam:
                paylar[platform][yil] = dict(
                    toplam=toplam, adetler=adetler, yuzdeler={k: 100 * n / toplam for k, n in adetler.items()},
                )
    animasyon_yillari = sorted(paylar[QUEST].keys() & paylar[STEAM].keys())
    ortak = [yil for yil in animasyon_yillari if yil != kismi_yil]
    degisimler = {
        p: paylar[p][ortak[-1]]["yuzdeler"]["Ücretsiz"] - paylar[p][ortak[0]]["yuzdeler"]["Ücretsiz"]
        for p in PLATFORMLAR
    } if len(ortak) >= 2 else {}
    p_degerleri = {p: _q4_p_degeri(paylar[p][ortak[0]], paylar[p][ortak[-1]])
                   for p in degisimler}
    return dict(yillar=yillar, paylar=paylar, ortak=ortak, degisimler=degisimler, p_degerleri=p_degerleri,
                animasyon_yillari=animasyon_yillari, kismi_yil=kismi_yil)


def _q4_baslik(r):
    """Grafiğe sığan kısa başlık; ayrıntı ana mesaj kutusunda."""
    parcalar = []
    for platform, fark in r["degisimler"].items():
        if r["p_degerleri"][platform] < 0.05:
            parcalar.append(f"{_yer(platform)} {_sayi(abs(fark), 1)} puan {'arttı' if fark > 0 else 'azaldı'}")
        else:
            parcalar.append(f"{_yer(platform)} belirgin bir eğilim yok")
    return "Ücretsiz oyun payı: " + (", ".join(parcalar) or "karşılaştırma için yeterli yıl yok")


def q4_text(r):
    bulgular = []
    for platform, fark in r["degisimler"].items():
        yer = _yer(platform)
        if r["p_degerleri"][platform] < 0.05:
            yon = "arttı" if fark > 0 else "azaldı"
            bulgular.append(f"{yer} ücretsiz pay <b>{_sayi(abs(fark), 1)} yüzde puan</b> {yon}")
        else:
            paylar = [r["paylar"][platform][yil]["yuzdeler"]["Ücretsiz"] for yil in r["ortak"]]
            aralik = f"%{_sayi(min(paylar), 1)}–%{_sayi(max(paylar), 1)}"
            bulgular.append(f"{yer} belirgin bir eğilim yok, ücretsiz pay tam yıllarda <b>{aralik}</b> arasında dalgalanıyor")
    mesaj = (
        f"<b>{r['ortak'][0]}–{r['ortak'][-1]}</b> arasındaki ortak tam yıllarda {' ve '.join(bulgular)}."
        if bulgular else "Ücretsiz oyun payını karşılaştırmak için en az iki ortak tam yıl gerekiyor."
    )
    yani = (
        "Meta Quest’te oyununuzun fiyatını planlarken yeni çıkan oyunlar arasında ücretsiz seçeneklerin arttığını hesaba katın."
        if r["p_degerleri"].get(QUEST, 1) < 0.05 and r["degisimler"][QUEST] > 0 else
        "Oyununuzun fiyatını planlarken her mağazanın tam yıllardaki ücretsiz oyun payına ayrı ayrı bakın."
    )
    return (
        mesaj + " <b>Yani:</b> " + yani,
        "Kaydırıcı seçili çıkış yılının fiyat dağılımını, çizgiler yıllara göre ücretsiz oyun payını gösterir."
        + (" Gölgeli alan yıl tamamlanmadan toplanan veriyi gösterir." if r["kismi_yil"] in r["yillar"] else ""),
        "Oranlar, her yıl çıkan oyunların 2026’daki liste fiyatlarına dayanır; çıktığında ücretli olan bir oyun sonradan ücretsiz olmuş olabilir. "
        f"Eğilim, {r['ortak'][0]} ile {r['ortak'][-1]} paylarının karşılaştırılmasıyla sınandı." if r["ortak"] else
        "Oranlar, her yıl çıkan oyunların 2026’daki liste fiyatlarına dayanır.",
    )


def _q4_kare(r, yil):
    izler = []
    for katman in FIYAT_KATMANLARI:
        y, bilgi = [], []
        for platform in PLATFORMLAR:
            veri = r["paylar"][platform].get(yil)
            y.append(veri["yuzdeler"][katman] if veri else None)
            bilgi.append([
                _sayi(veri["adetler"][katman]), _sayi(veri["toplam"]), _sayi(y[-1]),
            ] if veri else ["—", "—", "—"])
        izler.append(go.Bar(x=list(PLATFORMLAR), y=y, customdata=bilgi))
    return izler


def _q4_animasyon(r):
    yillar = r["animasyon_yillari"]
    secili_yil = yillar[-1] if yillar else None
    fig = go.Figure(_q4_kare(r, secili_yil))
    renkler = ("#DCE7F3", "#9AB8DA", "#527AAA", "#203A60")
    for iz, katman, renk in zip(fig.data, FIYAT_KATMANLARI, renkler):
        iz.update(
            name=katman, marker_color=renk,
            hovertemplate=f"<b>%{{x}} · {escape(katman)}</b><br>Pay: %%{{customdata[2]}}"
                          "<br>Oyun: %{customdata[0]} / %{customdata[1]}<extra></extra>",
        )
    frames = []
    for yil in yillar:
        uyarilar = []
        if yil == r["kismi_yil"]:
            uyarilar.append(dict(x=1, y=1.04, xref="paper", yref="paper", xanchor="right",
                                 text=f"{yil} · Kısmi yıl", showarrow=False))
        frames.append(go.Frame(name=str(yil), data=_q4_kare(r, yil), layout=dict(annotations=uyarilar)))
    if frames:
        fig.update_layout(annotations=frames[-1].layout.annotations)
    fig.update_layout(barmode="stack", legend=dict(title_text="Fiyat katmanı", orientation="h", y=1.05),
                      margin=dict(t=105), height=580)
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=list(PLATFORMLAR), range=[-0.5, 1.5])
    fig.update_yaxes(title_text="Oyunların payı (%)", range=[0, 101], ticksuffix="%")
    _animasyon(fig, frames)
    return _fig_baslik(fig, _q4_baslik(r), "Çıkış yılına ve platforma göre oyunların fiyat katmanlarındaki payları")


def q4_figures(mq, sv, r):
    statik = go.Figure()
    for platform in PLATFORMLAR:
        satirlar = [r["paylar"][platform].get(yil) for yil in r["yillar"]]
        statik.add_scatter(
            x=r["yillar"], y=[v["yuzdeler"]["Ücretsiz"] if v else None for v in satirlar],
            name=platform, mode="lines+markers", line=dict(color=PLATFORM_RENK[platform], width=3),
            customdata=[[_sayi(v["yuzdeler"]["Ücretsiz"]), _sayi(v["adetler"]["Ücretsiz"]), _sayi(v["toplam"])]
                        if v else None for v in satirlar],
            hovertemplate=f"<b>{platform} · %{{x}}</b><br>Ücretsiz payı: %%{{customdata[0]}}"
                          "<br>Ücretsiz oyun: %{customdata[1]} / %{customdata[2]}<extra></extra>",
        )
    kismi_yil = r["kismi_yil"]
    if kismi_yil in r["yillar"]:
        statik.add_vrect(x0=kismi_yil - 0.5, x1=kismi_yil + 0.5, fillcolor=NOTR, opacity=0.22, line_width=0)
        _ok(statik, kismi_yil, 97, f"{kismi_yil} · Kısmi yıl", ax=-65, ay=10)
    if r["ortak"]:
        yil = r["ortak"][-1]
        q = r["paylar"][QUEST][yil]["yuzdeler"]["Ücretsiz"]
        s = r["paylar"][STEAM][yil]["yuzdeler"]["Ücretsiz"]
        _ok(statik, yil, q, f"{QUEST} · %{_sayi(q, 1)}", ax=-75, ay=-36)
        _ok(statik, yil, s, f"{STEAM} · %{_sayi(s, 1)}", ax=-85, ay=-36)
    statik.update_xaxes(title_text="Çıkış yılı", dtick=1, tickformat="d")
    statik.update_yaxes(title_text="Ücretsiz oyunların payı (%)", range=[0, 102], ticksuffix="%")
    statik.update_layout(legend=dict(orientation="h", y=1.02))
    _fig_baslik(statik, _q4_baslik(r), "Her çıkış yılında ücretsiz olan oyunların iki mağazadaki payları")
    return [_q4_animasyon(r), statik]


def q5_compute(mq, sv):
    """Her platform ve yıl için o güne kadar çıkmış ana türlerin toplamlarını hesaplar."""
    yillar = _yillar(mq, sv)
    kareler = {}
    for platform, veri in _veriler(mq, sv):
        kareler[platform] = {}
        for yil in yillar:
            secim = veri.loc[veri["cikis_yili"].le(yil)]
            turler = secim.groupby("ana_tur").agg(
                oyun=("ana_tur", "size"), ilgi=("populerlik", "sum"),
                gecerli=("kohort_ust25", "count"), onde=("kohort_ust25", "sum"),
            )
            kareler[platform][yil] = {
                tur: dict(oyun=int(v.oyun), ilgi=int(v.ilgi), gecerli=int(v.gecerli), onde=int(v.onde),
                          oran=100 * float(v.onde) / v.gecerli)
                for tur, v in turler.iterrows() if v.gecerli
            }

    kalabalik, referans, mesaj_alt_adet = 50, 25, 10
    ortak = [yil for yil in yillar if all(kareler[p][yil] for p in PLATFORMLAR)]
    final = {p: kareler[p].get(yillar[-1], {}) if yillar else {} for p in PLATFORMLAR}
    x_max = max((v["oyun"] for p in PLATFORMLAR for v in final[p].values()), default=kalabalik)
    ilgi_max = max((v["ilgi"] for p in PLATFORMLAR for v in final[p].values()), default=1)
    sonuc = dict(yillar=yillar, ortak=ortak, kareler=kareler, kalabalik=kalabalik, referans=referans,
                 mesaj_alt_adet=mesaj_alt_adet, x_max=x_max, ilgi_max=ilgi_max)
    sonuc["sonuclar"] = {p: _q5_one_cikanlar(sonuc, final[p]) for p in PLATFORMLAR}
    return sonuc


def _q5_one_cikanlar(r, turler):
    adaylar = [
        (tur, v) for tur, v in turler.items()
        if r["mesaj_alt_adet"] <= v["gecerli"] and v["oyun"] < r["kalabalik"] and v["oran"] >= r["referans"]
    ]
    firsat = max(adaylar, key=lambda oge: oge[1]["oran"], default=None)
    kalabalik = max(turler.items(), key=lambda oge: oge[1]["oyun"], default=None)
    return firsat, kalabalik


def _q5_sonuc(r, platform):
    firsat, kalabalik = r["sonuclar"][platform]
    yer = _yer(platform)
    if not firsat:
        return f"{yer} az oyunlu türler arasında öne çıkma oranı %{r['referans']}’e ulaşan yeterli örnek yok."
    tur, v = firsat
    diger_tur, diger = kalabalik
    return (
        f"{yer} öne çıkma oranı: {tr_tur(tur)} <b>%{_sayi(v['oran'], 1)}</b>, "
        f"en kalabalık tür {tr_tur(diger_tur)} <b>%{_sayi(diger['oran'], 1)}</b>"
    )


def q5_text(r):
    ozet = []
    for platform in PLATFORMLAR:
        firsat, _ = r["sonuclar"][platform]
        if firsat:
            tur, deger = firsat
            yer = "Steam örnekleminde" if platform == STEAM else _yer(platform)
            ozet.append(f"{yer} {tr_tur(tur)} grubunda <b>%{_sayi(deger['oran'], 1)}</b> "
                        f"({_sayi(deger['gecerli'], 0)} oyunda {_sayi(deger['onde'], 0)})")
    mesaj = (
        f"Az oyunlu türler arasında en yüksek öne çıkma payı {' ve '.join(ozet)}."
        if ozet else "Az oyunlu gruplarda karşılaştırmaya yetecek veri bulunamadı."
    )
    return (
        mesaj + " <b>Yani:</b> Yeni oyununuz için tür seçerken az oyunla yüksek ilgi gören türleri de inceleyin ve karar vermeden önce bu ilgiyi kaç oyunun topladığına bakın.",
        f"Sağda daha çok oyun, yukarıda aynı yıl çıkanlar arasında aylık ilgide ilk %{r['referans']}’e girenlerin daha yüksek payı var. "
        "Balon büyüdükçe seçilen yıla kadar çıkan oyunların toplam ilgisi artar.",
        "Geçmiş yıllar da oyunların 2026’daki puan ve yorum sayılarıyla hesaplanır; o yılki ilgi ölçülmemiştir. "
        "Steam sonuçları örneklemden gelir ve az oyunlu türlerde birkaç oyun oranı büyük ölçüde değiştirebilir.",
    )


def _q5_kare(r, yil):
    izler = []
    for platform in PLATFORMLAR:
        turler = r["kareler"][platform].get(yil, {})
        firsat, kalabalik = _q5_one_cikanlar(r, turler)
        etiketli = {oge[0] for oge in (firsat, kalabalik) if oge}
        sirali = sorted(turler.items(), key=lambda oge: oge[1]["ilgi"], reverse=True)
        izler.append(go.Scatter(
            x=[v["oyun"] for _, v in sirali], y=[v["oran"] for _, v in sirali],
            ids=[tur for tur, _ in sirali],
            marker=dict(size=[v["ilgi"] for _, v in sirali]),
            text=[escape(tr_tur(tur)) if tur in etiketli else "" for tur, _ in sirali],
            customdata=[[escape(tr_tur(tur)), str(yil), _sayi(v["oyun"]), _sayi(v["oran"]), _sayi(v["ilgi"])]
                        for tur, v in sirali],
        ))
    return izler


def q5_figures(mq, sv, r):
    son = r["yillar"][-1] if r["yillar"] else None
    izler = _q5_kare(r, son)
    for iz, platform in zip(izler, PLATFORMLAR):
        iz.update(
            name=platform, mode="markers+text", textposition="top center",
            textfont=dict(size=11), visible=platform == (QUEST if izler[0].x else STEAM), showlegend=False,
            marker=dict(color=PLATFORM_RENK[platform], opacity=0.65, sizemode="area", sizemin=7,
                        sizeref=2 * max(1, r["ilgi_max"]) / 57**2, line=dict(width=1, color="white")),
            hovertemplate=f"<b>%{{customdata[0]}} · {platform}</b><br>%{{customdata[1]}} yılına kadar"
                          "<br>Oyun: %{customdata[2]}<br>Öne çıkma oranı: %%{customdata[3]}"
                          "<br>Toplam ilgi: %{customdata[4]}<extra></extra>",
        )
    fig = go.Figure(izler)
    frames = [go.Frame(name=str(yil), data=_q5_kare(r, yil), traces=[0, 1]) for yil in r["ortak"]]
    ust = max(r["x_max"], r["kalabalik"] * 2)
    fig.update_xaxes(**log_ticks(1, ust, "O yıla kadar çıkan oyun sayısı"), range=[-0.16, log10(ust) + 0.22])
    fig.update_yaxes(title_text="Öne çıkan oyunların payı (%)", range=[-5, 108], ticksuffix="%")
    fig.add_vline(x=r["kalabalik"], line_dash="dot", line_color=NOTR)
    fig.add_hline(y=r["referans"], line_dash="dot", line_color=NOTR)
    for x, y, metin, hizalama in (
        (0.02, 0.97, "Az oyun, yüksek pay", "left"),
        (0.98, 0.97, "Çok oyun, yüksek pay", "right"),
        (0.02, 0.03, "Az oyun, düşük pay", "left"),
        (0.98, 0.03, "Çok oyun, düşük pay", "right"),
    ):
        fig.add_annotation(x=x, y=y, xref="paper", yref="paper", xanchor=hizalama, text=metin,
                           font=dict(color="#475569", size=12), showarrow=False)
    _ok(fig, log10(r["kalabalik"]), r["referans"],
        f"{r['kalabalik']} oyun · %{r['referans']} referans", ax=80, ay=-31)
    alt_baslik = (
        f"Başlık {son} sonucunu, baloncuklar seçili yıla kadar çıkan oyunları gösteriyor"
        if son else "Türlere göre oyun sayısı, öne çıkma oranı ve toplam ilgi"
    )
    basliklar = {
        p: _fig_baslik(go.Figure(), _q5_sonuc(r, p), alt_baslik).layout.title.to_plotly_json()
        for p in PLATFORMLAR
    }
    platform_menusu = dict(
        x=1, xanchor="right", y=1.03, yanchor="bottom", active=0 if fig.data[0].visible else 1,
        buttons=[dict(label=p, method="update",
                      args=[dict(visible=[p == q for q in PLATFORMLAR]), dict(title=basliklar[p])])
                 for p in PLATFORMLAR],
    )
    fig.update_layout(height=590)
    _animasyon(fig, frames, platform_menusu)
    fig.update_layout(title=basliklar[QUEST if fig.data[0].visible else STEAM])
    return [fig]
