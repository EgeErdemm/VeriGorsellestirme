"""Yeni gelen tahta çıkabilir mi? Meta Quest ve Steam VR için yıllara göre top‑10 yarışı.

top10_compute(mq, sv, n=10) -> dict: her yıl için o yıla kadar çıkmış oyunların ilk n'i.
top10_text(r) -> (mesaj, okuma, dikkat): grafiğin altına yazılacak metinler.
top10_figures(mq, sv, r) -> [go.Figure]: animasyonlu bar yarışı ve özet çizgi grafiği.

Popülerlik ölçüsü, satışın dolaylı göstergesidir: Meta Quest'te puan sayısı
(Rating_Count), Steam'de toplam yorum sayısı (total_reviews). Veri 2026'nın tek
bir anlık görüntüsü olduğundan her kare "o yıla kadar çıkan oyunların bugünkü
popülerliğini" gösterir; o yılın gerçek sıralaması değildir.

Steam tarafı için Steam VR verisi önerilir: _, sv = load_data(steam="vr").
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from vr_style import NOTR, PLATFORM_RENK, VURGU, baslik, fmt_sayi

_ESKI_RENK = {"Meta Quest": "#93C5FD", "Steam": "#FDBA74", "Steam VR": "#FDBA74"}
_SURE_MS = 1100
_EK = {"Meta Quest": "’te", "Steam": "’de", "Steam VR": "’da"}


def _kisalt(metin, uzunluk=30):
    metin = str(metin)
    return metin if len(metin) <= uzunluk else metin[: uzunluk - 1] + "…"


def top10_compute(mq, sv, n=10):
    platformlar = {}
    for veri in (mq, sv):
        platform = veri["platform"].iloc[0]
        v = veri.dropna(subset=["cikis_yili", "populerlik"])
        v = v.assign(cikis_yili=v["cikis_yili"].astype(int))
        platformlar[platform] = v[["baslik", "cikis_yili", "populerlik", "yayinci"]]

    ilk = {p: int(v["cikis_yili"].min()) for p, v in platformlar.items()}
    # Bir platformda en az n oyun birikmeden yarış anlamsız; ilk karede iki platformdan biri dolu olsun.
    baslangic = min(
        int(v["cikis_yili"].sort_values().iloc[min(n, len(v)) - 1]) for v in platformlar.values()
    )
    son = max(int(v["cikis_yili"].max()) for v in platformlar.values())
    yillar = list(range(baslangic, son + 1))

    kareler, ozet = {}, []
    for yil in yillar:
        for p, v in platformlar.items():
            havuz = v[v["cikis_yili"] <= yil]
            ust = havuz.nlargest(n, "populerlik").reset_index(drop=True)
            ust["sira"] = np.arange(1, len(ust) + 1)
            ust["yeni"] = ust["cikis_yili"].eq(yil)
            kareler[(p, yil)] = ust
            if len(havuz):
                ozet.append({
                    "platform": p, "yil": yil, "oyun_sayisi": len(havuz),
                    "yeni_giren": int(ust["yeni"].sum()),
                    "lider": ust.loc[0, "baslik"], "lider_yili": int(ust.loc[0, "cikis_yili"]),
                })
    ozet = pd.DataFrame(ozet)
    son_liste = {p: kareler[(p, son)] for p in platformlar}
    return {"n": n, "yillar": yillar, "ilk_yil": ilk, "kareler": kareler,
            "ozet": ozet, "son_liste": son_liste, "platformlar": list(platformlar)}


def top10_text(r):
    n, satirlar = r["n"], []
    for p in r["platformlar"]:
        o = r["ozet"][r["ozet"]["platform"] == p]
        liste = r["son_liste"][p]
        son3 = liste["cikis_yili"].ge(r["yillar"][-1] - 2).sum()
        ort_giren = o["yeni_giren"].iloc[1:].mean() if len(o) > 1 else np.nan
        lider_degisim = int((o["lider"] != o["lider"].shift()).sum() - 1)
        satirlar.append((p, int(son3), ort_giren, lider_degisim, liste.loc[0, "baslik"],
                         int(liste.loc[0, "cikis_yili"])))

    parcalar = [
        f"<b>{p}</b>{_EK.get(p, '’de')} bugünkü ilk {n} oyunun <b>{son3}</b> tanesi son üç yılda "
        f"({r['yillar'][-1] - 2}–{r['yillar'][-1]}) çıktı; her yıl listeye ortalama "
        f"{f'{ort:.1f}'.replace('.', ',')} yeni oyun giriyor, lider {lid} kez değişti "
        f"(şimdiki lider: {lider}, {ly})"
        for p, son3, ort, lid, lider, ly in satirlar
    ]
    mesaj = ". ".join(parcalar) + "."
    okuma = (
        "Her kare bir yıl: o yıla kadar mağazaya çıkmış oyunlar bugünkü popülerliklerine göre "
        "sıralanır. Yeşil çubuklar o yıl çıkan ve listeye doğrudan giren oyunlardır."
    )
    dikkat = (
        "Popülerlik, satışın dolaylı göstergesidir (Quest’te puan, Steam’de yorum sayısı) ve 2026’da "
        "ölçülmüştür. Eski oyunlar daha uzun süre puan toplayabildiği için avantajlıdır; yine de "
        "listeye giren yeni oyunlar bu avantajı aşmış demektir."
    )
    return mesaj, okuma, dikkat


def _iz(r, p, yil):
    ust = r["kareler"][(p, yil)]
    n = r["n"]
    bos = n - len(ust)
    x = list(ust["populerlik"]) + [0] * bos
    y = list(ust["sira"]) + list(range(len(ust) + 1, n + 1))
    renk = [VURGU if yeni else _ESKI_RENK[p] for yeni in ust["yeni"]] + [NOTR] * bos
    metin = [fmt_sayi(v) for v in ust["populerlik"]] + [""] * bos
    hover = [
        f"<b>{b}</b><br>Çıkış yılı: {c}<br>Popülerlik: {fmt_sayi(v)}<br>Yayıncı: {y if isinstance(y, str) else '—'}"
        for b, c, v, y in zip(ust["baslik"], ust["cikis_yili"], ust["populerlik"], ust["yayinci"])
    ] + [""] * bos
    return dict(x=x, y=y, text=metin, hovertext=hover, marker=dict(color=renk))


def _eksenler(r, yil):
    """Her karede değişen eksen ayarları: x aralığı ve y eksenindeki oyun adları."""
    ayar = {}
    for i, p in enumerate(r["platformlar"], 1):
        ek = "" if i == 1 else str(i)
        ust = r["kareler"][(p, yil)]
        dolu = len(ust) > 0
        adlar = [f"{s}. {_kisalt(b, 24)} ({c})" for s, b, c in zip(ust["sira"], ust["baslik"], ust["cikis_yili"])]
        adlar += [f"{s}." for s in range(len(ust) + 1, r["n"] + 1)]
        ayar[f"xaxis{ek}"] = dict(range=[0, float(ust["populerlik"].max() * 1.22) if dolu else 1.0],
                                  showticklabels=dolu)
        ayar[f"yaxis{ek}"] = dict(ticktext=adlar)
    return ayar


def _durum_metni(r, p, yil):
    if yil < r["ilk_yil"][p]:
        return f"{p} mağazası henüz yok (açılış: {r['ilk_yil'][p]})"
    if yil == r["ilk_yil"][p]:
        return "Mağazanın ilk yılı: listenin tamamı yeni"
    yeni = int(r["kareler"][(p, yil)]["yeni"].sum())
    return f"Bu yıl çıkıp listeye giren: <b>{yeni}</b>"


def _yaris(r):
    p1, p2 = r["platformlar"]
    n, yillar = r["n"], r["yillar"]
    fig = make_subplots(rows=1, cols=2, subplot_titles=(p1, p2), horizontal_spacing=0.24)
    for kolon, p in enumerate((p1, p2), 1):
        fig.add_trace(go.Bar(
            orientation="h", name=p, showlegend=False, textposition="outside",
            textfont=dict(color="#334155", size=12), hoverinfo="text", cliponaxis=False,
            **_iz(r, p, yillar[0]),
        ), row=1, col=kolon)
        fig.update_yaxes(autorange=False, range=[n + 0.6, 0.4], tickvals=list(range(1, n + 1)),
                         showgrid=False, tickfont=dict(size=12), automargin=False, row=1, col=kolon)
        # Oyun adları karede değiştiği için kenar boşluğu sabit: otomatik boşluk ilk kareye göre kalır.
        fig.update_xaxes(title_text="Popülerlik (puan / yorum sayısı)",
                         domain=[0, 0.41] if kolon == 1 else [0.6, 1], row=1, col=kolon)

    def notlar(yil):
        return [
            dict(text=f"<b>{yil}</b>", x=1.0, y=0.02, xref="paper", yref="paper", showarrow=False,
                 xanchor="right", yanchor="bottom", font=dict(size=56, color="rgba(100,116,139,0.22)")),
            dict(text=_durum_metni(r, p1, yil), x=-0.2, y=-0.15, xref="paper", yref="paper",
                 showarrow=False, xanchor="left", yanchor="top", font=dict(size=13, color=PLATFORM_RENK[p1])),
            dict(text=_durum_metni(r, p2, yil), x=0.6, y=-0.15, xref="paper", yref="paper",
                 showarrow=False, xanchor="left", yanchor="top", font=dict(size=13, color=PLATFORM_RENK[p2])),
        ]

    alt_baslik_notlari = list(fig.layout.annotations)  # alt grafik başlıkları korunmalı
    fig.frames = [
        go.Frame(
            name=str(yil),
            data=[go.Bar(**_iz(r, p1, yil)), go.Bar(**_iz(r, p2, yil))],
            traces=[0, 1],
            layout=go.Layout(annotations=alt_baslik_notlari + notlar(yil), **_eksenler(r, yil)),
        )
        for yil in yillar
    ]
    fig.update_layout(
        annotations=alt_baslik_notlari + notlar(yillar[0]), **_eksenler(r, yillar[0]),
        height=760, bargap=0.2, margin=dict(t=95, b=250, l=215, r=55),
        updatemenus=[dict(
            type="buttons", direction="left", x=-0.2, y=-0.25, xanchor="left", yanchor="top",
            showactive=False, pad=dict(r=10, t=0),
            buttons=[
                dict(label="▶ Oynat", method="animate", args=[None, dict(
                    frame=dict(duration=_SURE_MS, redraw=True), fromcurrent=True,
                    transition=dict(duration=_SURE_MS * 0.6, easing="cubic-in-out"))]),
                dict(label="⏸ Durdur", method="animate", args=[[None], dict(
                    frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))]),
            ],
        )],
        sliders=[dict(
            active=0, x=0.2, len=0.8, y=-0.2, yanchor="top", pad=dict(t=0),
            currentvalue=dict(prefix="Yıl: ", font=dict(size=14)),
            transition=dict(duration=0),
            steps=[dict(label=str(yil), method="animate", args=[[str(yil)], dict(
                frame=dict(duration=0, redraw=True), mode="immediate", transition=dict(duration=0))])
                for yil in yillar],
        )],
    )
    fig.add_trace(go.Bar(x=[None], y=[None], marker_color=VURGU, name="O yıl çıkan oyun"))
    for p in (p1, p2):
        fig.add_trace(go.Bar(x=[None], y=[None], marker_color=_ESKI_RENK[p], name=f"Daha önce çıkan ({p})"))
    fig.update_layout(legend=dict(orientation="h", x=-0.2, y=-0.42, xanchor="left", yanchor="top"))
    baslik(
        fig, "Yeni gelen tahta çıkabilir mi?",
        "Her yıl, o yıla kadar çıkan oyunlar arasında en popüler 10 oyun (popülerlik 2026’da ölçüldü)",
    )
    return fig.update_layout(title=dict(xref="container", x=0.012))


def _ozet_grafik(r):
    fig = go.Figure()
    for p in r["platformlar"]:
        o = r["ozet"][r["ozet"]["platform"] == p]
        fig.add_trace(go.Scatter(
            x=o["yil"], y=o["yeni_giren"], mode="lines+markers", name=p,
            line=dict(color=PLATFORM_RENK[p], width=3), marker=dict(size=9),
            customdata=np.stack([o["lider"], o["lider_yili"]], axis=-1),
            hovertemplate="%{x}: %{y} yeni oyun listeye girdi<br>Lider: %{customdata[0]} (%{customdata[1]})<extra>" + p + "</extra>",
        ))
    fig.update_yaxes(title_text=f"O yıl çıkıp ilk {r['n']}’e giren oyun", rangemode="tozero", dtick=1)
    fig.update_xaxes(title_text="Yıl", dtick=1)
    fig.update_layout(height=420, margin=dict(b=110),
                      legend=dict(orientation="h", y=-0.25, yanchor="top", x=0))
    return baslik(fig, "Her yıl kaç yeni oyun tahta çıktı?",
                  "Animasyondaki yeşil çubukların yıllara göre sayısı")


def top10_figures(mq, sv, r):
    return [_yaris(r), _ozet_grafik(r)]
