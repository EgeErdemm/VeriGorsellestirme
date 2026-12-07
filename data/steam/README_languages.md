# Steam VR dil desteği ve haritalar

`extract_languages.py` yalnızca `_cache.jsonl` ile `SteamVR_Games_2026.csv` dosyalarını okur. Yeniden üretmek için proje kökünde `notebook_review/.venv/bin/python data/steam/extract_languages.py` çalıştırılır.

Çıktı `SteamVR_Languages_2026.csv`, katalogdaki 2.000 oyunun 1.999’u için 9.430 oyun–dil satırı içerir. 2.000 oyunun tamamının `browse:<appid>` kaydı vardır. CSV’ye yalnızca `supported=true` satırları alınır. `tam_ses` ve `altyazi` bayrakları bağımsız olarak saklanır. Aynı oyun–dil kaydı yinelenirse her bayrak, kayıtlardan en az birinde doğruysa doğru olur.

## Enum adlarının doğrulanması

Aynı 101 oyun için `details:<appid>` kaydındaki `supported_languages` metni ile `browse:<appid>` kaydındaki desteklenen dil kodları karşılaştırıldı. Metinde ilk HTML satır sonundan başlayan tam ses dipnotu, HTML etiketleri ve yıldızlar çıkarıldı. HTML karakterleri çözüldü ve virgülle ayrılan adlar boşluk ve büyük/küçük harf farkları giderilerek karşılaştırıldı. Her oyunda ortak dil adlarının sayısı iki listenin birleşimindeki adların sayısına bölündü. Toplam oran, bu iki sayının oyunlar üzerinden toplanmasıyla hesaplandı.

- **Uyum %100 (790/790).** 101 oyunun 101’inde dil kümeleri aynıydı. Karşılaştırılan 34 farklı kod arasında eşleşmeyen kod yoktur. Örneğin, `2663530` numaralı oyunda enum 30, mağaza metnindeki “Indonesian” ile eşleşti.
- `elanguage=-1` olan satırların ayrımı `eadditionallanguage` alanıyla yapılır. `ek:10` Katalanca, `ek:21` İbranice, `ek:22` Hintçe ve `ek:35` Litvanca olarak karşılaştırmada doğrulandı.
- **Adı doğrulanmadı:** Ana kod `31` ile ek kodlar `0–9, 11–20, 23–24, 26–34, 36–37, 39–73` karşılaştırma örnekleminde desteklenen dil olarak yer almadı. Bu 69 kodun 486 kaydı, kodları ve bayraklarıyla CSV’de saklandı. Ülke atanmadığı için haritalarda görünmezler.

## Ülke ve dil seçimi

Haritalarda her ISO-3 konumu bir Steam diline bağlanır. Çok dilli ülkelerde tek bir dil seçildiği için renkten konuşur sayısı, oyuncu sayısı veya ülkedeki diğer dillerin desteği çıkarılamaz. Eşlemesi olmayan ülkeler açık gri kalır.

| Konum | Seçilen Steam dili | Seçim gerekçesi |
| --- | --- | --- |
| İsviçre (CHE) | Almanca | Almanca konuşulan nüfus ağırlığı |
| Belçika (BEL) | Felemenkçe | Felemenkçe konuşulan nüfus ağırlığı |
| Hindistan (IND) | Hintçe | Ülkenin geniş konuşur kitlesi olan dillerinden biri |
| Kanada (CAN), İrlanda (IRL) | İngilizce | Ülke genelinde yaygın kullanım |
| Güney Afrika (ZAF), Singapur (SGP), Filipinler (PHL) | İngilizce | Ortak iletişimde veya kamusal yaşamda yaygın kullanım |
| Pakistan (PAK), Tanzanya (TZA) | İngilizce | Resmî dil; Urduca ve Svahili Steam dil listesinde yok |
| Kamerun (CMR), Haiti (HTI), Madagaskar (MDG), Ruanda (RWA) | Fransızca | Eğitim veya kamusal kullanımda yer alan ortak Steam dili |
| Kırgızistan (KGZ), Kazakistan (KAZ), Belarus (BLR) | Rusça | Ülke içi iletişimde yaygın kullanım |
| Fildişi Sahili (CIV), Senegal (SEN), Burkina Faso (BFA), Mali (MLI), Nijer (NER) | Fransızca | Haritada ortak iletişim dili seçimi |
| Cibuti (DJI), Somali (SOM), Çad (TCD), Komorlar (COM), Kıbrıs (CYP) | Cibuti ve Somali’de Arapça, Çad ve Komorlar’da Fransızca, Kıbrıs’ta Yunanca | Birden fazla dil bulunan konumlar için tek seçim |
| Çin (CHN), Tayvan (TWN), Hong Kong (HKG), Makao (MAC) | Çin’de Basitleştirilmiş Çince, diğerlerinde Geleneksel Çince | Steam’in ayırdığı yazı biçimleri |
| İspanya (ESP), İspanyolca konuşulan Latin Amerika, Portekiz (PRT), Brezilya (BRA) | İlgili bölgesel İspanyolca veya Portekizce | Steam’in Avrupa ve Amerika için ayrı tuttuğu dil seçenekleri |

## Hesap kapsamı

İlk harita 2016’dan veri toplama yılından önceki son yıla kadar ilerler. İlk karede 2016’dan önce çıkan oyunlar da dahildir. Payda, doğrudan o yılın sonuna kadar çıkan Steam VR oyunlarının sayısıdır. Skala her karede %0–100’dür. Dil bilgisi mağazanın toplama günündeki durumunu gösterir. Bir çevirinin eklendiği tarih önbellekte bulunmaz.

İkinci harita tarihli Steam VR örnekleminin tamamını, kısmi 2026 yılı dahil, kullanır. Her oyun için mağazadaki ilk tür kullanılır. En az 30 oyun tarafından desteklenen bir dilde, en az 10 oyunu bulunan türler karşılaştırılır. Türe ait oyunların o dildeki payı, aynı türün bütün örneklemdeki payına bölünür. Birin üstündeki en yüksek oran seçilir. Eşitlikte önce o dildeki tür oyunlarının sayısı, ardından Türkçe tür adı kullanılır.

Plotly, dünya geometrisini görüntüleme anında `cdn.plot.ly` üzerinden yükler. Küçük konumların ayrı alan olarak renklendirilebilmesi Plotly geometrisinin kapsamına bağlıdır.

## Ek notlar (denetim sonrası)

- `ek:21` (İbranice) ve `ek:22` (Hintçe) karşılaştırma örnekleminde yalnız aynı tek oyunda birlikte geçiyor; küme olarak doğrulandı, birbirine göre sırası alfabetik enum sırasına dayanıyor.
- Dil → tür haritasında İngilizce hesaba katılmaz: oyunların %99'undan fazlasında bulunduğu için her türün oranı 1,0 çıkar ve karşılaştırma anlamsızdır. İngilizce konuşulan ülkeler bu haritada gri görünür.
