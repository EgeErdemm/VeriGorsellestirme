# Steam VR oyunları

`SteamVR_Games_2026.csv`, ABD Steam mağazasında İngilizce olarak toplanan bağımsız Steam VR verisidir. Bir satır bir Steam `appid` değerini temsil eder.

## Derleme ve doğrulama

**27 Kasım 2026 UTC.** Pandas 3.1.1 ile **2.000 benzersiz oyun ve 32 sütun** doğrulandı. VR dağılımı 1.514 VR Only ve 486 VR Supported. CSV’deki en erken ve en geç kaynak zamanları sırasıyla `2026-11-27T18:42:06+00:00` ve `2026-11-27T18:53:49+00:00`.

Bu derlemede 100 oyun için tekil zenginleştirme denendi. CSV’de 101 tekil Store `appdetails` kaydı, 1500 toplu `appdetails` fiyat kaydı ve 167 SteamSpy eşleşmesi kullanıldı. Kesin olumlu ve olumsuz inceleme adedi 147 oyunda, toplam inceleme sayısı 2000 oyunda mevcut.

**İnceleme düzeltmesi.** SteamSpy olumlu ve olumsuz adetleri sıfır olduğunda, Store Browse pozitif bir toplam ve olumlu yüzde bildiriyorsa toplam ile oran Store Browse’dan alınır ve kesin adetler boş bırakılır. Önbellekten ağ isteği olmadan yapılan düzeltme 20 satırı etkiledi. Sıfır toplamlı oyun sayısı 22’den 2’ye düştü. Örneğin Escape Simulator 2 (`2879840`) için toplam 4.738 ve olumlu oran %91 oldu.

Önbellekten yeniden üretilen CSV için SHA-256 `d81dd8c67a51ec7cf2e86ccfffc754d8c67017a7ed71a680d19cd870a75b72d2`.

| Sütun | Eksik satır | Eksik oranı |
| --- | ---: | ---: |
| `appid` | 0 | %0,00 |
| `title` | 0 | %0,00 |
| `developer` | 3 | %0,15 |
| `publisher` | 6 | %0,30 |
| `release_date` | 1 | %0,05 |
| `release_year` | 1 | %0,05 |
| `genres` | 0 | %0,00 |
| `vr_support` | 0 | %0,00 |
| `price_usd` | 2 | %0,10 |
| `initial_price_usd` | 2 | %0,10 |
| `discount_pct` | 2 | %0,10 |
| `is_free` | 0 | %0,00 |
| `positive` | 1853 | %92,65 |
| `negative` | 1853 | %92,65 |
| `total_reviews` | 0 | %0,00 |
| `positive_ratio` | 2 | %0,10 |
| `review_score_desc` | 0 | %0,00 |
| `owners_low` | 1833 | %91,65 |
| `owners_high` | 1833 | %91,65 |
| `owners_mid` | 1833 | %91,65 |
| `ccu` | 1833 | %91,65 |
| `avg_playtime_min` | 1833 | %91,65 |
| `median_playtime_min` | 1833 | %91,65 |
| `screenshot_count` | 0 | %0,00 |
| `movie_count` | 0 | %0,00 |
| `desc_chars` | 1 | %0,05 |
| `language_count` | 0 | %0,00 |
| `dlc_count` | 0 | %0,00 |
| `metacritic` | 1868 | %93,40 |
| `has_website` | 0 | %0,00 |
| `source` | 0 | %0,00 |
| `collected_at` | 0 | %0,00 |

## Kaynaklar ve kapsam

- SteamDB’nin VR etiket sayfası denendi. HTTP 403 ve `cf-mitigated: challenge` döndü. İstek bu noktada sonlandırıldı. [SteamDB VR](https://steamdb.info/tag/21978/)
- SteamSpy `VR` ve `VR Only` etiket istekleri sırasıyla 125 ve 26 kayıt döndürdü. Aday kimlikleri tekilleştirildi. Sahiplik, eşzamanlı oyuncu sayısı, oynama süresi ve varsa inceleme adetleri SteamSpy etiket, `all` ve oyun ayrıntısı yanıtlarından gelir. [SteamSpy API](https://steamspy.com/api.php)
- Steam Store `Games` ve VR filtreli arama sonuçları aday havuzunu tamamlar. Steam Store Browse sonuçları uygulama türünü, VR kategorisini ve mağaza meta verisini doğrular. ABD fiyatları `appdetails` üzerinden toplu alınır. Tekil `appdetails` yanıtı alındığında mağaza sütunları için önceliklidir. [Steam Store araması](https://store.steampowered.com/search/?category1=998&vrsupport=401%2C402), [Store Browse](https://api.steampowered.com/IStoreBrowseService/GetItems/v1/), [Store appdetails örneği](https://store.steampowered.com/api/appdetails?appids=546560&cc=us&l=english)
- Steam Reviews JSON isteğinde dil ve satın alma türü `all` olarak ayarlanır. Denenen istekler mağaza ana sayfasına HTTP 302 ile yönlendirildi. Bu derlemede mevcut kesin adetler SteamSpy’dan, değerlendirme etiketi Steam Store Browse özetinden alınmıştır. [Steamworks inceleme belgeleri](https://partner.steamgames.com/doc/store/getreviews)

Örneklem önce SteamSpy etiket adaylarını, ardından Steam Store aramasının varsayılan sırasındaki adayları kullanır. Mağaza verisinde oyun türü ve VR desteği doğrulanan yayımlanmış ilk 2.000 benzersiz uygulama alınır. DLC, demo, araç, video ve paket türleri kapsam dışıdır. VR zorunluluğu bildiren oyunlar `VR Only` olarak sınıflandırılır. VR desteği veya hareket izlemeli kumanda desteği bildiren diğer uygun oyunlar `VR Supported` olarak sınıflandırılır.

## Sütunlar

| Sütun | Açıklama |
| --- | --- |
| `appid` | Steam uygulama kimliği |
| `title` | Steam mağazasındaki oyun adı |
| `developer`, `publisher` | Geliştirici ve yayıncı adları. Birden çok ad için ayraç ` \| ` |
| `release_date`, `release_year` | Steam çıkış tarihi `YYYY-MM-DD` ve tarihten türetilen yıl |
| `genres` | Steam mağazası türleri. Ayraç ` \| ` |
| `vr_support` | `VR Only` veya `VR Supported` |
| `price_usd`, `initial_price_usd` | ABD mağazasında güncel ve indirim öncesi fiyat, USD |
| `discount_pct` | İndirim yüzdesi, 0–100 |
| `is_free` | Steam'in ücretsiz uygulama işareti |
| `positive`, `negative` | Kaynağın raporladığı olumlu ve olumsuz Steam inceleme adetleri |
| `total_reviews` | Olumlu ve olumsuz adetlerin toplamı. Kesin adetler bulunmadığında Store Browse’un raporladığı toplam |
| `positive_ratio` | Olumlu adedin toplama oranı, 0–1. Kesin adetler bulunmadığında Store Browse’un tam yüzde olarak raporladığı oranın 0–1 karşılığı. Toplam sıfırsa boş |
| `review_score_desc` | Steam inceleme kategorisi veya inceleme durumu metni |
| `owners_low`, `owners_high`, `owners_mid` | SteamSpy sahiplik tahmininin alt ve üst sınırı ile aritmetik orta noktası |
| `ccu` | SteamSpy kaydındaki eşzamanlı oyuncu sayısı |
| `avg_playtime_min`, `median_playtime_min` | SteamSpy tüm zamanlar ortalama ve medyan oynama süreleri, dakika |
| `screenshot_count`, `movie_count` | Kaynakta dönen ekran görüntüsü ve fragman sayısı |
| `desc_chars` | Steam kısa açıklamasının karakter sayısı |
| `language_count` | Arayüz, ses veya altyazı desteği listelenen farklı dil sayısı |
| `dlc_count` | Steam’in listelediği DLC sayısı. Store Browse için satın alma bölümündeki sayı |
| `metacritic` | Steam’de yayımlanan Metacritic puanı, 0–100 |
| `has_website` | Steam meta verisinde bir resmî site bağlantısı bulunma durumu |
| `source` | Satıra veri sağlayan kaynaklar. Ayraç ` \| ` |
| `collected_at` | Satıra veri sağlayan yanıtların en yeni toplanma zamanı, UTC ve ISO 8601 |

Platform, yaş ve hareket izlemeli kumanda verisi, kaynakta bulunduğunda Store yanıtlarıyla birlikte önbellekte tutulur. CSV 32 sütun içerir.

## Yeniden çalıştırma

Betik, macOS veya Linux üzerinde Python 3 ve `curl` 7.84 veya üstüyle çalışır. Bulunduğu dizine yazar ve HTTPS bağlantılarında sistem sertifika doğrulamasını kullanır.

```bash
python3 data/steam/collect_steam_vr.py
```

İstekler arasında en az 1,5 saniye bırakılır. SteamSpy `all` istekleri arasında en az 60 saniye bırakılır. HTTP 429 durumunda `Retry-After` ve artan bekleme süresi uygulanır. `_cache.jsonl` başarılı yanıtları saklar. Aynı komut yeniden çalıştırıldığında bu yanıtlar tekrar indirilmeden devam edilir. CSV, katalog tamamlandığında ve tekil zenginleştirme sırasında düzenli olarak atomik biçimde yenilenir.

`--bulk-only` katalog, toplu fiyatlar ve mevcut önbellekten CSV üretir. `--enrich-limit N` tekil ayrıntı isteklerinin kapsadığı oyun sayısını bir çalıştırma için sınırlar. `--target N` örneklem büyüklüğünü, `--spy-pages N` SteamSpy toplu sayfa üst sınırını ayarlar. Varsayılan toplama hedefi 2.000 oyundur. Tam tekil zenginleştirme 2.000 oyun için birkaç saat sürebilir.

## Sınırlılıklar

- Örneklem Steam Store sıralamasına ve ABD mağazasının görünürlüğüne bağlıdır. Mağaza sıralaması, fiyatlar ve değerlendirmeler zamanla değişir.
- SteamSpy sahiplik tahminleri aralıklıdır. SteamSpy kaydı bulunmayan oyunlarda sahiplik, oyuncu ve oynama süresi alanları boş kalır. İnceleme adetleri kaynakların farklı filtreleri veya toplama zamanları nedeniyle farklılaşabilir. Store Browse özeti mağazanın satın alma ve konu dışı etkinlik filtrelerine tabidir. Kesin olumlu ve olumsuz adetler yalnız bunları doğrudan sağlayan yanıtlardan alınır.
- Fiyat, ABD mağazasında bir USD fiyatı gözlendiğinde veya oyun ücretsiz işaretlendiğinde doldurulur. Çok oyunlu paket fiyatları kullanılmaz. Metacritic puanı ve çıkış tarihi yalnız kaynakta kullanılabilir değer varsa doldurulur.
- Store Browse ile `appdetails` farklı fragman ve DLC listeleri döndürebilir. Veri aynı kaynakta ve aynı anda alınmış tek bir anlık görüntü olarak değerlendirilmemelidir.
