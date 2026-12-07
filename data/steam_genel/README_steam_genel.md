# Steam Genel oyunları

`SteamGenel_Games_2026.csv`, ABD Steam mağazasından İngilizce toplanan VR dışı oyun örneklemidir. Her oyun satırı bir Steam `appid` değerini temsil eder.

## Derleme ve doğrulama

**2026-11-28 UTC.** Oyun CSV’si **2000 benzersiz oyun ve 32 sütun** içerir. Kaynak zamanları `2026-11-28T20:15:12+00:00` ile `2026-11-28T20:41:45+00:00` arasındadır. Toplu `appdetails` fiyatı 1835 oyun satırında kullanıldı.

`SteamGenel_Languages_2026.csv` **16325 oyun–dil satırı ve 5 sütun** içerir. Desteklenen en az bir dil 1999 oyun için listelendi. Adı doğrulanmayan dil kodları: `29` (1 kayıt), `31` (52 kayıt), `ek:0` (34 kayıt), `ek:1` (34 kayıt), `ek:11` (33 kayıt), `ek:12` (41 kayıt), `ek:13` (33 kayıt), `ek:14` (36 kayıt), `ek:15` (40 kayıt), `ek:16` (35 kayıt), `ek:17` (34 kayıt), `ek:18` (33 kayıt), `ek:19` (34 kayıt), `ek:2` (33 kayıt), `ek:20` (33 kayıt), `ek:23` (33 kayıt), `ek:24` (33 kayıt), `ek:26` (35 kayıt), `ek:27` (33 kayıt), `ek:28` (38 kayıt), `ek:29` (33 kayıt), `ek:3` (33 kayıt), `ek:30` (33 kayıt), `ek:31` (33 kayıt), `ek:32` (33 kayıt), `ek:33` (33 kayıt), `ek:34` (36 kayıt), `ek:36` (33 kayıt), `ek:37` (35 kayıt), `ek:39` (33 kayıt), `ek:4` (33 kayıt), `ek:40` (33 kayıt), `ek:41` (33 kayıt), `ek:42` (34 kayıt), `ek:43` (33 kayıt), `ek:44` (33 kayıt), `ek:45` (33 kayıt), `ek:46` (38 kayıt), `ek:47` (33 kayıt), `ek:48` (33 kayıt), `ek:49` (40 kayıt), `ek:5` (35 kayıt), `ek:50` (33 kayıt), `ek:51` (33 kayıt), `ek:52` (33 kayıt), `ek:53` (42 kayıt), `ek:54` (35 kayıt), `ek:55` (33 kayıt), `ek:56` (33 kayıt), `ek:57` (34 kayıt), `ek:58` (33 kayıt), `ek:59` (34 kayıt), `ek:6` (37 kayıt), `ek:60` (34 kayıt), `ek:61` (33 kayıt), `ek:62` (33 kayıt), `ek:63` (33 kayıt), `ek:64` (33 kayıt), `ek:65` (35 kayıt), `ek:66` (33 kayıt), `ek:67` (33 kayıt), `ek:68` (34 kayıt), `ek:69` (33 kayıt), `ek:7` (34 kayıt), `ek:70` (33 kayıt), `ek:71` (33 kayıt), `ek:72` (33 kayıt), `ek:73` (33 kayıt), `ek:8` (38 kayıt), `ek:9` (33 kayıt).

### SHA-256

- `SteamGenel_Games_2026.csv` — `4aab27f69a746301e0f97f339915b6513724211b1cb3cffacc3ecaf90f70dd2c`
- `SteamGenel_Languages_2026.csv` — `196061e25d983bc13558fb8a2686648eae8fa0499993b21f51ef4518aec9ed87`
- `SteamGenel_SearchRanks_2026.csv` — `063be43f8bdc73c451d0cc58a44b7eebf9a31cc399b7d8b14cc6cc242a5a0402`

| Sütun | Eksik satır | Eksik oranı |
| --- | ---: | ---: |
| `appid` | 0 | %0,00 |
| `title` | 0 | %0,00 |
| `developer` | 2 | %0,10 |
| `publisher` | 6 | %0,30 |
| `release_date` | 5 | %0,25 |
| `release_year` | 5 | %0,25 |
| `genres` | 3 | %0,15 |
| `vr_support` | 0 | %0,00 |
| `price_usd` | 7 | %0,35 |
| `initial_price_usd` | 7 | %0,35 |
| `discount_pct` | 7 | %0,35 |
| `is_free` | 0 | %0,00 |
| `positive` | 2000 | %100,00 |
| `negative` | 2000 | %100,00 |
| `total_reviews` | 0 | %0,00 |
| `positive_ratio` | 0 | %0,00 |
| `review_score_desc` | 0 | %0,00 |
| `owners_low` | 2000 | %100,00 |
| `owners_high` | 2000 | %100,00 |
| `owners_mid` | 2000 | %100,00 |
| `ccu` | 2000 | %100,00 |
| `avg_playtime_min` | 2000 | %100,00 |
| `median_playtime_min` | 2000 | %100,00 |
| `screenshot_count` | 0 | %0,00 |
| `movie_count` | 0 | %0,00 |
| `desc_chars` | 42 | %2,10 |
| `language_count` | 1 | %0,05 |
| `dlc_count` | 0 | %0,00 |
| `metacritic` | 1810 | %90,50 |
| `has_website` | 0 | %0,00 |
| `source` | 0 | %0,00 |
| `collected_at` | 0 | %0,00 |

## Kaynaklar ve kapsam

- Steam Store araması `category1=998`, `cc=us`, `l=english` parametreleriyle, varsayılan sıralamada ve VR filtresi kapalı olarak sayfalandı. [Steam Store araması](https://store.steampowered.com/search/results/?category1=998&cc=us&l=english&start=0&count=100&infinite=1)
- Store Browse, uygulama türünü, yayım durumunu, VR kategorilerini ve oyun meta verisini doğrular. [Store Browse](https://api.steampowered.com/IStoreBrowseService/GetItems/v1/)
- ABD fiyatları toplu `appdetails` `price_overview` filtresiyle alındı. Store Browse’daki tek oyun fiyatı ve ücretsiz işareti Steam VR betiğindeki kurallarla kullanıldı. [Store appdetails](https://store.steampowered.com/api/appdetails?appids=1091500&filters=price_overview&cc=us&l=english)

### Örneklem tasarımı

- Steam VR arama önbelleğinin `search:0` kaydında `total_count=7157`. Derinlik oranı `2000 / 7157` (%27.9447).
- Steam Genel arama önbelleğinin `search:0` kaydında `total_count=192311`. Arama penceresi `round(192311 × 2000 / 7157) = 53741` ve bir tabanlı sıralar 1–53741 aralığında.
- `seed=2026` ile 100 sonuçluk, çakışmasız sayfaların sıfır tabanlı başlangıçları karıştırıldı. Ziyaret sırasıyla 21 ofset: `31000, 12000, 20700, 2000, 16900, 21100, 5600, 17900, 27700, 11200, 52500, 39000, 36100, 3400, 4400, 6300, 9700, 19500, 9400, 16800, 42300`. Bir sayfa pencere sınırını aşarsa yalnız pencere içindeki sonuçları kullanılır.
- Steam VR CSV’siyle çakışan kimlikler, mağazada VR desteği bildirilen oyunlar, oyun olmayan girdiler, yayımlanmamış oyunlar ve tekrarlanan kimlikler elendi. Ziyaret sırasındaki 2000. geçerli oyunda duruldu. Arama sırası en küçük 2001, medyan 16931.5, en büyük 52600.
- Eski tasarım varsayılan sıralamanın başından ilk 2000 geçerli oyunu alıyordu. `2000 / 192311` katalog derinliği için yaklaşık %1.0400 referansıdır. Yeni tasarım VR ile aynı göreli pencere derinliğinde rastgele sayfalar kullanır.

Steam VR örneklemi SteamSpy `VR` ve `VR Only` etiket adaylarıyla başladı ve VR filtreli Steam aramasıyla tamamlandı. Steam Genel adaylarının tamamı Steam Store aramasından geldi. Varsayılan mağaza sırası iki örneklemi de popüler oyunlara eğilimli kılar. Steam VR örnekleminde sınırlı tekil ayrıntı ve SteamSpy verisi kullanıldı. Steam Genel derlemesi Store Browse ve toplu fiyat yanıtlarına dayanır.

## Sütunlar

Oyun CSV’si Steam VR sütun şemasını aynı sırayla kullanır. Tüm oyunların `vr_support` değeri `None` metnidir. Pandas’ta bu metni korumak ve yalnız boş alanları eksik okumak için `pd.read_csv(path, keep_default_na=False, na_values=[""])` kullanın. İnceleme sayısı ve olumlu yorum oranı Store Browse özetinden alınır. Kesin olumlu ve olumsuz inceleme adetleri, sahiplik, eşzamanlı oyuncu ve oynama süreleri boş bırakılır. [Steam VR sütun şeması](../steam/README_steam.md#sütunlar)

`SteamGenel_SearchRanks_2026.csv` dosyasındaki `appid` oyun kimliğidir. `arama_sirasi` adayın elenmeyen ve elenen sonuçlar birlikte sayıldığında mağaza yanıtındaki bir tabanlı konumudur. Satır sırası oyun CSV’siyle aynıdır.

Dil CSV’si [Steam VR dil şemasını](../steam/README_languages.md) kullanır. `appid` Steam uygulama kimliğidir. `dil_kodu` Steam dil enum kodudur. Ek dil kodları `ek:` öneki taşır. `dil` Türkçe dil adıdır. `tam_ses` ve `altyazi` mağazanın destek işaretleridir. `supported=True` kayıtları alınır ve yinelenen oyun–dil çiftlerinde ses ve altyazı işaretleri birleştirilir.

## Yeniden çalıştırma

```bash
notebook_review/.venv/bin/python data/steam_genel/collect_steam_general.py
```

İstekler arasında en az 1,5 saniye bırakılır. HTTP 429 durumunda `Retry-After` ve artan bekleme süresi uygulanır. HTTP 5xx yanıtlarında artan bekleme süresi uygulanır. Bu dizindeki `_cache.jsonl` arama sonuçlarını, Store Browse yanıtlarını ve fiyat kayıtlarını saklar. Aynı komut önbellekteki yanıtları kullanarak devam eder.

## Sınırlılıklar

- Örneklem ABD mağazasındaki görünürlüğe ve derleme sırasında gözlenen varsayılan sıraya bağlıdır. Sıra, fiyat ve inceleme değerleri zamanla değişir.
- Sayfalar gruplar hâlinde örneklenir. Son sayfada yalnız hedefe ulaşana kadar ilerlenir. Eşlenen oran katalogdaki göreli derinliği karşılaştırır. İki örneklemin seçim yöntemi farklıdır ve üst pencerenin dışı temsil edilmez.
- İndirimdeki oyun payı (`discount_pct > 0`, payda tüm oyunlar, boş fiyatlar indirimli sayılmadı) Steam VR örnekleminde %9.00 (180/2000, 2026-11-27 UTC) ve Steam Genel örnekleminde %21.25 (425/2000, 2026-11-28 UTC). Genel ile VR arasındaki fark +12.25 yüzde puan. Önbellek kullanıldığı için fiyatların kaynak zamanları değişebilir. Derleme tarihleri ve mağaza kampanyaları karşılaştırmayı etkileyebilir.
- Store Browse inceleme özeti Steam’in mağaza filtrelerine tabidir. Olumlu yorum oranı kaynaktaki tam yüzdeden türetilir.
- Steam çıkış tarihi eksikse tarih ve yıl sütunları boş bırakılır. Oyunun ilk çıkış tarihi Steam çıkış tarihinin yerine kullanılmaz.
- Mağaza dil alanları oyunların dil desteğini ölçer. Oyuncu coğrafyası bu kaynaklarda bulunmaz.

## Excel çalışma kitabı

`excel/SteamGenel_Games_2026.xlsx`, Steam Genel (VR olmayan oyunlar) örneklemini Steam VR çalışma kitabının sayfa sırası ve stiliyle sunar. İki Steam Genel CSV’sini kullanır.

- Steam VR çalışma kitabındaki «VR Destek Tipine Göre» sayfasının yerinde «Dil Desteği» sayfası bulunur. Tablo her dil için benzersiz oyun sayısını ve bunun 2.000 oyun içindeki payını gösterir. Grafik en yaygın 12 dili gösterir. Adı doğrulanmamış kodlar kaynak CSV’deki etiketleriyle tabloda yer alır.
- Kapaktaki VR Only göstergesinin ve «Yıla Göre» çizgi grafiğindeki VR Only serisinin yerini en az bir DLC barındıran oyunların payı alır.
- Kalite raporundaki kaynak kapsamı ve uç değer örnekleri Steam Genel verisinden hesaplanır. Kesin olumlu ve olumsuz yorum adetleri, sahiplik, eşzamanlı oyuncu ve oynama süresi alanları ortak şemada boş olarak korunur.

Üretim için proje kökünde, pandas, NumPy ve openpyxl kurulu olan proje Python ortamıyla çalıştırın.

```bash
notebook_review/.venv/bin/python excel/scripts/build_steam_genel_excel.py
```
