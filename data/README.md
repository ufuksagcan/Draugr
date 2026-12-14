# Draugr eğitim verisi

Draugr'un dil modeli sürümü için girdi → anlatım çiftleri. Model, yıldız kartındaki ölçülmüş değerlerden
(`facts`) serbest bir anlatım yazmayı öğrenecek; README'deki dört kural burada da geçerli: yalnızca ölçülmüş
değerler, her değerin kaynağı, türetilenlerin işaretlenmesi, şüpheli ölçümlerin atılması.

## Adımlar

| Betik | Ne yapar |
|---|---|
| `collect_gaia.py` | Gaia DR3'ten (ESA arşivi, ADQL) 12 katmanlı, tüm gökyüzüne yayılmış ~37 bin yıldız çeker ve sitedeki yıldız kartı alanlarına çevirir. |
| `narrate_batch.js` | Her kart için `src/draugr.js`'in kendisiyle Türkçe ve İngilizce şablon anlatımı ve modelin girdisi `facts`'i yazar. LichSpec'in parlak/adlı yıldız kataloğu (`bright_stars.json`, ~15,5 bin) da eklenir. |
| `narrate_deep.js` | LichSpec'in derin gök (OpenNGC, Green 2019 SNR, Barnard, Sharpless…) ve kompakt cisim (ATNF pulsarları, McGill magnetarları, BlackCAT/WATCHDOG kara delikleri) kataloglarındaki her cisim için sitedeki TR/EN anlatımı ve modelin girdisini (`facts`: katalog alanları, türetilen değerler, anılan kaynaklar) yazar. `node data/narrate_deep.js <LichSpec>/web/js/deepsky.js <LichSpec>/web/data > kartlar.jsonl` |
| `split.py` | Kimliğe göre sabit train / val / test (%90 / %5 / %5). |
| `verify.py` | Uydurma sayı denetimi: bir metindeki her sayı girdide var mı? Şablon anlatımların tamamı geçiyor; dil modelinin yazdıkları bununla süzülür. |
| `kaggle/draugr_veri.ipynb` | Hepsini Kaggle'da çalıştırır; GPU varsa açık bir dil modeliyle serbest anlatım üretip `verify.py`'den geçirir. |

## Katmanlar (`collect_gaia.py`)

genel (G < 17) 9000 · RVS element oranları 5000 · FLAME kütle/yaş 4000 · sıcak (> 10 000 K) 2500 ·
kırmızı cüce 2500 · dev (log g < 2,5) 2500 · beyaz cüce 2000 · metalce fakir ([M/H] < −1,5) 2000 ·
çift (RUWE > 1,4 ya da NSS) 2000 · değişken 2500 · yakın (ϖ > 40 mas) 2000 · hızlı (|RV| > 150 km/s) 1000.

ESA arşivi anonim sorguyu 60 saniyede kesiyor. Bu yüzden her sorgu tek bir HEALPix seviye-5 pikseline
(source_id aralığı) bakar; pikseller karıştırılır ve her birinden en çok birkaç düzine yıldız alınır.

## Bir satır (`pairs.jsonl`)

```json
{"id": "gaia:…", "stratum": "dev",
 "facts": {"gaia": "…", "g": 12.3, "bprp": 1.4, "plx": 0.8, "eplx": 0.02, "teff": 4600, "logg": 2.3, "mh": -0.4,
           "origin": "gaia_dr3", "derived": {"dist_pc": 1250, "dist_ly": 4077, "teff": 4600, "cls": "K", "lum_class": "III"}},
 "narration_tr": "…", "narration_en": "…",
 "extra": {"vari_class": null, "evolstage_flame": 520, "has_xp_continuous": true, …}}
```

`extra.has_xp_continuous` olan yıldızlar Poltergeist'e verilebilir; onun element tahminleri sonraki sürümde `facts`'e eklenecek.

## Yerelde

```
python data/collect_gaia.py --out out/ --scale 0.05      # hızlı deneme
node data/narrate_batch.js out/cards.jsonl path/to/bright_stars.json > out/pairs.jsonl
python data/split.py out/pairs.jsonl out/
```
