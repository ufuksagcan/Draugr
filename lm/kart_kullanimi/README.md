# Kart kullanımı eğitimi

Kartsız sohbet verisiyle (genel astronomi soru-cevapları) eğitilen model, sitede bir yıldız seçilince gelen
kartı nasıl kullanacağını bilmez. Eski model ise kartı satır satır kopyalamayı öğrenmişti. Bu klasör ikisinin
arasını kuran küçük bir set üretir: kart + soru + **kartın yalnızca gereken alanını** kullanan, kısa bir genel
bilgiyle açıklayan cevap. Bu set kartsız verinin içine %10-20 oranında karıştırılır.

## Adımlar

```
python lm/kart_kullanimi/gaia_cek.py --sayi 7000 --cikti out/kartlar_gaia.jsonl          # Gaia DR3'ten rastgele yıldız
python lm/kart_kullanimi/uret.py --kartlar out/kartlar_gaia.jsonl --sayi 8000 \
       --genel draugr/qwen_buyuk --cikti out/kart_sohbet.jsonl                           # soru-cevaplar
python lm/kart_kullanimi/karistir.py --kart out/kart_sohbet.jsonl --qwen draugr/qwen_buyuk \
       --oran 0.15 --cikti out/karisik                                                    # karıştır + böl
python lm/kart_kullanimi/denetle.py --veri out/kart_sohbet.jsonl                         # şablon ve kopya denetimi
```

Ağ yoksa `gaia_cek.py --yerel lichspec_draugr_dataset/temiz/cards.jsonl` eski temiz kartlardan seçer.
Takımyıldız için `astropy` gerekir (yoksa alan yazılmaz).

| Dosya | Ne yapar |
|---|---|
| `gaia_cek.py` | Gaia'nın `random_index` sütunuyla tüm gökten rastgele yıldız çeker. %62 rastgele (G < 17); kalanı nadir türler için katmanlar: parlak (G < 9), yakın (ϖ > 20 mas), dev (log g < 3), sıcak (> 9 000 K), hızlı (\|RV\| > 100 km/s). Eski temizlik kuralları geçerli: fotometrik [M/H] alınmaz, ≥ 13 milyar yıllık FLAME yaşı ve sıcaklıkla çelişen ESP-HS türü atılır, paralaks hatası > %20 ise uzaklık yazılmaz. |
| `sablonlar.py` | **Dil başına 517, toplam 1.034 soru şablonu**, 40 konu (uzaklık, ışığın yaşı, yolculuk, görünürlük, sıcaklık, renk, Wien tepesi, tayf, evre, dev mi, Güneş'e benzerlik, log g, yarıçap, hacim, kütle, yoğunluk, ışınım, yaşanabilir bölge, yaş, ömür, kader, dikine hız, öz hareket, teğet hız, çift, değişen, metal, konum, takımyıldız, kimlik, kaynak, ölçüm mü tahmin mi, gezegen…) + adı geçen başka yıldız + kartsız sorular. Her biri ayrı yazıldı; aynı cümlenin kelime değiştirilmiş kopyası değil. |
| `cevaplar.py` | Konu başına cevap: gereken değer(ler) + Güneş, Dünya ya da çıplak göz sınırıyla kıyas ya da ne anlama geldiği. Karttan türetilen sayılar (Wien tepesi, yaşanabilir bölge, ömür, teğet hız, yoğunluk…) "≈, hesap" diye işaretlenir. Alan yoksa sayı uydurmadan neden olmadığını ve nasıl ölçüldüğünü söyler. |
| `uret.py` | Örnekleri üretir. Durumlar: **uygun** %66, **eksik** %12 (alan karttan silinir), **adlı** %8 (soru Betelgeuse gibi başka bir yıldızı soruyor, kart rastgele bir Gaia yıldızının: kart kullanılmaz), **genel** %8 (kartla ilgisiz genel soru + rastgele kart: cevap sorunun kendi cevabı), **kartsız** %6 ("bu yıldız" deniyor ama kart yok: önce yıldız seçilmesi istenir). Örneklerin ~%25'i iki soruludur. Şablonlar sırayla dağıtılır, hepsi eşit kullanılır. `--dil tr|en|ikisi`. |
| `karistir.py` | Kartsız veriyle karıştırır ve böler (%90/5/5). Kartsız Qwen verisi tamamen İngilizce olduğu için `--sohbet draugr/sohbet_v2 --sohbet-sayi 13000` eski Türkçe kartlı sohbetlerden de alır (kartı satır satır anlatan "anlat" turları atılır); böylece Türkçe payı ~%31 olur. Kart örnekleri yıldıza göre bölünür. Genel örneklerde kullanılan Qwen soruları kartsız veriden çıkarılır. |
| `denetle.py` | Şablon sayısı, birebir ya da çok benzer (Jaccard ≥ 0,75) soru çiftleri; cevaplarda geçen kart değeri sayısı (kopya ölçüsü) ve adlı/eksik cevaplara karttan sayı sızıp sızmadığı. |

## Biçim

Eski sohbet verisiyle aynı alanlar (`id, dil, tur, kart, mesajlar, metin`), ek olarak `durum` ve her mesajda
`konu`, `sablon`. `tur` kart örneklerinde `kart_kullan`, kartsız veride `genel`. `metin`:

```
<|kart|>{"gaia":"…","con":"Aqr","g":16.77,"plx":0.9764,…,"derived":{"dist_ly":3340,…}}
<|soru|>Bu ışık ne kadar eski?
<|cevap|>Bu yıldızın ışığı bize yaklaşık 3.340 yılda ulaşıyor, çünkü yıldız yaklaşık 3.340 ışık yılı uzakta. …<|son|>
```

Kartsız örneklerde `<|kart|>` satırı yoktur.
