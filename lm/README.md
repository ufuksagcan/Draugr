# Draugr dil modeli: sıfırdan eğitim

Şablon sürümün (`src/draugr.js`) yerine geçecek dil modeli. Hazır bir modelin ince ayarı değil: sözlüğü de
ağırlıkları da burada sıfırdan eğitilir. README'deki dört kural geçerli; en önemlisi **hiçbir sayı uydurulmaz**:
modelin her cevabı `data/verify.py`'den ve `lm/denetim.py`'den geçer: kartta olmayan bir sayı ya da konu, soruyla aynı dilde olmayan bir cümle veya yarım kalmış bir parantez içeren cevap kullanıcıya gösterilmez.

## Nerede ne çalışır

| Ne | Nerede | Not defteri |
|---|---|---|
| Bedava deneme: küçük derlem, 23M'lik `mini` model, hız ölçümü | **Kaggle** (T4, bedava) | [`kaggle/draugr_deneme.ipynb`](kaggle/draugr_deneme.ipynb) |
| Web'den astronomi metni toplama (fastText süzgeci), isteğe bağlı, gerçek eğitimden önce | **Colab, CPU** | [`colab/draugr_fasttext_veri.ipynb`](colab/draugr_fasttext_veri.ipynb) |
| Gerçek eğitim: 42M'lik `kucuk` (ya da 110M'lik `orta`) | **Colab Pro, A100** | [`colab/draugr_sifirdan.ipynb`](colab/draugr_sifirdan.ipynb) |
| **İngilizce astronomi ön eğitimi** (3,19 milyar parça, sıfırdan): 110M'lik `orta2k` (ya da `kucuk2k` / `buyuk2k`), 2048 parça bağlam | **Colab Pro, A100** | [`colab/draugr_astro_on_egitim_a100.ipynb`](colab/draugr_astro_on_egitim_a100.ipynb) |

Colab'da veri hazırlığı CPU çalışma zamanında yapılır (GPU birimi harcamaz), eğitim A100'de. Her şey Drive'daki
`Draugr/` klasörüne yazılır; eğitim 30 dakikada bir kaydeder, aynı hücre yeniden çalıştırılınca kaldığı yerden sürer.

## Adımlar

| Betik | Ne yapar |
|---|---|
| `derlem.py` | Türkçe Vikipedi (CC BY-SA), FineWeb-2 Türkçe web metni (ODC-By), İngilizce Vikipedi'nin astronomi maddeleri ve Drive'daki `Draugr/ham/ek/` (Antigravity'nin topladığı OpenStax, arXiv, NASA… metinleri) |
| `fasttext_suz.py` | FineWeb-Edu (İngilizce) ve FineWeb-2 (Türkçe) web derlemlerinden astronomi sayfalarını **fastText sınıflandırıcıyla** seçer (DCLM / FineWeb-Edu yöntemi). Pozitifler Vikipedi'nin astronomi maddeleri ve ek metinler; negatifler astronomi dışı Vikipedi, rastgele web, "futbol yıldızı" gibi zor örnekler ve astroloji. Kaldığı yerden sürer; MinHash ile tekilleştirir, Vikipedi kopyalarını atar. Çıktı `web_en_astro`, `web_tr_astro`. Colab: [`colab/draugr_fasttext_veri.ipynb`](colab/draugr_fasttext_veri.ipynb) (CPU) |
| `sohbet_verisi.py` | Temizlenmiş yıldız kartlarından (`veri/kartlar/`, 49 bin kart) Türkçe + İngilizce sohbetler: "Bu yıldızı anlat", "Ne kadar uzak?", "Kaç yaşında?"… Cevaplar şablon anlatımın doğrulanmış cümleleri; kartta olmayan bir şey sorulursa "kartta yok". 267 bin eğitim sohbeti, hepsi verify.py'den geçer. Sitedeki derin gök ve kompakt cisim kartlarından da sohbet üretir (`veri/derin/`, aşağıda) |
| `sohbet2.py` | Sohbet verisinin ikinci sürümü (denetim raporundan sonra): 3-12 turlu sohbetler (ortalama ~6), 23 bin farklı soru biçimi (çekirdek soru × çerçeve × takip sorusu × gürültü), "neden / nasıl biliyoruz" açıklamaları, Güneş, Sirius, dolunay ve Samanyolu ile karşılaştırmalar (içine kaç Dünya sığar, dolunay, Samanyolu), aynı bilgiyi başka sözlerle veren cevap şablonları. Eskiden "kart söylemiyor" denen soruların hepsi artık cevaplanıyor (yolculuk süresi, yıldızın sonu, gezegenler, adın kaynağı, yaşam, içine girmek); kartta gerçekten olmayan bilgi mesajların ~%1'inde soruluyor; cevap sorulan konuda kalır ve o bilginin neden kartta olmadığını söyler. Her cevap verify.py'den geçer |
| `zengin.py` | Kart zenginleştirme: takımyıldız (Gaia kaynak kimliğindeki HEALPix konumundan ve IAU sınırlarından), yüzey çekimi + yarıçaptan kütle, ışınım + sıcaklıktan yarıçap, Voyager 1 hızıyla yolculuk süresi, yıldızın sonu (kütleden ya da tayf türünden), Açık Ötegezegen Kataloğu'ndan gezegenler (`veri/gezegen/`, MIT lisansı, `data/gezegen_oec.py`). **Site de kartı bu alanlarla yazmalı**, yoksa model sitede olmayan alanı uydurmayı öğrenir |
| `site_kurallari.py` | Sitenin denetim kurallarını (`denetim.py` kalıpları, `sohbet2.py` SABIT metni) LichSpec `web/js/draugr_kurallar.js` dosyasına yazar; site ile eğitim denetimi elle kopyalanmadan aynı kalır |
| `site_derin_kartlar.py` | Derin gök ve kompakt cisimlerin Draugr kartlarını eğitimdekiyle aynı yoldan üretip LichSpec `web/data/draugr_derin.json` dosyasına yazar (site tek dilde çalıştığı için iki dilli adları kendisi kuramaz) |
| `derin_sohbet.py` | Galaksi, açık ve küresel küme, bulutsu, gezegenimsi bulutsu, süpernova kalıntısı, pulsar, magnetar ve kara delik kartları için konu kuralları, sorular ("Kaç ışık yılı genişliğinde?", "Saniyede kaç kez dönüyor?", "Olay ufku ne kadar büyük?"…) ve "kartta yok" cevapları. Kartlar `veri/derin/kartlar.jsonl.gz`: 17,4 bin cisim, `data/narrate_deep.js` ile LichSpec'in kendi kataloğundan ve şablon anlatımından üretilir; kimliğe göre %90/%5/%5 bölünür |
| `kart_kullanimi/` | Kartsız sohbet verisine karışacak kart kullanımı seti: Gaia DR3'ten rastgele yıldız kartları, 1.034 soru şablonu (TR+EN, 40 konu), kartın yalnızca gereken alanını kullanan açıklamalı cevaplar; eksik, alakasız ve hiç olmayan kart örnekleri. Ayrıntı: [`kart_kullanimi/README.md`](kart_kullanimi/README.md) |
| `tahmin_kartlari.py` | LichSpec modellerinin tahminleri için kart alanları ve TR/EN şablon cümleleri. Poltergeist yıldız kartına `pg` alanı yazar: sıcaklık, log g, [Fe/H] ve element oranları, hata paylarıyla. Phobetor görüntüde bulduğu cisim için ayrı kart yazar: tür, eminlik, kırmızıya kayma, kütle, yıldız oluşumu, boyut, biçim. Eğitim verisindeki tahmin değerleri gerçekçi dağılımlardan üretilir, çünkü Draugr sayıyı karttan okur ve yalnızca anlatmayı öğrenir. Gerçek değerleri site yazar |
| `tokenizer.py` | 32 bin parçalık SentencePiece BPE; rakamlar tek tek, sohbet işaretleri tek parça |
| `paketle.py` | Metni parça kimliklerine çevirir (`*.bin`); sohbetlerde yalnızca cevaplar öğrenilsin diye maske |
| `model.py` | Küçük GPT (RoPE, RMSNorm, SwiGLU) |
| `egit.py` | `on` (ön eğitim) ve `sohbet` aşamaları; kaynak karışımı `ortak.py`'de. `--karisim dogal`: klasördeki bütün kaynaklar boyları oranında, karıştırılmış sırayla ve yerine koymadan (bir turda her pencere bir kez). Kaldığı yerden birebir sürer; bozuk (NaN) adımı atlar, GPU belleği yetmezse 3 koduyla çıkar. Hızı ve kalan süreyi/birimi yazar |
| `astro_2_5b/on_egitim_veri.py` | Astronomi ön eğitim verisini Kaggle çekirdeğinin sabit bir sürümünden (`ufuksacan/draugr-astro-son2/versions/8`) doğrudan Colab'a indirir, paketler, parça sayılarını çekirdeğin raporuyla karşılaştırır |
| `colab/draugr_sohbet_orta2k.ipynb` | İngilizce astronomi ön eğitiminden (`<BOY>/on/model_on.pt`) sohbet ince ayarı: Kaggle `draugr-karisik-sohbet`, `DIL="en"` ile yalnız İngilizce. L4'te ≈ 20 dakika |
| `colab/draugr_sohbet_yenile.ipynb` | Yalnızca sohbet aşamasını yeni veriyle yeniden eğitir: Poltergeist ve Phobetor kartları, selam, konu dışı ve "kart söylemiyor" soruları, farklı soru kalıpları. L4'te yaklaşık 45 dakika sürer |
| `denetim.py` | Sayı dışı denetim: dil karışması, kapanmamış parantez, kartta olmayan konu, kartta olan şeye "yok" demek. Eğitim sohbetlerindeki 573 bin doğru cevapta hiç yanlış alarm vermez. Selama ve yıldızla ilgisiz sorulara ("Türkiye'nin başkenti?") model çalıştırılmadan kısa, hazır bir cevap verir |
| `sohbet.py` | Konuşma ve doğruluk ölçümü (hedef: uydurma sayısız cevap ≥ %97) |
| `onnx_aktar.py` | Tarayıcı için ONNX (önbellekli, int8, 43 MB) ve JSON sözlük; LichSpec sitesi bunlarla çalışır |

## Sohbet biçimi

```
<|kart|>{"g":16.77,"plx":0.9764,"teff":4318,…,"derived":{"dist_ly":3340,…}}
<|soru|>Bu yıldız ne kadar uzak?
<|cevap|>Yaklaşık 3.340 ışık yılı (1.024 parsek) uzakta.<|son|>
```

## Kestirimler

Colab birimleri (Mart 2026): A100 40GB saatte 5,4, L4 saatte 1,7. `kucuk` model + 1,5 milyar parça için
A100'de birkaç saat bekleniyor; kesin sayıyı Kaggle denemesinin son hücresi ve Colab'da eğitimin ilk dakikaları yazar.
