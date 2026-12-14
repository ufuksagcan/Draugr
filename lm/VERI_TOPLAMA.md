# Draugr ön eğitim verisi: nereden, nasıl toplandı

Bu dosya Draugr'un ön eğitim metninin her kaynağını, nasıl seçildiğini ve verilen kararları kayda geçirir.
Yıldızlara ait sayılar yalnızca yıldız kartlarından gelir (`data/`); buradaki metinler modele dili ve astronomi
anlatımını öğretir.

## Kaynaklar

| Kaynak (`ortak.py` adı) | Ne | Lisans | Nasıl seçildi | Ön eğitim payı |
|---|---|---|---|---|
| `web_tr` | FineWeb-2 Türkçe web metni | ODC-By 1.0 | İlk ~600 milyon kelime, birebir tekrarlar atılır (`derlem.py`) | %30 |
| `wiki_tr` | Türkçe Vikipedi (20231101), astronomi dışı | CC BY-SA 4.0 | Tümü (`derlem.py`) | %18 |
| `wiki_tr_astro` | Türkçe Vikipedi, astronomi maddeleri | CC BY-SA 4.0 | Başlık + ilk 3000 karakterde ≥ 4 farklı astronomi terimi | %5 |
| `web_tr_astro` | FineWeb-2 Türkçe'den astronomi sayfaları | ODC-By 1.0 | **fastText sınıflandırıcı** (aşağıda) | %7 |
| `wiki_en_astro` | İngilizce Vikipedi, astronomi maddeleri | CC BY-SA 4.0 | ≥ 4 farklı astronomi terimi | %8 |
| `web_en_astro` | FineWeb-Edu'dan astronomi sayfaları | ODC-By 1.0 | **fastText sınıflandırıcı** (aşağıda) | %10 |
| `ek_en`, `ek_tr` | OpenStax Astronomy 2e, arXiv astro-ph özetleri, NASA… (`draugr_ek_veri/`) | CC BY 4.0, CC0, Public Domain… | Elle seçilen açık lisanslı kaynaklar | %9, %3 |
| `sohbet` | Yıldız kartlarından soru-cevap | MIT (kendi verimiz) | `sohbet_verisi.py` | %10 |

Bir kaynak eğitim boyunca en çok 4 kez görülür (`egit.py --en_cok_tekrar`); az veri olan kaynağın payı
kendiliğinden diğerlerine dağılır.

## Web'den astronomi metni: fastText süzgeci (`fasttext_suz.py`)

DCLM ve FineWeb-Edu'nun kullandığı yöntem: bilinen iyi metinlerle küçük bir sınıflandırıcı eğitilir, sonra büyük
bir web derlemi bununla puanlanıp eşiği geçen sayfalar alınır. Colab'da CPU üzerinde
`colab/draugr_fasttext_veri.ipynb` ile çalıştırıldı (Aralık 2026).

**Taranan derlemler:** İngilizce için `HuggingFaceFW/fineweb-edu` (`sample/100BT`), Türkçe için
`HuggingFaceFW/fineweb-2` (`data/tur_Latn/train`). İkisi de ODC-By 1.0 (Common Crawl kullanım koşullarıyla).
Parke dosyaları sabit tohumla (42) karıştırılıp sırayla tarandı.

**Eğitim örnekleri (dil başına):**
- Pozitif: Vikipedi'nin başlık + ilk 3000 karakterinde ≥ 5 farklı astronomi terimi geçen maddeleri (astroloji
  terimi geçenler hariç) ve varsa `ek` metinleri.
- Negatif: ≤ 1 terim geçen Vikipedi maddeleri; hiç terim geçmeyen rastgele web sayfaları; yalnızca 1-2 terim geçen
  "zor" web sayfaları ("futbol yıldızı", Yıldız soyadı, "star" geçen ürün sayfaları); astroloji/burç sayfaları
  (Türkçe web'de gezegen adları en çok burç yazılarında geçtiği için).
- Model: fastText, kelime + 2'li öbek, 64 boyut, 8 tur; sıkıştırılmış `.ftz` (~13 MB). Belgenin ilk 800 kelimesi,
  küçük harfe çevrilmiş (Türkçe I/İ dikkate alınarak).

**Doğrulama (örneklerin %10'u, eğitimde görülmedi):**

| Eşik | İngilizce isabet | İngilizce kapsama | Türkçe isabet | Türkçe kapsama |
|---|---|---|---|---|
| 0,50 | %98,6 | %98,6 | %90,9 | %94,1 |
| 0,70 | %99,0 | %97,8 | %93,4 | %91,7 |
| **0,80 (kullanılan)** | **%99,1** | **%97,5** | **%93,8** | **%89,3** |
| 0,90 | %99,3 | %96,2 | %96,1 | %87,6 |

İsabet: "astronomi" denen sayfaların ne kadarı gerçekten astronomi. Kapsama: astronomi sayfalarının ne kadarının
yakalandığı. Etiketler anahtar sözcük kuralından geldiği için bu sayılar sınıflandırıcının kurala uyumunu ölçer;
seçilen sayfalardan rastgele örnekler ayrıca gözle denetlenir (not defterinin 5. adımı). İngilizce doğrulamada 2.429, Türkçe'de 169
pozitif vardı: Türkçe Vikipedi'de 5 terim eşiğini geçen madde az.

**Seçilenlere ek süzgeçler:** en az 400 karakter ve 60 kelime, ortalama kelime uzunluğu 3-12, harf oranı ≥ %60;
eşiği geçse de ≥ 2 astroloji terimi geçen sayfa atılır.

**Sonuç (tekilleştirmeden önce):**

| | Taranan sayfa | Seçilen | Oran | Kelime | Astroloji diye atılan |
|---|---|---|---|---|---|
| İngilizce (FineWeb-Edu) | 91,4 milyon | 525 bin | %0,57 | 301,5 milyon | 499 |
| Türkçe (FineWeb-2) | 95,1 milyon | 91 bin | %0,10 | 30,5 milyon | 616 |

İngilizce 300 milyon kelime hedefinde durdu. Türkçe'de astronomi oranı binde bir: FineWeb-Edu "eğitici" sayfalardan
seçilmiş, FineWeb-2 Türkçe ise süzülmemiş genel web. Türkçe hedefi 20 milyon kelimeydi: `web_tr_astro`'nun %7'lik
payı (1,5 milyar parçalık ön eğitimde ~105 milyon parça) en çok 4 tekrarla bundan fazlasını kullanamaz.

**Tekilleştirme** (`birlestir`, ana eğitim not defterinin veri turunda): normalize edilmiş metnin birebir aynısı ve
MinHash (5'li kelime öbekleri, 64 permütasyon, Jaccard ≥ 0,8) ile neredeyse aynısı atılır; Vikipedi astronomi
maddelerinin kopyası olan web sayfaları da atılır. Son sayılar `web_<dil>_astro_ozet.json`'a yazılır.

## Kararlar

- **Çeviri yok.** İngilizce astronomi metnini makine çevirisiyle Türkçe'ye çevirmek değerlendirildi (Opus-MT,
  20-50 milyon kelime) ve **yapılmadı** (7 Aralık 2026). Sebep: çeviri sayıları ve sayı biçimini bozabiliyor
  ("1.5" / "1,5"), terimleri yanlış çevirebiliyor ("magnitude" → "büyüklük", doğrusu "kadir"), modele çeviri
  kokan Türkçe öğretiyor. Draugr'un ana kuralı sayı uydurmamak; ön eğitim metninde de yapay zekâ üretimi ya da
  çevirisi metin kullanılmıyor (`draugr_antigravity/GOREV.md` ile aynı kural).
- **Yapay metin yok.** Hiçbir kaynakta metin üretilmedi, özetlenmedi; yalnızca kaynağın kendi metni seçildi ve
  temizlendi.
- **NC/ND lisanslı kaynak yok.** Yalnızca CC0, CC BY, CC BY-SA, ODC-By ve kamu malı.
