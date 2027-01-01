"""Draugr dil modeli: ortak ayarlar (özel işaretler, kaynak adları, model boyları)."""
KART, SORU, CEVAP, SON = "<|kart|>", "<|soru|>", "<|cevap|>", "<|son|>"
OZEL = [KART, SORU, CEVAP, SON]

# Ön eğitim kaynakları ve karışım ağırlıkları (bulunamayan kaynak atlanır, kalanlar yeniden ölçeklenir).
ON_EGITIM_KARISIM = {
    "web_tr": 0.30,          # FineWeb-2 Türkçe (ODC-By)
    "wiki_tr": 0.18,         # Türkçe Vikipedi, astronomi dışı (CC BY-SA)
    "wiki_tr_astro": 0.05,   # Türkçe Vikipedi, astronomi maddeleri
    "web_tr_astro": 0.07,    # FineWeb-2 Türkçe'den fastText ile süzülen astronomi sayfaları (fasttext_suz.py)
    "wiki_en_astro": 0.08,   # İngilizce Vikipedi, astronomi maddeleri
    "web_en_astro": 0.10,    # FineWeb-Edu'dan fastText ile süzülen astronomi sayfaları (ODC-By)
    "ek_en": 0.09,           # Antigravity'nin topladığı İngilizce astronomi (OpenStax, arXiv, NASA, ESA, ESO…)
    "ek_tr": 0.03,           # Antigravity'nin topladığı Türkçe astronomi (küçük; en çok 4 kez görülür)
    "sohbet": 0.10,          # yıldız kartı sohbetleri, yarısı İngilizce (ön eğitimde tüm metin öğrenilir)
}
# Model Türkçe ve İngilizce konuşacak: ön eğitimin yaklaşık %32'si İngilizce. web_*_astro yoksa (fastText
# süzmesi çalıştırılmadıysa) payları diğer kaynaklara dağılır.
# Sohbet aşaması: çoğunlukla kart sohbetleri (yalnızca cevaplardan öğrenir), dil unutulmasın diye biraz genel metin.
# astro_on: ön eğitim metninden kesit (sohbet3_karistir.py); model ön eğitim bilgisini unutmasın diye
SOHBET_KARISIM = {"sohbet": 0.80, "astro_on": 0.20, "web_tr": 0.08, "wiki_tr": 0.06, "wiki_tr_astro": 0.03, "wiki_en_astro": 0.03}

# Model boyları. Parametre sayısı 32k sözlükle (bağlı gömme) yaklaşık.
BOYLAR = {
    # Kaggle denemesi: hattın çalıştığını görmek için (≈ 23M)
    "mini":  dict(n_katman=6,  n_bas=6,  d_model=384, blok=512),
    # Colab A100, ilk gerçek model (≈ 42M)
    "kucuk": dict(n_katman=8,  n_bas=8,  d_model=512, blok=1024),
    # Colab A100, birimler yeterse (≈ 110M)
    "orta":  dict(n_katman=12, n_bas=12, d_model=768, blok=1024),
    # İngilizce astronomi ön eğitimi (~3,2 milyar parça, lm/colab/draugr_astro_on_egitim_a100.ipynb).
    # 2048 parça bağlam: uzun makaleler ve uzun kart + cevaplar tek pencereye sığsın. Baş boyu hep 64.
    "kucuk2k": dict(n_katman=8,  n_bas=8,  d_model=512,  blok=2048),   # ≈ 42M
    "orta2k":  dict(n_katman=12, n_bas=12, d_model=768,  blok=2048),   # ≈ 110M
    "buyuk2k": dict(n_katman=16, n_bas=16, d_model=1024, blok=2048),   # ≈ 235M
}

# Boyların ön eğitimdeki en yüksek öğrenme oranı (egit.py --lr verilmezse). Büyüdükçe düşer.
ON_LR = {"mini": 3e-3, "kucuk": 2e-3, "kucuk2k": 2e-3, "orta": 1.2e-3, "orta2k": 1e-3, "buyuk2k": 7e-4}
