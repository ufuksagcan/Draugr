"""Draugr dil modeli: ortak ayarlar (özel işaretler, kaynak adları, model boyları)."""
KART, SORU, CEVAP, SON = "<|kart|>", "<|soru|>", "<|cevap|>", "<|son|>"
OZEL = [KART, SORU, CEVAP, SON]

# Sitenin sayı doğrulayıcısının kart dışında kabul ettiği genel bilgi sayıları (LichSpec web/js/draugr_kurallar.js
# "SABIT"; Draugr derin-gok dalında lm/sohbet2.py + lm/derin_sohbet.py). Ölçüm ve veri temizliği sitedekiyle aynı
# kuralı kullansın diye burada: check_numbers(cevap, kart, SABIT).
SABIT = (
    'Samanyolu diski ~100.000 ışık yılı; nötron yıldızı ~20 km; küresel kümeler 10 milyar yıl; '
    '≲ 0,08 Güneş kütlesi; 1 GHz; Voyager 1 saniyede 17 km; ışık saniyede 300.000 km; '
    'Güneş 5.772 K, 4,6 milyar yıl; evren 13,8 milyar yıl; '
    'Sirius yarıçap 1,7, kütle 2,1, 9.940 K, 8,6 ışık yılı, -1,46 kadir; Proxima 4,2 ışık yılı; '
    'çıplak göz 6 kadir; Güneş çekirdeği 15 milyon derece; 1,3 milyon Dünya; Dünya 333.000; lav 1.400 K; '
    'fırın 500 K; Ay 1,3 saniye; 8 dakika; dolunay -12,7; Venüs -4,6; RUWE 1,4; 5 kadir 100 kat; '
    'Güneş = 1; Celsius farkı 273; olay ufku 3 km; dolunay 30′ 0,5°; 8 ve 25 Güneş kütlesi; '
    '0,5 Güneş kütlesi; [Fe/H] -1 ve 0,3, 2 kat, onda bir 10; Bayer 1603; Hipparcos 1997; Gaia DR3 2022; '
    'Dreyer 1888, 1895, 1908; Messier 1781; Caldwell 1995; Barnard 1927; Sharpless 1959; Lynds 1965'
)

# Kart kullanımı setinde asıl cevabı karttan hesaplanan konular (lm/kart_kullanimi/cevaplar.py: yaşanabilir bölge
# AU'su, hacim, kalan ömür, mutlak parlaklık, yoğunluk, yolculuk süresi, km, toplam öz hareket, teğet hız, tepe dalga
# boyu, % paralaks hatası). Kartta bu sayılar yok: sohbet3 temizliği bu turları eğitime almaz
# (lm/sohbet_ft/sohbet3_temizle.py), ölçüm (sohbet.py --olc_ham) ayrı sayar.
HESAP_KONULARI = {"yasanabilir", "hacim", "omur", "mutlak_parlaklik", "yogunluk", "yolculuk", "km_uzaklik",
                  "ozhareket", "teget_hiz", "tepe_dalga", "olcum_guven"}

# Sohbet doğrulamasında kategori başına ayrı kayıp (paketle.py --sohbet_ek; dosya yoksa atlanır)
SOHBET_DOGRULAMA_EK = ("sohbet_kart", "sohbet_astro", "sohbet_genel")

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
