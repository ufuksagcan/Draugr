"""Draugr sohbet verisi, ikinci sürüm: uzun, çok turlu ve çeşitli sohbetler.

İlk sürümün (sohbet_verisi.py) denetiminde bulunanlar ve buradaki karşılıkları (rapor: "Draugr sohbet verisi
denetim raporu"):
  - sohbetler kısaydı (ortalama 2,2 tur), soru kalıpları azdı (823 farklı soru): burada sohbet 3-12 tur, soru
    kalıpları çerçeve + gürültü + takip sorusu + iki konulu soru ile çoğaltılır;
  - mesajların %10,9'u "kart söylemiyor / kartta yok" diye kaçıyordu: kartın kendisinden ya da açık kataloglardan
    çıkan bilgiler (lm/zengin.py) karta eklenir ve bu sorular cevaplanır; gerçekten bilinmeyen kalanlar seyrek sorulur
    ve kuru bir "yok" yerine karttaki en yakın bilgiyle cevaplanır;
  - "Yani…"/"So…" ile başlayan yarım cevaplar, iç içe parantezler, ışık yolculuğu sorusuna hız cümlesi, kartta
    yaşı olan yıldıza "ne zaman oluştu" sorusunun "söylemiyor" cevabı gibi hatalar yapısal olarak kapatıldı.

Cevaplardaki her sayı karttan (ya da SABIT'teki genel bilgi sayılarından) gelir ve data/verify.py'den geçer;
geçmeyen tur sohbetten çıkarılır. Neden/nasıl açıklamaları ve karşılaştırmalar kural tabanlı şablonlardır; hiçbir
metin bir dil modeline ürettirilmez.

    python lm/sohbet2.py --kartlar <yeniden anlatılmış yıldız kartları klasörü> --cikti out/sohbet2 [--ornek 50]
"""
import argparse
import gzip
import json
import math
import os
import random
import re
import sys

KOK = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(KOK, "..", "data"))
sys.path.insert(0, KOK)
from verify import check_numbers  # noqa: E402
from denetim import konu_disi  # noqa: E402
import denetim as D  # noqa: E402
from tahmin_kartlari import pg_uret, pg_cumleler, phobetor_uret, phobetor_cumleler, sayi  # noqa: E402
import derin_sohbet as DS  # noqa: E402
import sohbet_verisi as SV  # noqa: E402
import zengin as Z  # noqa: E402

KART, SORU, CEVAP, SON = SV.KART, SV.SORU, SV.CEVAP, SV.SON

# Şablonların kendi yazdığı genel bilgi sayıları (kartın değil): doğrulamada bilinen sayılır.
SABIT = DS.SABIT + (
    "; Voyager 1 saniyede 17 km; ışık saniyede 300.000 km; Güneş 5.772 K, 4,6 milyar yıl; evren 13,8 milyar yıl; "
    "Sirius yarıçap 1,7, kütle 2,1, 9.940 K, 8,6 ışık yılı, -1,46 kadir; Proxima 4,2 ışık yılı; çıplak göz 6 kadir; "
    "Güneş çekirdeği 15 milyon derece; 1,3 milyon Dünya; Dünya 333.000; lav 1.400 K; fırın 500 K; Ay 1,3 saniye; 8 dakika; dolunay -12,7; Venüs -4,6; RUWE 1,4; 5 kadir 100 kat; Güneş = 1; Celsius farkı 273; olay ufku 3 km; dolunay 30′ 0,5°; 8 ve 25 Güneş kütlesi; 0,5 Güneş kütlesi; [Fe/H] -1 ve 0,3, 2 kat, "
    "onda bir 10; Bayer 1603; Hipparcos 1997; Gaia DR3 2022; Dreyer 1888, 1895, 1908; Messier 1781; Caldwell 1995; "
    "Barnard 1927; Sharpless 1959; Lynds 1965"
)

# ------------------------------------------------------------------ küçük yardımcılar

def L(d, tr, en):
    return tr if d == 0 else en


def dil(d):
    return "tr" if d == 0 else "en"


def anlamli(x, n=2):
    if x is None:
        return None
    if x == 0:
        return 0
    return round(x, n - 1 - int(math.floor(math.log10(abs(x)))))


def say(x, d, n=3):
    """Sayıyı n anlamlı basamakla, dile göre yazar; büyük sayılar milyon / milyar ile."""
    x = anlamli(x, n)
    for esik, tr, en in ((1e9, "milyar", "billion"), (1e6, "milyon", "million")):
        if abs(x) >= esik:
            v = anlamli(x / esik, n)
            nd = max(0, n - 1 - int(math.floor(math.log10(abs(v)))))
            t = sayi(v, nd, dil(d))
            ayr = "," if d == 0 else "."
            if ayr in t:
                t = t.rstrip("0").rstrip(ayr)
            return f"{t} {L(d, tr, en)}"
    nd = max(0, n - 1 - int(math.floor(math.log10(abs(x))))) if x else 0
    t = sayi(x, nd, dil(d))
    ayr = "," if d == 0 else "."
    if ayr in t:                          # "4,60" → "4,6", "1,00" → "1"
        t = t.rstrip("0").rstrip(ayr)
    return t


def bagimsiz(c):
    """Anlatımdan koparılan cümle tek başına cevap olabilsin: baştaki "Yani"/"So" atılır, iç içe parantez açılır."""
    c = c.strip().replace(" ,", ",").replace(" (?)", " (belirsiz)" if re.search(r"[çğıöşüÇĞİÖŞÜ]|ilişkili|Şu an", c) else " (uncertain)")
    m = re.match(r"(Yani|So) (.)", c)
    if m:
        c = m.group(2).upper() + c[m.end():]
    # "(X (Y))" → "(X, Y)"
    for _ in range(2):
        c = re.sub(r"\(([^()]*?)\s*\(([^()]*)\)\)", r"(\1, \2)", c)
    return c


def tr_kucuk(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


def ascii_tr(s):
    return s.translate(str.maketrans("ıİşŞğĞçÇöÖüÜ", "iIsSgGcCoOuU"))


# ------------------------------------------------------------------ soru dilbilgisi
# Her konu için çekirdek sorular ({o}: "yıldız", "galaksi"...), kısa takip biçimi ve iki konulu soruda ikinci parça.
# Çerçeveler ve gürültü (küçük harf, soru işaretsiz, Türkçe karaktersiz yazım) çekirdekleri çoğaltır.

CEKIRDEK = {
    "kimlik": (["Bu ne?", "Bu hangi {o}?", "Bu {o}in adı ne?", "Adı ne?", "Neye bakıyorum?", "Bu {o} hangisi?",
                "Şu an neye bakıyorum?", "Bu ne, kim bu?"],
               ["What is this?", "Which {o} is this?", "What is this {o} called?", "What's its name?",
                "What am I looking at?", "Which one is this?", "What's this {o}?"]),
    "nedir": (["Bu nasıl bir cisim?", "Bu ne tür bir şey?", "Türü ne?", "Ne tür bir {o}?", "Bu tam olarak ne?",
               "Bu {o} nasıl bir şey?"],
              ["What kind of object is this?", "What type is it?", "What is it exactly?", "What sort of {o} is it?",
               "What kind of thing is this?"]),
    "takimyildiz": (["Hangi takımyıldızda?", "Gökyüzünde nerede?", "Hangi takımyıldızın içinde?", "Gökte nerede bulurum?",
                     "Hangi takımyıldıza bakmalıyım?", "Takımyıldızı ne?"],
                    ["Which constellation is it in?", "Where is it in the sky?", "Where do I find it in the sky?",
                     "What constellation is that?", "Which part of the sky is it in?"]),
    "parlaklik": (["Ne kadar parlak?", "Kaç kadir?", "Parlaklığı ne kadar?", "Parlak mı?", "Gökte ne kadar parlak görünüyor?"],
                  ["How bright is it?", "What is its magnitude?", "Is it bright?", "How bright does it look?",
                   "What magnitude is it?"]),
    "gorunurluk": (["Çıplak gözle görebilir miyim?", "Teleskop lazım mı?", "Dürbünle görünür mü?",
                    "Gökyüzünde görmek için ne lazım?", "Buradan görebilir miyim?", "Gözle görünür mü?"],
                   ["Can I see it with the naked eye?", "Do I need a telescope?", "Can I see it with binoculars?",
                    "What do I need to see it?", "Can I see it from here?", "Is it visible to the eye?"]),
    "uzaklik": (["Ne kadar uzak?", "Kaç ışık yılı uzakta?", "Bize uzaklığı ne kadar?", "Buraya ne kadar uzak?",
                 "Bize ne kadar uzakta?", "Uzaklığı ne?", "Dünya'dan ne kadar uzak?"],
                ["How far away is it?", "How many light years away is it?", "What is its distance?", "How far is it from us?",
                 "How far from Earth is it?", "How distant is it?"]),
    "isik_yolu": (["Gördüğüm ışık ne kadar eski?", "Işığı ne zaman yola çıktı?", "Işığı bize kaç yılda geliyor?",
                   "Şu an gördüğüm ışık ne zamandan kalma?"],
                  ["How old is the light I am seeing?", "When did its light set out?", "How long does its light take to reach us?",
                   "How old is the light from it?"]),
    "tur": (["Tayf türü ne?", "Nasıl bir yıldız?", "Hangi tür yıldız?", "Ne renk?", "Rengi ne?", "Ne tür bir yıldız bu?"],
            ["What is its spectral type?", "What kind of star is it?", "What type of star is this?", "What colour is it?",
             "What color is it?"]),
    "sicaklik": (["Yüzey sıcaklığı kaç derece?", "Ne kadar sıcak?", "Sıcaklığı ne?", "Kaç Kelvin?", "Yüzeyi ne kadar sıcak?"],
                 ["What is its surface temperature?", "How hot is it?", "What temperature is it?", "How many kelvin?",
                  "How hot is its surface?"]),
    "yaricap": (["Ne kadar büyük?", "Yarıçapı ne kadar?", "Güneş'ten büyük mü?", "Boyutu ne?", "Güneş'e göre ne kadar büyük?"],
                ["How big is it?", "What is its radius?", "Is it bigger than the Sun?", "What size is it?",
                 "How big is it compared with the Sun?"]),
    "kutle": (["Kütlesi ne kadar?", "Ne kadar ağır?", "Kaç Güneş kütlesi?", "Güneş'e göre ne kadar ağır?"],
              ["What is its mass?", "How massive is it?", "How many solar masses?", "How heavy is it compared with the Sun?"]),
    "yas": (["Kaç yaşında?", "Ne kadar yaşlı?", "Yaşı ne?", "Ne zaman oluştu?", "Ne kadar zamandır var?"],
            ["How old is it?", "What is its age?", "When did it form?", "How long has it been around?"]),
    "isinim": (["Ne kadar ışık yayıyor?", "Işınım gücü ne kadar?", "Güneş'ten parlak mı?", "Güneş'ten çok mu ışık saçıyor?"],
               ["How much light does it give off?", "What is its luminosity?", "Is it more luminous than the Sun?",
                "Does it shine more than the Sun?"]),
    "kimya": (["Neyden oluşuyor?", "Kimyasal yapısı nasıl?", "Metal bolluğu ne kadar?", "İçinde ne var?", "Metalliği ne?"],
              ["What is it made of?", "What is its chemical make-up?", "How metal-rich is it?", "What's its metallicity?"]),
    "hiz": (["Bize yaklaşıyor mu, uzaklaşıyor mu?", "Dikine hızı ne?", "Ne kadar hızlı hareket ediyor?", "Bize doğru mu geliyor?"],
            ["Is it moving towards us or away?", "What is its radial velocity?", "How fast is it moving?", "Is it coming towards us?"]),
    "es": (["Bir eşi var mı?", "Çift yıldız mı?", "Yalnız mı, eşi var mı?"],
           ["Does it have a companion?", "Is it a binary star?", "Is it alone or does it have a partner?"]),
    "degisken": (["Parlaklığı değişiyor mu?", "Değişen bir yıldız mı?", "Yanıp sönüyor mu?"],
                 ["Does its brightness change?", "Is it a variable star?", "Does it flicker?"]),
    "cekim": (["Yüzey çekimi ne?", "log g kaç?"], ["What is its surface gravity?", "What is log g?"]),
    "poltergeist": (["Poltergeist ne diyor?", "Tayfından ne çıkıyor?", "Poltergeist tahmini ne?"],
                    ["What does Poltergeist say?", "What does its spectrum tell us?", "What is Poltergeist's estimate?"]),
    "sinif": (["Bu ne?", "Phobetor ne buldu?", "Bu bir galaksi mi?", "Görüntüde ne var?"],
              ["What is this object?", "What did Phobetor find?", "Is it a galaxy?", "What is in the image?"]),
    "yildiz_olusumu": (["Yıldız oluşturuyor mu?", "Ne kadar yıldız üretiyor?", "Yeni yıldız doğuyor mu?"],
                       ["Is it forming stars?", "How fast does it form stars?", "Are new stars being born there?"]),
    "bicim": (["Nasıl bir şekli var?", "Sarmal mı?", "Biçimi ne?"], ["What shape is it?", "Is it a spiral?", "What does it look like?"]),
    "phobetor": (["Bu değerler ölçüm mü?", "Bunlar kesin mi?", "Bu sayılara ne kadar güvenebilirim?"],
                 ["Are these values measured?", "How sure are these numbers?", "How much can I trust these numbers?"]),
    "gok_boyu": (["Gökyüzünde ne kadar büyük görünüyor?", "Dolunaydan büyük mü?", "Gökte ne kadar yer kaplıyor?"],
                 ["How big does it look in the sky?", "Is it bigger than the full Moon?", "How much sky does it cover?"]),
    "gercek_boyut": (["Gerçekte ne kadar büyük?", "Kaç ışık yılı genişliğinde?", "Samanyolu'ndan büyük mü?", "Çapı ne kadar?"],
                     ["How big is it really?", "How many light years across is it?", "Is it bigger than the Milky Way?",
                      "How wide is it?"]),
    "kara_delik": (["Kara deliği var mı?", "Olay ufku ne kadar büyük?"], ["Does it have a black hole?", "How big is the event horizon?"]),
    "uyeler": (["Kaç yıldızı var?", "Kümede kaç yıldız var?", "Kaç üyesi var?"],
               ["How many stars does it have?", "How many stars are in the cluster?", "How many members does it have?"]),
    "merkez_yildiz": (["Ortasında ne var?", "Bulutsuyu ne parlatıyor?"], ["What is in the middle?", "What makes the nebula glow?"]),
    "radyo": (["Radyoda ne kadar parlak?", "Radyo akısı ne?"], ["How bright is it in radio?", "What is its radio flux?"]),
    "aydinlatan": (["Bulutsuyu ne aydınlatıyor?", "Işığı nereden geliyor?"], ["What lights up the nebula?", "Where does its light come from?"]),
    "dönme": (["Ne kadar hızlı dönüyor?", "Saniyede kaç kez dönüyor?", "Dönme periyodu ne?"],
              ["How fast does it spin?", "How many times a second does it turn?", "What is its spin period?"]),
    "manyetik": (["Manyetik alanı ne kadar güçlü?", "Manyetik alanı ne?"], ["How strong is its magnetic field?", "What is its magnetic field?"]),
    "enerji": (["Ne kadar enerji kaybediyor?", "Güneş'ten çok mu enerji saçıyor?"],
               ["How much energy does it lose?", "Does it give off more energy than the Sun?"]),
    "yoldas": (["Bir yoldaşı var mı?", "Çift sistem mi?", "Yörünge periyodu ne?"],
               ["Does it have a companion?", "Is it in a binary?", "What is its orbital period?"]),
    "iliskili": (["Bir küme ya da kalıntıyla ilişkili mi?", "Neyle ilişkili?"], ["Is it associated with a cluster or a remnant?", "What is it associated with?"]),
    "kirmizi_kayma": (["Kırmızıya kayması ne?", "z değeri kaç?"], ["What is its redshift?", "What is its z?"]),
    "kesif": (["Ne zaman keşfedildi?", "Keşif yayını hangi yıl?"], ["When was it discovered?", "What year is the discovery paper?"]),
    "konum": (["Samanyolu'nun içinde mi?", "Hangi galaksinin içinde?"], ["Is it inside the Milky Way?", "Which galaxy is it in?"]),
    # zenginleştirmeyle cevaplanan, eskiden "kart söylemiyor" denen sorular
    "yolculuk": (["Oraya gitmek ne kadar sürer?", "Bir uzay aracıyla kaç yılda varırız?", "Ona gitmek ne kadar sürer?",
                  "Oraya gidebilir miyiz?"],
                 ["How long would it take to get there?", "How long would a spacecraft take to get there?",
                  "Could we travel there?"]),
    "son": (["Sonunda ne olacak?", "Bu {o} patlayacak mı?", "Kara deliğe dönüşecek mi?", "Ömrünün sonunda ne olacak?",
             "Süpernova olacak mı?"],
            ["What will happen to it in the end?", "Is it going to explode?", "Will it become a black hole?",
             "How will it end?", "Will it go supernova?"]),
    "gezegen": (["Gezegeni var mı?", "Etrafında gezegen var mı?", "İçinde kaç gezegen var?", "Bilinen gezegenleri var mı?"],
                ["Does it have planets?", "Are there planets around it?", "How many planets are in it?", "Does it have any known planets?"]),
    "yasam": (["Orada yaşam var mı?", "Orada canlı olabilir mi?", "Yaşam olabilir mi?"],
              ["Is there life there?", "Could there be life there?", "Could anything live there?"]),
    "ad": (["Adını kim koymuş?", "Bu ad nereden geliyor?", "Adı ne anlama geliyor?", "Bunu kim keşfetti?"],
           ["Who named it?", "Where does the name come from?", "What does its name mean?", "Who discovered it?"]),
    "icine": (["İçine girersek ne olur?", "Yanına gitsek ne olur?", "İçinden geçebilir miyiz?"],
              ["What would happen if we went inside?", "What would happen if we flew close to it?", "Could we fly through it?"]),
    "elementler": (["Tüm element oranlarını söyler misin?", "Element oranları tek tek ne?", "Hangi elementler ölçülmüş?",
                    "Bütün elementleri sayar mısın?", "Element ayrıntısını verir misin?"],
                   ["Can you list all the element ratios?", "What are the element ratios one by one?", "Which elements were measured?",
                    "Can you give me all the elements?", "Give me the element details."]),
    "kuasar_kd": (["İçinde kara delik var mı?", "Merkezinde kara delik var mı?"], ["Is there a black hole in it?", "Does it have a black hole at the centre?"]),
}
# Takip sorusunda kısa biçim: "Peki ya {kısa}?"
KISA = {
    "takimyildiz": ("takımyıldızı", "constellation"), "parlaklik": ("parlaklığı", "brightness"),
    "uzaklik": ("uzaklığı", "distance"), "tur": ("tayf türü", "spectral type"), "sicaklik": ("sıcaklığı", "temperature"),
    "yaricap": ("yarıçapı", "radius"), "kutle": ("kütlesi", "mass"), "yas": ("yaşı", "age"),
    "isinim": ("ışınım gücü", "luminosity"), "kimya": ("metal bolluğu", "metallicity"), "hiz": ("hızı", "speed"),
    "cekim": ("yüzey çekimi", "surface gravity"), "gok_boyu": ("gökteki boyu", "size on the sky"),
    "gercek_boyut": ("gerçek boyutu", "actual size"), "uyeler": ("üye sayısı", "number of stars"),
    "radyo": ("radyo akısı", "radio flux"), "manyetik": ("manyetik alanı", "magnetic field"),
    "dönme": ("dönme hızı", "spin"), "yoldas": ("yoldaşı", "companion"), "kirmizi_kayma": ("kırmızıya kayması", "redshift"),
    "gezegen": ("gezegenleri", "planets"), "elementler": ("tüm element oranları", "full element ratios"), "son": ("sonu", "fate"), "isik_yolu": ("ışığının yaşı", "light's age"),
    "yildiz_olusumu": ("yıldız oluşumu", "star formation"), "bicim": ("biçimi", "shape"), "es": ("eşi", "companion"),
}
TAKIP = (["Peki ya {k}?", "Ya {k}?", "{K} ne peki?", "Peki {k} ne kadar?", "Bir de {k}?", "{K}?", "Peki {k}?"],
         ["What about its {k}?", "And its {k}?", "{K}?", "How about its {k}?", "And the {k}?"])
NASIL = (["Bunu nasıl biliyoruz?", "Nasıl ölçülmüş?", "Bunu nereden biliyoruz?", "Nasıl hesaplandı?", "Neden?", "Açıklar mısın?",
          "Nasıl yani?", "Bu bilgi nereden geliyor?"],
         ["How do we know that?", "How was that measured?", "How do you know?", "How was it worked out?", "Why?", "Can you explain?",
          "Where does that number come from?"])
ANLAM = (["Bu ne demek?", "Bu ne anlama geliyor?", "Açıklar mısın?", "Nasıl yani?", "Neden?", "Anlamadım, açar mısın?"],
         ["What does that mean?", "What does that tell us?", "Can you explain?", "How so?", "Why?", "I don't follow, can you explain?"])
ANLAM_KONU = {"parlaklik", "kimya", "gok_boyu", "isinim", "isik_yolu", "kirmizi_kayma", "kara_delik", "phobetor", "dönme", "es"}
KARSI = (["Bu çok mu?", "Bu fazla mı, az mı?", "Neyle karşılaştırabilirim?", "Güneş'e göre nasıl?", "Bu büyük bir sayı mı?"],
         ["Is that a lot?", "Is that a lot or a little?", "What can I compare that with?", "How does that compare with the Sun?",
          "Is that big?"])
TESEKKUR = (["Teşekkürler!", "Sağ ol.", "Tamam, anladım, teşekkürler.", "Harika, teşekkür ederim.", "Süper, sağ ol!"],
            ["Thanks!", "Thank you.", "Got it, thanks.", "Great, thank you!", "Cool, thanks!"])
RICA = (["Rica ederim! Başka merak ettiğin bir şey olursa sor.", "Ne demek! Kartta başka bir şey sormak istersen buradayım.",
         "Rica ederim. İstersen uzaklığını ya da ne olduğunu da sorabilirsin."],
        ["You're welcome! Ask if anything else comes to mind.", "Any time! I'm here if you want to ask anything else about this card.",
         "You're welcome. You can also ask how far away it is or what it is."])
CERCEVE = (["{q}", "{q}", "{q}", "Peki, {lq}", "Merak ettim, {lq}", "Şunu sorayım: {lq}", "{q0} acaba?", "{q0} biliyor musun?",
            "Söyler misin, {lq}", "Bir şey soracağım: {lq}", "{q0}, merak ettim.", "Hocam {lq}"],
           ["{q}", "{q}", "{q}", "So, {lq}", "Quick question: {lq}", "I was wondering, {lq}", "{q0}, do you know?",
            "Can you tell me: {lq}", "Hey, {lq}", "One thing: {lq}", "{q0}, by the way?"])

NESNE = {"yildiz": ("yıldız", "star"), "phobetor": ("cisim", "object"), "gal": ("galaksi", "galaxy"), "ocl": ("küme", "cluster"),
         "gcl": ("küme", "cluster"), "neb": ("bulutsu", "nebula"), "rfn": ("bulutsu", "nebula"), "drk": ("bulutsu", "nebula"),
         "pn": ("bulutsu", "nebula"), "snr": ("kalıntı", "remnant"), "psr": ("pulsar", "pulsar"), "mag": ("magnetar", "magnetar"),
         "ns": ("nötron yıldızı", "neutron star"), "bh": ("kara delik", "black hole"), "smbh": ("kara delik", "black hole"),
         "merger": ("olay", "event")}


def ek_in(o):
    """"{o}in" → Türkçe tamlayan eki (yıldızın, galaksinin, kümenin...)."""
    son_unlu = [c for c in o if c in "aeıioöuü"][-1]
    uyum = {"a": "ın", "ı": "ın", "e": "in", "i": "in", "o": "un", "u": "un", "ö": "ün", "ü": "ün"}[son_unlu]
    return o + ("n" + uyum if o[-1] in "aeıioöuü" else uyum)


def doldur(q, d, nesne):
    o = nesne[d]
    if d == 0:
        return q.replace("{o}in", ek_in(o)).replace("{o}", o)
    return q.replace("{o}", o)


def gurultu(rng, q, d):
    r = rng.random()
    if r < 0.12:
        q = tr_kucuk(q) if d == 0 else q.lower()
    elif r < 0.22:
        q = q.rstrip("?.!")
    elif r < 0.27:
        q = (tr_kucuk(q) if d == 0 else q.lower()).rstrip("?.!")
    if d == 0 and rng.random() < 0.08:
        q = ascii_tr(q)
    return q


def cercevele(rng, q, d):
    c = rng.choice(CERCEVE[d])
    q0 = q.rstrip("?.!")
    lq = (tr_kucuk(q[0]) if d == 0 else q[0].lower()) + q[1:]
    return c.format(q=q, q0=q0, lq=lq)


# Yıldıza özgü soru biçimleri öbür cisimlerde sorulmaz ("Bu galaksi patlayacak mı?" olmasın)
YILDIZA_OZGU = {"Bu {o} patlayacak mı?", "Kara deliğe dönüşecek mi?", "Süpernova olacak mı?", "Is it going to explode?",
                "Will it become a black hole?", "Will it go supernova?", "Güneş'ten büyük mü?", "Güneş'e göre ne kadar büyük?",
                "Is it bigger than the Sun?", "How big is it compared with the Sun?"}


def cekirdek(konu, d, tur):
    c = CEKIRDEK[konu][d]
    if tur != "yildiz":
        c = [q for q in c if q not in YILDIZA_OZGU] or c
    return c


def soru(rng, konu, d, nesne, cerceve=True, tur="yildiz"):
    q = doldur(rng.choice(cekirdek(konu, d, tur)), d, nesne)
    if cerceve and rng.random() < 0.45:
        q = cercevele(rng, q, d)
    return gurultu(rng, q, d)


def takip_sorusu(rng, konu, d):
    k = KISA[konu][d]
    q = rng.choice(TAKIP[d]).replace("{K}", k[0].upper() + k[1:]).replace("{k}", k)
    return gurultu(rng, q, d)


# ------------------------------------------------------------------ kart → bilgi

def kart_turu(kart):
    st = kart.get("stratum", "")
    if st.startswith(("dso_", "cmp_")):
        return DS.grup(st)
    return "phobetor" if "cumleler" in kart else "yildiz"


def bilgi_topla(kart, tur):
    """{konu: [tr cümleler, en cümleler]} — anlatımın doğrulanmış cümleleri, bağımsız hâle getirilmiş."""
    if tur == "phobetor":
        cs = kart["cumleler"]
    elif tur == "yildiz":
        cs = SV.cumleler(kart)
        if kart["facts"].get("pg"):
            cs = cs + pg_cumleler(kart["facts"]["pg"])
    else:
        cs = SV.cumleler(kart, DS.konular)
    var = {}
    for konular, tr, en in cs:
        tr, en = bagimsiz(tr), bagimsiz(en)
        if len([m for m in ORAN.finditer(tr) if m.group(1) in ELEMENT]) >= ELEMENT_OZET_EN_AZ:
            ilk = "elementler" not in var
            var.setdefault("elementler", ([], []))
            var["elementler"][0].append(element_ozeti(tr, 0, tam=True, on=ilk))
            var["elementler"][1].append(element_ozeti(en, 1, tam=True, on=ilk))
        tr, en = element_ozeti(tr, 0), element_ozeti(en, 1)
        for k in konular:
            var.setdefault(k, ([], []))
            var[k][0].append(tr)
            var[k][1].append(en)
    # Kimya cevabı önce sade sonucu versin: "→ Güneş'ten biraz metal fakir" kısmı başa
    if "kimya" in var:
        for d in (0, 1):
            m = re.search(r"→ ([^.(]+?)(?:\s*[—-]\s*([^.]+))?\.", " ".join(var["kimya"][d]))
            if m:
                bas = m.group(1).strip()
                var["kimya"][d].insert(0, L(d, f"Kısaca: {bas} bir yıldız.", f"In short, it is {bas}."))
    # İlk sürümde "Kırmızıya kayması" sorusu ışık yolculuğu sorusuyla karışıyordu: galakside ışık yolu uzaklıktan.
    return var

ELEMENT = D.ELEMENT


ORAN = re.compile(r"\[([A-Z][a-z]?)/Fe\] = (-?\d+[.,]\d+)(?: ± \d+[.,]\d+)?")


ELEMENT_OZET_EN_AZ = 5    # daha kısa listeler (Gaia RVS: 1-3 element) olduğu gibi kalır


def element_ozeti(cumle, d, tam=False, on=True):
    """Element oranları listesi (UFUK: listeyi kimse anlamaz, cevaplar da çok uzuyordu).

    tam=False: listenin yerine sade bir özet ve yalnızca en belirgin iki farkın değeri; tüm liste "elementler" konusunda.
    tam=True: özet + "0, tam Güneş'teki gibi demek" açıklamasıyla tüm liste (yalnızca istenince)."""
    esler = [m for m in ORAN.finditer(cumle) if m.group(1) in ELEMENT]
    if len(esler) < ELEMENT_OZET_EN_AZ:
        return cumle
    bas = cumle[:esler[0].start()].rstrip()
    son = cumle[esler[-1].end():]
    oran = [(m.group(1), float(m.group(2).replace(",", ".")), m.group(0)) for m in esler]
    farkli = sorted((x for x in oran if abs(x[1]) >= 0.15), key=lambda x: -abs(x[1]))[:2]
    if tam:
        return (L(d, "Ayrıntı (0, tam Güneş'teki gibi demek): ", "In detail (0 means exactly like the Sun): ") if on else "") + cumle
    if not farkli:
        ozet = L(d, "hepsinin oranı Güneş'tekine çok yakın", "all of them are in proportions very close to the Sun's")
    else:
        parca = []
        for e, v, ham in farkli:
            yon = L(d, "Güneş'tekinden fazla", "more than in the Sun") if v > 0 else L(d, "Güneş'tekinden az", "less than in the Sun")
            parca.append(f"{ELEMENT[e][d]} ({yon}, {ham})")
        ozet = L(d, f"çoğu Güneş'teki oranda; en belirgin fark {' ve '.join(parca)}",
                 f"most are in the Sun's proportions; the clearest difference is {' and '.join(parca)}")
    # baştaki "…element oranları:" kalıbı korunur (kimya denetimi ve kaynak bilgisi için)
    bas = bas[:-1] if bas.endswith(":") else bas
    son = son if son.strip() not in ("", ".") else "."
    return f"{bas}: {ozet}{son}"


def T(var, k, d):
    return " ".join(var[k][d]) if k in var else None


def deger(f, konu):
    dv = f.get("derived", {})
    return {
        "yaricap": f.get("rad") or dv.get("r_lt"),
        "kutle": f.get("mass") or dv.get("m_logg") or f.get("m"),
        "sicaklik": dv.get("teff") if "teff" in dv else None,
        "uzaklik": dv.get("dist_ly") or dv.get("ly"),
        "parlaklik": f.get("v") if f.get("v") is not None else f.get("g") if f.get("g") is not None else f.get("mag"),
        "isinim": f.get("lumf") or dv.get("lum_v_sun"),
        "yas": f.get("age"),
        "gercek_boyut": dv.get("size_ly"),
        "gok_boyu": f.get("a"),
    }.get(konu)


def zengin_cevaplar(kart, tur, f, var, nesne):
    """Zenginleştirme ve tür bilgisiyle yazılan yeni konular: {konu: (tr, en)}."""
    out = {}
    dv = f.get("derived", {})
    ly = dv.get("dist_ly") or dv.get("ly")
    yy = dv.get("yolculuk_yil")
    teff = dv.get("teff")

    # --- yolculuk
    if yy and ly:
        out["yolculuk"] = (
            f"Bugünkü en hızlı uzak yolcumuz Voyager 1 (saniyede yaklaşık 17 km) ile yaklaşık {say(yy, 0, 2)} yıl sürerdi. "
            f"Işık bile oraya yaklaşık {say(ly, 0)} yılda varıyor.",
            f"With Voyager 1, our fastest far traveller (about 17 km per second), it would take about {say(yy, 1, 2)} years. "
            f"Even light takes about {say(ly, 1)} years to get there.")
    elif tur == "phobetor" and f.get("isik_yolu_gyr"):
        g = f["isik_yolu_gyr"]
        out["yolculuk"] = (
            f"Hiçbir araçla varılamaz: ışığı bile bize yaklaşık {sayi(g, 1, 'tr')} milyar yılda ulaştı ve evren o sürede genişlemeye devam etti.",
            f"No spacecraft could ever get there: even its light took about {sayi(g, 1, 'en')} billion years to reach us, and the universe kept expanding meanwhile.")

    # --- paralaksı olmayan yıldızda kaba uzaklık
    if tur == "yildiz" and "uzaklik" not in var and dv.get("dist_fot_ly") and f.get("g") is not None:
        x, Lf, g = dv["dist_fot_ly"], dv["L_fot"], f["g"]
        out["uzaklik"] = (
            f"Kartta güvenilir bir paralaks ölçümü yok, ama parlaklığından kabaca tahmin edebilirim: Güneş'in yaklaşık {say(Lf, 0)} katı ışık yayan bir yıldız {sayi(g, 2, 'tr')} kadir göründüğüne göre yaklaşık {say(x, 0, 2)} ışık yılı uzakta olmalı. Bu kaba bir tahmin: aradaki toz yıldızı olduğundan sönük gösterdiği için gerçek uzaklık biraz daha az olabilir.",
            f"The card has no reliable parallax, but I can make a rough estimate from its brightness: a star giving off about {say(Lf, 1)} times the Sun's light that looks magnitude {sayi(g, 2, 'en')} should be about {say(x, 1, 2)} light years away. It is only a rough estimate: dust in between makes the star look fainter, so the true distance may be somewhat smaller.")
    # --- son
    if tur == "yildiz" and dv.get("son"):
        m = f.get("mass") or dv.get("m_logg")
        neden = (f"Kütlesi yaklaşık {say(m, 0)} Güneş kütlesi", f"Its mass is about {say(m, 1)} solar masses") if m else \
                ("Tayf türüne göre", "Judging by its spectral type")
        metin = {
            "kc": ("küçük bir kırmızı cüce: yakıtını o kadar yavaş harcıyor ki trilyonlarca yıl yaşayacak, evrenin bugünkü yaşından çok daha uzun. Sonunda patlamadan sönüp bir beyaz cüceye dönüşecek.",
                   "it is a small red dwarf: it burns its fuel so slowly that it will live for trillions of years, far longer than the universe's present age. In the end it will fade into a white dwarf without exploding."),
            "bc": ("8 Güneş kütlesinin altında kaldığı için patlamayacak: yakıtı bitince şişip kırmızı dev olacak, dış katmanlarını bir gezegenimsi bulutsu olarak savuracak ve geriye bir beyaz cüce kalacak.",
                   "it stays below 8 solar masses, so it will not explode: when its fuel runs out it will swell into a red giant, shed its outer layers as a planetary nebula, and leave a white dwarf behind."),
            "ny": ("8 Güneş kütlesinden ağır bir yıldız: ömrünün sonunda süpernova olarak patlayacak ve geriye büyük olasılıkla bir nötron yıldızı kalacak.",
                   "it is heavier than 8 solar masses: at the end of its life it will explode as a supernova, most likely leaving a neutron star behind."),
            "kd": ("25 Güneş kütlesinden de ağır: ömrünün sonunda çekirdeği çökecek, büyük olasılıkla bir süpernovayla, ve geriye bir kara delik kalacak.",
                   "it is heavier than even 25 solar masses: at the end of its life its core will collapse, most likely in a supernova, leaving a black hole behind."),
        }[dv["son"]]
        out["son"] = (f"{neden[0]}; {metin[0]}", f"{neden[1]}; {metin[1]}")
    elif tur in ("psr", "ns", "mag"):
        out["son"] = ("Dönmesi giderek yavaşlayacak ve soğuyacak; milyonlarca yıl içinde atımları sönükleşecek ama nötron yıldızı olarak kalacak.",
                      "Its spin will keep slowing down and it will cool; over millions of years its pulses will fade, but it will stay a neutron star.")
    elif tur in ("bh", "smbh"):
        out["son"] = ("Kara delik olarak kalacak: çevresinden madde yuttukça kütlesi artabilir. Kara delikler bilinen hiçbir yolla dağılmaz; kuramsal olarak akıl almaz uzunlukta bir sürede buharlaşırlar.",
                      "It will stay a black hole: it can grow as it swallows matter around it. Black holes do not break apart in any known way; in theory they evaporate over an unimaginably long time.")
    elif tur == "ocl":
        out["son"] = ("Zamanla dağılacak: yıldızları birbirine gevşek bağlı olduğu için Samanyolu'nun çekimiyle ayrılıp galaksinin yıldızlarına karışacak.",
                      "It will drift apart: its stars are only loosely bound, so the Milky Way's gravity will pull them away until they mix with the galaxy's other stars.")
    elif tur == "gcl":
        out["son"] = ("Küresel kümeler çok sıkı bağlıdır: milyarlarca yıldır bir arada duruyor ve çok daha uzun süre küre olarak kalacak, yalnızca dış yıldızlarını yavaş yavaş kaybedecek.",
                      "Globular clusters are tightly bound: it has held together for billions of years and will stay a ball of stars far longer, only slowly losing its outer stars.")
    elif tur == "snr":
        out["son"] = ("Genişledikçe yavaşlayıp soğuyacak ve on binlerce, yüz binlerce yıl içinde yıldızlararası gaza karışacak; içindeki ağır elementler yeni yıldızların yapı taşı olacak.",
                      "As it expands it will slow down and cool, mixing into interstellar gas over tens to hundreds of thousands of years; its heavy elements will become building blocks for new stars.")
    elif tur == "neb":
        out["son"] = ("İçinde doğan sıcak yıldızların ışığı ve rüzgârı gazı zamanla dağıtacak; geriye bulutsu değil, bir yıldız kümesi kalacak.",
                      "The light and winds of the hot young stars born inside it will slowly blow the gas away; what remains will be a star cluster rather than a nebula.")
    elif tur == "drk":
        out["son"] = ("En yoğun yerleri kendi çekimiyle çöktükçe içinde yeni yıldızlar doğacak; bu yıldızların ışığı sonunda bulutu dağıtacak.",
                      "As its densest parts collapse under their own gravity, new stars will be born inside it; their light will eventually disperse the cloud.")
    elif tur == "gal":
        out["son"] = ("Gazı tükendikçe yeni yıldız oluşumu azalacak ve galaksi yavaş yavaş kızarıp sönükleşecek; bu süreçte başka galaksilerle birleşebilir.",
                      "As its gas runs out, star formation will slow down and the galaxy will slowly redden and fade; along the way it may merge with other galaxies.")
    elif tur == "pn" and "merkez_yildiz" in var:
        out["son"] = (T(var, "merkez_yildiz", 0) + " Bulutsunun gazı ise birkaç on bin yıl içinde dağılıp görünmez olacak.",
                      T(var, "merkez_yildiz", 1) + " The nebula's gas will spread out and fade from view within a few tens of thousands of years.")

    # --- gezegen
    if tur == "yildiz" and "gezegen" in dv:
        g = dv["gezegen"]
        if g:
            adlar_tr = ", ".join(g["ad"]) + (" ve diğerleri" if g["n"] > len(g["ad"]) else "")
            adlar_en = ", ".join(g["ad"]) + (" and others" if g["n"] > len(g["ad"]) else "")
            ilk = ""
            ilk_en = ""
            if g.get("yil"):
                ilk = f" İlki {g['yil']} yılında bulundu."
                ilk_en = f" The first was found in {g['yil']}."
            out["gezegen"] = (f"Evet: Açık Ötegezegen Kataloğu'na göre {g['n']} onaylı gezegeni var ({adlar_tr}).{ilk}",
                              f"Yes: according to the Open Exoplanet Catalogue it has {g['n']} confirmed planet{'s' if g['n'] > 1 else ''} ({adlar_en}).{ilk_en}")
        else:
            out["gezegen"] = ("Açık Ötegezegen Kataloğu'nda bu yıldızın bilinen bir gezegeni yok. Bu, gezegeni olmadığı anlamına gelmez: yalnızca henüz bulunmadı. Gezegenler çoğunlukla yıldızın önünden geçerken ışığını azaltmalarından ya da yıldızı çekip sallamalarından bulunur.",
                              "The Open Exoplanet Catalogue lists no known planets for this star. That does not mean it has none: they just haven't been found. Planets are mostly found when they dim the star by passing in front of it, or by the wobble they cause.")
    elif tur in ("gal",):
        out["gezegen"] = ("Bu uzaklıkta tek tek gezegenler görülemez; ama milyarlarca yıldızı olan bir galakside çok sayıda gezegen olması beklenir.",
                          "Individual planets can't be seen at this distance, but a galaxy with billions of stars is expected to have huge numbers of planets.")
    elif tur in ("ocl", "gcl"):
        out["gezegen"] = ("Kümenin yıldızlarında bilinen gezegenler kartta yok. Kümelerde gezegen bulmak zordur: yıldızlar uzak ve sönüktür.",
                          "The card lists no known planets in the cluster. Planets are hard to find in clusters, because the stars are distant and faint.")
    elif tur in ("neb", "drk", "rfn"):
        out["gezegen"] = ("Bir bulutsunun içinde gezegen değil, yeni yıldızlar ve onların çevresinde ileride gezegenlere dönüşebilecek toz diskleri doğar.",
                          "A nebula doesn't hold planets as such: new stars form in it, along with dusty discs around them that may later turn into planets.")

    # --- yaşam
    if tur == "yildiz" and teff:
        g = dv.get("gezegen")
        gz = (" Etrafında gezegenler var ama onlarda yaşam olup olmadığını bilmiyoruz.", " It does have planets, but we don't know whether any of them host life.") \
            if g else (" Bilinen bir gezegeni de yok.", " It has no known planets either.") if g == 0 else ("", "")
        out["yasam"] = (f"Yıldızın kendisinde yaşam olamaz: yüzeyi yaklaşık {sayi(teff, 0, 'tr')} K.{gz[0]} Şimdiye kadar yaşam yalnızca Dünya'da biliniyor.",
                        f"There can be no life on the star itself: its surface is about {sayi(teff, 0, 'en')} K.{gz[1]} So far life is known only on Earth.")
    elif tur in ("bh", "smbh", "psr", "ns", "mag", "merger", "snr"):
        out["yasam"] = ("Bildiğimiz yaşam için çok sert bir ortam: çevresinde güçlü ışınım ve çok güçlü çekim var. Şimdiye kadar yaşam yalnızca Dünya'da biliniyor.",
                        "It is far too harsh for life as we know it: there is intense radiation and extreme gravity around it. So far life is known only on Earth.")
    elif tur in ("gal", "gcl", "ocl", "neb", "rfn", "drk", "pn", "phobetor"):
        out["yasam"] = ("Bilmiyoruz: bu kadar uzaktaki gezegenleri tek tek inceleyemiyoruz. Şimdiye kadar yaşam yalnızca Dünya'da biliniyor.",
                        "We don't know: we can't study planets that far away one by one. So far life is known only on Earth.")

    # --- içine girersek
    if tur == "yildiz" and teff:
        out["icine"] = (f"Hiçbir araç dayanamazdı: yüzeyi yaklaşık {sayi(teff, 0, 'tr')} K sıcaklıkta yoğun gaz, içi ise milyonlarca derece.",
                        f"No spacecraft could survive: its surface is dense gas at about {sayi(teff, 0, 'en')} K, and its interior is millions of degrees.")
    elif tur in ("bh",):
        out["icine"] = ("Olay ufkunu geçtikten sonra geri dönüş yok; ışık bile kaçamaz. Bu kadar küçük bir kara deliğin yanında gelgit kuvveti o kadar güçlü ki bir cisim daha ufka varmadan ip gibi uzar.",
                        "Once past the event horizon there is no way back; not even light escapes. Near a black hole this small the tidal pull is so strong that anything is stretched like spaghetti before it even reaches the horizon.")
    elif tur == "smbh":
        out["icine"] = ("Olay ufkunu geçtikten sonra geri dönüş yok; ışık bile kaçamaz. Süper kütleli kara deliklerde ufuktaki gelgit kuvveti zayıftır, yani ufku fark etmeden geçebilirsin ama yine de geri dönemezsin.",
                        "Once past the event horizon there is no way back; not even light escapes. Around a supermassive black hole the tidal pull at the horizon is weak, so you might cross it without noticing, but you still could never come back.")
    elif tur in ("psr", "ns", "mag"):
        out["icine"] = ("Yaklaşamazdın bile: atom çekirdeği yoğunluğunda bir cisim, çekimi ve ışınımı her şeyi ezer. Bir çay kaşığı kadarı milyarlarca ton gelirdi.",
                        "You couldn't even get close: it has the density of an atomic nucleus, and its gravity and radiation would crush anything. A teaspoon of it would weigh billions of tonnes.")
    elif tur in ("neb", "rfn", "drk", "pn", "snr"):
        out["icine"] = ("Bulutsu, Dünya'da yapılabilen en iyi vakumdan bile seyrek bir gazdır: içinden geçerken çoğu yerde fark etmezdin bile. Uzaktan gördüğümüz parlaklık, ışık yıllarınca derinliğin üst üste binmesinden gelir.",
                        "A nebula is gas thinner than the best vacuum we can make on Earth: flying through it you wouldn't notice it in most places. The glow we see from afar comes from light years of depth adding up.")
    elif tur in ("gal", "gcl", "ocl"):
        out["icine"] = ("Çarpışacak bir şey bulmak bile zor olurdu: yıldızlar arasındaki mesafeler çok büyüktür. Zaten bir galaksinin, Samanyolu'nun içindeyiz ve Güneş'e en yakın yıldız 4,2 ışık yılı uzakta.",
                        "You'd struggle to hit anything: the distances between stars are enormous. We already live inside a galaxy, the Milky Way, and the nearest star to the Sun is 4.2 light years away.")

    # --- ad
    ad = ad_aciklama(kart, tur, f)
    if ad:
        out["ad"] = ad

    # --- kuasar ve kara delik
    if tur == "phobetor" and f.get("sinif") == "kuasar":
        out["kuasar_kd"] = ("Evet, tanımı gereği: bir kuasarın parlaklığı, merkezindeki süper kütleli kara deliğe düşen maddenin ısınıp parlamasından gelir. Kütlesini ise Phobetor tahmin etmiyor.",
                            "Yes, by definition: a quasar's light comes from matter heating up as it falls into the supermassive black hole at its centre. Phobetor does not estimate the black hole's mass, though.")
    return out


def ad_aciklama(kart, tur, f):
    """Ad / katalog açıklaması: ad önekinden kesin olarak çıkar."""
    kim = kart["id"].split(":", 1)[-1]
    name = f.get("name") or ""
    desig = f.get("desig") or ""
    if tur == "phobetor":
        return ("Bu cismin bir adı yok: Phobetor onu bir gökyüzü görüntüsünde buldu ve henüz bir katalogda adlandırılmadı.",
                "It has no name: Phobetor found it in a sky image and it hasn't been named in a catalogue yet.")
    if tur == "yildiz":
        if f.get("name"):
            return ("Bu, yıldızın geleneksel adı; Uluslararası Astronomi Birliği (IAU) yıldız adlarını resmî olarak onaylıyor. Çıplak gözle görülen parlak yıldızlar binlerce yıldır biliniyor, yani tek bir kâşifi yok.",
                    "This is the star's traditional name; the International Astronomical Union (IAU) officially approves star names. Bright naked-eye stars have been known for thousands of years, so there is no single discoverer.")
        if re.match(r"^[α-ω]", desig):
            return ("Bayer adı: Johann Bayer 1603'te her takımyıldızın yıldızlarına, kabaca parlaklık sırasıyla Yunan harfleri verdi; arkasından takımyıldızın kısaltması gelir.",
                    "It is a Bayer designation: in 1603 Johann Bayer gave the stars of each constellation Greek letters, roughly in order of brightness, followed by the constellation's abbreviation.")
        if f.get("hip"):
            return ("HIP numarası, Hipparcos uydusunun 1997'de yayımlanan kataloğundaki sıra numarası. Bu kadar sönük bir yıldızın tek bir kâşifi yok: gökyüzü taramalarıyla kataloglandı.",
                    "The HIP number is its entry in the catalogue of the Hipparcos satellite, published in 1997. A star this faint has no single discoverer: it was catalogued by sky surveys.")
        return ("Bu ad, Gaia uzay teleskobunun 2022'de yayımlanan üçüncü veri sürümündeki (DR3) kaynak numarası. Bu yıldızı tek bir kişi keşfetmedi: Gaia gökyüzünü tarayarak bir milyardan fazla yıldızı kataloğa ekledi.",
                "This is its source number in the third data release (DR3) of the Gaia space telescope, published in 2022. No single person discovered it: Gaia scanned the sky and catalogued more than a billion stars.")
    if tur in ("psr", "mag") or kim.startswith("PSR"):
        return ("PSR \"pulsar\" demek; J'den sonraki sayılar gökyüzündeki konumunu (sağ açıklık ve dik açıklık) verir. Keşif yılını kart \"keşif yayını\" olarak yazıyor.",
                "PSR stands for \"pulsar\"; the numbers after J give its position on the sky (right ascension and declination). The card gives its discovery year as the \"discovery paper\".")
    if re.match(r"^G\d", kim):
        return ("Bu bir konum adı: G'den sonraki sayılar Samanyolu'na göre koordinatlarını (galaktik boylam ve enlem) verir. Süpernova kalıntıları çoğunlukla radyo taramalarında bulunur.",
                "It is a position name: the numbers after G give its coordinates relative to the Milky Way (galactic longitude and latitude). Supernova remnants are mostly found in radio surveys.")
    if f.get("M") or re.match(r"^M\d", name):
        return ("M numarası Messier kataloğundan: Charles Messier 1781'de kuyruklu yıldızlarla karışmasın diye bulanık görünen cisimlerin listesini tamamladı.",
                "The M number comes from the Messier catalogue: Charles Messier completed his list of fuzzy-looking objects in 1781 so they wouldn't be confused with comets.")
    if kim.startswith("NGC"):
        return ("NGC, John Dreyer'in 1888'de yayımladığı Yeni Genel Katalog (New General Catalogue); numara o katalogdaki sırası.",
                "NGC is the New General Catalogue published by John Dreyer in 1888; the number is its entry in that catalogue.")
    if kim.startswith("IC"):
        return ("IC, Dreyer'in 1895 ve 1908'de yayımladığı ek kataloglar (Index Catalogue); numara o katalogdaki sırası.",
                "IC is the Index Catalogue, Dreyer's supplements published in 1895 and 1908; the number is its entry there.")
    if kim.startswith("B "):
        return ("B numarası Barnard kataloğundan: Edward Emerson Barnard karanlık bulutsuların listesini 1927'de yayımladı.",
                "The B number comes from the Barnard catalogue: Edward Emerson Barnard published his list of dark nebulae in 1927.")
    if kim.startswith("Sh2"):
        return ("Sh2, Stewart Sharpless'ın 1959'da yayımladığı parlak bulutsu kataloğu.", "Sh2 is the catalogue of bright nebulae Stewart Sharpless published in 1959.")
    return None


AYDINLATMA = {
    # konu: kaynak alanına göre "nasıl biliyoruz / neden" açıklaması
}


def aciklama(konu, tur, f, var):
    """Neden / nasıl biliyoruz açıklaması: (tr, en) ya da None."""
    dv = f.get("derived", {})
    if konu in ("uzaklik", "isik_yolu") and konu == "isik_yolu":
        ly = dv.get("dist_ly") or dv.get("ly")
        if ly:
            return (f"Işık saniyede yaklaşık 300.000 km yol alır; bir ışık yılı, ışığın bir yılda gittiği yoldur. Bu yüzden yaklaşık {say(ly, 0)} ışık yılı uzaktaki bir cismin ışığı bize o kadar yılda ulaşır: onu bugünkü hâliyle değil, ışığın yola çıktığı andaki hâliyle görürüz.",
                    f"Light travels about 300,000 km every second; a light year is the distance light covers in a year. So the light of something about {say(ly, 1)} light years away takes that many years to reach us: we see it not as it is today but as it was when the light set out.")
        return ("Uzaktaki bir cismin ışığı bize ulaşana kadar zaman geçer; bu yüzden uzağa bakmak geçmişe bakmaktır.",
                "Light from a distant object takes time to reach us, so looking far away means looking back in time.")
    if konu == "uzaklik":
        if tur == "yildiz" and f.get("plx"):
            kaynak = ("Hipparcos", "Hipparcos") if f.get("v") is not None and f.get("hip") else ("Gaia", "Gaia")
            return (f"Paralaksla: Dünya Güneş'in çevresinde dolanırken yakın yıldızlar uzak arka plana göre çok az yer değiştirir. Bu kaymanın açısı ne kadar küçükse yıldız o kadar uzaktır. {kaynak[0]} bu yıldızın paralaksını {sayi(f['plx'], 2, 'tr')} mili yay saniyesi ölçtü.",
                    f"By parallax: as the Earth orbits the Sun, nearby stars shift very slightly against the distant background. The smaller that shift, the farther away the star. {kaynak[1]} measured this star's parallax as {sayi(f['plx'], 2, 'en')} milliarcseconds.")
        ds = f.get("ds") or f.get("dk")
        tablo = {
            "hubble": ("Hubble yasasıyla: evren genişlediği için uzak galaksiler bizden uzaklaşır ve ne kadar uzaktalarsa o kadar hızlı uzaklaşırlar. Galaksinin uzaklaşma hızından uzaklığı hesaplanır.",
                       "With Hubble's law: because the universe is expanding, distant galaxies move away from us, and the farther they are the faster they recede. Its distance is worked out from how fast it is moving away."),
            "cf4": ("Galaksi uzaklıklarını farklı yöntemlerle (Cepheid değişenleri, süpernovalar, galaksi dönme hızları) derleyen Cosmicflows-4 kataloğundan.",
                    "From the Cosmicflows-4 catalogue, which combines galaxy distances from several methods (Cepheid variables, supernovae, galaxy rotation speeds)."),
            "hr23": ("Kümenin üye yıldızlarının Gaia paralakslarının ortalamasından: tek tek yıldızların küçük ölçüm hataları ortalamada azalır.",
                     "From the average Gaia parallax of the cluster's member stars: the small errors of individual stars shrink when averaged."),
            "lmc": ("Büyük Macellan Bulutu'nun uzaklığı, içindeki örten çift yıldızlarla yüzde birden iyi bir duyarlılıkla ölçüldü; bu cisim o galaksinin içinde olduğu için aynı uzaklıktadır.",
                    "The distance to the Large Magellanic Cloud was measured to better than one percent using eclipsing binary stars in it; this object lies inside that galaxy, so it is at the same distance."),
            "harris": ("Kümedeki yıldızların parlaklıklarından: belirli türdeki yıldızların gerçek parlaklığı bilindiği için görünen parlaklıkla karşılaştırılıp uzaklık bulunur.",
                       "From the brightness of its stars: certain kinds of stars have a known true brightness, so comparing it with how bright they look gives the distance."),
            "bh18": ("Gaia ölçümleri ve kümedeki yıldızların hareketleriyle birleştirilen uzaklık kataloğundan (Baumgardt ve Hilker).",
                     "From Baumgardt and Hilker's catalogue, which combines Gaia measurements with the motions of the cluster's stars."),
            "gs21": ("Ortadaki yıldızın Gaia paralaksından: bulutsuyu parlatan yıldız ile bulutsu aynı uzaklıktadır.",
                     "From the Gaia parallax of the central star: the star that makes the nebula glow is at the same distance as the nebula."),
            "dm": ("Radyo atımları yolda serbest elektronlardan geçerken düşük frekanslar biraz gecikir. Bu gecikmeden (dağılma ölçüsü) aradaki elektron miktarı, oradan da uzaklık kestirilir.",
                   "As its radio pulses travel through free electrons, the lower frequencies arrive slightly later. That delay (the dispersion measure) gives the amount of electrons in between, and from that the distance is estimated."),
        }
        if ds in tablo:
            return tablo[ds]
        if tur == "phobetor" and f.get("z"):
            return ("Kırmızıya kaymadan: evren genişledikçe ışığın dalga boyu da uzar ve renkleri kırmızıya kayar. Phobetor bu kaymayı görüntüdeki renklerden tahmin ediyor.",
                    "From the redshift: as the universe expands, light's wavelength is stretched and its colours shift to the red. Phobetor estimates that shift from the colours in the image.")
        return None
    if konu in ("sicaklik", "tur") and tur == "yildiz" and dv.get("teff"):
        t = dv["teff"]
        renk = ("mavimsi beyaz", "bluish white") if t >= 10000 else ("beyaz", "white") if t >= 7500 else \
            ("sarımsı beyaz", "yellowish white") if t >= 6000 else ("sarı", "yellow") if t >= 5200 else \
            ("turuncu", "orange") if t >= 3700 else ("kırmızı", "red")
        nasil = ("tayfındaki çizgilerden" if f.get("teff_s") else "tayf türünden" if dv.get("teff_from_sp") else
                 "renginden" if dv.get("teff_from_colour") else "Gaia'nın renk ve tayf ölçümlerinden",
                 "the lines in its spectrum" if f.get("teff_s") else "its spectral type" if dv.get("teff_from_sp") else
                 "its colour" if dv.get("teff_from_colour") else "Gaia's colour and spectrum measurements")
        return (f"Yıldızın rengi yüzey sıcaklığından gelir: sıcak yıldızlar mavi, soğuk yıldızlar kırmızı ışıkta daha çok ışık saçar. Yaklaşık {sayi(t, 0, 'tr')} K ile bu yıldız {renk[0]} görünür. Sıcaklığı {nasil[0]} bulundu.",
                f"A star's colour comes from its surface temperature: hot stars give off more blue light, cool stars more red. At about {sayi(t, 0, 'en')} K this star looks {renk[1]}. Its temperature was found from {nasil[1]}.")
    if konu == "parlaklik":
        m = deger(f, "parlaklik")
        if m is not None:
            return (f"Kadir ölçeği ters işler: sayı küçüldükçe cisim parlaklaşır ve her 5 kadir 100 kat parlaklık farkı demektir. Karanlık bir gökyüzünde çıplak gözle yaklaşık 6 kadire kadar görebiliriz; bu cisim {sayi(m, 1, 'tr')} kadir.",
                    f"The magnitude scale runs backwards: the smaller the number, the brighter the object, and every 5 magnitudes is a factor of 100 in brightness. Under a dark sky the naked eye reaches about magnitude 6; this object is {sayi(m, 1, 'en')}.")
    if konu == "kutle":
        if tur == "yildiz":
            if f.get("mass"):
                return ("Gaia'nın evrim modeli (FLAME), yıldızın sıcaklığını ve ışınım gücünü yıldız evrimi hesaplarıyla karşılaştırıp kütlesini buluyor; yani doğrudan ölçüm değil, modelden hesap.",
                        "Gaia's evolution model (FLAME) compares the star's temperature and luminosity with stellar evolution calculations to find its mass; so it is a model estimate, not a direct measurement.")
            if dv.get("m_logg"):
                return ("Yüzey çekimi (log g) ve yarıçaptan hesaplandı: bir yıldızın yüzeyindeki çekim kütlesiyle artar, yarıçapının karesiyle azalır. İkisi de bilindiğinde kütle çıkar, ama log g'deki küçük bir hata kütleyi epey değiştirir.",
                        "It was worked out from the surface gravity (log g) and the radius: gravity at a star's surface grows with its mass and falls with the square of its radius. Knowing both gives the mass, though a small error in log g changes the mass quite a lot.")
        if tur in ("bh",):
            return ("Yoldaş yıldızın yörünge hareketinden: yoldaşın ne kadar hızlı ve hangi sürede dolandığı, görünmeyen cismin kütlesini verir.",
                    "From the orbit of its companion star: how fast and how often the companion goes round gives the mass of the unseen object.")
        if tur == "gcl" and f.get("mass"):
            return ("Kümedeki yıldızların hızlarından: kütle ne kadar büyükse yıldızlar o kadar hızlı hareket eder.",
                    "From the speeds of the cluster's stars: the more mass, the faster the stars move.")
        if tur == "phobetor":
            return ("Phobetor bunu görüntüdeki renk ve parlaklıktan tahmin ediyor; ölçüm değil.", "Phobetor estimates it from the colours and brightness in the image; it is not a measurement.")
    if konu == "yas":
        if tur == "yildiz" and f.get("age"):
            return ("Yaş doğrudan ölçülemez: Gaia, yıldızın sıcaklığını ve ışınım gücünü evrim modelleriyle karşılaştırıp hesaplıyor. Bu yüzden belirsizliği büyüktür.",
                    "Age can't be measured directly: Gaia works it out by comparing the star's temperature and luminosity with evolution models. That is why it is quite uncertain.")
        if tur == "ocl":
            return ("Üye yıldızların renk ve parlaklık dağılımından: kümedeki en ağır yıldızlar ilk önce yaşlanır, hangi yıldızların artık anakolda olmadığına bakarak kümenin yaşı bulunur.",
                    "From the colours and brightnesses of its member stars: the heaviest stars age first, so seeing which stars have already left the main sequence gives the cluster's age.")
        if tur in ("psr", "mag", "ns"):
            return ("Dönmesinin ne kadar hızlı yavaşladığından hesaplanan karakteristik yaş: gerçek yaşın kabaca bir tahminidir.",
                    "It is the characteristic age, calculated from how fast its spin is slowing down: a rough estimate of its true age.")
    if konu == "yaricap" and tur == "yildiz":
        if f.get("rad"):
            return ("Gaia yarıçapı, yıldızın ışınım gücünden ve sıcaklığından hesaplıyor: aynı sıcaklıkta daha çok ışık yayan bir yıldızın daha büyük olması gerekir.",
                    "Gaia works out the radius from the star's luminosity and temperature: at the same temperature, a star that gives off more light must be bigger.")
        if dv.get("r_lt"):
            return ("Işınım gücünden ve sıcaklıktan hesaplandı: aynı sıcaklıkta daha çok ışık yayan bir yıldızın daha büyük olması gerekir.",
                    "It was worked out from the luminosity and temperature: at the same temperature, a star that gives off more light must be bigger.")
    if konu == "gercek_boyut" and dv.get("size_ly"):
        return ("Gökteki görünen boyunu uzaklığıyla çarparak hesaplandı: aynı açıyı kaplayan bir cisim ne kadar uzaktaysa o kadar büyüktür.",
                "It was worked out by multiplying its apparent size on the sky by its distance: an object covering the same angle is bigger the farther away it is.")
    if konu == "hiz":
        return ("Tayftaki çizgilerin kaymasından (Doppler etkisi): bize yaklaşan cismin ışığı maviye, uzaklaşanınki kırmızıya kayar.",
                "From the shift of the lines in its spectrum (the Doppler effect): light from something coming towards us shifts to blue, and from something moving away to red.")
    if konu == "kirmizi_kayma":
        return ("Evren genişledikçe uzak galaksilerin ışığının dalga boyu uzar ve tayf çizgileri kırmızıya kayar; z bu kaymanın oranıdır.",
                "As the universe expands, the light of distant galaxies is stretched and their spectral lines shift towards red; z measures that shift.")
    if konu == "es" and f.get("ruwe"):
        return ("RUWE, Gaia'nın konum ölçümlerinin tek bir yıldız modeline ne kadar iyi uyduğunu gösterir. 1,4'ün üstü genellikle görünmeyen bir eşin yıldızı hafifçe salladığına işaret eder.",
                "RUWE shows how well Gaia's position measurements fit a single-star model. Values above 1.4 usually mean an unseen companion is gently tugging the star around.")
    if konu == "kimya":
        return ("[Fe/H] logaritmik bir ölçek: 0 Güneş kadar demir demek, -1 Güneş'in onda biri, +0,3 yaklaşık 2 katı. Ağır elementler önceki yıldız kuşaklarında üretildiği için yaşlı yıldızlar genellikle metal fakiridir.",
                "[Fe/H] is a logarithmic scale: 0 means as much iron as the Sun, -1 a tenth of it, +0.3 about 2 times. Heavy elements are made by earlier generations of stars, so old stars are usually metal-poor.")
    if konu == "dönme":
        return ("Dev bir yıldızın çekirdeği çöküp yalnızca ~20 km'ye sıkışınca, kollarını kapatan bir buz patencisi gibi dönüşü çok hızlanır.",
                "When a giant star's core collapses to only ~20 km across, its spin speeds up enormously, like an ice skater pulling in their arms.")
    if konu == "kara_delik" or (konu == "kutle" and tur in ("smbh",)):
        return ("Olay ufkunun yarıçapı kütleyle orantılıdır: her Güneş kütlesi için yaklaşık 3 km. Bu sınırın içinden ışık bile kaçamaz.",
                "The radius of the event horizon is proportional to the mass: about 3 km for every solar mass. Not even light can escape from inside it.")
    if konu == "gok_boyu":
        return ("Dolunay gökte yaklaşık 30′ (yarım derece) yer kaplar; ′ işareti yay dakikası, yani bir derecenin altmışta biri.",
                "The full Moon covers about 30′ (half a degree) of sky; the ′ sign means arcminutes, a sixtieth of a degree.")
    if konu == "isinim":
        return ("Işınım gücü, cismin her saniye saçtığı toplam ışık; Güneş'inkiyle karşılaştırılarak verilir. Görünen parlaklıktan farklıdır: çok ışık yayan bir yıldız uzaktaysa sönük görünebilir.",
                "Luminosity is the total light an object gives off every second, given relative to the Sun's. It is different from how bright it looks: a very luminous star can look faint if it is far away.")
    if konu == "phobetor" or tur == "phobetor":
        return ("Phobetor, LichSpec'in gökyüzü görüntülerini inceleyen yapay zekâ modeli; cisimleri ve özelliklerini görüntüden tahmin ediyor. Bu yüzden değerler ölçüm değil, tahmin.",
                "Phobetor is LichSpec's AI model that studies sky images; it estimates objects and their properties from the image. That is why these values are estimates, not measurements.")
    return None


def karsilastir(konu, tur, f, d):
    """"Bu çok mu?" cevabı: kartın değeri ve bilinen bir başvuru (SABIT'teki sayılar)."""
    v = deger(f, konu)
    if v is None:
        return None
    s = lambda x, n=3: say(x, d, n)  # noqa: E731
    if konu == "yaricap" and tur == "yildiz":
        b = ("Güneş'ten büyük", "bigger than the Sun") if v > 1.05 else ("Güneş'ten küçük", "smaller than the Sun") if v < 0.95 else ("Güneş'le aşağı yukarı aynı boyda", "about the same size as the Sun")
        n = f.get("derived", {}).get("dunya_sigar")
        ek = (f" İçine yaklaşık {say(n, 0, 2)} Dünya sığardı; Güneş'in içine yaklaşık 1,3 milyon Dünya sığıyor.",
              f" About {say(n, 1, 2)} Earths would fit inside it; the Sun could hold about 1.3 million.") if n else ("", "")
        return L(d, f"Güneş'in yarıçapının yaklaşık {s(v)} katı, yani {b[0]}.{ek[0]}",
                 f"About {s(v)} times the Sun's radius, so it is {b[1]}.{ek[1]}")
    if konu == "kutle" and tur == "yildiz":
        return L(d, f"Güneş'in yaklaşık {s(v)} katı ağır. Güneş de zaten Dünya'nın yaklaşık 333.000 katı.",
                 f"About {s(v)} times as heavy as the Sun. And the Sun itself is about 333,000 times the Earth.")
    if konu == "sicaklik" and tur == "yildiz":
        b = ("Güneş'ten daha sıcak", "hotter than the Sun") if v > 6000 else ("Güneş'ten daha soğuk", "cooler than the Sun") if v < 5500 else ("Güneş'e yakın", "close to the Sun")
        return L(d, f"Güneş'in yüzeyi yaklaşık 5.772 K; bu yıldız {sayi(v, 0, 'tr')} K, yani {b[0]}. Karşılaştırma için erimiş lav yaklaşık 1.400 K, bir mutfak fırını en fazla 500 K civarı.",
                 f"The Sun's surface is about 5,772 K; this star is {sayi(v, 0, 'en')} K, so it is {b[1]}. For comparison, molten lava is about 1,400 K and a kitchen oven at most around 500 K.")
    if konu == "uzaklik":
        a = L(d, f"Işık Ay'dan bize 1,3 saniyede, Güneş'ten 8 dakikada gelir; bu cismin ışığı ise yaklaşık {s(v)} yılda geliyor.",
              f"Light reaches us from the Moon in 1.3 seconds and from the Sun in 8 minutes; light from this object takes about {s(v)} years.")
        if v > 3e5:
            a += L(d, " Samanyolu diski ~100.000 ışık yılı genişliğinde, yani bu cisim galaksimizin çok dışında.",
                   " The Milky Way's disc is ~100,000 light years across, so this object is far outside our galaxy.")
        return a
    if konu == "parlaklik":
        b = ("çıplak gözle görülebilir", "visible to the naked eye") if v <= 6 else ("çıplak gözle görülemez", "too faint for the naked eye")
        return L(d, f"Dolunay -12,7, en parlak hâlinde Venüs -4,6 kadir; karanlık bir gökyüzünde çıplak gözle yaklaşık 6 kadire kadar görebiliriz. {sayi(v, 1, 'tr')} kadirle bu cisim {b[0]}.",
                 f"The full Moon is magnitude -12.7 and Venus at its brightest -4.6; under a dark sky the naked eye reaches about magnitude 6. At {sayi(v, 1, 'en')}, this object is {b[1]}.")
    if konu == "isinim" and tur == "yildiz":
        b = ("Güneş'ten daha çok", "more than the Sun") if v > 1.1 else ("Güneş'ten daha az", "less than the Sun") if v < 0.9 else ("Güneş kadar", "about as much as the Sun")
        return L(d, f"Güneş'in yaklaşık {s(v)} katı ışık yayıyor, yani {b[0]}.",
                 f"It gives off about {s(v)} times the Sun's light, so {b[1]}.")
    if konu == "yas" and tur == "yildiz":
        b = ("Güneş'ten daha yaşlı", "older than the Sun") if v > 4.8 else ("Güneş'ten daha genç", "younger than the Sun") if v < 4.4 else ("Güneş'le aşağı yukarı aynı yaşta", "about the same age as the Sun")
        return L(d, f"Güneş yaklaşık 4,6 milyar yaşında, evren 13,8 milyar. Bu yıldız yaklaşık {s(v)} milyar yaşında, yani {b[0]}.",
                 f"The Sun is about 4.6 billion years old and the universe 13.8 billion. This star is about {s(v)} billion years old, so {b[1]}.")
    if konu == "gercek_boyut":
        b = ("büyük", "bigger") if v > 1.1e5 else ("küçük", "smaller")
        return L(d, f"Samanyolu diski ~100.000 ışık yılı genişliğinde; bu cisim yaklaşık {s(v)} ışık yılı, yani Samanyolu'ndan {b[0]}.",
                 f"The Milky Way's disc is ~100,000 light years across; this object is about {s(v)} light years, so it is {b[1]} than the Milky Way.")
    if konu == "gok_boyu":
        b = ("dolunaydan büyük", "bigger than the full Moon") if v > 33 else ("dolunaydan küçük", "smaller than the full Moon") if v < 27 else ("dolunayla aşağı yukarı aynı", "about the same as the full Moon")
        return L(d, f"Dolunay gökte yaklaşık 30′ yer kaplar; bu cisim {sayi(v, 0 if v >= 10 else 1, 'tr')}′, yani {b[0]}.",
                 f"The full Moon covers about 30′ of sky; this object is {sayi(v, 0 if v >= 10 else 1, 'en')}′, so it is {b[1]}.")
    return None


# ------------------------------------------------------------------ cevap çeşitliliği
# Anlatım cümlesinin yanında aynı bilgiyi başka sözlerle veren cevap şablonları (değerler yine karttan).

def _con_tablosu():
    js = open(os.path.join(KOK, "..", "src", "draugr.js"), encoding="utf-8").read()
    out = []
    for ad in ("CON_TR", "CON_EN"):
        blok = re.search(ad + r" = \{(.*?)\};", js, re.S).group(1)
        out.append(dict(re.findall(r'(\w+): "([^"]+)"', blok)))
    return out


CON_TR, CON_EN = _con_tablosu()


def gorunurluk(m, d):
    if m <= 6:
        return L(d, "karanlık bir gökyüzünde çıplak gözle görülür", "you can see it with the naked eye under a dark sky")
    if m <= 9:
        return L(d, "dürbünle görülür", "binoculars will show it")
    if m <= 13:
        return L(d, "küçük bir teleskop gerekir", "you need a small telescope")
    return L(d, "ancak büyük bir teleskopla ya da uzun pozlamalı fotoğrafta görülür", "only a large telescope or a long-exposure photo will show it")


def ad_bul(f, tur):
    if tur == "phobetor":
        return None
    if f.get("name"):
        return f["name"]
    if f.get("desig"):
        return f["desig"]
    if f.get("hip"):
        return f"HIP {f['hip']}"
    if f.get("gaia"):
        return f"Gaia DR3 {f['gaia']}"
    return None


def alt_cevap(konu, tur, f, d, rng):
    """Konu için anlatım cümlesinden farklı sözlerle bir cevap ya da None."""
    dv = f.get("derived", {})
    v = deger(f, konu)
    t = lambda x, n=3: say(x, d, n)  # noqa: E731
    sec = rng.choice
    if konu == "kimlik":
        ad = ad_bul(f, tur)
        if not ad:
            return None
        return sec(L(d, [f"Bu {ad}.", f"Karşındaki {ad}.", f"Baktığın cisim {ad}.", f"Adı {ad}."],
                       [f"This is {ad}.", f"You're looking at {ad}.", f"It's {ad}.", f"Its name is {ad}."]))
    if konu == "takimyildiz" and f.get("con") in CON_TR:
        c = f["con"]
        return sec(L(d, [f"{CON_TR[c]} ({c}) takımyıldızında.", f"Gökyüzünde {CON_TR[c]} takımyıldızının sınırları içinde.",
                         f"{CON_TR[c]} takımyıldızına bakarsan orada."],
                       [f"In {CON_EN[c]} ({c}).", f"It's in the constellation {CON_EN[c]}.", f"Look towards {CON_EN[c]}: that's where it is."]))
    if v is None:
        return None
    if konu == "uzaklik":
        pc = dv.get("dist_pc")
        sec_tr = [f"Yaklaşık {t(v)} ışık yılı uzakta.", f"Kabaca {t(v)} ışık yılı.", f"{t(v)} ışık yılı kadar uzakta duruyor."]
        sec_en = [f"About {t(v)} light years away.", f"Roughly {t(v)} light years.", f"It sits some {t(v)} light years away."]
        if pc:
            sec_tr.append(f"Bize uzaklığı yaklaşık {t(v)} ışık yılı, yani {t(pc)} parsek.")
            sec_en.append(f"It is about {t(v)} light years from us, or {t(pc)} parsecs.")
        a = sec(L(d, sec_tr, sec_en))
        if dv.get("dist_err_pct"):
            a += L(d, f" Ölçümün belirsizliği yaklaşık %{sayi(dv['dist_err_pct'], 0, 'tr')}.", f" The measurement is uncertain by about {sayi(dv['dist_err_pct'], 0, 'en')}%.")
        return a
    if konu == "sicaklik" and tur == "yildiz":
        T_ = sayi(v, 0, dil(d))
        return sec(L(d, [f"Yüzeyi yaklaşık {T_} K.", f"{T_} kelvin civarında.", f"Yüzey sıcaklığı yaklaşık {T_} K; Celsius'a çevirince de neredeyse aynı sayı, fark yalnızca 273 derece."],
                       [f"Its surface is about {T_} K.", f"Around {T_} kelvin.", f"About {T_} K at the surface; in Celsius it's almost the same number, the difference is only 273 degrees."]))
    if konu == "parlaklik":
        m = sayi(v, 1, dil(d))
        return sec(L(d, [f"{m} kadir: {gorunurluk(v, 0)}.", f"Görünür parlaklığı {m} kadir; {gorunurluk(v, 0)}.", f"Parlaklığı {m} kadir."],
                       [f"Magnitude {m}: {gorunurluk(v, 1)}.", f"Its apparent magnitude is {m}; {gorunurluk(v, 1)}.", f"It shines at magnitude {m}."]))
    if konu == "gorunurluk":
        m = deger(f, "parlaklik")
        if m is None:
            return None
        return sec(L(d, [f"{sayi(m, 1, 'tr')} kadir parlaklığıyla {gorunurluk(m, 0)}.", f"Parlaklığı {sayi(m, 1, 'tr')} kadir, yani {gorunurluk(m, 0)}."],
                       [f"At magnitude {sayi(m, 1, 'en')}, {gorunurluk(m, 1)}.", f"It is magnitude {sayi(m, 1, 'en')}, so {gorunurluk(m, 1)}."]))
    if konu == "yaricap" and tur == "yildiz":
        return sec(L(d, [f"Yarıçapı Güneş'inkinin yaklaşık {t(v)} katı.", f"Güneş'i 1 kabul edersek yarıçapı {t(v)}.", f"Güneş'in yaklaşık {t(v)} katı büyüklükte."],
                       [f"Its radius is about {t(v)} times the Sun's.", f"Taking the Sun as 1, its radius is {t(v)}.", f"About {t(v)} times the size of the Sun."]))
    if konu == "kutle" and tur == "yildiz":
        return sec(L(d, [f"Kütlesi Güneş'in yaklaşık {t(v)} katı.", f"Yaklaşık {t(v)} Güneş kütlesi.", f"Güneş'i 1 kabul edersek kütlesi {t(v)}."],
                       [f"Its mass is about {t(v)} times the Sun's.", f"About {t(v)} solar masses.", f"Taking the Sun as 1, its mass is {t(v)}."]))
    if konu == "yas" and tur == "yildiz":
        return sec(L(d, [f"Yaklaşık {t(v)} milyar yaşında.", f"Gaia'nın modeline göre yaşı {t(v)} milyar yıl civarında."],
                       [f"About {t(v)} billion years old.", f"According to Gaia's model it is around {t(v)} billion years old."]))
    if konu == "isinim" and tur == "yildiz":
        return sec(L(d, [f"Güneş'in yaklaşık {t(v)} katı ışık yayıyor.", f"Işınım gücü Güneş'inkinin {t(v)} katı kadar."],
                       [f"It gives off about {t(v)} times as much light as the Sun.", f"Its luminosity is about {t(v)} times the Sun's."]))
    if konu == "gercek_boyut":
        return sec(L(d, [f"Yaklaşık {t(v)} ışık yılı genişliğinde.", f"Bir ucundan öbür ucuna kabaca {t(v)} ışık yılı."],
                       [f"About {t(v)} light years across.", f"Roughly {t(v)} light years from one side to the other."]))
    if konu == "gok_boyu":
        a = sayi(v, 0 if v >= 10 else 1, dil(d))
        return sec(L(d, [f"Gökte yaklaşık {a}′ yer kaplıyor.", f"Görünen boyu {a} yay dakikası."],
                       [f"It covers about {a}′ of sky.", f"Its apparent size is {a} arcminutes."]))
    return None


ON_EK = (["Karta göre: ", "Kısaca: ", "Şöyle söyleyeyim: ", "Kartta yazana göre: "],
         ["According to the card: ", "In short: ", "Here's what the card says: ", "From the card: "])


def cesitle(konu, tur, f, d, rng, a):
    """Anlatım cümlesi (a) ya da başka sözlerle aynı bilgi; bazen kısa bir girişle."""
    if rng.random() < 0.55:
        b = alt_cevap(konu, tur, f, d, rng)
        if b:
            a = b
    if rng.random() < 0.08 and not a.startswith(("Gaia", "Şu an", "You are")):
        a = rng.choice(ON_EK[d]) + a
    return a


# "Kartta yok" cevabı: konuda kalır, neden bilinmediğini sade dille söyler; başka bir konuya atlamaz (UFUK'un yorumu).
YOK = {
    "kutle": ("Kartta bu {o}in kütlesi yok, uydurmak istemem.", "The card gives no mass for this {o}, and I won't make one up."),
    "yas": ("Kartta bu {o}in yaşı yok; yaş doğrudan ölçülemez, bir modelle hesaplanır ve bu kartta o hesap yok.",
            "The card gives no age for this {o}; ages can't be measured directly, only modelled, and this card has no such model."),
    "uzaklik": ("Kartta bu {o} için güvenilir bir uzaklık yok; tahmin yürütmüyorum.", "The card has no reliable distance for this {o}, so I won't guess one."),
    "hiz": ("Kartta dikine hız ölçümü yok: Gaia bu kadar sönük yıldızların çoğunun tayfını alamıyor.",
            "The card has no radial velocity: Gaia can't take spectra of most stars this faint."),
    "kimya": ("Kartta kimyasal yapıya dair bir ölçüm yok: bunun için yıldızın tayfı gerekir ve bu kartta yok.",
              "The card has no measurement of its chemical make-up: that needs the star's spectrum, which this card doesn't have."),
    "sicaklik": ("Kartta ölçülmüş bir yüzey sıcaklığı yok: ne tayfı ne de güvenilir bir rengi var.",
                 "The card has no measured surface temperature: it has neither a spectrum nor a reliable colour."),
}
# Neden bilinmediği, cisim türüne göre (yine aynı konuda)
YOK_NEDEN = {
    ("uzaklik", "yildiz"): ("Paralaksı ölçülemeyecek kadar küçük ya da hatalı, kaba bir tahmin için gereken ışınım gücü de kartta yok.",
                           "Its parallax is too small or too uncertain to use, and the card lacks the luminosity needed for a rough estimate."),
    ("uzaklik", "phobetor"): ("Phobetor bu görüntü türünde uzaklık tahmin etmiyor; bunun için cismin renklerini ayrıntılı gösteren bir görüntü ya da tayfı gerekir.",
                             "Phobetor doesn't estimate distances from this kind of image; that needs an image with detailed colours, or a spectrum."),
    ("uzaklik", "gal"): ("Galaksi uzaklıkları çoğunlukla uzaklaşma hızından bulunur; bu galaksinin hızı da kartta yok.",
                        "Galaxy distances usually come from how fast they recede, and this galaxy's speed isn't on the card either."),
    ("uzaklik", "neb"): ("Bulutsuların kendi paralaksı yoktur; uzaklıkları ancak içindeki ya da yakınındaki yıldızlardan bulunur ve bu bulutsu için o ölçüm yok.",
                        "Nebulae have no parallax of their own; their distance can only come from stars in or near them, and that isn't available here."),
    ("kutle", "gal"): ("Bir galaksinin kütlesi yıldızlarının ve gazının hareketinden ölçülür; bu kartta o ölçüm yok.",
                      "A galaxy's mass is measured from how its stars and gas move, and this card has no such measurement."),
    ("kutle", "neb"): ("Bir bulutsunun kütlesi gazın ve tozun parlaklığından modelle hesaplanır; bu kartta o hesap yok.",
                      "A nebula's mass is modelled from the glow of its gas and dust, and this card has no such model."),
    ("kutle", "yildiz"): ("Kütle için ya bir evrim modeli ya da yüzey çekimiyle yarıçap gerekir; bu kartta ikisi de yok.",
                         "A mass needs either an evolution model or the surface gravity and radius, and this card has neither."),
}
YOK_NEDEN[("uzaklik", "snr")] = ("Süpernova kalıntılarının paralaksı ölçülemez; uzaklıkları genişleme hızından ya da önündeki gazdan bulunur ve bu kalıntı için o ölçüm yok.",
                                 "Supernova remnants have no measurable parallax; their distance comes from expansion speed or gas in front of them, and that isn't available here.")
YOK_NEDEN[("kutle", "snr")] = ("Bir kalıntının kütlesi saçılan gazın parlaklığından modelle hesaplanır; bu kartta o hesap yok.",
                              "A remnant's mass is modelled from the glow of its expanding gas, and this card has no such model.")
YOK_NEDEN[("uzaklik", "ocl")] = ("Kümenin uzaklığı üye yıldızlarının ortalama paralaksından bulunur; bu küme için o ortalama kartta yok.",
                                "A cluster's distance comes from the average parallax of its member stars, and that average isn't on this card.")
YOK_NEDEN[("kutle", "ocl")] = ("Kümenin kütlesi üye yıldızların sayılıp tartılmasıyla bulunur; bu kartta o sayım yok.",
                              "A cluster's mass comes from counting and weighing its member stars, and this card has no such count.")
for _t in ("drk", "rfn", "pn"):
    YOK_NEDEN[("uzaklik", _t)] = YOK_NEDEN[("uzaklik", "neb")]
    YOK_NEDEN[("kutle", _t)] = YOK_NEDEN[("kutle", "neb")]


def yok_cevap(konu, var, zc, d, nesne, tur="yildiz"):
    tr, en = YOK[konu]
    a = doldur(tr if d == 0 else en, d, nesne)
    n = YOK_NEDEN.get((konu, tur))
    return a + " " + n[d] if n else a


# ------------------------------------------------------------------ sohbet kurucu

KIYAS_SORU = re.compile(r"samanyolu|milky way|dolunay|full moon|güneş.?(t|d)en (büyük|parlak)|güneşten|bigger than the sun|more luminous than the sun|güneş.?e göre|compared with the sun", re.I)
# Gizli şaka (UFUK'un isteği): "Güneş'e girsek ne olur?" sorusuna önce şaka, sonra doğru bilgi. Sohbetlerin ~%0,4'ünde.
SAKA_SORU = (["Güneş'e girsek ne olur?", "Güneş'in içine girersek ne olur?", "Güneşe dalsak ne olur?", "Güneş'in içine girebilir miyiz?",
              "Güneş'e gitsek ne olur?"],
             ["What if we flew into the Sun?", "What would happen if we went into the Sun?", "Could we dive into the Sun?"])
_SAKA_BILGI = ("Şaka şaka: Güneş'in yüzeyi yaklaşık 5.772 K, çekirdeği 15 milyon derece. Hiçbir araç yaklaşamaz bile, çok önceden buharlaşırdık.",
               "Just kidding: the Sun's surface is about 5,772 K and its core 15 million degrees. No spacecraft could even get close; it would vaporise long before.")
SAKA_CEVAP = ([f"Hiç dert değil, yoğunluğu falan umursamam, dalarım içine! 😄 {_SAKA_BILGI[0]}",
               f"Kolay, burnumu tıkar batarım! 😄 {_SAKA_BILGI[0]}",
               f"Ben hazırım, yoğunluk dinlemem, dalıp giderim! 😄 {_SAKA_BILGI[0]}"],
              [f"No problem, I'd ignore the density and dive straight in! 😄 {_SAKA_BILGI[1]}",
               f"Easy, I'd hold my nose and sink right in! 😄 {_SAKA_BILGI[1]}"])

GENEL = {"ad", "yasam", "icine", "son", "yolculuk", "gezegen"}


def tur_sayisi(rng):
    """3-12 tur, ortalama ~7."""
    return min(12, max(3, int(round(rng.triangular(3, 12, 6.5)))))


def kart_hazirla(kart, gezegenler, rng, pg_oran):
    tur = kart_turu(kart)
    f = kart["facts"]
    if tur == "yildiz":
        if rng.random() < pg_oran:
            pg = pg_uret(f, rng)
            if pg:
                f["pg"] = pg
        Z.ek_alanlar(f, gezegenler)
    elif tur != "phobetor":
        dv = f.setdefault("derived", {})
        if dv.get("ly"):
            dv["yolculuk_yil"] = Z._anlamli(dv["ly"] * Z.ISIK_YILI_KM / (Z.VOYAGER_KM_S * Z.YIL_S))
    return tur


def sohbetler(kart, tur, rng, n_sohbet):
    girdi, f = SV.kart_girdisi(kart["facts"])
    nesne = NESNE.get(tur, ("cisim", "object"))
    var = bilgi_topla(kart, tur)
    if tur in ("gal",) and "kirmizi_kayma" in var and "isik_yolu" not in var:
        pass
    zc = zengin_cevaplar(kart, tur, f, var, nesne)
    if tur == "yildiz":
        anlatim = [kart["narration_tr"], kart["narration_en"]]
        if f.get("pg"):
            ek = pg_cumleler(f["pg"])
            anlatim = [anlatim[0] + "\n" + " ".join(c[1] for c in ek), anlatim[1] + "\n" + " ".join(c[2] for c in ek)]
        anlat_q = SV.ANLAT
    elif tur == "phobetor":
        anlatim = ["\n".join(c[1] for c in kart["cumleler"]), "\n".join(c[2] for c in kart["cumleler"])]
        anlat_q = SV.ANLAT_CISIM
    else:
        anlatim = [kart["narration_tr"], kart["narration_en"]]
        a = DS.ANLAT.get(tur, DS.GENEL_ANLAT)
        anlat_q = (a[0] + DS.GENEL_ANLAT[0][:2], a[1] + DS.GENEL_ANLAT[1][:2])
    # anlatımda da element listeleri kısa özet olarak (tümü "elementler" sorusuyla)
    anlatim = ["\n".join(element_ozeti(bagimsiz(x), d) for x in a.split("\n")) for d, a in enumerate(anlatim)]

    # Cevap verilebilir konular
    cevap = {}
    for k in var:
        if k in CEKIRDEK:
            cevap[k] = (T(var, k, 0), T(var, k, 1))
    for k, v in zc.items():
        if k not in cevap:
            cevap[k] = v
    if tur != "yildiz":
        cevap.pop("tur", None)
    if tur in ("psr", "mag", "ns", "bh", "smbh", "merger"):
        cevap.pop("nedir", None) if False else None
    # "Ne zaman oluştu?" yaş sorusunun biçimi; yaş yoksa "yas" cevapsız konular arasında.
    eksik = [k for k in YOK if k not in cevap and (tur == "yildiz" or k in ("kutle", "yas", "uzaklik"))]
    if tur == "phobetor":
        eksik = [k for k in ("kutle", "uzaklik") if k not in cevap]
    out = []
    for d in (0, 1):
        for _ in range(n_sohbet):
            out.append((dil(d), tek_sohbet(rng, d, tur, f, var, cevap, eksik, zc, anlatim, anlat_q, nesne)))
    sonuc, red = [], 0
    for dl, turlar in out:
        temiz = []
        for q, a, etiket in turlar:
            if check_numbers(a, f, SABIT):
                red += 1
                continue
            temiz.append((q, a, etiket))
        if len(temiz) < 2:
            continue
        sonuc.append({"id": kart["id"], "dil": dl, "tur": tur, "kart": girdi,
                      "mesajlar": [{"soru": q, "cevap": a, "konu": e} for q, a, e in temiz],
                      "metin": SV.sohbet_yaz(girdi, [(q, a) for q, a, _ in temiz])})
    return sonuc, red


def tek_sohbet(rng, d, tur, f, var, cevap, eksik, zc, anlatim, anlat_q, nesne):
    hedef = tur_sayisi(rng)
    turlar = []
    kullanildi = set()
    son_konu = None

    verilen = set()

    def ekle(q, a, e):
        turlar.append((q, a, e))
        verilen.add(a)

    # açılış
    r = rng.random()
    if r < 0.06:
        q = rng.choice(SV.SELAMLAR[d])
        ekle(gurultu(rng, q, d), konu_disi(q), "selam")
    r = rng.random()
    if r < 0.25:
        ekle(gurultu(rng, rng.choice(anlat_q[d]), d), anlatim[d], "anlat")
        kullanildi |= {"kimlik", "takimyildiz", "nedir", "sinif"}
    elif r < 0.6 and ("kimlik" in cevap or "sinif" in cevap):
        k = "kimlik" if "kimlik" in cevap else "sinif"
        a = cevap[k][d]
        if k == "kimlik" and "nedir" in cevap and rng.random() < 0.5:
            a = a + " " + cevap["nedir"][d]
            kullanildi.add("nedir")
        ekle(soru(rng, k, d, nesne, tur=tur), a, k)
        kullanildi.add(k)
        son_konu = k

    havuz = [k for k in cevap if k not in kullanildi and k not in ("kimlik",)]
    rng.shuffle(havuz)
    # Genel bilgi konuları (ad, yaşam, içine girmek, son, yolculuk, gezegen) sohbet başına en çok iki kez
    genel = [k for k in havuz if k in GENEL]
    ozel = [k for k in havuz if k not in GENEL]
    genel = genel[:rng.choice((0, 1, 1, 2))]
    havuz = ozel + genel
    rng.shuffle(havuz)
    yok_hakki = rng.random() < 0.10      # sohbetlerin ~%10'unda bir "kartta yok" sorusu: mesajların ~%1,5'i
    disi_hakki = rng.random() < 0.10
    saka_hakki = rng.random() < 0.004
    while len(turlar) < hedef:
        if son_konu:
            r = rng.random()
            ac = aciklama(son_konu, tur, f, var) if r < 0.18 else None
            if ac and ("neden", son_konu) not in kullanildi and ac[d] not in verilen:
                ekle(gurultu(rng, rng.choice((ANLAM if son_konu in ANLAM_KONU else NASIL)[d]), d), ac[d], "neden:" + son_konu)
                kullanildi.add(("neden", son_konu))
                continue
            ka = karsilastir(son_konu, tur, f, d) if 0.18 <= r < 0.30 else None
            if ka and ("karsi", son_konu) not in kullanildi and ka not in verilen:
                ekle(gurultu(rng, rng.choice(KARSI[d]), d), ka, "karsi:" + son_konu)
                kullanildi.add(("karsi", son_konu))
                continue
        if yok_hakki and eksik and rng.random() < 0.2:
            yok_hakki = False
            k = rng.choice(eksik)
            ekle(soru(rng, k, d, nesne, tur=tur), yok_cevap(k, var, zc, d, nesne, tur), "yok:" + k)
            son_konu = None
            continue
        if saka_hakki:
            saka_hakki = False
            ekle(gurultu(rng, rng.choice(SAKA_SORU[d]), d), rng.choice(SAKA_CEVAP[d]), "saka")
            continue
        if disi_hakki and rng.random() < 0.2:
            disi_hakki = False
            q = rng.choice(SV.KONU_DISI[d])
            ekle(gurultu(rng, q, d), konu_disi(q), "konu_disi")
            continue
        if not havuz:
            break
        k = havuz.pop()
        a = cevap[k][d]
        if not a or a in verilen or any(a in v or v in a for v in verilen if len(v) > 40):
            continue
        if son_konu and k in KISA and rng.random() < 0.35:
            q = takip_sorusu(rng, k, d)
            a = cesitle(k, tur, f, d, rng, a)
        elif havuz and k not in GENEL and rng.random() < 0.10 and havuz[-1] in KISA and cevap[havuz[-1]][d] \
                and "elementler" not in (k, havuz[-1]):     # tüm liste başka bir cevaba eklenip uzamasın
            k2 = havuz.pop()
            q = soru(rng, k, d, nesne, cerceve=False, tur=tur).rstrip("?.!") + L(d, "? Bir de ", "? And its ") + KISA[k2][d] + "?"
            a = a + " " + cevap[k2][d]
            kullanildi.add(k2)
        else:
            q = soru(rng, k, d, nesne, tur=tur)
            ka = karsilastir(k, tur, f, d) if KIYAS_SORU.search(q) else None
            if ka:                      # "Samanyolu'ndan büyük mü?" gibi sorulara doğrudan karşılaştırma
                a = ka
                kullanildi.add(("karsi", k))
            else:
                a = cesitle(k, tur, f, d, rng, a)
        ekle(q, a, k)
        kullanildi.add(k)
        son_konu = k
    if rng.random() < 0.15:
        ekle(gurultu(rng, rng.choice(TESEKKUR[d]), d), rng.choice(RICA[d]), "tesekkur")
    return turlar


def oku(yol):
    op = gzip.open if yol.endswith(".gz") else open
    with op(yol, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kartlar", required=True, help="yeniden anlatılmış yıldız kartları: train/val/test.jsonl(.gz)")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--derin", default=os.path.join(KOK, "veri", "derin", "kartlar.jsonl.gz"))
    ap.add_argument("--tohum", type=int, default=7)
    ap.add_argument("--pg_oran", type=float, default=0.6)
    ap.add_argument("--cisim_oran", type=float, default=0.3)
    ap.add_argument("--ornek", type=int, default=0, help="yalnızca bu kadar rastgele sohbet yaz (gözden geçirme için)")
    a = ap.parse_args()
    os.makedirs(a.cikti, exist_ok=True)
    rng = random.Random(a.tohum)
    gezegenler = Z.gezegen_dizini()
    for bolum in ("train", "val", "test"):
        yol = next((os.path.join(a.kartlar, bolum + u) for u in (".jsonl.gz", ".jsonl")
                    if os.path.exists(os.path.join(a.kartlar, bolum + u))), None)
        if not yol:
            continue

        def kartlar():
            n = 0
            for kart in oku(yol):
                yield kart
                n += 1
                if rng.random() < a.cisim_oran:
                    f = phobetor_uret(rng)
                    yield {"id": f"phobetor:{bolum}:{n}", "facts": f, "cumleler": phobetor_cumleler(f)}
            if a.derin and os.path.exists(a.derin):
                for kart in DS.oku(a.derin):
                    if DS.bolum(kart["id"]) == bolum:
                        yield kart
        n = red = 0
        with open(os.path.join(a.cikti, bolum + ".jsonl"), "w", encoding="utf-8") as fo:
            for kart in kartlar():
                tur = kart_hazirla(kart, gezegenler, rng, a.pg_oran)
                n_s = 1 if tur in ("yildiz", "phobetor") else 2
                ss, r = sohbetler(kart, tur, rng, n_s)
                red += r
                for s in ss:
                    fo.write(json.dumps(s, ensure_ascii=False) + "\n")
                    n += 1
        print(f"{bolum}: {n} sohbet, verify.py'den geçemeyen {red} tur atıldı", flush=True)


if __name__ == "__main__":
    main()
