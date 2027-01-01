"""Derin gök ve kompakt cisim kartları için konu kuralları, sorular ve "yok" cevapları.

Kartları `data/narrate_deep.js` yazar (LichSpec'in sitesindeki katalog ve anlatımın kendisi):
galaksiler, açık ve küresel kümeler, bulutsular (salma, yansıma, karanlık, gezegenimsi), süpernova
kalıntıları, pulsarlar, magnetarlar ve kara delikler. sohbet_verisi.py bu modülü kullanarak onlardan da
sohbet üretir; cevaplar yine yalnızca kartın anlatım cümleleridir ve verify.py'den geçer.
"""
import gzip
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
from verify import check_numbers  # noqa: E402

# Şablonun kendi yazdığı genel bilgi sayıları (kartın değil, anlatımın sabitleri): denetimde bilinen sayılır.
SABIT = ("Samanyolu diski ~100.000 ışık yılı; nötron yıldızı ~20 km; küresel kümeler 10 milyar yıl; "
         "≲ 0,08 Güneş kütlesi; 1 GHz")

# Cümle → konu (Türkçe cümleye bakılır; İngilizcesi aynı sıradadır)
KURALLAR = [
    ("kimlik", r"^Şu an baktığın cisim"),
    ("nedir", r"takımyıldızında bir |^Bir (pulsar|magnetar|milisaniye)|nötron yıldızı:|^(Kabuk|Dolu|Bileşik) tür"),
    ("takimyildiz", r"takımyıldızında|takımyıldızı yönünde"),
    ("parlaklik", r"^Toplam parlaklığı"),
    ("gok_boyu", r"^Gökyüzünde .* boyunda"),
    ("uzaklik", r"[Uu]zaklığı \S"),
    ("isik_yolu", r"yola çıktı|ışığı bize yaklaşık"),
    ("gercek_boyut", r"çapa karşılık geliyor"),
    ("hiz", r"yaklaşıyor|bizden uzaklaşıyor"),
    ("kutle", r"(^|; |Toplam )[Kk]ütlesi"),
    ("kara_delik", r"olay ufku|^Merkezinde .*kara delik"),
    ("yas", r"yaşında|karakteristik yaşı"),
    ("uyeler", r"üye yıldızı"),
    ("kimya", r"metal bolluğu"),
    ("merkez_yildiz", r"^Ortadaki sıcak yıldız"),
    ("radyo", r"radyo akısı"),
    ("aydinlatan", r"aydınlatıyor"),
    ("dönme", r"dönüyor|dönen bir"),
    ("manyetik", r"manyetik alanı"),
    ("enerji", r"dönme enerjisi"),
    ("yoldas", r"dolanıyor"),
    ("iliskili", r"^İlişkili olduğu yer"),
    ("kirmizi_kayma", r"Kırmızıya kayması z|kırmızıya kayma z"),
    ("kesif", r"^Keşif yayını"),
    ("konum", r"uydu galaksilerinden"),
]

SORULAR = {
    "kimlik": (["Bu ne?", "Bu cismin adı ne?", "Hangi cisim bu?", "Adı ne?"],
               ["What is this?", "What is this object called?", "Which object is this?", "What's its name?"]),
    "nedir": (["Bu nasıl bir cisim?", "Bu ne tür bir şey?", "Galaksi mi, bulutsu mu?", "Türü ne?"],
              ["What kind of object is this?", "What type is it?", "Is it a galaxy or a nebula?", "What is it exactly?"]),
    "takimyildiz": (["Hangi takımyıldızda?", "Gökyüzünde nerede?"], ["Which constellation is it in?", "Where is it in the sky?"]),
    "parlaklik": (["Ne kadar parlak?", "Çıplak gözle görebilir miyim?", "Teleskopla görebilir miyim?", "Kaç kadir?"],
                  ["How bright is it?", "Can I see it with the naked eye?", "Can I see it with a telescope?", "What is its magnitude?"]),
    "gok_boyu": (["Gökyüzünde ne kadar büyük görünüyor?", "Dolunaydan büyük mü?"],
                 ["How big does it look in the sky?", "Is it bigger than the full Moon?"]),
    "uzaklik": (["Ne kadar uzak?", "Bize uzaklığı ne kadar?", "Kaç ışık yılı uzakta?"],
                ["How far away is it?", "What is its distance?", "How many light years away is it?"]),
    "isik_yolu": (["Gördüğüm ışık ne kadar eski?", "Işığı ne zaman yola çıktı?"],
                  ["How old is the light I am seeing?", "When did its light set out?"]),
    "gercek_boyut": (["Gerçekte ne kadar büyük?", "Kaç ışık yılı genişliğinde?", "Samanyolu'ndan büyük mü?"],
                     ["How big is it really?", "How many light years across is it?", "Is it bigger than the Milky Way?"]),
    "hiz": (["Bize yaklaşıyor mu, uzaklaşıyor mu?", "Ne kadar hızlı uzaklaşıyor?"],
            ["Is it moving towards us or away?", "How fast is it moving away?"]),
    "kutle": (["Kütlesi ne kadar?", "Ne kadar ağır?", "Kaç Güneş kütlesi?"], ["What is its mass?", "How massive is it?", "How many solar masses?"]),
    "kara_delik": (["Kara deliği var mı?", "Olay ufku ne kadar büyük?"], ["Does it have a black hole?", "How big is the event horizon?"]),
    "yas": (["Kaç yaşında?", "Ne kadar yaşlı?"], ["How old is it?", "What is its age?"]),
    "uyeler": (["Kaç yıldızı var?", "Kümede kaç yıldız var?"], ["How many stars does it have?", "How many stars are in the cluster?"]),
    "kimya": (["Metal bolluğu ne?", "Neyden oluşuyor?"], ["What is its metallicity?", "What is it made of?"]),
    "merkez_yildiz": (["Ortasında ne var?", "Bulutsuyu ne parlatıyor?"], ["What is in the middle?", "What makes the nebula glow?"]),
    "radyo": (["Radyoda ne kadar parlak?", "Radyo akısı ne?"], ["How bright is it in radio?", "What is its radio flux?"]),
    "aydinlatan": (["Bulutsuyu ne aydınlatıyor?", "Işığı nereden geliyor?"], ["What lights up the nebula?", "Where does its light come from?"]),
    "dönme": (["Ne kadar hızlı dönüyor?", "Saniyede kaç kez dönüyor?", "Dönme periyodu ne?"],
              ["How fast does it spin?", "How many times a second does it turn?", "What is its spin period?"]),
    "manyetik": (["Manyetik alanı ne kadar güçlü?"], ["How strong is its magnetic field?"]),
    "enerji": (["Ne kadar enerji kaybediyor?", "Güneş'ten çok mu enerji saçıyor?"],
               ["How much energy does it lose?", "Does it give off more energy than the Sun?"]),
    "yoldas": (["Bir yoldaşı var mı?", "Çift sistem mi?", "Yörünge periyodu ne?"],
               ["Does it have a companion?", "Is it in a binary?", "What is its orbital period?"]),
    "iliskili": (["Nerede bulunuyor?", "Bir küme ya da kalıntıyla ilişkili mi?"],
                 ["Where is it located?", "Is it associated with a cluster or a remnant?"]),
    "kirmizi_kayma": (["Kırmızıya kayması ne?", "Işığı ne kadar yolda kaldı?"], ["What is its redshift?", "How long has its light been travelling?"]),
    "kesif": (["Ne zaman keşfedildi?", "Keşif yayını hangi yıl?"], ["When was it discovered?", "What year is the discovery paper?"]),
    "konum": (["Samanyolu'nun içinde mi?", "Hangi galaksinin içinde?"], ["Is it inside the Milky Way?", "Which galaxy is it in?"]),
}

YOK = {
    "uzaklik": ("Kartta bu cisim için bir uzaklık ölçümü yok; tahmin yürütmüyorum.",
                "The card has no distance for this object, so I won't guess one."),
    "kutle": ("Kartta bu cismin kütlesi yok; uydurmak istemem.", "The card gives no mass for this object, and I won't make one up."),
    "yas": ("Kartta bu cismin yaşı yok.", "The card gives no age for this object."),
}

ANLAT = {
    "gal": (["Bu galaksiyi anlat.", "Bu galaksi hakkında ne biliniyor?"], ["Tell me about this galaxy.", "What is known about this galaxy?"]),
    "ocl": (["Bu kümeyi anlat.", "Bu yıldız kümesini anlat."], ["Tell me about this cluster.", "Describe this star cluster."]),
    "gcl": (["Bu küresel kümeyi anlat.", "Bu kümeyi anlat."], ["Tell me about this globular cluster.", "Describe this cluster."]),
    "neb": (["Bu bulutsuyu anlat."], ["Tell me about this nebula."]),
    "rfn": (["Bu bulutsuyu anlat."], ["Tell me about this nebula."]),
    "drk": (["Bu karanlık bulutsuyu anlat."], ["Tell me about this dark nebula."]),
    "pn": (["Bu gezegenimsi bulutsuyu anlat.", "Bu bulutsuyu anlat."], ["Tell me about this planetary nebula.", "Describe this nebula."]),
    "snr": (["Bu süpernova kalıntısını anlat."], ["Tell me about this supernova remnant."]),
    "psr": (["Bu pulsarı anlat.", "Bu nötron yıldızını anlat."], ["Tell me about this pulsar.", "Describe this neutron star."]),
    "mag": (["Bu magnetarı anlat."], ["Tell me about this magnetar."]),
    "ns": (["Bu nötron yıldızını anlat."], ["Tell me about this neutron star."]),
    "bh": (["Bu kara deliği anlat."], ["Tell me about this black hole."]),
    "smbh": (["Bu kara deliği anlat.", "Bu süper kütleli kara deliği anlat."], ["Tell me about this black hole.", "Describe this supermassive black hole."]),
    "merger": (["Bunu anlat."], ["Tell me about this."]),
}
GENEL_ANLAT = (["Bu cismi anlat.", "Kartı özetle.", "Bu nedir, anlat.", "Anlat."],
               ["Describe this object.", "Summarise the card.", "What is this? Tell me.", "Tell me more."])

KART_SOYLEMIYOR = (["Orada yaşam var mı?", "Oraya gitmek ne kadar sürer?", "İçine girersek ne olur?", "Adını kim koymuş?",
                    "Sonunda ne olacak?", "Bunu kim keşfetti?", "İçinde kaç gezegen var?"],
                   ["Is there life there?", "How long would it take to get there?", "What would happen if we went inside?",
                    "Who named it?", "What will happen to it in the end?", "How many planets are in it?"])


def grup(stratum):
    return stratum.split("_", 1)[1]


def bolum(kimlik):
    """Kimliğe göre sabit train / val / test (%90 / %5 / %5)."""
    h = int(hashlib.md5(kimlik.encode()).hexdigest()[:8], 16) % 100
    return "val" if h < 5 else "test" if h < 10 else "train"


def oku(yol):
    """Kartları okur; verify.py'den geçmeyen satır (TR ya da EN) iki dilde birlikte atılır."""
    op = gzip.open if yol.endswith(".gz") else open
    atilan = 0
    with op(yol, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            k = json.loads(line)
            tr, en = k["narration_tr"].split("\n"), k["narration_en"].split("\n")
            if len(tr) != len(en):
                continue
            tut = [(a, b) for a, b in zip(tr, en)
                   if not check_numbers(a, k["facts"], SABIT) and not check_numbers(b, k["facts"], SABIT)]
            atilan += len(tr) - len(tut)
            if len(tut) < 2:
                continue
            k["narration_tr"], k["narration_en"] = "\n".join(a for a, _ in tut), "\n".join(b for _, b in tut)
            yield k
    if atilan:
        print(f"  derin gök kartları: verify.py'den geçmeyen {atilan} satır atıldı", flush=True)


def konular(tr_cumle):
    # Kurala uymayan cümleler cismin türünü anlatan genel cümleler ya da kataloğun notudur: "Bu ne?" sorusunun cevabı.
    return {k for k, p in KURALLAR if re.search(p, tr_cumle)} or {"nedir"}
