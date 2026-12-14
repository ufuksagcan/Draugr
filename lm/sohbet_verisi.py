"""Yıldız kartlarından sohbet (soru-cevap) verisi üretir.

Her kart için Türkçe ve İngilizce sohbetler yazılır. Cevaplar kartın şablon anlatımındaki cümlelerden
alınır (src/draugr.js'in yazdığı, doğrulanmış cümleler), hiçbir sayı uydurulmaz. Kartta olmayan bir şey
sorulursa cevap "kartta yok" der: model boşluğu tahminle doldurmamayı da öğrenir.
Her cevap data/verify.py'den, modelin göreceği girdiye (kart) karşı geçirilir; geçmeyen sohbet atılır.

    python lm/sohbet_verisi.py --kartlar lm/veri/kartlar --cikti out/sohbet
"""
import argparse
import gzip
import json
import math
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
from verify import check_numbers  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from denetim import konu_disi  # noqa: E402
from tahmin_kartlari import pg_uret, pg_cumleler, phobetor_uret, phobetor_cumleler  # noqa: E402
import derin_sohbet as DS  # noqa: E402

# Modelin gördüğü özel işaretler (tokenizer'da tek parça)
KART, SORU, CEVAP, SON = "<|kart|>", "<|soru|>", "<|cevap|>", "<|son|>"


def yuvarla(x):
    """Kart sayısını 4 anlamlı basamağa indirir (girdi kısa kalsın)."""
    if isinstance(x, int) and not isinstance(x, bool) and abs(x) >= 10 ** 16:
        x = float(x)               # 3349999999999999968097251360768 gibi bozuk yazımlar yerine 3.35e+30
    if isinstance(x, bool) or not isinstance(x, float):
        return x
    if x == 0 or not math.isfinite(x):
        return x
    r = round(x, 3 - int(math.floor(math.log10(abs(x)))))
    return int(r) if r == int(r) and 1000 <= abs(r) < 10 ** 16 else r


def kart_girdisi(facts):
    """facts → modelin girdisi (kısa JSON) ve doğrulamada kullanılan sözlük."""
    def gez(v):
        if isinstance(v, dict):
            return {k: gez(x) for k, x in v.items() if k != "origin"}
        return yuvarla(v)
    f = gez(facts)
    return json.dumps(f, ensure_ascii=False, separators=(",", ":")), f


# Cümle → konu. Türkçe cümleye bakılır; İngilizce karşılığı aynı sıradadır.
KURALLAR = [
    ("kimlik", r"^Şu an baktığın"),
    ("takimyildiz", r"takımyıldızında yer alıyor"),
    ("parlaklik", r"parlaklığı .*kadir"),
    ("uzaklik", r"ışık yılı .*uzakta|Paralaks ölçümünün hata payı"),
    ("isik_yolu", r"yola çıktı"),
    ("tur", r"^Tayf türü"),
    ("sicaklik", r"^Yüzey sıcaklığı"),
    ("yaricap", r"yarıçapı"),
    ("evrim", r"evrim modeli"),
    ("mutlak", r"mutlak kadiri"),
    ("kimya", r"^Kimyasal yapı|element oranları"),
    ("hiz", r"^Bize (yaklaşıyor|uzaklaşıyor)"),
    ("es", r"RUWE|eşi olabilir"),
    ("degisken", r"parlaklığında değişim"),
]
TR_BOL = re.compile(r"(?<=[.)])\s+(?=[A-ZÇĞİÖŞÜ\[])")
EN_BOL = re.compile(r"(?<=[.)])\s+(?=[A-Z\[])")


def cumleler(kart, kurallar=None):
    """[(konular, tr_cümle, en_cümle)]; TR/EN cümle sayısı tutmazsa satır bütün alınır."""
    out = []
    for a, b in zip(kart["narration_tr"].split("\n"), kart["narration_en"].split("\n")):
        sa, sb = TR_BOL.split(a), EN_BOL.split(b)
        if len(sa) != len(sb):
            sa, sb = [a], [b]
        for x, y in zip(sa, sb):
            if kurallar:                       # derin gök / kompakt cisim kartı
                out.append((kurallar(x), x, y))
                continue
            konular = {k for k, p in KURALLAR if re.search(p, x)}
            if "evrim" in konular:
                konular.discard("evrim")
                if "ışınım gücü" in x:
                    konular.add("isinim")
                if "kütle" in x:
                    konular.add("kutle")
                if "yaş" in x:
                    konular.add("yas")
            if "mutlak" in konular:
                konular |= {"isinim"}
            if "parlaklik" in konular and "görül" in x:
                konular.add("gorunurluk")
            out.append((konular or {"diger"}, x, y))
    return out


SORULAR = {
    "kimlik": (["Bu hangi yıldız?", "Yıldızın adı ne?", "Bu yıldız hangisi?"],
               ["Which star is this?", "What is this star called?", "What star am I looking at?"]),
    "takimyildiz": (["Hangi takımyıldızda?", "Bu yıldız hangi takımyıldızda yer alıyor?"],
                    ["Which constellation is it in?", "In what constellation is this star?"]),
    "parlaklik": (["Ne kadar parlak görünüyor?", "Parlaklığı ne kadar?", "Kaç kadir?"],
                  ["How bright does it look?", "What is its magnitude?", "How bright is it?"]),
    "gorunurluk": (["Çıplak gözle görebilir miyim?", "Gökyüzünde görmek için ne lazım?"],
                   ["Can I see it with the naked eye?", "What do I need to see it?"]),
    "uzaklik": (["Bu yıldız ne kadar uzak?", "Bize uzaklığı ne kadar?", "Kaç ışık yılı uzakta?"],
                ["How far away is this star?", "What is its distance?", "How many light years away is it?"]),
    "isik_yolu": (["Işığı bize ne zaman yola çıktı?", "Gördüğüm ışık ne kadar eski?"],
                  ["When did its light leave the star?", "How old is the light I am seeing?"]),
    "tur": (["Tayf türü ne?", "Bu nasıl bir yıldız?", "Hangi tür yıldız?"],
            ["What is its spectral type?", "What kind of star is it?", "What type of star is this?"]),
    "sicaklik": (["Yüzey sıcaklığı kaç derece?", "Ne kadar sıcak?", "Sıcaklığı ne?"],
                 ["What is its surface temperature?", "How hot is it?", "What temperature is it?"]),
    "yaricap": (["Ne kadar büyük?", "Yarıçapı ne kadar?", "Güneş'ten büyük mü?"],
                ["How big is it?", "What is its radius?", "Is it bigger than the Sun?"]),
    "kutle": (["Kütlesi ne kadar?", "Güneş'e göre ne kadar ağır?"],
              ["What is its mass?", "How massive is it compared with the Sun?"]),
    "yas": (["Kaç yaşında?", "Bu yıldız ne kadar yaşlı?"],
            ["How old is it?", "What is the age of this star?"]),
    "isinim": (["Ne kadar ışık yayıyor?", "Işınım gücü ne kadar?", "Güneş'ten parlak mı?"],
               ["How much light does it give off?", "What is its luminosity?", "Is it more luminous than the Sun?"]),
    "kimya": (["Neyden oluşuyor?", "Kimyasal yapısı nasıl?", "Metal bolluğu ne kadar?"],
              ["What is it made of?", "What is its chemical make-up?", "How metal-rich is it?"]),
    "hiz": (["Bize yaklaşıyor mu, uzaklaşıyor mu?", "Dikine hızı ne?"],
            ["Is it moving towards us or away?", "What is its radial velocity?"]),
    "es": (["Bir eşi var mı?", "Çift yıldız mı?"],
           ["Does it have a companion?", "Is it a binary star?"]),
    "degisken": (["Parlaklığı değişiyor mu?", "Değişen bir yıldız mı?"],
                 ["Does its brightness change?", "Is it a variable star?"]),
}

# Aynı sorunun kısa ve günlük biçimleri (model yalnızca kalıp ezberlemesin)
EK_SORULAR = {
    "kimlik": (["Bu ne?", "Adı ne?", "Hangi yıldız bu?"], ["What is this?", "What's its name?", "Which star is it?"]),
    "uzaklik": (["Ne kadar uzak?", "Uzaklığı?", "Kaç parsek?", "Bize ne kadar uzakta?", "Buraya uzaklığı ne kadar?"],
                ["How far?", "How far is it?", "Distance?", "How many parsecs away?", "How far from us?"]),
    "sicaklik": (["Sıcaklığı kaç?", "Kaç Kelvin?", "Ne kadar sıcak bu yıldız?"],
                 ["How hot?", "Temperature?", "How many kelvin?"]),
    "parlaklik": (["Parlak mı?", "Ne kadar parlak?"], ["Is it bright?", "Brightness?"]),
    "gorunurluk": (["Teleskopla görebilir miyim?", "Gözle görünür mü?", "Buradan görünür mü?"],
                   ["Can I see it with a telescope?", "Is it visible to the eye?", "Can I see it from here?"]),
    "tur": (["Ne renk?", "Neden bu renkte?", "Neden kırmızı?", "Rengi ne?"],
            ["What colour is it?", "Why is it this colour?", "What color is it?"]),
    "yaricap": (["Boyutu ne?", "Güneş'ten kaç kat büyük?"], ["Size?", "How many times bigger than the Sun?"]),
    "kimya": (["Metalliği ne?", "İçinde ne var?"], ["Metallicity?", "What's in it?"]),
}
YENI_SORULAR = {
    "cekim": (["Yüzey çekimi ne?", "log g kaç?"], ["What is its surface gravity?", "What is log g?"]),
    "poltergeist": (["Poltergeist ne diyor?", "Tayfından ne çıkıyor?", "Poltergeist tahmini ne?"],
                    ["What does Poltergeist say?", "What does its spectrum tell us?", "What is Poltergeist's estimate?"]),
    "sinif": (["Bu ne?", "Bu cisim ne?", "Phobetor ne buldu?", "Bu bir galaksi mi?"],
              ["What is this object?", "What did Phobetor find?", "Is it a galaxy?"]),
    "yildiz_olusumu": (["Yıldız oluşturuyor mu?", "Ne kadar yıldız üretiyor?"],
                       ["Is it forming stars?", "How fast does it form stars?"]),
    "bicim": (["Nasıl bir şekli var?", "Sarmal mı?", "Biçimi ne?"], ["What shape is it?", "Is it a spiral?", "What does it look like?"]),
    "phobetor": (["Bu değerler ölçüm mü?", "Bunlar kesin mi?"], ["Are these values measured?", "How sure are these numbers?"]),
}
ANLAT = (["Bu yıldızı anlat.", "Bana bu yıldızdan bahset.", "Bu yıldız hakkında ne biliniyor?", "Kartı özetle.", "Anlat."],
         ["Tell me about this star.", "Describe this star.", "What is known about this star?", "Summarise the card.", "Tell me more."])
ANLAT_CISIM = (["Bu cismi anlat.", "Kartı özetle.", "Bu nedir, anlat.", "Phobetor ne buldu, anlat."],
               ["Describe this object.", "Summarise the card.", "What is this? Tell me.", "Tell me what Phobetor found."])
YOK = {
    "takimyildiz": ("Kartta bu yıldızın takımyıldızı yazmıyor.", "The card does not give this star's constellation."),
    "uzaklik": ("Kartta bu yıldız için güvenilir bir uzaklık ölçümü yok; tahmin yürütmüyorum.",
                "The card has no reliable distance for this star, so I won't guess one."),
    "sicaklik": ("Kartta ölçülmüş bir yüzey sıcaklığı yok.", "The card has no measured surface temperature."),
    "yaricap": ("Kartta bu yıldızın yarıçapı için bir ölçüm yok.", "The card has no radius for this star."),
    "kutle": ("Kartta kütle değeri yok; uydurmak istemem.", "The card gives no mass, and I won't make one up."),
    "yas": ("Kartta bu yıldızın yaşı yok. Yaş doğrudan ölçülemez, ancak bir evrim modeliyle hesaplanır; bu kartta o hesap yok.",
            "The card gives no age. Ages can't be measured directly, only calculated with an evolution model, and this card has none."),
    "kimya": ("Kartta kimyasal yapıya dair bir ölçüm yok.", "The card has no measurement of its chemical make-up."),
    "hiz": ("Kartta dikine hız ölçümü yok.", "The card has no radial velocity measurement."),
    "es": ("Kartta görünmeyen bir eşe işaret eden bir bulgu yok.", "Nothing on the card points to an unseen companion."),
    "degisken": ("Kartta değişen yıldız işareti yok.", "The card does not flag it as a variable star."),
    "poltergeist": ("Bu yıldız için kartta Poltergeist tahmini yok.", "The card has no Poltergeist estimate for this star."),
}

# Phobetor cisim kartları için sorular ve "yok" cevapları (yıldız sorularındaki "bu yıldız" ifadesi olmadan)
CISIM_SORULAR = {
    "sinif": YENI_SORULAR["sinif"],
    "parlaklik": (["Ne kadar parlak?", "Parlaklığı ne kadar?", "Kaç kadir?"], ["How bright is it?", "What is its magnitude?"]),
    "uzaklik": (["Ne kadar uzak?", "Kırmızıya kayması ne?", "Bize uzaklığı ne kadar?"],
                ["How far away is it?", "What is its redshift?", "How far is it?"]),
    "isik_yolu": (["Işığı ne zaman yola çıktı?", "Gördüğüm ışık ne kadar eski?"],
                  ["When did its light set out?", "How old is the light I am seeing?"]),
    "kutle": (["Kütlesi ne kadar?", "Ne kadar ağır?"], ["What is its mass?", "How massive is it?"]),
    "yaricap": (["Ne kadar büyük?", "Boyutu ne?"], ["How big is it?", "What size is it?"]),
    "yildiz_olusumu": YENI_SORULAR["yildiz_olusumu"],
    "bicim": YENI_SORULAR["bicim"],
    "phobetor": YENI_SORULAR["phobetor"],
}
CISIM_YOK = {
    "uzaklik": ("Kartta bu cisim için uzaklık tahmini yok.", "The card has no distance estimate for this object."),
    "kutle": ("Kartta kütle tahmini yok.", "The card gives no mass estimate."),
}

# Selam, konu dışı ve "yıldızla ilgili ama kart söylemiyor" soruları
SELAMLAR = (["Merhaba", "Selam", "Merhaba!", "Nasılsın?", "Sen kimsin?", "Günaydın", "İyi akşamlar"],
            ["Hello", "Hi", "Hey!", "How are you?", "Who are you?", "Good evening"])
KONU_DISI = (["Türkiye'nin başkenti neresi?", "2+2 kaç?", "Bana bir şiir yaz.", "Hava nasıl?", "Bugün maç var mı?",
              "Bir fıkra anlat.", "Python nasıl öğrenilir?", "En iyi telefon hangisi?", "Yemek tarifi ver."],
             ["What is the capital of France?", "What is 2+2?", "Write me a poem.", "What's the weather like?",
              "Tell me a joke.", "How do I learn Python?", "Recommend a phone.", "Give me a recipe."])
KART_SOYLEMIYOR = (["Bu yıldız patlayacak mı?", "Gezegeni var mı?", "Ona gitmek ne kadar sürer?", "Orada yaşam var mı?",
                    "Adını kim koymuş?", "Ne zaman oluştu?", "İçinde kara delik var mı?", "Sonunda ne olacak?"],
                   ["Is it going to explode?", "Does it have planets?", "How long would it take to get there?",
                    "Is there life there?", "Who named it?", "When did it form?", "Will it become a black hole?"])
SOYLEMIYOR_CEVAP = ("Bu güzel bir soru ama kart bunu söylemiyor. Ben yalnızca karttaki ölçümleri ve model tahminlerini anlatabiliyorum.",
                    "That's a good question, but the card doesn't say. I can only talk about the measurements and model estimates on the card.")


def soru_sec(rng, k, d, cisim=False):
    if cisim == "derin":
        havuz = list(DS.SORULAR[k][d])
    elif cisim:
        havuz = list(CISIM_SORULAR[k][d])
    else:
        havuz = list(SORULAR.get(k, YENI_SORULAR.get(k, ([], [])))[d]) + list(EK_SORULAR.get(k, ([], []))[d])
    q = rng.choice(havuz)
    r = rng.random()
    if r < 0.08:
        q = (q.replace("İ", "i").replace("I", "ı") if d == 0 else q).lower()
    elif r < 0.14:
        q = q.rstrip("?.!")
    return q


def ek_tur(rng, d, soylemiyor=None):
    """Sohbete serpiştirilen selam / konu dışı / kartın söylemediği soru turu (ya da None)."""
    r = rng.random()
    if r < 0.12:
        q = rng.choice(SELAMLAR[d])
        return q, konu_disi(q)
    if r < 0.20:
        q = rng.choice(KONU_DISI[d])
        return q, konu_disi(q)
    if r < 0.30:
        return rng.choice((soylemiyor or KART_SOYLEMIYOR)[d]), SOYLEMIYOR_CEVAP[d]
    return None


def sohbet_yaz(girdi, turlar):
    s = f"{KART}{girdi}\n"
    for q, a in turlar:
        s += f"{SORU}{q}\n{CEVAP}{a}{SON}\n"
    return s


def kart_sohbetleri(kart, rng, n_soru=2):
    """kart: {"id", "facts", "narration_tr", "narration_en"} (yıldız) ya da {"id", "facts", "cumleler"} (Phobetor)."""
    girdi, f = kart_girdisi(kart["facts"])
    cisim = "cumleler" in kart
    derin = kart.get("stratum", "").startswith(("dso_", "cmp_"))
    sabit, soylemiyor = (DS.SABIT, DS.KART_SOYLEMIYOR) if derin else ("", None)
    if derin:
        cs = cumleler(kart, DS.konular)
        anlatim = [kart["narration_tr"], kart["narration_en"]]
        yok = DS.YOK
        anlat_sorulari = DS.ANLAT.get(DS.grup(kart["stratum"]), DS.GENEL_ANLAT)
        anlat_sorulari = (anlat_sorulari[0] + DS.GENEL_ANLAT[0][:2], anlat_sorulari[1] + DS.GENEL_ANLAT[1][:2])
        cisim = "derin"
    elif cisim:
        cs = kart["cumleler"]
        anlatim = ["\n".join(c[1] for c in cs), "\n".join(c[2] for c in cs)]
        yok = CISIM_YOK
    else:
        cs = cumleler(kart)
        anlatim = [kart["narration_tr"], kart["narration_en"]]
        pg = kart["facts"].get("pg")
        if pg:
            ek = pg_cumleler(pg)
            cs = cs + ek
            anlatim = [anlatim[0] + "\n" + " ".join(c[1] for c in ek), anlatim[1] + "\n" + " ".join(c[2] for c in ek)]
        yok = YOK
    var = {}
    for konular, tr, en in cs:
        for k in konular:
            var.setdefault(k, ([], []))
            var[k][0].append(tr)
            var[k][1].append(en)
    if cisim == "derin":
        soruyla = sorted(k for k in var if k in DS.SORULAR)
    else:
        soruyla = sorted(k for k in var if (k in CISIM_SORULAR if cisim else (k in SORULAR or k in YENI_SORULAR)))
        anlat_sorulari = ANLAT_CISIM if cisim else ANLAT
    eksik = [k for k in yok if k not in var]
    out = []
    for d in (0, 1):
        dil = "tr" if d == 0 else "en"
        tur = [(rng.choice(anlat_sorulari[d]), anlatim[d])]
        if rng.random() < 0.3 and soruyla:
            k = rng.choice(soruyla)
            tur.append((soru_sec(rng, k, d, cisim), " ".join(var[k][d])))
        if rng.random() < 0.3:
            e = ek_tur(rng, d, soylemiyor)
            if e:
                tur.insert(0 if rng.random() < 0.5 else len(tur), e)
        out.append((dil, "anlat", tur))
        for _ in range(n_soru):
            secilen = rng.sample(soruyla, min(len(soruyla), rng.randint(1, 3)))
            tur = [(soru_sec(rng, k, d, cisim), " ".join(var[k][d])) for k in secilen]
            if eksik and rng.random() < 0.25:
                k = rng.choice(eksik)
                tur.insert(rng.randint(0, len(tur)), (soru_sec(rng, k, d, cisim), yok[k][d]))
            e = ek_tur(rng, d, soylemiyor)
            if e:
                tur.insert(rng.randint(0, len(tur)), e)
            if tur:
                out.append((dil, "soru", tur))
    sonuc, red = [], 0
    for dil, tip, tur in out:
        if any(check_numbers(a, f, sabit) for _, a in tur):
            red += 1
            continue
        sonuc.append({"id": kart["id"], "dil": dil, "tip": tip, "kart": girdi,
                      "mesajlar": [{"soru": q, "cevap": a} for q, a in tur],
                      "metin": sohbet_yaz(girdi, tur)})
    return sonuc, red


def oku(yol):
    op = gzip.open if yol.endswith(".gz") else open
    with op(yol, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kartlar", required=True, help="train/val/test.jsonl(.gz) olan klasör")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--soru", type=int, default=2, help="kart ve dil başına soru-cevap sohbeti")
    ap.add_argument("--tohum", type=int, default=7)
    ap.add_argument("--pg_oran", type=float, default=0.45, help="Poltergeist tahmini eklenen yıldız kartı oranı")
    ap.add_argument("--cisim_oran", type=float, default=0.3, help="yıldız kartı başına Phobetor cisim kartı")
    ap.add_argument("--derin", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "veri", "derin", "kartlar.jsonl.gz"),
                    help="derin gök ve kompakt cisim kartları (data/narrate_deep.js); yoksa atlanır")
    a = ap.parse_args()
    os.makedirs(a.cikti, exist_ok=True)
    rng = random.Random(a.tohum)
    for bolum in ("train", "val", "test"):
        yol = next((os.path.join(a.kartlar, bolum + u) for u in (".jsonl.gz", ".jsonl")
                    if os.path.exists(os.path.join(a.kartlar, bolum + u))), None)
        if not yol:
            continue
        n = red = 0
        with open(os.path.join(a.cikti, bolum + ".jsonl"), "w", encoding="utf-8") as fo:
            def kartlar():
                for kart in oku(yol):
                    if rng.random() < a.pg_oran:
                        pg = pg_uret(kart["facts"], rng)
                        if pg:
                            kart["facts"]["pg"] = pg
                    yield kart
                    if rng.random() < a.cisim_oran:   # Phobetor cisim kartları yıldız kartlarının arasına
                        f = phobetor_uret(rng)
                        yield {"id": f"phobetor:{bolum}:{n}", "facts": f, "cumleler": phobetor_cumleler(f)}
                # Sitedeki galaksi, bulutsu, küme, pulsar ve kara delik kartları (kimliğe göre bölünmüş)
                if a.derin and os.path.exists(a.derin):
                    for kart in DS.oku(a.derin):
                        if DS.bolum(kart["id"]) == bolum:
                            yield kart
            for kart in kartlar():
                ss, r = kart_sohbetleri(kart, rng, a.soru)
                red += r
                for s in ss:
                    fo.write(json.dumps(s, ensure_ascii=False) + "\n")
                    n += 1
        print(f"{bolum}: {n} sohbet yazıldı, {red} sohbet verify.py'den geçemedi ve atıldı")


if __name__ == "__main__":
    main()
