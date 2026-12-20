"""Kart kullanımı sohbetleri üretir: kart + şablon soru + kartın yalnızca gereken alanını kullanan cevap.

Durumlar (varsayılan oranlar):
  uygun     %66  Kart soruyu cevaplıyor. Cevap gereken değer(ler) + kısa genel açıklama; kart kopyalanmaz.
  eksik     %12  Sorunun gerektirdiği alan kartta yok (yoksa karttan silinir). Cevap sayı uydurmaz, neden yok, nasıl ölçülür.
  adli      %8   Soru başka, adı bilinen bir yıldızı soruyor (Betelgeuse…), kart ise rastgele bir Gaia yıldızının.
               Cevap kartın o yıldıza ait olmadığını söyler, karttaki sayıları kullanmaz.
  genel     %8   Kartla ilgisiz genel bir astronomi sorusu (temiz Qwen soru-cevap setinden) + rastgele bir kart.
               Cevap sorunun kendi cevabı; kart görmezden gelinir. (Yalnızca İngilizce; --genel verilmezse atlanır.)
  kartsiz   %6   "Bu yıldız…" diye soruluyor ama kart yok. Cevap önce bir yıldız seçilmesini ister.
Örneklerin ~%25'inde aynı kart üzerine ikinci bir soru (farklı konu) eklenir.

    python lm/kart_kullanimi/uret.py --kartlar out/kartlar_gaia.jsonl --sayi 6000 --cikti out/kart_sohbet.jsonl \
        --genel draugr/qwen_buyuk
"""
import argparse
import copy
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cevaplar import CEVAP, GEREK, L, eksik_cevap, uygun_mu, kart_alan  # noqa: E402
from sablonlar import SORULAR, ADLI_SORULAR, KARTSIZ_SORULAR  # noqa: E402

KART, SORU, CEVAP_I, SON = "<|kart|>", "<|soru|>", "<|cevap|>", "<|son|>"

ORANLAR = {"uygun": 0.66, "eksik": 0.12, "adli": 0.08, "genel": 0.08, "kartsiz": 0.06}

# Adı bilinen yıldızlar: yalnızca niteliksel, iyi bilinen bilgiler (sayı yok).
UNLU = [
    ("Betelgeuse", "Betelgeuse", "Avcı takımyıldızında bir kırmızı süperdev; ömrünün sonuna yaklaşmış ve bir gün süpernova olarak patlaması bekleniyor", "a red supergiant in Orion, near the end of its life and expected to go supernova one day"),
    ("Sirius", "Sirius", "gece gökyüzünün en parlak yıldızı; Büyük Köpek takımyıldızında, yakın bir A tipi yıldız ve beyaz cüce bir eşi var", "the brightest star in the night sky, a nearby A-type star in Canis Major with a white dwarf companion"),
    ("Vega", "Vega", "Çalgı takımyıldızında parlak, beyaz bir A tipi yıldız; parlaklık ölçeğinin tarihsel sıfır noktası", "a bright white A-type star in Lyra, the historical zero point of the magnitude scale"),
    ("Kutup Yıldızı", "Polaris", "Küçükayı'da, gök kuzey kutbuna çok yakın duran sarımsı bir süperdev; aynı zamanda bir sefeid değişeni", "a yellowish supergiant in Ursa Minor sitting very close to the north celestial pole, and a Cepheid variable"),
    ("Rigel", "Rigel", "Avcı takımyıldızında mavi-beyaz bir süperdev", "a blue-white supergiant in Orion"),
    ("Antares", "Antares", "Akrep takımyıldızının kalbinde bir kırmızı süperdev", "a red supergiant at the heart of Scorpius"),
    ("Aldebaran", "Aldebaran", "Boğa takımyıldızında turuncu bir dev", "an orange giant in Taurus"),
    ("Arcturus", "Arcturus", "Çoban takımyıldızında turuncu bir dev; kuzey gökyüzünün en parlak yıldızı", "an orange giant in Boötes, the brightest star in the northern sky"),
    ("Proxima Centauri", "Proxima Centauri", "Güneş'e en yakın yıldız; Erboğa'da küçük bir kırmızı cüce ve en az bir gezegeni var", "the closest star to the Sun, a small red dwarf in Centaurus with at least one planet"),
    ("Deneb", "Deneb", "Kuğu takımyıldızında beyaz bir süperdev; çok uzak olmasına rağmen çok parlak görünür", "a white supergiant in Cygnus that looks bright despite being very far away"),
    ("Altair", "Altair", "Kartal takımyıldızında çok hızlı dönen bir A tipi yıldız", "a rapidly spinning A-type star in Aquila"),
    ("Spika", "Spica", "Başak takımyıldızında mavi-beyaz bir yakın çift yıldız", "a close blue-white binary star in Virgo"),
    ("Canopus", "Canopus", "Karina takımyıldızında, gece gökyüzünün ikinci en parlak yıldızı", "the second-brightest star in the night sky, in Carina"),
    ("Procyon", "Procyon", "Küçük Köpek takımyıldızında bir F tipi yıldız; beyaz cüce bir eşi var", "an F-type star in Canis Minor with a white dwarf companion"),
    ("Alfa Centauri", "Alpha Centauri", "Erboğa'da Güneş'e en yakın yıldız sistemi; iki Güneş benzeri yıldız ve Proxima'dan oluşur", "the nearest star system to the Sun in Centaurus, two Sun-like stars plus Proxima"),
    ("Capella", "Capella", "Arabacı takımyıldızında sarı devlerden oluşan bir çoklu sistem", "a multiple system of yellow giants in Auriga"),
]


def kart_json(k):
    return json.dumps(k, ensure_ascii=False, separators=(",", ":"))


class Sirali:
    """Şablonları sırayla, karıştırarak dağıtır: her şablon eşit sayıda kullanılır."""

    def __init__(self, liste, r):
        self.liste, self.r, self.kuyruk = list(liste), r, []

    def al(self):
        if not self.kuyruk:
            self.kuyruk = list(range(len(self.liste)))
            self.r.shuffle(self.kuyruk)
        i = self.kuyruk.pop()
        return i, self.liste[i]


def alan_sil(k, alan):
    """Eksik durumu için kartın kopyasından bir alanı (ve ona bağlı türetilmiş alanları) siler."""
    k = copy.deepcopy(k)
    d = k.get("derived", {})
    if alan in ("d.dist_ly", "d.dist_pc", "plx", "eplx"):
        for x in ("plx", "eplx"):
            k.pop(x, None)
        for x in ("dist_ly", "dist_pc", "dist_err_pct"):
            d.pop(x, None)
    elif alan == "d.cls":
        k.pop("teff", None), k.pop("sp", None), d.pop("cls", None)
    elif alan == "d.lum_class":
        k.pop("logg", None), d.pop("lum_class", None)
    elif alan == "teff":
        k.pop("teff", None)
        if not k.get("sp"):
            d.pop("cls", None)
    elif alan == "logg":
        k.pop("logg", None), d.pop("lum_class", None)
    elif alan in ("pmra", "pmdec"):
        k.pop("pmra", None), k.pop("pmdec", None)
    elif alan in ("ra", "dec"):
        k.pop("ra", None), k.pop("dec", None)
    elif alan == "ruwe":
        k.pop("ruwe", None), k.pop("nss", None)
    elif alan.startswith("d."):
        d.pop(alan[2:], None)
    else:
        k.pop(alan, None)
    if "derived" in k and not k["derived"]:
        k.pop("derived")
    return k


def genel_qa(klasor):
    """Temiz (iki hakemin de doğru dediği, markdown'sız) Qwen soru-cevapları."""
    temiz = set(open(os.path.join(klasor, "hakem", "temiz_cift_hakem.txt")).read().split())
    bayrak = {}
    yol = os.path.join(klasor, "hakem", "bayraklar.jsonl")
    if os.path.exists(yol):
        for s in open(yol, encoding="utf-8"):
            d = json.loads(s)
            bayrak[d["id"]] = d.get("bayraklar") or d.get("flags") or []
    cikti = []
    for p in sorted(glob.glob(os.path.join(klasor, "qwen_cevaplar_parca*.jsonl"))):
        for s in open(p, encoding="utf-8"):
            d = json.loads(s)
            if d["id"] in temiz and not bayrak.get(d["id"]) and d.get("bitis") == "stop" and "**" not in d["qwen_cevap"]:
                cikti.append({"id": d["id"], "soru": d["soru"], "cevap": d["qwen_cevap"].strip()})
    return cikti


# Her kartta bulunan alanlara dayanan konular daha seyrek, nadir alanlara dayananlar daha sık seçilir.
AGIRLIK = {"kimlik": 0.5, "kaynak": 0.5, "konum": 0.5, "takimyildiz": 0.5, "cift": 0.5, "tahmin_mi": 0.6,
           "yas": 1.6, "metal": 2.0, "degisen": 2.0, "dikine_hiz": 1.5, "kader": 1.4, "omur": 1.4, "yogunluk": 1.2}


def tur_uygun(k, dil, r, sablon, haric=()):
    konular = [c for c in CEVAP if c not in haric and uygun_mu(c, k)]
    konu = r.choices(konular, [AGIRLIK.get(c, 1.0) for c in konular])[0]
    i, s = sablon[(konu, dil)].al()
    return konu, i, s.format(gaia=k["gaia"]), CEVAP[konu](k, dil, r)


def uret(kartlar, sayi, r, qa, oranlar, diller=("tr", "en")):
    sablon = {(c, d): Sirali(SORULAR[c][d], r) for c in SORULAR for d in ("tr", "en")}
    adli = {d: Sirali(ADLI_SORULAR[d], r) for d in ("tr", "en")}
    kartsiz = {d: Sirali(KARTSIZ_SORULAR[d], r) for d in ("tr", "en")}
    if not qa:
        oranlar = dict(oranlar, genel=0.0)
    durumlar, agirlik = zip(*oranlar.items())
    qa_sira = list(range(len(qa)))
    r.shuffle(qa_sira)
    cikti = []
    for j in range(sayi):
        k0 = kartlar[j % len(kartlar)]["kart"]
        durum = r.choices(durumlar, agirlik)[0]
        if durum == "genel" and "en" not in diller:
            durum = "uygun"
        dil = "en" if durum == "genel" else r.choice(diller)
        k, mesaj, kaynak = k0, [], None
        if durum == "uygun":
            konu, i, soru, cevap = tur_uygun(k, dil, r, sablon)
            mesaj.append({"soru": soru, "cevap": cevap, "konu": konu, "sablon": f"{konu}/{dil}/{i}"})
        elif durum == "eksik":
            # Gaia'da her kaynakta olan alanlar (parlaklık, konum, kimlik) eksik örneğine konmaz: gerçekte hep vardır.
            konu = r.choice([c for c in GEREK if GEREK[c] and c not in ("kimlik", "parlaklik", "gorunurluk", "konum", "takimyildiz")])
            if uygun_mu(konu, k):
                alan = r.choice([a for a in GEREK[konu] if a != "__yok__"]) if konu != "gezegen" else None
                if alan:
                    k = alan_sil(k, alan)
            i, s = sablon[(konu, dil)].al()
            mesaj.append({"soru": s.format(gaia=k["gaia"]), "cevap": eksik_cevap(konu, k, dil, r), "konu": konu, "sablon": f"{konu}/{dil}/{i}"})
        elif durum == "adli":
            tr_ad, en_ad, tr_t, en_t = r.choice(UNLU)
            ad = tr_ad if dil == "tr" else en_ad
            i, s = adli[dil].al()
            soru = s.format(isim=ad)
            cevap = L(dil,
                      f"Elimdeki kart {ad} için değil, Gaia DR3 {k['gaia']} adlı başka bir yıldız için. Karttaki sayıları {ad}'e uygularsam yanlış olur. Genel olarak bilinen şu: {ad}, {tr_t}. Sayısal ayrıntılar için {ad}'i haritada seçersen onun kartından cevaplarım.",
                      f"The card I have isn't for {ad}; it belongs to a different star, Gaia DR3 {k['gaia']}. Using its numbers for {ad} would be wrong. What is generally known: {ad} is {en_t}. For exact figures, select {ad} on the map and I'll answer from its own card.")
            mesaj.append({"soru": soru, "cevap": cevap, "konu": "adli", "sablon": f"adli/{dil}/{i}"})
        elif durum == "genel":
            q = qa[qa_sira[len([m for m in cikti if m["durum"] == "genel"]) % len(qa_sira)]]
            kaynak = q["id"]
            mesaj.append({"soru": q["soru"], "cevap": q["cevap"], "konu": "genel", "sablon": f"qwen/{q['id']}"})
        else:  # kartsiz
            k = None
            i, soru = kartsiz[dil].al()
            cevap = r.choice([
                L(dil, "Şu an seçili bir yıldız ya da yıldız kartı görmüyorum, o yüzden hangi yıldızı kastettiğini bilemiyorum. Haritada bir yıldıza tıklarsan ya da adını yazarsan onun ölçülerine bakarak cevaplarım.",
                  "I don't see a selected star or a star card right now, so I can't tell which star you mean. Click a star on the map or type its name and I'll answer from its measurements."),
                L(dil, "Hangi yıldızdan söz ettiğini göremiyorum; bana bir kart gelmedi. Bir yıldız seçersen ya da adını söylersen bakarım. Uydurma bir sayı vermek istemem.",
                  "I can't see which star you mean; no card came through. Pick a star or tell me its name and I'll look. I'd rather not make up a number."),
                L(dil, "Bunun için bir yıldız seçmen gerekiyor: kart olmadan o yıldızın uzaklığı, sıcaklığı ya da kütlesi hakkında bir şey söyleyemem. Genel bir astronomi sorusu ise onu sorabilirsin.",
                  "You'll need to select a star first: without a card I can't say anything about its distance, temperature or mass. If it's a general astronomy question, go ahead and ask."),
            ])
            mesaj.append({"soru": soru, "cevap": cevap, "konu": "kartsiz", "sablon": f"kartsiz/{dil}/{i}"})
        if durum in ("uygun", "eksik") and r.random() < 0.25:
            konu, i, soru, cevap = tur_uygun(k, dil, r, sablon, haric={m["konu"] for m in mesaj})
            mesaj.append({"soru": soru, "cevap": cevap, "konu": konu, "sablon": f"{konu}/{dil}/{i}"})
        kj = kart_json(k) if k is not None else None
        metin = (f"{KART}{kj}\n" if kj else "") + "\n".join(f"{SORU}{m['soru']}\n{CEVAP_I}{m['cevap']}{SON}" for m in mesaj)
        cikti.append({"id": f"kk{j:06d}", "dil": dil, "tur": "kart_kullan", "durum": durum, "kart": kj,
                      "mesajlar": mesaj, "metin": metin, "kaynak_id": kaynak})
    return cikti


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kartlar", required=True, help="gaia_cek.py çıktısı")
    ap.add_argument("--sayi", type=int, default=6000)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--genel", help="qwen_buyuk klasörü (genel soru + alakasız kart örnekleri için)")
    ap.add_argument("--dil", choices=("tr", "en", "ikisi"), default="ikisi", help="soru-cevap dili")
    ap.add_argument("--tohum", type=int, default=7)
    a = ap.parse_args()
    r = random.Random(a.tohum)
    kartlar = [json.loads(s) for s in open(a.kartlar, encoding="utf-8")]
    r.shuffle(kartlar)
    qa = genel_qa(a.genel) if a.genel else []
    ornekler = uret(kartlar, a.sayi, r, qa, ORANLAR, ("tr", "en") if a.dil == "ikisi" else (a.dil,))
    with open(a.cikti, "w", encoding="utf-8") as f:
        for o in ornekler:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"{len(ornekler)} örnek → {a.cikti}", Counter(o["durum"] for o in ornekler), file=sys.stderr)


if __name__ == "__main__":
    main()
