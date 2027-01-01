"""sohbet3 verisini eğitimden önce temizler ve karışımı ayarlar (sohbet defteri paketlemeden önce çağırır).

    python lm/sohbet_ft/sohbet3_temizle.py --girdi /content/sohbet_veri/indir/sohbet --cikti /content/sohbet_veri \
        --dil en --genel-M 80 --astro-tekrar 4 --kart-tekrar 3

Girdi: sohbet3_karistir.py çıktısı (<girdi>/{train,val,test}.jsonl; Kaggle draugr-sohbet3-en).
Çıktı: <cikti>/sohbet/{train,val,test}.jsonl (paketle.py --sohbet), kategori başına ayrı doğrulama
       <cikti>/sohbet_{kart,astro,genel}/val.jsonl (paketle.py --sohbet_ek) ve <cikti>/temizlik_ozet.json.

Neden gerekli (1 Oca 2027 incelemesi):
  1. Kart cevaplarının ~%40'ı sitenin sayı doğrulayıcısından (data/verify.py + ortak.SABIT, sitedeki
     draugr_lm.js checkNumbers ile aynı) geçmiyordu: kartta olmayan, karttan hesaplanmış sayılar (yolculuk süresi,
     km'ye çevrilmiş yarıçap, "244 K daha serin", Celsius, içine kaç Dünya sığar…). 110M'lik model bunları
     hesaplayamıyor, kalıbı ezberleyip yanlış sayı yazıyor ("hesaplar yanlış"); sitede de bu cevaplar reddediliyor.
     Burada: asıl cevabı hesap olan konuların (ortak.HESAP_KONULARI) turları alınmaz; diğer cevaplar cümle cümle
     denetlenir: doğrulanmayan ya da "≈"/"calculated" işaretli (hesaplanmış) parantez ve cümleler atılır, ilk cümle
     yan cümlesinden kısaltılabilir; asıl cevabı kurtarılamayan tur alınmaz. Sabit eşikler ("hatası değerin
     %20'sinden büyük") sayısız yazılır, 1 milyar yıldan genç yaş "0.46 billion", "Güneş'ten 244 K serin" "Güneş'ten
     (5.772 K) serin" biçimine çevrilir. Kartta yarıçap/ışınım gücü varken "log g yok, cüce mi dev mi söyleyemem"
     diyen turlar da alınmaz (kartı okumamayı öğretir).
  2. 1B toplamanın ~%82'si çoktan seçmeli sorular, ~%67'si "\\boxed{B}" biçiminde cevap, çoğu **kalın** yazılı.
     \\boxed{…} açılır (yalnız kutudan oluşan son satır, gövde sonucu söylemiyorsa "The answer is B." olur),
     markdown işaretleri atılır (eski kart setindeki "markdown'sız" kuralı gibi).
  3. Genel (astronomi dışı) veri astronomiyi boğmasın: insan yazımı (Stack Exchange, oasst, sohbet) önce, sonra
     çoktan seçmeli bilim, en son hesap/matematik soruları; --genel-M milyon parçaya kadar.
  4. Astronomi ve kart tekrarları (--astro-tekrar, --kart-tekrar) yeniden kurulur: girdi tekilleştirilip bu kadar
     kez yazılır (çekirdeği yeniden çalıştırmadan değiştirilebilsin diye).
Aynı girdi ve --tohum ile çıktı birebir aynıdır (Colab koparsa yeniden çalıştırılan defter aynı veriyle sürer).
"""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

KOK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(KOK, "lm"))
sys.path.insert(0, os.path.join(KOK, "data"))
from ortak import HESAP_KONULARI, SABIT  # noqa: E402
from verify import check_numbers, numbers  # noqa: E402

KAR_TOKEN = 4.3  # İngilizcede karakter/parça (Draugr sözlüğü); yalnız özet ve genel seçimi için kestirim

# ------------------------------------------------------------------ kart cevapları
CUMLE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ0-9\"(])")
PARANTEZ = re.compile(r"\s*\([^()]*\)")
DUZELT = [  # sabit eşikler: sayı kartta değil, ama cümlenin asıl söylediği ("uzaklık yok") kalmalı
    (re.compile(r"its error is over 20% of the value"), "its error is too large"),
    (re.compile(r"hata payı değerin %20'sinden büyük"), "hata payı çok büyük"),
    (re.compile(r"Stars spend about 90% of their lives"), "Stars spend most of their lives"),
    (re.compile(r"ömürlerinin yaklaşık %90'ını"), "ömürlerinin çoğunu"),
    # Güneş'le sıcaklık farkı hesaplanmış bir sayı; Güneş'in sıcaklığı (SABIT) ile kıyas doğrulanabilir
    (re.compile(r", (only )?\d[\d,]* K (hotter|cooler) than the Sun\b"), r", \2 than the Sun (5,772 K)"),
    (re.compile(r", Güneş'ten (sadece )?\d[\d.]* K (sıcak|serin)\b"), r", Güneş'ten (5.772 K) \2"),
]


def _yas_duzelt(cevap, f):
    """1 milyar yıldan genç FLAME yaşı "460 million" diye yazılmış: kartta age = 0,46 (milyar yıl)."""
    a = f.get("age")
    if not isinstance(a, (int, float)) or a >= 1:
        return cevap
    en, tr = f"{a * 1000:,.0f} million", f"{a * 1000:,.0f}".replace(",", ".") + " milyon"
    return (cevap.replace(f"about {en} years old", f"about {a:.2f} billion years old")
            .replace(f"yaklaşık {tr} yaşında", f"yaklaşık {a:.2f}".replace(".", ",") + " milyar yaşında"))


# Kart şablonları (lm/kart_kullanimi/cevaplar.py) karttan hesaplanan sayıyı "≈" ya da "calculated" diye işaretler.
# Böyle bir sayı karttaki bir değerle rastlantıyla tutsa da ("a pull about 0.39 times Earth's (calculated, ≈)")
# alınmaz: model hesabı yapamıyor, yalnız kalıbı ezberliyor.
HESAP_IZI = re.compile(r"≈|\bcalculated\b|\brough estimate\b|\bhesap\b")


def _gecer(metin, f):
    """sitenin sayı doğrulayıcısından (kart + SABIT) geçer ve hesaplanmış sayı taşımaz"""
    if check_numbers(metin, f, SABIT):
        return False
    return not (HESAP_IZI.search(metin) and numbers(metin))


def _kart_sayisi(metin, f):
    """metinde kartın bir değerine denk gelen (SABIT'ten değil) en az bir sayı var mı"""
    return any(not check_numbers(tok, f) for tok, _ in numbers(metin))


def _ust_duzey_bol(c):
    """cümleyi parantez dışındaki ", " ve "; " yerlerinden böler: [(parça, ardından gelen ayraç)]"""
    out, bas, derin = [], 0, 0
    i = 0
    while i < len(c):
        ch = c[i]
        if ch == "(":
            derin += 1
        elif ch == ")":
            derin = max(0, derin - 1)
        elif derin == 0 and ch in ",;" and c[i + 1:i + 2] == " ":
            out.append((c[bas:i], ch + " "))
            bas = i + 2
            i += 1
        i += 1
    out.append((c[bas:], ""))
    return out


def _toparla(c, nokta):
    c = re.sub(r"\s+([.,;:])", r"\1", c).strip().rstrip(",;:").strip()
    if nokta and c and c[-1] not in ".!?":
        c += "."
    return c


def _parantez_at(c, f):
    """doğrulanmayan parantezleri atar: "0,55 Güneş yarıçapı, yaklaşık 380.000 km (≈)" → yan cümle kalır"""
    nokta = c.rstrip().endswith((".", "!", "?"))
    return _toparla(PARANTEZ.sub(lambda m: "" if check_numbers(m.group(), f, SABIT) else m.group(), c), nokta)


def _ilk_cumle_onar(c, f):
    """Asıl cevabı taşıyan ilk cümle: doğrulanmayan parantezler, sonra sondaki yan cümleler atılır; kalan kısım
    kartın bir sayısını taşımalı ("Its radius is about 0.55 times the Sun's, roughly 380,000 km." → ilk yan cümle).
    Olmuyorsa None."""
    nokta = c.rstrip().endswith((".", "!", "?"))
    c1 = _parantez_at(c, f)
    if c1 and _gecer(c1, f) and _kart_sayisi(c1, f):
        return c1
    parcalar = _ust_duzey_bol(c1)
    kalan = ""
    for p, ayrac in parcalar:
        if not _gecer(p, f):
            break
        kalan += p + ayrac
    kalan = _toparla(kalan, nokta)
    if not kalan or not _kart_sayisi(kalan, f):
        return None
    return kalan


# Asıl cevabı hesapla yazılmış konular (ortak.HESAP_KONULARI: yaşanabilir bölge AU'su, hacim, kalan ömür, mutlak
# parlaklık, yoğunluk, yolculuk süresi, km, toplam öz hareket, teğet hız, tepe dalga boyu, % hata). Bu konuların
# turları hiç alınmaz (satir_temizle): cümle atmak asıl cevabı götürüp kaçamak bir cevap bırakıyordu ("Its
# luminosity is 14.3 times the Sun's. This is only a distance estimate…" — yaşanabilir bölge sorusuna); yalnız
# doğrulanan turları almak da bu sorulara sadece "kartta yok" cevaplarını bırakıyordu (kartta değer varken de
# "yok" demeyi öğretirdi).


def celiskili_eksik(cevap, f, konu):
    """"Kartta log g yok, cüce mi dev mi söyleyemem" cevabı kartta yarıçap ya da ışınım gücü varken çelişkili (cevap
    kendisi "ya da gerçek ışınım gücünden" diyor; ör. yarıçap 25 Güneş, ışınım 244 Güneş): kartı okumamayı öğretir."""
    if konu not in ("dev_mi", "evre") or not re.search(r"no surface gravity|log g\)? yok|yüzey çekimi yok", cevap):
        return False
    return bool(f.get("rad") or f.get("lumf") or (f.get("derived") or {}).get("lum_class"))


def kart_cevap_temizle(cevap, f, konu=None):
    """Kart cevabını sitenin sayı doğrulayıcısından geçecek hale getirir; asıl cevap kurtarılamıyorsa None.
    İlk cümle yan cümlesinden kısaltılabilir; sonraki cümleler ya bütün kalır (doğrulanmayan parantezi atılarak)
    ya bütün atılır (yarım cümle bırakılmaz)."""
    for r, y in DUZELT:
        cevap = r.sub(y, cevap)
    cevap = _yas_duzelt(cevap, f)
    kati = konu in HESAP_KONULARI
    out = []
    for i, c in enumerate(CUMLE.split(cevap.strip())):
        if not _gecer(c, f):
            c1 = _parantez_at(c, f)
            if c1 and _gecer(c1, f):
                c = c1
            elif kati:
                return None
            elif i == 0:
                c = _ilk_cumle_onar(c, f)
                if c is None:
                    return None
            else:
                continue
        out.append(c)
    s = " ".join(out).strip()
    return s if s and _gecer(s, f) else None


# ------------------------------------------------------------------ toplama (Nemotron, SE…) cevapları
SECENEK = re.compile(r"(?:^|\n)\s*\(?([A-J])[:.)]\s")
KALIN = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", re.S)
BASLIK = re.compile(r"(?m)^#{1,6}\s+")


def mcq_mu(soru):
    return len(set(SECENEK.findall(soru))) >= 3


def _boxed_ac(s):
    """\\boxed{…} → içi (iç içe süslü parantezli), içteki \\text{X} → X"""
    out, i = [], 0
    while True:
        j = s.find("\\boxed{", i)
        if j < 0:
            out.append(s[i:])
            break
        out.append(s[i:j])
        k, derin = j + 7, 1
        while k < len(s) and derin:
            derin += {"{": 1, "}": -1}.get(s[k], 0)
            k += 1
        ic = s[j + 7:k - 1] if derin == 0 else s[j + 7:]
        ic = re.sub(r"\\(?:text|mathrm|textbf)\{([^{}]*)\}", r"\1", ic)
        out.append(ic.strip())
        i = k
    return "".join(out)


YALNIZ_BOXED = re.compile(r"^\s*(\$+|\\\[|\\\()?\s*\\boxed\{.*\}\s*(\$+|\\\]|\\\))?\s*\.?\s*$")


def bicim_temizle(cevap):
    satirlar = cevap.split("\n")
    # Yalnız \boxed{…} olan satır: gövde sonucu zaten söylüyorsa atılır, söylemiyorsa düz cümle olur
    # ("... reciprocal aid.\n\n\boxed{C}" → "... reciprocal aid.\n\nThe answer is C.").
    govde = [x for x in satirlar if not YALNIZ_BOXED.match(x)]
    if any(x.strip() for x in govde) and len(govde) < len(satirlar):
        yeni = []
        for x in satirlar:
            if not YALNIZ_BOXED.match(x):
                yeni.append(x)
                continue
            ic = _boxed_ac(x).strip().strip("$").strip()
            ic = re.sub(r"^\\[\[(]\s*|\s*\\[\])]$", "", ic).strip().rstrip(".")
            onceki = "\n".join(yeni)[-300:]
            if not ic or re.search(r"(?<![\w\\])" + re.escape(ic) + r"(?!\w)", onceki):
                continue
            yeni.append(f"The answer is {ic}.")
        satirlar = yeni
    c = _boxed_ac("\n".join(satirlar))
    c = re.sub(r"\\\[\s*\\\]|\\\(\s*\\\)|\$\$\s*\$\$", "", c)   # içi boşalan matematik bloğu
    c = KALIN.sub(r"\1", c)
    c = BASLIK.sub("", c)
    c = re.sub(r"\n{3,}", "\n\n", c)
    return c.strip()


# ------------------------------------------------------------------ satırlar
def kategori(r):
    """özet ve kategori başına doğrulama için: kart (kart kullanımı), astro (astronomi soru-cevabı: toplamanın
    astronomisi + kart setinin kartsız Qwen/Nemotron astronomi soruları), genel (astronomi dışı)"""
    if r.get("tur") == "kart_kullan":
        return "kart"
    return "astro" if r.get("tur") == "astro" or r.get("kaynak") == "kart_seti" else "genel"


def grup(r):
    """tekrar sayısı için: kart seti bütün olarak (--kart-tekrar), toplamanın astronomisi (--astro-tekrar), genel"""
    if r.get("kaynak") == "kart_seti":
        return "kart"
    return "astro" if r.get("tur") == "astro" else "genel"


def token(r):
    n = len(r.get("kart") or "") + sum(len(m["soru"]) + len(m["cevap"]) for m in r["mesajlar"])
    return int(n / KAR_TOKEN)


ONCELIK = {"se_astronomy": 0, "se_space": 0, "se_physics": 0, "oasst2_en": 0, "oasst2_tr": 0, "aya_tr": 0,
           "lnem_chat": 0, "lnem_science": 1, "instructurca": 1}


def genel_oncelik(r):
    """0 insan yazımı/sohbet, 1 çoktan seçmeli bilim, 2 hesap/matematik (nem_stem çoktan seçmeli değilse)"""
    k = r.get("kaynak")
    if k in ONCELIK:
        return ONCELIK[k]
    return 1 if mcq_mu(r["mesajlar"][0]["soru"]) else 2


def satir_temizle(r, say, onbellek):
    """Satırı temizler (yerinde değil, kopya döner); atılacaksa None."""
    anahtar = (r.get("kaynak"), r.get("id"))
    if anahtar in onbellek:
        return onbellek[anahtar]
    r = dict(r)
    if r.get("kaynak") == "kart_seti":
        if r.get("tur") == "kart_kullan" and r.get("kart") and r.get("durum") in ("uygun", "eksik"):
            f = json.loads(r["kart"])
            yeni = []
            for m in r["mesajlar"]:
                say["kart_tur"] += 1
                if m.get("konu") in HESAP_KONULARI:
                    say["kart_tur_atildi"] += 1
                    say[f"kart_atildi_hesap:{m['konu']}"] += 1
                    continue
                if celiskili_eksik(m["cevap"], f, m.get("konu")):
                    say["kart_tur_atildi"] += 1
                    say["kart_atildi_celiskili_eksik"] += 1
                    continue
                c = kart_cevap_temizle(m["cevap"], f, m.get("konu"))
                if c is None:
                    say["kart_tur_atildi"] += 1
                    say[f"kart_atildi:{m.get('konu', '?')}"] += 1
                    continue
                if c != m["cevap"]:
                    say["kart_tur_duzeltildi"] += 1
                yeni.append({**m, "cevap": c})
            if not yeni:
                say["kart_satir_atildi"] += 1
                onbellek[anahtar] = None
                return None
            r["mesajlar"] = yeni
    else:
        yeni = []
        for m in r["mesajlar"]:
            c = bicim_temizle(m["cevap"])
            if c != m["cevap"]:
                say["bicim_duzeltildi"] += 1
            if len(c) < 2:
                continue
            yeni.append({**m, "cevap": c})
        if not yeni:
            onbellek[anahtar] = None
            return None
        r["mesajlar"] = yeni
    r.pop("metin", None)   # eski metin alanı temizlenmemiş hali taşır; paketle.py mesajlar'ı kullanır
    r.pop("token", None)
    onbellek[anahtar] = r
    return r


def oku(yol):
    with open(yol, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                yield json.loads(l)


def yaz(yol, satirlar):
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    with open(yol, "w", encoding="utf-8") as g:
        for r in satirlar:
            g.write(json.dumps(r, ensure_ascii=False) + "\n")


def ozetle(satirlar):
    t = Counter()
    for r in satirlar:
        t[kategori(r)] += token(r)
    top = sum(t.values()) or 1
    return {"satir": len(satirlar), "token_M": round(top / 1e6, 1),
            **{f"{k}_pay": round(v / top, 3) for k, v in sorted(t.items())},
            "mcq_pay": round(sum(token(r) for r in satirlar if r.get("kaynak") != "kart_seti" and mcq_mu(r["mesajlar"][0]["soru"]))
                             / top, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--girdi", required=True, help="sohbet3_karistir.py çıktısının sohbet/ klasörü")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--dil", default="en", help="en, tr ya da hepsi")
    ap.add_argument("--genel-M", type=float, default=80, help="astronomi dışı soru-cevaptan en çok kaç milyon parça")
    ap.add_argument("--astro-tekrar", type=int, default=0, help="astronomi soru-cevapları kaç kez (0: girdideki gibi)")
    ap.add_argument("--kart-tekrar", type=int, default=0, help="kart seti kaç kez (0: girdideki gibi)")
    ap.add_argument("--tohum", type=int, default=0)
    a = ap.parse_args()
    rnd = random.Random(a.tohum)
    ozet = {"ayar": vars(a)}
    say = Counter()
    onbellek = {}

    for bolum in ("train", "val", "test"):
        yol = os.path.join(a.girdi, f"{bolum}.jsonl")
        if not os.path.exists(yol):
            continue
        tekil, kat = {}, Counter()
        for r in oku(yol):
            if a.dil != "hepsi" and r.get("dil", "en") != a.dil:
                continue
            k = (r.get("kaynak"), r.get("id"))
            kat[k] += 1
            tekil.setdefault(k, r)
        girdi_ozet = ozetle([r for k, r in tekil.items() for _ in range(kat[k])])
        temiz = {}
        for k, r in tekil.items():
            t = satir_temizle(r, say, onbellek)
            if t is not None:
                temiz[k] = t
        satirlar = []
        if bolum == "train":
            gruplar = defaultdict(list)
            for k, r in temiz.items():
                gruplar[grup(r)].append((k, r))
            # tekrar sayısı: verilmemişse girdideki (sohbet3_karistir.py: astronomi 4, kart 3)
            for ad, tekrar in (("astro", a.astro_tekrar), ("kart", a.kart_tekrar)):
                for k, r in gruplar[ad]:
                    satirlar += [r] * (tekrar or kat[k])
            genel = [r for _, r in gruplar["genel"]]
            rnd.shuffle(genel)
            genel.sort(key=genel_oncelik)   # kararlı sıralama: öncelik içinde rastgele
            hedef, t, secilen = a.genel_M * 1e6, 0, Counter()
            for r in genel:
                if t >= hedef:
                    break
                satirlar.append(r)
                t += token(r)
                secilen[r.get("kaynak")] += token(r)
            ozet["genel_secilen_M"] = {k: round(v / 1e6, 1) for k, v in secilen.most_common()}
            ozet["genel_havuz_M"] = round(sum(token(r) for r in genel) / 1e6, 1)
        else:
            satirlar = list(temiz.values())
        rnd.shuffle(satirlar)
        yaz(os.path.join(a.cikti, "sohbet", f"{bolum}.jsonl"), satirlar)
        if bolum == "val":   # kategori başına doğrulama kaybı (egit.py sohbet_kart / sohbet_astro / sohbet_genel)
            for ad in ("kart", "astro", "genel"):
                yaz(os.path.join(a.cikti, f"sohbet_{ad}", "val.jsonl"), [r for r in satirlar if kategori(r) == ad])
        ozet[bolum] = {"girdi": girdi_ozet, "cikti": ozetle(satirlar)}
        print(bolum, json.dumps(ozet[bolum], ensure_ascii=False), flush=True)

    ozet["sayac"] = dict(sorted(say.items()))
    if say["kart_tur"]:
        print(f"kart turları: {say['kart_tur']:,} (tekil), düzeltilen {say['kart_tur_duzeltildi']:,}, atılan "
              f"{say['kart_tur_atildi']:,} (asıl cevabı karttan doğrulanamıyor)", flush=True)
    json.dump(ozet, open(os.path.join(a.cikti, "temizlik_ozet.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
