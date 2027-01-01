"""sohbet4: şıksız, az tekrarlı, kaçamaksız sohbet verisi. sohbet3'ün tekilleri + hakem onaylı Qwen cevapları.

    python lm/sohbet_ft/sohbet4_kur.py --girdi sohbet --qwen qwen_buyuk --cikti sohbet4 [--kart-yeni kart_yeni.jsonl]

Ufuk'un kararları (1 Oca 2027): çoktan seçmeli soru yok (mcq_acik.py çevirir, çevrilemeyen atılır); hiçbir satır
2'den çok geçmez; model "kartta yok / söyleyemem" demeye alışmaz. Çok hesaplı soru-cevaplar da atılır (110M'lik model
hesap yapamıyor). Yeni kart soruları (--kart-yeni) ayrı hazırlanır; verilince eski şablon kart satırları 1 kez yazılır.
Çıktı paketle.py'nin okuduğu düzendedir: <cikti>/sohbet/{train,val,test}.jsonl, <cikti>/sohbet_{kart,astro,genel}/val.jsonl
"""
import argparse
import glob
import json
import os
import random
import re
import sys
from collections import Counter
from multiprocessing import Pool

KOK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(KOK, "lm"), os.path.join(KOK, "data"), os.path.dirname(os.path.abspath(__file__))]
from kart_olc import KACAMAK, celiski  # noqa: E402
from mcq_acik import cevir  # noqa: E402
from sohbet3_temizle import bicim_temizle, kategori, mcq_mu, satir_temizle, token, yaz  # noqa: E402

YOK = re.compile(r"^(The|This) (card|star) (I have isn't|has no|says nothing|doesn't)|^There's no |^I (can't|don't) see|"
                 r"^You'll need to|^That needs a |^Gaia's data shows no", re.I)
SITE = re.compile(r"select a star|star card|no card came|pick a star|click a star|select .{1,40} on the map", re.I)
BOYUT = re.compile(r"\b(bigger|larger|smaller|size|radius|wide)\b", re.I)
RET = re.compile(r"^(I'm sorry|Sorry,|As an AI|I can't|I cannot|I'm unable|I am unable)", re.I)
IZ = re.compile(r"\b(option|choice|statement)s? \(?[A-J]\b|\bcorrect (answer|option|choice)\b|\bthe answer is \(?[A-J]\b", re.I)

ASTRO = re.compile(r"\b(star|stars|stellar|planet\w*|exoplanet\w*|galax\w+|galactic|solar|sun|lunar|moons?|earth's (orbit|axis|rotation)|orbit\w*|"
                   r"comets?|asteroids?|meteor\w*|cosm\w+|universe|big bang|telescopes?|astro\w+|supernova\w*|nebula\w*|black holes?|neutron|"
                   r"pulsars?|quasars?|dark (matter|energy)|redshift\w*|gravitational (wave|lens)\w*|hubble|milky way|spacecraft|satellites?|"
                   r"kepler\w*|mars|venus|jupiter|saturn|mercury|uranus|neptune|pluto|eclips\w+|constellation\w*|light.years?|parsecs?)\b", re.I)
MATH = re.compile(r"\\\(.*?\\\)|\\\[.*?\\\]|\$[^$]*\$", re.S)
HARF = re.compile(r"(?<![\w\-.'’=*/+])([B-HJ])(?=\)|[.,;:](?:\s|$)|\s(?:is|are|was|and|or|as|a|an|the|because|since|correctly|directly|suggests?|describes?|"
                  r"refers?|incorrectly|does|do|makes?|fits?|mentions?|states?|claims?|contradicts?|involves?|could|would|may|can)\b)")
ADLI = re.compile(r"\b(type|class|star|planet|vitamin|hepatitis|group|phase|point|object|body|species|layer|ring|band|cell|factor|model|"
                  r"particle|molecule|company|gene|protein|apollo|cyclin|region|element|product|reactant|state|system)s?$", re.I)
YETIM = re.compile(r"(?m)\n\s*(?:They|While they|While these|While this|Though)\b")


def sik_kalintisi(soru, cevap):
    """Şıkları atılmış cevapta hâlâ şık harfi ("the most accurate statement is B", "D is invalid") ya da sahipsiz
    şık açıklaması ("They react violently…" paragrafı) var mı"""
    c, q = MATH.sub(" ", cevap), MATH.sub(" ", soru)
    for m in HARF.finditer(c):
        if not re.search(rf"\b{m.group(1)}\b", q) and not ADLI.search(c[:m.start()].rstrip()):
            return True
    return bool(YETIM.search(c))


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def hesapli(t):
    return len(re.findall(r"(?<![<>!])=|\\frac|\\int|\\sum|\\approx|\\times", t))


def isle(x):
    yol, bas, bit, bolum = x
    say, out, onb, iz = Counter(), {}, {}, {}   # iz: satır → ne oldu (tekil sayım)
    with open(yol, "rb") as f:
        f.seek(bas)
        if bas:
            f.readline()
        while f.tell() < bit:
            l = f.readline()
            if not l:
                break
            r = json.loads(l)
            k = kategori(r)
            ana = (r.get("kaynak"), r.get("id"))
            if ana in out or ana in onb or ana in iz:
                continue
            if k == "kart":
                r2 = satir_temizle(r, Counter(), onb)
                if r2 is None:
                    iz[ana] = "kart: eski temizlik attı"
                    continue
                kalan = []
                fk = json.loads(r["kart"]) if r.get("kart") else {}
                for m in r2["mesajlar"]:
                    yok = r["durum"] in ("eksik", "kartsiz", "adli") and (YOK.search(m["cevap"]) or KACAMAK.search(m["cevap"]))
                    if m.get("konu") == "gunes_benzeri" and BOYUT.search(m["soru"]):
                        say["kart: boyut sorusuna sıcaklık cevabı"] += 1
                    elif r["durum"] in ("uygun", "eksik") and celiski(m["soru"], m["cevap"], fk):
                        say["kart: kartla çelişiyor"] += 1
                    elif yok:
                        m = {**m, "_yok": 1}
                        kalan.append(m)
                    else:
                        kalan.append(m)
                # aynı satırda normal cevap varsa kaçamak tur atılır; yalnız kaçamaksa ayrı havuza
                normal = [m for m in kalan if "_yok" not in m]
                say["kart: kaçamak tur"] += len(kalan) - len(normal)
                if normal:
                    r2 = {**r2, "mesajlar": normal}
                elif kalan:
                    r2 = {**r2, "mesajlar": [{a: b for a, b in m.items() if a != "_yok"} for m in kalan], "_kat": "kacamak"}
                else:
                    continue
                r2.setdefault("_kat", "kart")
                out[ana] = r2
                continue
            m = r["mesajlar"][0]
            r.pop("metin", None)
            r.pop("token", None)
            if mcq_mu(m["soru"]):
                q, c, neden = cevir(m["soru"], m["cevap"])
                if not q:
                    iz[ana] = f"{k}: şıklı, atıldı"
                    continue
                iz[ana] = f"{k}: şıklı, çevrildi"
                r["mesajlar"] = [{"soru": q, "cevap": c}]
                r["_mcq"] = 1
            t = []
            for m in r["mesajlar"]:
                c = bicim_temizle(m["cevap"])
                if len(c) < 20 or RET.search(c) or SITE.search(c):
                    t = None
                    break
                t.append({**m, "cevap": c})
            if not t:
                iz[ana] = f"{k}: kısa/ret"
                continue
            tum = " ".join(m["cevap"] for m in t)
            if IZ.search(tum):
                iz[ana] = f"{k}: şık izi"
                continue
            if r.get("_mcq") and sik_kalintisi(t[0]["soru"], tum):
                iz[ana] = f"{k}: şık izi"
                continue
            if k == "astro" and (r["kaynak"] in ("lnem_chat", "oasst2_en") or r.get("_mcq") and not ASTRO.search(t[0]["soru"])):
                k = "genel"       # fastText yanlış etiketi (kimya, kurgu dünya, metin kısaltma…)
                r["tur"] = "genel"
            if hesapli(tum) > (8 if str(r.get("kaynak")).startswith("se_") and k == "astro" else 3):
                iz[ana] = f"{k}: hesap ağırlıklı"
                continue
            r["mesajlar"] = t
            if k == "genel" and r["kaynak"] == "kart_seti":
                r["kaynak"] = "nemotron_mc"   # kategori() kart_seti'ni hep astro sayar
            r["_kat"] = k
            out[ana] = r
    return bolum, say, out, iz


def qwen(kok):
    temiz = set(open(os.path.join(kok, "hakem/temiz_cift_hakem.txt")).read().split())
    for p in sorted(glob.glob(os.path.join(kok, "gemini_antigravity/gemini_parca*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            if r["id"] in temiz and r["etiket"] == "doğru" and r.get("bitis") == "stop":
                yield {"id": r["id"], "dil": "en", "tur": "astro", "kart": None, "kaynak": "qwen_hakemli", "_kat": "astro",
                       "mesajlar": [{"soru": r["soru"].strip(), "cevap": bicim_temizle(r["qwen_cevap"])}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--girdi", required=True)
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--kart-yeni", nargs="*", default=[])
    ap.add_argument("--sinav", nargs="*", default=[os.path.join(KOK, "lm/olcum/acik_uclu_100.json")], help="eğitime girmeyecek sorular")
    ap.add_argument("--tekrar", type=int, default=2)
    ap.add_argument("--kacamak", type=int, default=300, help="'kartta yok' satırlarından en çok kaçı kalsın")
    ap.add_argument("--genel-oran", type=float, default=1.0, help="genel ≤ astro (tekrarlı) × oran")
    ap.add_argument("--tohum", type=int, default=0)
    a = ap.parse_args()
    a.tekrar = min(a.tekrar, 2)
    rnd = random.Random(a.tohum)
    isler = []
    for b in ("test", "val", "train"):
        y = os.path.join(a.girdi, b + ".jsonl")
        s, n = os.path.getsize(y), 32 if b == "train" else 1
        isler += [(y, s * i // n, s * (i + 1) // n, b) for i in range(n)]
    say, H = Counter(), {"train": {}, "val": {}, "test": {}}
    S = {b: Counter() for b in H}
    Z = {b: {} for b in H}
    with Pool() as p:
        for b, s, o, z in p.imap(isle, isler):
            S[b] += s          # kart tur sayaçları: parçalar arası yinelenen satır birden çok sayılabilir
            Z[b].update(z)
            H[b].update(o)
    yasak = set()
    for y in a.sinav:
        d = json.load(open(y, encoding="utf-8"))
        yasak |= {norm(q if isinstance(q, str) else q["soru"]) for q in d}
    ozet = {"ayar": vars(a), "sayac": dict(sorted(Counter(Z["train"].values()).items())), "kart_tur_sayac": dict(S["train"])}
    ek = list(qwen(a.qwen))
    yeni_kart = [json.loads(l) for y in a.kart_yeni for l in open(y, encoding="utf-8")]
    for b in ("test", "val", "train"):
        g, kart, kac = {}, [], []
        kaynak = sorted(H[b].values(), key=lambda r: (str(r.get("kaynak")), str(r.get("id"))))
        if b == "train":
            kaynak = ek + kaynak
        for r in kaynak:
            k = r.pop("_kat")
            if k in ("kart", "kacamak"):
                (kart if k == "kart" else kac).append(r)
                continue
            q = norm(" ".join(m["soru"] for m in r["mesajlar"]))
            if b == "train" and q in yasak:
                say["sınav/val/test sorusu, eğitimden çıkarıldı"] += 1
                continue
            if q in g:
                say["aynı soru"] += 1
                continue
            g[q] = (k, r)
        if b != "train":
            yasak |= set(g)
        astro = [r for k, r in g.values() if k == "astro"]
        genel = [r for k, r in g.values() if k == "genel"]
        rnd.shuffle(kac)
        rnd.shuffle(genel)
        if b == "train":
            kac = kac[:a.kacamak]
            tk = 1 if yeni_kart else a.tekrar
            hedef, t, sec = sum(map(token, astro)) * a.tekrar * a.genel_oran, 0, []
            genel.sort(key=lambda r: 0 if r["kaynak"] in ("se_physics", "se_space", "oasst2_en", "lnem_chat") else 1)
            for r in genel:
                if t >= hedef:
                    break
                sec.append(r)
                t += token(r)
            ozet["genel_havuz"], ozet["genel_secilen"] = len(genel), len(sec)
            genel = sec
            sat = astro * a.tekrar + kart * tk + kac + yeni_kart * a.tekrar + genel
        else:
            kac = kac[:len(kart) // 30]
            sat = astro + kart + kac + genel
        ozet[b] = {"tekil": {"astro": len(astro), "kart": len(kart), "kacamak": len(kac), "kart_yeni": len(yeni_kart) if b == "train" else 0,
                             "genel": len(genel)}, "satir": len(sat), "token_M": round(sum(map(token, sat)) / 1e6, 2),
                   "astro_kaynak": dict(Counter(r["kaynak"] + ("_mcq" if r.get("_mcq") else "") for r in astro)),
                   "genel_kaynak": dict(Counter(r["kaynak"] + ("_mcq" if r.get("_mcq") else "") for r in genel)),
                   "token_M_tur": {n: round(sum(map(token, x)) / 1e6, 2) for n, x in (("astro_tekil", astro), ("kart_tekil", kart), ("genel", genel))}}
        rnd.shuffle(sat)
        sat = [{x: y for x, y in r.items() if x != "_mcq"} for r in sat]
        yaz(os.path.join(a.cikti, "sohbet", b + ".jsonl"), sat)
        if b == "val":
            for ad in ("kart", "astro", "genel"):
                yaz(os.path.join(a.cikti, f"sohbet_{ad}", "val.jsonl"), [r for r in sat if kategori(r) == ad])
    ozet["elenen"] = dict(say)
    json.dump(ozet, open(os.path.join(a.cikti, "sohbet4_ozet.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(ozet, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
