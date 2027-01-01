"""Yalnız İngilizce sohbet seti: eski karışık setin İngilizce kartsız satırları + yeniden, daha çok üretilmiş
İngilizce kart kullanımı örnekleri (eksik alan payı yüksek: kartta olmayanı uydurmasın diye).

    python lm/kart_kullanimi/karisik_en.py --eski karisik_tr/ --kartlar kartlar_gaia.jsonl \
        --qwen draugr/qwen_buyuk --sayi 20000 --cikti karisik_en/

Kart örnekleri yıldıza göre bölünür (bir yıldız yalnız bir bölümde). "genel" durumundaki (kartla ilgisiz genel
soru) örnekler yalnız eğitim bölümündeki Qwen sorularından alınır; doğrulama/testteki genel sorular sızmaz.
"""
import argparse, hashlib, json, os, random, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uret as U  # noqa: E402


def bolum_sec(gaia):
    h = int(hashlib.md5(str(gaia).encode()).hexdigest()[:8], 16) % 100
    return "val" if h < 5 else "test" if h < 10 else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eski", required=True, help="karisik_tr klasörü (train/val/test.jsonl)")
    ap.add_argument("--kartlar", required=True)
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--sayi", type=int, default=20000)
    ap.add_argument("--eksik", type=float, default=0.20)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--tohum", type=int, default=31)
    a = ap.parse_args()
    r = random.Random(a.tohum)
    os.makedirs(a.cikti, exist_ok=True)
    eski = {b: [json.loads(l) for l in open(os.path.join(a.eski, b + ".jsonl"), encoding="utf-8")] for b in ("train", "val", "test")}
    tut = {b: [x for x in rr if x["dil"] == "en" and x["tur"] != "kart_kullan"] for b, rr in eski.items()}
    egitim_id = {x["id"] for x in tut["train"]}
    qa = [q for q in U.genel_qa(a.qwen) if q["id"] in egitim_id]
    kartlar = [json.loads(s) for s in open(a.kartlar, encoding="utf-8")]
    r.shuffle(kartlar)
    oran = dict(U.ORANLAR)
    oran["uygun"] -= a.eksik - oran["eksik"]
    oran["eksik"] = a.eksik
    yeni = U.uret(kartlar, a.sayi, r, qa, oran, ("en",))
    say = Counter()
    for o in yeni:
        gaia = json.loads(o["kart"])["gaia"] if o["kart"] else o["id"]
        b = bolum_sec(gaia)
        tut[b].append(o)
        say[(b, o["durum"])] += 1
    ozet = {}
    for b, rr in tut.items():
        r.shuffle(rr)
        with open(os.path.join(a.cikti, b + ".jsonl"), "w", encoding="utf-8") as f:
            for x in rr:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        ozet[b] = {"satir": len(rr), "kart_kullan": sum(x["tur"] == "kart_kullan" for x in rr),
                   "durum": dict(Counter(x["durum"] for x in rr if x["tur"] == "kart_kullan"))}
    ozet["ayar"] = {"sayi": a.sayi, "oranlar": oran, "qwen_genel_havuz": len(qa)}
    json.dump(ozet, open(os.path.join(a.cikti, "ozet.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(ozet, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
