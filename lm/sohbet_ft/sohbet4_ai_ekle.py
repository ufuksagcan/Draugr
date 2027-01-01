"""sohbet4 çıktısına ai_sohbet (açık uçlu asistan sohbetleri) ekler; sohbet4'ün kurallarıyla:
astro satırları train'de 2 kez, genel 1 kez; sınav, val ve test soruları train'e girmez; aynı soru bir kez.

    python lm/sohbet_ft/sohbet4_ai_ekle.py --sohbet4 sohbet4 --ai ai_sohbet --cikti sohbet4_ai

Çıktı paketle.py'nin düzeni: <cikti>/sohbet/{train,val,test}.jsonl, <cikti>/sohbet_{kart,astro,genel}/val.jsonl
"""
import argparse, glob, gzip, json, os, random, re, sys
from collections import Counter

KOK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(KOK, "lm"), os.path.join(KOK, "data"), os.path.dirname(os.path.abspath(__file__))]
from sohbet3_temizle import bicim_temizle, kategori, token, yaz  # noqa: E402

RET = re.compile(r"^(I'm sorry|Sorry,|As an AI|I can't|I cannot|I'm unable|I am unable)", re.I)
IZ = re.compile(r"\b(option|choice|statement)s? \(?[A-J]\b|\bcorrect (answer|option|choice)\b|\bthe answer is \(?[A-J]\b", re.I)


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def oku(y):
    op = gzip.open if y.endswith(".gz") else open
    if not os.path.exists(y):
        return []
    return [json.loads(l) for l in op(y, "rt", encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sohbet4", required=True)
    ap.add_argument("--ai", nargs="+", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--sinav", nargs="*", default=[os.path.join(KOK, "lm/olcum/acik_uclu_100.json")])
    ap.add_argument("--tekrar", type=int, default=2)
    ap.add_argument("--tohum", type=int, default=0)
    a = ap.parse_args()
    a.tekrar = min(a.tekrar, 2)
    rnd, say, ozet = random.Random(a.tohum), Counter(), {"ayar": vars(a)}
    yasak = set()
    for y in a.sinav:
        yasak |= {norm(q if isinstance(q, str) else q["soru"]) for q in json.load(open(y, encoding="utf-8"))}
    s4 = {b: oku(os.path.join(a.sohbet4, "sohbet", b + ".jsonl")) or oku(os.path.join(a.sohbet4, "sohbet", b + ".jsonl.gz"))
          for b in ("test", "val", "train")}
    gorulen = {norm(" ".join(m["soru"] for m in r["mesajlar"])) for b in s4 for r in s4[b]}
    for b in ("test", "val"):
        yasak |= {norm(" ".join(m["soru"] for m in r["mesajlar"])) for r in s4[b]}
    ek = {b: [] for b in s4}
    for b in ("test", "val", "train"):
        for k in a.ai:
            for r in (x for y in sorted(glob.glob(os.path.join(k, b + "*.jsonl.gz"))) for x in oku(y)):
                m = [{"soru": t["soru"], "cevap": bicim_temizle(t["cevap"])} for t in r["mesajlar"]]
                if any(RET.match(t["cevap"]) or IZ.search(t["cevap"]) for t in m):
                    say["ret/şık izi"] += 1
                    continue
                q = norm(" ".join(t["soru"] for t in m))
                if q in gorulen or (b == "train" and q in yasak):
                    say["sohbet4'te ya da sınavda var"] += 1
                    continue
                gorulen.add(q)
                if b != "train":
                    yasak.add(q)
                ek[b].append({"id": r["id"], "dil": "en", "tur": r["tur"], "durum": r["durum"], "kart": None,
                              "mesajlar": m, "kaynak": r["kaynak"]})
    for b in ("test", "val", "train"):
        astro = [r for r in ek[b] if r["tur"] == "astro"]
        genel = [r for r in ek[b] if r["tur"] != "astro"]
        yeni = (astro * a.tekrar if b == "train" else astro) + genel
        sat = s4[b] + yeni
        rnd.shuffle(sat)
        ozet[b] = {"sohbet4_satir": len(s4[b]), "ai_astro_tekil": len(astro), "ai_genel": len(genel), "satir": len(sat),
                   "token_M": round(sum(map(token, sat)) / 1e6, 2), "ai_token_M": round(sum(map(token, yeni)) / 1e6, 2),
                   "kategori_token_M": {c: round(sum(token(r) for r in sat if kategori(r) == c) / 1e6, 2) for c in ("kart", "astro", "genel")},
                   "ai_kaynak": dict(Counter(r["kaynak"] for r in ek[b]))}
        yaz(os.path.join(a.cikti, "sohbet", b + ".jsonl"), sat)
        if b == "val":
            for ad in ("kart", "astro", "genel"):
                yaz(os.path.join(a.cikti, f"sohbet_{ad}", "val.jsonl"), [r for r in sat if kategori(r) == ad])
    ozet["elenen"] = dict(say)
    json.dump(ozet, open(os.path.join(a.cikti, "sohbet4_ai_ozet.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(ozet, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
