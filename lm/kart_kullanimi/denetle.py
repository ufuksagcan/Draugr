"""Şablon ve çıktı denetimi.

1. Soru şablonu sayısı (dil ve konu başına) ve bağımsızlık: aynı ya da birbirine çok benzeyen soru çiftleri
   (küçük harf, noktalama yok, kelime kümesi Jaccard ≥ --esik) raporlanır. Çift varsa çıkış kodu 1.
2. Üretilmiş veri verilirse (--veri): kart kopyalama ölçüsü. Her cevapta karttaki sayısal alanlardan kaç
   tanesinin değeri geçiyor; "uygun" cevapların kaçının 5'ten fazla kart değeri yazdığı (kopya şüphesi).
   Eksik/adlı/kartsız cevaplarda karttan hiçbir değer geçmemeli.

    python lm/kart_kullanimi/denetle.py --veri out/kart_sohbet.jsonl
"""
import argparse
import itertools
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sablonlar import SORULAR, ADLI_SORULAR, KARTSIZ_SORULAR  # noqa: E402


def kelimeler(s):
    return set(re.sub(r"[^\w\s{}]", " ", s.lower()).split())


def sablon_denetimi(esik):
    sorun = 0
    for dil in ("tr", "en"):
        tum = [(c, s) for c in SORULAR for s in SORULAR[c][dil]]
        tum += [("adli", s) for s in ADLI_SORULAR[dil]] + [("kartsiz", s) for s in KARTSIZ_SORULAR[dil]]
        normal = Counter(" ".join(sorted(kelimeler(s))) for _, s in tum)
        tekrar = [k for k, v in normal.items() if v > 1]
        print(f"{dil}: {len(tum)} şablon, {len({s for _, s in tum})} farklı, {len(SORULAR)} konu + adlı + kartsız")
        for k in tekrar:
            print(f"  aynı kelimeler: {k}")
            sorun += 1
        for c in list(SORULAR) + ["adli", "kartsiz"]:
            grup = [s for cc, s in tum if cc == c]
            for a, b in itertools.combinations(grup, 2):
                ka, kb = kelimeler(a), kelimeler(b)
                j = len(ka & kb) / len(ka | kb)
                if j >= esik:
                    print(f"  benzer ({j:.2f}) [{c}]: {a!r} ~ {b!r}")
                    sorun += 1
    return sorun


def sayilar(metin):
    return {re.sub(r"[.,]", "", x) for x in re.findall(r"\d[\d.,]*", metin)}


def kart_degerleri(kart):
    k = json.loads(kart)
    d = k.pop("derived", {})
    k.pop("gaia", None)
    cikti = {}
    for ad, v in list(k.items()) + [("d." + a, b) for a, b in d.items()]:
        if isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) >= 1:
            s = re.sub(r"[.,]", "", f"{abs(v):.2f}".rstrip("0").rstrip("."))
            if len(s) >= 2:
                cikti[ad] = s
    return cikti


def veri_denetimi(yol):
    say = Counter()
    kopya = Counter()
    sizinti = []
    for satir in open(yol, encoding="utf-8"):
        o = json.loads(satir)
        say[o["durum"]] += 1
        if not o["kart"]:
            continue
        deg = kart_degerleri(o["kart"])
        gaia = json.loads(o["kart"])["gaia"]
        for m in o["mesajlar"][:1]:
            sy = sayilar(m["cevap"].replace(gaia, ""))
            gecen = [a for a, s in deg.items() if len(s) >= 3 and any(x.startswith(s) for x in sy)]
            if o["durum"] == "uygun":
                kopya[min(len(gecen), 6)] += 1
            elif m["konu"] in ("renk", "tayf"):  # renk yoksa BP-RP'nin neden yetmediğini söyler: beklenen
                continue
            elif o["durum"] in ("adli", "eksik") and gecen:
                sizinti.append((o["id"], o["durum"], m["konu"], gecen))
    print("durumlar:", dict(say))
    toplam = sum(kopya.values())
    print("uygun cevaplarda geçen kart değeri sayısı:", {k if k < 6 else "6+": f"%{100 * v / toplam:.1f}" for k, v in sorted(kopya.items())})
    print(f"adlı/eksik cevaplarda kart değeri geçen: {len(sizinti)}")
    for x in sizinti[:10]:
        print("  ", x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--veri")
    ap.add_argument("--esik", type=float, default=0.75)
    a = ap.parse_args()
    sorun = sablon_denetimi(a.esik)
    if a.veri:
        veri_denetimi(a.veri)
    sys.exit(1 if sorun else 0)


if __name__ == "__main__":
    main()
