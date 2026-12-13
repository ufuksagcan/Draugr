"""Sitenin (LichSpec web/js/draugr_kurallar.js) denetim kurallarını buradan üretir, elle kopyalanmaz.

Draugr'un sitede verdiği her cevap, eğitim verisinin geçtiği denetimle aynı denetimden geçmeli:
  - sayılar: data/verify.py (kartta ya da SABIT'te olmayan sayı yok);
  - konu, dil, "yok" cümleleri, konu dışı sorular: lm/denetim.py.
Bu betik denetim.py'nin kalıplarını ve sohbet2.py'nin SABIT metnini JavaScript'e yazar:

    python lm/site_kurallari.py <LichSpec>/web/js/draugr_kurallar.js
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import denetim as D  # noqa: E402
import sohbet2  # noqa: E402
import soru_eslestir as SE  # noqa: E402


def kalip(r):
    return {"src": r.pattern, "i": bool(r.flags & 2)}


def main(cikti):
    k = {
        "KIMYA": sorted(D.KIMYA),
        "KONULAR": [[ad, p, sorted(g)] for ad, p, g in D.KONULAR],
        "YOKLAR": [[p, sorted(g)] for p, g in D.YOKLAR],
        "GENEL": kalip(D.GENEL),
        "EN": sorted(D.EN), "TR": sorted(D.TR),
        "SELAM": kalip(D.SELAM), "YILDIZ": kalip(D.YILDIZ), "TAKIP": kalip(D.TAKIP), "KESIN_DISI": kalip(D.KESIN_DISI),
        "CEVAP": {d: {"selam": D.konu_disi(s, esitte=d), "disi": D.konu_disi(q, esitte=d)}
                  for d, s, q in (("tr", "Merhaba", "Hava nasıl?"), ("en", "Hello", "What's the weather like?"))},
        "SABIT": sohbet2.SABIT,
        "ELEMENT": D.ELEMENT, "ELEMENT_ESIK": D.ELEMENT_ESIK,
        # soru konusu (katlanmış, büyük/küçük harf duyarsız), cevaptaki konu izleri, eğitimdeki soru biçimleri
        "SORU_KONU": [[k, D.katla(p)] for k, p in D.SORU_KONU],
        "CEVAP_KONU": D.CEVAP_KONU, "KANONIK": D.KANONIK,
        # lm/soru_eslestir.py: niyet, kalıp soru, cevap konusu, kodla cevap için alan → konu (hepsi re.I)
        "SE": {"NIYETLER": [[ad, p.pattern] for ad, p in SE.NIYETLER], "KALIP": SE.KALIP,
               "CEVAP": {k: r.pattern for k, r in SE.CEVAP.items()}, "ATLA": SE.ATLA.pattern, "ANLAT": SE.ANLAT.pattern,
               "ALAN_KONU": SE.ALAN_KONU, "KOMSU": {k: sorted(v) for k, v in SE.KOMSU.items()},
               "RENK": SE.RENK, "EVRE": SE.EVRE, "KIYAS": SE.KIYAS.pattern},
    }
    with open(cikti, "w", encoding="utf-8") as f:
        f.write("// Üretildi: Draugr reposu, lm/site_kurallari.py (lm/denetim.py + lm/sohbet2.py SABIT). Elle değiştirmeyin.\n")
        f.write("(function (g) { g.DraugrKurallar = " + json.dumps(k, ensure_ascii=False) + "; })"
                "(typeof window !== \"undefined\" ? window : globalThis);\n")


if __name__ == "__main__":
    main(sys.argv[1])
