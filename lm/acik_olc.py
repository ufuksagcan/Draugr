"""Kartsız açık uçlu sınav: 100 soru (olcum/acik_uclu_100.json), modelin kendi ilk cevabı. Cevaplar okunarak puanlanır:
doğru +1, ana cevap doğru ama yanlış ayrıntı var 0, yanlış −1, kaçamak 0."""
import json, os, sys
KOK = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KOK)
from ortak import CEVAP, SORU  # noqa: E402
from sohbet import Draugr  # noqa: E402

model, sp, cikti = sys.argv[1:4]
dr = Draugr(model, sp)
with open(cikti, "w", encoding="utf-8") as g:
    for i, s in enumerate(json.load(open(os.path.join(KOK, "olcum", "acik_uclu_100.json")))):
        c = dr._uret(dr.sp.encode(SORU + s + "\n" + CEVAP), 0.0, 400)
        g.write(json.dumps({"soru": s, "cevap": c, "bitti": dr.bitti}, ensure_ascii=False) + "\n")
        print(f"#{i + 1} {s}\n{c}{'' if dr.bitti else ' […yarım]'}\n", flush=True)
