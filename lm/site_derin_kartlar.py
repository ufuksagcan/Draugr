"""Sitenin derin gök ve kompakt cisim kartları için Draugr girdisi (LichSpec web/data/draugr_derin.json).

Eğitimde bu cisimlerin kartı data/narrate_deep.js'in olgularından kurulur (iki dildeki adlar, anlatımın andığı
kaynaklar, sohbet2.py'nin eklediği alanlar). Site tek dilde çalıştığı için bunları kendisi aynen kuramaz; kartlar
burada eğitimdekiyle aynı yoldan üretilip cisim kimliğiyle yazılır:

    python lm/site_derin_kartlar.py <LichSpec>/web/data/draugr_derin.json
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import derin_sohbet as DS  # noqa: E402
import sohbet2  # noqa: E402
import sohbet_verisi as SV  # noqa: E402


def main(cikti, derin=os.path.join(sohbet2.KOK, "veri", "derin", "kartlar.jsonl.gz")):
    rng = random.Random(0)
    out = {}
    for kart in DS.oku(derin):
        sohbet2.kart_hazirla(kart, None, rng, 0)
        out[kart["id"]] = SV.kart_girdisi(kart["facts"])[0]
    with open(cikti, "w", encoding="utf-8") as f:
        json.dump({"meta": {"kaynak": "Draugr reposu lm/site_derin_kartlar.py (data/narrate_deep.js olguları)",
                            "anahtar": "dso:<OpenNGC kimliği> ya da cmp:<kompakt cisim kimliği>"},
                   "kart": out}, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{len(out)} kart yazıldı", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1])
