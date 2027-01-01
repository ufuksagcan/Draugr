"""Gerçek kullanıcı tarzı sorularla Draugr ölçümü (sitedeki ONNX modeliyle, sitedeki gibi 4 deneme).

    python lm/olcum/gercek_olc.py --onnx <LichSpec>/web/models/draugr.onnx [--konu_denetimi 1]

Ölçülen: uydurmasız mı (eski ölçüm), soruyu doğru konuda mı cevapladı (yeni), kartın tamamını mı döktü.
"""
import argparse, gzip, json, os, sys, time
import numpy as np
import onnxruntime as ort
import sentencepiece as spm
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK); sys.path.insert(0, os.path.join(os.path.dirname(KOK), "data"))
from ortak import CEVAP, KART, SON, SORU  # noqa: E402
from verify import check_numbers  # noqa: E402
import denetim as D  # noqa: E402
import sohbet2  # noqa: E402
import sohbet_verisi as SV  # noqa: E402
import zengin as Z  # noqa: E402

GEZEGEN = Z.gezegen_dizini()


class Model:
    def __init__(self, onnx, sp):
        o = ort.SessionOptions(); o.intra_op_num_threads = os.cpu_count()
        self.s = ort.InferenceSession(onnx, o)
        self.sp = spm.SentencePieceProcessor(model_file=sp)
        self.son = self.sp.piece_to_id(SON)
        self.rng = np.random.default_rng(0)

    def onek(self, kart, gecmis, soru):
        ids = self.sp.encode(f"{KART}{kart}\n")
        for q, c in gecmis:
            ids += self.sp.encode(f"{SORU}{q}\n{CEVAP}") + self.sp.encode(f"{c}{SON}") + self.sp.encode("\n")
        return ids + self.sp.encode(f"{SORU}{soru}\n{CEVAP}")

    def uret(self, ids, t, n=500):
        k = np.zeros((8, 1, 8, 0, 64), np.float32); v = k.copy()
        x = np.array([ids], np.int64); out = []
        for _ in range(n):
            logit, k, v = self.s.run(None, {"ids": x, "gecmis_k": k, "gecmis_v": v})
            l = logit[0]
            if t == 0:
                y = int(l.argmax())
            else:
                top = np.argpartition(-l, 40)[:40]; p = np.exp((l[top] - l[top].max()) / t); p /= p.sum()
                y = int(top[self.rng.choice(40, p=p)])
            if y == self.son:
                break
            out.append(y); x = np.array([[y]], np.int64)
        return self.sp.decode(out)


def hazirla(f):
    """Sitedeki gibi: kart zenginleştirmesi (lm/zengin.py, web/js/draugr_lm.js) sonra model girdisi."""
    Z.ek_alanlar(f, GEZEGEN)
    return SV.kart_girdisi(f)[0]


def kartlar():
    istek = {"Azha", "Betelgeuse", "Aldebaran"}
    out = {}
    for l in gzip.open(os.path.join(KOK, "veri/kartlar/test.jsonl.gz"), "rt"):
        k = json.loads(l)
        ad = k["facts"].get("name")
        if ad in istek and ad not in out:
            out[ad] = hazirla(k["facts"])
    for bolum in ("val", "train"):
        if len(out) >= 3:
            break
        for l in gzip.open(os.path.join(KOK, f"veri/kartlar/{bolum}.jsonl.gz"), "rt"):
            k = json.loads(l)
            ad = k["facts"].get("name")
            if ad in istek and ad not in out:
                out[ad] = hazirla(k["facts"])
    # bir de adsız Gaia yıldızı (yarıçap, kütle, yaş kartta)
    for l in gzip.open(os.path.join(KOK, "veri/kartlar/test.jsonl.gz"), "rt"):
        k = json.loads(l); f = k["facts"]
        if "name" not in f and f.get("rad") and f.get("mass") and f.get("age"):
            out["Gaia " + str(f.get("gaia"))] = hazirla(f)
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--sp", default=os.path.join(os.path.dirname(KOK), "model", "draugr_sp.model"))
    ap.add_argument("--konu_denetimi", type=int, default=1, help="denetleyici konu uyumunu da istesin mi")
    ap.add_argument("--kanonik", type=int, default=0, help="soru konusu açıksa modele eğitimdeki soru biçimi verilsin")
    ap.add_argument("--cikti", default="")
    a = ap.parse_args()
    m = Model(a.onnx, a.sp)
    S = json.load(open(os.path.join(os.path.dirname(__file__), "gercek_sorular.json"), encoding="utf-8"))
    kk = kartlar()
    print("kartlar:", list(kk))
    say = {"toplam": 0, "dogru_konu": 0, "dokme": 0, "cevapsiz": 0, "uydurmasiz": 0}
    kayit = []
    t0 = time.time()

    def sor(kart, gecmis, q, dl, beklenen):
        f = json.loads(kart)
        c, ok = None, False
        yildiz = "kind" not in f and "kaynak" not in f
        mq = D.kanonik_soru(q, dl, yildiz) if a.kanonik else q
        for i in range(4):
            c = D.ozet_duzelt(m.uret(m.onek(kart, gecmis, mq), 0 if i == 0 else 0.7), f)
            ned = check_numbers(c, f, sohbet2.SABIT) + D.sorunlar(c, q, f, dl)
            if a.konu_denetimi and yildiz:
                ned += D.konu_sorunlari(c, q)
            if not ned:
                ok = True
                break
        if not ok:
            c = "Bu soruya kartla doğrulanmış bir cevap üretemedim." if dl == "tr" else "I couldn't produce an answer that the card supports."
        var = D.cevap_konulari(c)
        dogru = ok and (len(var) >= 3 if beklenen == "anlat" else beklenen in var)
        dokme = ok and beklenen != "anlat" and len(var - {beklenen}) >= 3
        return c, ok, dogru, dokme

    for ad, kart in kk.items():
        for dl in ("tr", "en"):
            for konu, qs in S[dl].items():
                for q in qs:
                    c, ok, dogru, dokme = sor(kart, [], q, dl, konu)
                    say["toplam"] += 1; say["uydurmasiz"] += ok; say["cevapsiz"] += (not ok)
                    say["dogru_konu"] += dogru; say["dokme"] += dokme
                    kayit.append({"kart": ad, "soru": q, "konu": konu, "cevap": c, "gecti": ok, "dogru_konu": dogru, "dokme": dokme})
                    if not dogru:
                        print(f"✗ [{ad}] {q!r} → {c[:160]!r}", flush=True)
    # UFUK'un konuşması, geçmişle
    for ad in ("Azha",):
        if ad not in kk:
            continue
        g = []
        for q in S["konusma"][0]:
            c, ok, _, _ = sor(kk[ad], g, q, "tr", D.soru_konusu(q) or "?")
            print(f"[konuşma {ad}] > {q}\n{c}\n", flush=True)
            g.append((q, c))
    T = say["toplam"]
    print(f"\n{T} soru ({len(kk)} kart, {time.time() - t0:.0f} sn)")
    print(f"  doğru konuda cevap:            %{100 * say['dogru_konu'] / T:.1f}")
    print(f"  kartın tamamını döktü:         %{100 * say['dokme'] / T:.1f}")
    print(f"  cevap üretemedi (4 deneme):    %{100 * say['cevapsiz'] / T:.1f}")
    if a.cikti:
        json.dump(kayit, open(a.cikti, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
