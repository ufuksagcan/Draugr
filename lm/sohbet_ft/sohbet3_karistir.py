"""sohbet3 eğitim setini kurar: 1B sohbet toplaması + kart seti + ön eğitim metninden tekrar payı.

Amaç: astronomi payı yüksek bir sohbet ince ayarı, ve model ön eğitimde öğrendiğini unutmasın diye
ön eğitim metninin bir kesiti de (cevap maskesi olmadan, düz metin olarak) eğitime karışır.

    python lm/sohbet_ft/sohbet3_karistir.py --toplama /tmp/sohbet/final \
        --kart /kaggle/input/draugr-karisik-sohbet-en --on /kaggle/input/draugr-astro-son2 --cikti /kaggle/working

Çıktı:
    <cikti>/sohbet/{train,val,test}.jsonl   paketle.py --sohbet girdisi (sohbet defterinin beklediği biçim)
    <cikti>/ham/astro_on.jsonl.gz           paketle.py --ham girdisi ({"text": ...}); egit.py'de "astro_on" kaynağı
    <cikti>/ozet.json

Karışım (eğitim bölümü):
    - toplamadaki astronomi soru-cevaplarının hepsi, --astro-tekrar kez
    - kart setinin hepsi (kartlı + kartsız), --kart-tekrar kez
    - toplamadaki genel soru-cevaplardan rastgele --genel-M milyon parça
    - ön eğitim metninden rastgele --tekrar-M milyon parça (ayrı dosya)
"""
import argparse
import glob
import gzip
import json
import os
import random
import zlib
from collections import Counter

KAR_TOKEN = 4.3  # İngilizcede karakter/parça (Draugr sözlüğü)


def oku(yol):
    if yol.endswith(".gz"):
        with gzip.open(yol, "rt", encoding="utf-8") as f:
            for l in f:
                yield json.loads(l)
    else:
        with open(yol, encoding="utf-8") as f:
            for l in f:
                yield json.loads(l)


def bul(klasor, bolum):
    for ad in (f"{bolum}.jsonl.gz", f"{bolum}.jsonl"):
        y = glob.glob(os.path.join(klasor, "**", ad), recursive=True)
        if y:
            return y[0]
    raise SystemExit(f"{klasor} içinde {bolum}.jsonl(.gz) yok")


def token(r):
    if r.get("token"):
        return r["token"]
    n = len(r.get("kart") or "") + sum(len(m["soru"]) + len(m["cevap"]) for m in r["mesajlar"])
    return int(n / KAR_TOKEN)


def sade(r, kaynak):
    return {"id": r["id"], "dil": r.get("dil", "en"), "tur": r.get("tur"), "durum": r.get("durum"),
            "kart": r.get("kart"), "mesajlar": r["mesajlar"], "kaynak": r.get("kaynak", kaynak)}


def on_metin_ornekle(klasor, hedef_token, cikti, rnd):
    dosyalar = sorted(glob.glob(os.path.join(klasor, "**", "final", "*.jsonl.gz"), recursive=True))
    if not dosyalar:
        raise SystemExit(f"{klasor} içinde final/*.jsonl.gz yok")
    # 1. geçiş: toplam karakter (json çözmeden, yalnız açarak)
    top = 0
    for y in dosyalar:
        d = zlib.decompressobj(31)
        with open(y, "rb") as f:
            while True:
                b = f.read(1 << 24)
                if not b:
                    break
                top += len(d.decompress(b))
    p = min(1.0, hedef_token * KAR_TOKEN / max(1, top))
    print(f"ön eğitim metni ~{top / KAR_TOKEN / 1e9:.2f}B parça, örnekleme oranı {p:.4f}", flush=True)
    say = Counter()
    with gzip.open(cikti, "wt", encoding="utf-8") as g:
        for y in dosyalar:
            ad = os.path.basename(y)[: -len(".jsonl.gz")]
            with gzip.open(y, "rt", encoding="utf-8") as f:
                satirlar = (l for l in f if rnd.random() < p)  # json yalnız seçilen satırda çözülür
                for l in satirlar:
                    r = json.loads(l)
                    t = r.get("text") or r.get("metin") or ""
                    if t:
                        g.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
                        say[ad] += int(len(t) / KAR_TOKEN)
    print("tekrar metni (M parça):", {k: round(v / 1e6, 1) for k, v in say.most_common()}, flush=True)
    return dict(say)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toplama", required=True, help="sohbet_topla.py final/ klasörü")
    ap.add_argument("--kart", required=True, help="draugr-karisik-sohbet-en (train/val/test.jsonl)")
    ap.add_argument("--on", default="", help="draugr-astro-son2 çıktısı (astro/final/*.jsonl.gz); boşsa tekrar metni yok")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--astro-tekrar", type=int, default=4)
    ap.add_argument("--kart-tekrar", type=int, default=3)
    ap.add_argument("--genel-M", type=float, default=200)
    ap.add_argument("--tekrar-M", type=float, default=100)
    ap.add_argument("--tohum", type=int, default=0)
    a = ap.parse_args()
    rnd = random.Random(a.tohum)
    os.makedirs(os.path.join(a.cikti, "sohbet"), exist_ok=True)
    os.makedirs(os.path.join(a.cikti, "ham"), exist_ok=True)
    ozet = {"ayar": vars(a)}

    for bolum in ("train", "val", "test"):
        toplama = [sade(r, "toplama") for r in oku(bul(a.toplama, bolum))]
        kart = [sade(r, "kart_seti") for r in oku(bul(a.kart, bolum)) if r.get("dil", "en") == "en"]
        astro = [r for r in toplama if r["tur"] == "astro"]
        genel = [r for r in toplama if r["tur"] != "astro"]
        rnd.shuffle(genel)
        if bolum == "train":
            sec, t = [], 0
            for r in genel:
                if t >= a.genel_M * 1e6:
                    break
                sec.append(r)
                t += token(r)
            satirlar = astro * a.astro_tekrar + kart * a.kart_tekrar + sec
        else:
            # doğrulama/test: astronominin hepsi, genelden astronomi kadar, kart setinin hepsi
            satirlar = astro + genel[: max(len(astro), 500)] + kart
        rnd.shuffle(satirlar)
        say = Counter()
        with open(os.path.join(a.cikti, "sohbet", f"{bolum}.jsonl"), "w", encoding="utf-8") as g:
            for r in satirlar:
                g.write(json.dumps(r, ensure_ascii=False) + "\n")
                k = "kart_seti" if r["kaynak"] == "kart_seti" else ("astro" if r["tur"] == "astro" else "genel")
                say[k] += token(r)
        t = sum(say.values())
        ozet[bolum] = {"satir": len(satirlar), "token_M": round(t / 1e6, 1),
                       **{f"{k}_pay": round(v / max(1, t), 3) for k, v in say.items()},
                       "tekil_astro_token_M": round(sum(token(r) for r in astro) / 1e6, 1)}
        print(bolum, ozet[bolum], flush=True)

    if a.on:
        ozet["tekrar_metni"] = on_metin_ornekle(a.on, a.tekrar_M * 1e6, os.path.join(a.cikti, "ham", "astro_on.jsonl.gz"), rnd)
    json.dump(ozet, open(os.path.join(a.cikti, "ozet.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
