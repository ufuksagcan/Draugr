"""Derlemi ve sohbetleri sözlükle sayılara çevirip eğitimin okuyacağı ikili dosyalara yazar.

    python lm/paketle.py --ham /content/ham --sohbet out/sohbet --sp veri/draugr_sp.model --cikti veri/

Çıktı (her kaynak için): <kaynak>_train.bin, <kaynak>_val.bin (uint16 parça kimlikleri, belgeler arasında
<eos>). Sohbetler için ayrıca sohbet_<bölüm>.mask (uint8: 1 = modelin öğreneceği cevap parçası) ve
sohbet_<bölüm>.idx (int64: her sohbetin başladığı yer). meta.json kaynak başına parça sayısını tutar.
"""
import argparse
import gzip
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import CEVAP, KART, SON, SORU  # noqa: E402

_sp = None


def _baslat(yol):
    global _sp
    import sentencepiece as spm
    _sp = spm.SentencePieceProcessor(model_file=yol)
    assert _sp.get_piece_size() <= 65535, "sözlük uint16'ya sığmıyor"


def _belgeler(metinler, val_her=100):
    """Bir grup belge → (train, val) parça dizileri; her val_her'inci belge doğrulamaya ayrılır."""
    ids = _sp.encode(metinler)
    eos = _sp.eos_id()
    tr, va = [], []
    for j, x in enumerate(ids):
        hedef = va if j % val_her == val_her - 1 else tr
        hedef.extend(x)
        hedef.append(eos)
    return np.asarray(tr, dtype=np.uint16), np.asarray(va, dtype=np.uint16)


def _sohbet(satirlar):
    """Bir grup sohbet → (parçalar, maske, başlangıçlar). Cevap ve <|son|> öğrenilir; kart ve soru öğrenilmez."""
    toks, mask, bas = [], [], []
    for line in satirlar:
        r = json.loads(line)
        bas.append(len(toks))
        # Kartsız sohbette (kart None) kart satırı yazılmaz; model doğrudan soruyla başlar.
        parcalar = [(f"{KART}{r['kart']}\n", 0)] if r.get("kart") else []
        for m in r["mesajlar"]:
            parcalar += [(f"{SORU}{m['soru']}\n{CEVAP}", 0), (f"{m['cevap']}{SON}", 1), ("\n", 0)]
        for metin, ogren in parcalar:
            ids = _sp.encode(metin)
            toks += ids
            mask += [ogren] * len(ids)
        toks.append(_sp.eos_id())
        mask.append(0)
    return np.asarray(toks, np.uint16), np.asarray(mask, np.uint8), np.asarray(bas, np.int64)


def gruplar(it, n):
    g = []
    for x in it:
        g.append(x)
        if len(g) == n:
            yield g
            g = []
    if g:
        yield g


def kaynak_paketle(yol, ad, cikti, havuz):
    ft, fv = open(os.path.join(cikti, f"{ad}_train.bin"), "wb"), open(os.path.join(cikti, f"{ad}_val.bin"), "wb")
    n = {"train": 0, "val": 0}

    def metinler():
        with gzip.open(yol, "rt", encoding="utf-8") as fh:
            for line in fh:
                yield json.loads(line)["text"]

    for tr, va in havuz.imap(_belgeler, gruplar(metinler(), 512), chunksize=1):
        tr.tofile(ft), va.tofile(fv)
        n["train"] += len(tr)
        n["val"] += len(va)
    ft.close(), fv.close()
    print(f"  {ad}: train {n['train'] / 1e6:.1f} M, val {n['val'] / 1e6:.2f} M parça", flush=True)
    return n


def sohbet_paketle(klasor, cikti, havuz, ad="sohbet"):
    n = {}
    for bolum in ("train", "val", "test"):
        yol = os.path.join(klasor, bolum + ".jsonl")
        if not os.path.exists(yol):
            continue
        ft = open(os.path.join(cikti, f"{ad}_{bolum}.bin"), "wb")
        fm = open(os.path.join(cikti, f"{ad}_{bolum}.mask"), "wb")
        basl, kayma = [], 0
        with open(yol, encoding="utf-8") as fh:
            for t, m, b in havuz.imap(_sohbet, gruplar(fh, 1024), chunksize=1):
                t.tofile(ft), m.tofile(fm)
                basl.append(b + kayma)
                kayma += len(t)
        ft.close(), fm.close()
        (np.concatenate(basl) if basl else np.zeros(0, np.int64)).tofile(os.path.join(cikti, f"{ad}_{bolum}.idx"))
        n[bolum] = kayma
        print(f"  {ad} {bolum}: {kayma / 1e6:.1f} M parça", flush=True)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ham", required=True)
    ap.add_argument("--sohbet", default="", help="sohbet_verisi.py çıktısı; yalnız düz metin paketlenecekse boş")
    ap.add_argument("--sp", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--sohbet_ek", action="append", default=[], metavar="AD=KLASOR",
                    help="ek sohbet kaynağı (ör. sohbet_kart=out/sohbet_kart): AD_<bölüm>.bin/.mask/.idx; egit.py "
                         "bunları kategori başına doğrulama kaybı için okur (ortak.SOHBET_DOGRULAMA_EK)")
    ap.add_argument("--isci", type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(a.cikti, exist_ok=True)
    meta_yol = os.path.join(a.cikti, "meta.json")
    meta = json.load(open(meta_yol)) if os.path.exists(meta_yol) else {}
    with Pool(a.isci, initializer=_baslat, initargs=(a.sp,)) as havuz:
        for f in sorted(os.listdir(a.ham)):
            if f.endswith(".jsonl.gz"):
                ad = f[: -len(".jsonl.gz")]
                meta[ad] = kaynak_paketle(os.path.join(a.ham, f), ad, a.cikti, havuz)
                json.dump(meta, open(meta_yol, "w"), indent=1)
        if a.sohbet:
            meta["sohbet"] = sohbet_paketle(a.sohbet, a.cikti, havuz)
        for ek in a.sohbet_ek:
            ad, klasor = ek.split("=", 1)
            meta[ad] = sohbet_paketle(klasor, a.cikti, havuz, ad)
    import hashlib
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=a.sp)
    meta["_sozluk"] = sp.get_piece_size()
    meta["_sp_md5"] = hashlib.md5(open(a.sp, "rb").read()).hexdigest()  # eğitim aynı sözlükle mi, denetlemek için
    json.dump(meta, open(meta_yol, "w"), indent=1)
    top = sum(v.get("train", 0) for k, v in meta.items() if not k.startswith("_") and isinstance(v, dict))
    print(f"Toplam eğitim parçası: {top / 1e6:.0f} M")


if __name__ == "__main__":
    main()
