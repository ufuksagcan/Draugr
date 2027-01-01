"""Draugr astronomi ön eğitim verisi, 3. aşama: açık lisanslı İngilizce kitap ve Vikipedi metnini Türkçeye çevirir.

    python lm/astro_2_5b/astro_cevir_tr.py --is IS --kaynaklar libretexts,pressbooks,doab,wiki_en \
        --hedef_token 5000000 --gpu 0 --parca 0/2

Model: Helsinki-NLP/opus-mt-tc-big-en-tr (CC BY 4.0), CTranslate2'ye çevrilip int8_float16 çalışır
(yoksa transformers fp16). Girdi `final/<kaynak>.jsonl.gz` (fastText'ten ve tekilleştirmeden geçmiş İngilizce),
çıktı `ceviri/ceviri_<kaynak>.<parca>.jsonl.gz`; birleştirme ve Türkçe süzgeç `astro_ft.py` ile yapılır.

Çeviri denetimi, cümle başına:
  - çıktı Türkçe mi (fastText lid, 40 karakterden uzun cümlelerde),
  - uzunluk oranı 0,5–2,0 arası mı,
  - sayılar korunmuş mu (ondalık ayracı farkı yok sayılır),
  - aynı kelime/üçlü tekrar döngüsü var mı, çevrilmeden kopyalanmış mı.
Bir belgede cümlelerin %10'undan fazlası düşerse belge atılır; daha azsa yalnızca düşen cümleler çıkarılır.
"""
import argparse
import gzip
import json
import os
import re
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import temizlik as T  # noqa: E402

MODEL = "Helsinki-NLP/opus-mt-tc-big-en-tr"
LISANS_EK = " · makine çevirisi: opus-mt-tc-big-en-tr (CC BY 4.0)"
CUMLE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(])")
SAYI = re.compile(r"\d[\d.,]*\d|\d")


def cumlelere_bol(paragraf):
    parca = CUMLE.split(paragraf.strip())
    out = []
    for p in parca:
        # çok uzun cümleyi noktalı virgülden böl (model 512 parçayla sınırlı)
        if len(p) > 700:
            out.extend(x for x in re.split(r"(?<=;)\s+", p) if x)
        else:
            out.append(p)
    return [x for x in out if x.strip()]


def sayilar(s):
    return Counter(re.sub(r"[.,]", "", x) for x in SAYI.findall(s))


def denetle(kaynak, ceviri):
    if not ceviri.strip():
        return "bos"
    oran = len(ceviri) / max(1, len(kaynak))
    if len(kaynak) > 20 and not 0.5 <= oran <= 2.0:
        return "uzunluk"
    if sayilar(kaynak) != sayilar(ceviri):
        return "sayi"
    k = ceviri.lower().split()
    if any(k[i] == k[i + 1] == k[i + 2] == k[i + 3] for i in range(len(k) - 3)):
        return "tekrar"
    uc = Counter(" ".join(k[i:i + 3]) for i in range(len(k) - 2))
    if uc and uc.most_common(1)[0][1] >= 3:
        return "tekrar"
    if len(kaynak) > 40:
        if ceviri.strip() == kaynak.strip():
            return "kopya"
        d, p = T.dil_bul(ceviri)
        if d != "tr" or p < 0.5:
            return "dil"
    return ""


class Cevirmen:
    def __init__(self, gpu, is_k):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.ct2 = None
        try:
            import ctranslate2
            yol = os.path.join(is_k, "_ct2_opus_en_tr")
            if not os.path.exists(os.path.join(yol, "model.bin")):
                ctranslate2.converters.TransformersConverter(MODEL).convert(yol, quantization="int8_float16",
                                                                             force=True)
            if gpu < 0:                       # CPU: int8, tüm çekirdekler
                self.ct2 = ctranslate2.Translator(yol, device="cpu", compute_type="int8",
                                                  intra_threads=os.cpu_count())
            else:
                self.ct2 = ctranslate2.Translator(yol, device="cuda", device_index=gpu, compute_type="int8_float16")
            deneme = self.tok.convert_ids_to_tokens(self.tok.encode("The star is bright."))
            self.ct2.translate_batch([deneme], beam_size=1)      # CUDA kitaplıkları yüklenebiliyor mu?
            print(f"CTranslate2 ({'CPU' if gpu < 0 else f'GPU {gpu}'}) hazır", flush=True)
        except Exception as e:
            import torch
            from transformers import AutoModelForSeq2SeqLM
            print(f"CTranslate2 yok ({e}); transformers fp16", flush=True)
            self.dev = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
            self.m = AutoModelForSeq2SeqLM.from_pretrained(MODEL).to(self.dev).eval()
            if self.dev != "cpu":
                self.m.half()

    def cevir(self, cumleler, batch=64, beam=3):
        sira = sorted(range(len(cumleler)), key=lambda i: len(cumleler[i]))
        out = [""] * len(cumleler)
        for b in range(0, len(sira), batch):
            idx = sira[b:b + batch]
            metin = [cumleler[i] for i in idx]
            if self.ct2 is not None:
                kaynak = [self.tok.convert_ids_to_tokens(self.tok.encode(t, truncation=True, max_length=400))
                          for t in metin]
                sonuc = self.ct2.translate_batch(kaynak, beam_size=beam, max_decoding_length=512,
                                                 repetition_penalty=1.1, max_batch_size=batch)
                ceviri = [self.tok.decode(self.tok.convert_tokens_to_ids(r.hypotheses[0]), skip_special_tokens=True)
                          for r in sonuc]
            else:
                import torch
                enc = self.tok(metin, return_tensors="pt", padding=True, truncation=True, max_length=400).to(self.dev)
                with torch.no_grad():
                    g = self.m.generate(**enc, num_beams=beam, max_new_tokens=512, repetition_penalty=1.1)
                ceviri = self.tok.batch_decode(g, skip_special_tokens=True)
            for i, c in zip(idx, ceviri):
                out[i] = c
        return out


def belge_cevir(cev, r, beam=3):
    paragraflar = [p for p in r["text"].split("\n\n") if p.strip()]
    cumle, yer = [], []
    for pi, p in enumerate(paragraflar):
        for c in cumlelere_bol(p):
            cumle.append(c)
            yer.append(pi)
    if not cumle:
        return None, Counter({"bos_belge": 1})
    ceviri = cev.cevir(cumle, beam=beam)
    neden = Counter()
    yeni = [[] for _ in paragraflar]
    for c, t, pi in zip(cumle, ceviri, yer):
        n = denetle(c, t)
        neden[n or "gecti"] += 1
        if not n:
            yeni[pi].append(t.strip())
    if neden["gecti"] < 0.9 * len(cumle):
        neden["belge_atildi"] += 1
        return None, neden
    return "\n\n".join(" ".join(p) for p in yeni if p), neden


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--is", dest="is_klasoru", required=True)
    ap.add_argument("--kaynaklar", default="libretexts,pressbooks,doab,wiki_en,arxiv_ozet")
    ap.add_argument("--hedef_token", type=int, default=5_000_000, help="bu süreç için en çok kaynak (EN) token")
    ap.add_argument("--sure_dk", type=float, default=600)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--parca", default="0/1", help="k/n: belgelerin k. dilimi (iki GPU için 0/2 ve 1/2)")
    ap.add_argument("--beam", type=int, default=3)
    ap.add_argument("--onceki", default="", help="daha önce çevrilmiş belgelerin dosyaları (glob); bunlar atlanır")
    a = ap.parse_args()
    k, n = map(int, a.parca.split("/"))
    import glob
    atla = set()
    for f in glob.glob(a.onceki) if a.onceki else []:
        for line in gzip.open(f, "rt", encoding="utf-8"):
            atla.add(json.loads(line)["id"][3:])          # "tr:" önekini at
    if atla:
        print(f"{len(atla):,} belge daha önce çevrilmiş, atlanacak", flush=True)
    T.lid_yukle()
    cev = Cevirmen(a.gpu, a.is_klasoru)
    os.makedirs(os.path.join(a.is_klasoru, "ceviri"), exist_ok=True)
    t0 = time.time()
    kaynak_tok = 0
    istat = Counter()
    # Kaynak başına eşit pay: kitaplar önce (küçükler), sonra Vikipedi.
    kaynaklar = a.kaynaklar.split(",")
    for ki, ad in enumerate(kaynaklar):
        yol = os.path.join(a.is_klasoru, "final", f"{ad}.jsonl.gz")
        if not os.path.exists(yol):
            print(f"[{ad}] {yol} yok, atlandı", flush=True)
            continue
        pay = (a.hedef_token - kaynak_tok) / (len(kaynaklar) - ki)
        harcanan = 0
        cikti = os.path.join(a.is_klasoru, "ceviri", f"ceviri_{ad}.{k}.jsonl.gz")
        with gzip.open(cikti, "wt", encoding="utf-8") as fo:
            for i, line in enumerate(gzip.open(yol, "rt", encoding="utf-8")):
                if i % n != k:
                    continue
                if harcanan >= pay or (time.time() - t0) / 60 > a.sure_dk:
                    break
                r = json.loads(line)
                if r["id"] in atla:
                    continue
                metin, neden = belge_cevir(cev, r, a.beam)
                istat.update(neden)
                harcanan += r.get("token", 0)
                if metin is None:
                    continue
                fo.write(json.dumps({"id": "tr:" + r["id"], "kaynak": f"ceviri_{ad}", "dil": "tr",
                                     "lisans": (r.get("lisans") or "") + LISANS_EK, "url": r.get("url"),
                                     "kaynak_p": r.get("p_astro", 0), "text": metin}, ensure_ascii=False) + "\n")
                istat[f"belge_{ad}"] += 1
        kaynak_tok += harcanan
        dk = (time.time() - t0) / 60
        print(f"[{ad}] {harcanan:,} EN token çevrildi; toplam {kaynak_tok:,} ({dk:.1f} dk, "
              f"{kaynak_tok / max(1e-9, dk * 60):.0f} token/sn) · {dict(istat)}", flush=True)
    json.dump({"kaynak_token": kaynak_tok, "sure_dk": (time.time() - t0) / 60, **istat},
              open(os.path.join(a.is_klasoru, "ceviri", f"istatistik.{k}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
