"""Draugr astronomi ön eğitim verisi, 1. aşama: kaynakları indir, temizle, aday ve negatif örnekleri yaz.

    python lm/astro_2_5b/astro_veri_topla.py --is /kaggle/temp/astro --oran 0.01 \
        --arxiv_meta /kaggle/input/arxiv/arxiv-metadata-oai-snapshot.json

Kaynaklar (hepsi açık lisanslı; lisans her belgede `lisans` alanında):
  arxiv_tam   Common Pile arxiv_papers_filtered: yalnızca CC BY / CC BY-SA / CC0 makaleler, LaTeXML+Trafilatura metni.
              arXiv kataloğundan (Kaggle Cornell-University/arxiv) kategorisinde astro-ph geçenler aday olur.
  arxiv_ozet  Common Pile arxiv_abstracts_filtered: astro-ph özetleri (özetler CC0). Tam metni alınmış makalenin
              özeti seçim aşamasında atılır.
  libretexts, pressbooks, doab
              Common Pile kitap kaynakları (CC BY / CC BY-SA / CC0). Yalnızca 2000 ve sonrası. Bölüm bazında aday:
              astronomi terimi yoğun ya da kitabın konu/başlığı astronomi.
  wiki_en, wiki_tr
              Vikipedi 20231101 (CC BY-SA 4.0). Terim puanı ≥ 3 olan maddeler aday.

Aday dosyası astronomi olduğu kesin olmayan belgeleri de içerir; asıl karar `astro_ft.py`'deki fastText
süzgecinindir. Negatifler (astronomi dışı belgeler, astroloji) süzgecin eğitimi için ayrıca örneklenir.
Her kaynak bitince `durum.json`'a yazılır; aynı komut yeniden çalıştırılınca biten kaynak atlanır.
"""
import argparse
import glob
import gzip
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import temizlik as T  # noqa: E402

CP = "common-pile"
VIKI = "20231101"
NEG_SINIR = {"arxiv_tam": 6000, "arxiv_ozet": 6000, "libretexts": 4000, "pressbooks": 4000, "doab": 3000,
             "wiki_en": 12000, "wiki_tr": 12000}
ACIK = ("Creative Commons - Attribution -", "Creative Commons - Attribution Share-Alike",
        "Creative Commons Zero", "Public Domain", "CC BY", "CC0")


def lisans_acik(l):
    l = l or ""
    return l.startswith(ACIK) and "NonCommercial" not in l and "No Derivatives" not in l and "NoDerivatives" not in l


def yil_bul(s):
    m = re.findall(r"(19\d\d|20\d\d)", s or "")
    return int(m[0]) if m else None


# ---------------------------------------------------------------- indirme

def hf_dosyalar(repo, onek=""):
    from huggingface_hub import HfApi
    return sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset")
                  if f.startswith(onek) and (f.endswith(".gz") or f.endswith(".parquet")))


def hf_indir(repo, dosya, hedef):
    from huggingface_hub import hf_hub_download
    for d in range(5):
        try:
            return hf_hub_download(repo, dosya, repo_type="dataset", local_dir=hedef)
        except Exception as e:  # ağ kopması
            print(f"  indirme hatası ({e}); {d + 1}. yeniden deneme", flush=True)
            time.sleep(20 * (d + 1))
    raise RuntimeError(f"{repo}/{dosya} indirilemedi")


def secilecek_dosyalar(dosyalar, oran):
    """Oran < 1 ise dosyaların ilk ⌈oran·N⌉ tanesi ve onların içinden oran·N/⌈oran·N⌉ belge."""
    if oran >= 1:
        return dosyalar, 1.0
    k = max(1, math.ceil(oran * len(dosyalar)))
    return dosyalar[:k], min(1.0, oran * len(dosyalar) / k)


def jsonl_oku(yol):
    with gzip.open(yol, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


# ---------------------------------------------------------------- yazıcı

class Yazici:
    def __init__(self, is_k, kaynak):
        os.makedirs(os.path.join(is_k, "aday"), exist_ok=True)
        os.makedirs(os.path.join(is_k, "neg"), exist_ok=True)
        self.ad = os.path.join(is_k, "aday", kaynak + ".jsonl.gz")
        self.ng = os.path.join(is_k, "neg", kaynak + ".jsonl.gz")
        self.fa = gzip.open(self.ad + ".tmp", "wt", encoding="utf-8")
        self.fn = gzip.open(self.ng + ".tmp", "wt", encoding="utf-8")
        self.say = {"okunan": 0, "aday": 0, "neg": 0, "aday_karakter": 0, "elenen": {}}

    def aday(self, r):
        self.fa.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.say["aday"] += 1
        self.say["aday_karakter"] += len(r["text"])

    def neg(self, r):
        self.fn.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.say["neg"] += 1

    def ele(self, neden):
        self.say["elenen"][neden] = self.say["elenen"].get(neden, 0) + 1

    def kapat(self):
        self.fa.close()
        self.fn.close()
        os.replace(self.ad + ".tmp", self.ad)
        os.replace(self.ng + ".tmp", self.ng)
        return self.say


# ---------------------------------------------------------------- işçi

def _isle(is_):
    """(tur, kayit, kaynak, dil) → (tur, kayit|None, neden). tur: 'aday' | 'neg'."""
    tur, r, kaynak, dil = is_
    t, neden = T.temizle(r["text"], kaynak, dil)
    if t is None:
        # astroloji metni negatif olarak değerli: temizlenmeden kısaltılıp saklanır
        if neden == "astroloji" and tur == "neg":
            r["text"] = r["text"][:20000]
            r["etiket"] = "astroloji"
            return tur, r, ""
        return tur, None, neden
    r["text"] = t
    if tur == "aday":
        r["puan"] = T.astro_puani(t, dil)
    return tur, r, ""


def calistir(isler, yazici, cekirdek):
    with Pool(cekirdek, initializer=T.lid_yukle) as pool:
        for tur, r, neden in pool.imap_unordered(_isle, isler, chunksize=8):
            if r is None:
                yazici.ele(f"{tur}:{neden}")
            elif tur == "aday":
                yazici.aday(r)
            else:
                yazici.neg(r)


# ---------------------------------------------------------------- kaynaklar

def astro_kimlikler(meta_yol, is_k):
    """arXiv kataloğundan astro-ph geçen makaleler: kimlik → (kategoriler, birincil_mi)."""
    onbellek = os.path.join(is_k, "astro_ph_kimlik.tsv")
    if not os.path.exists(onbellek):
        print("arXiv kataloğu okunuyor…", flush=True)
        with open(meta_yol, encoding="utf-8") as fh, open(onbellek + ".tmp", "w") as fo:
            for line in fh:
                r = json.loads(line)
                c = r["categories"].split()
                if any(x.startswith("astro-ph") for x in c):
                    fo.write(f"{r['id']}\t{r['categories']}\t{int(c[0].startswith('astro-ph'))}\n")
        os.replace(onbellek + ".tmp", onbellek)
    d = {}
    for line in open(onbellek):
        k, c, b = line.rstrip("\n").split("\t")
        d[k] = (c, b == "1")
    print(f"astro-ph listesi: {len(d):,} makale", flush=True)
    return d


def arxiv(a, kaynak, astro):
    repo = f"{CP}/arxiv_papers_filtered" if kaynak == "arxiv_tam" else f"{CP}/arxiv_abstracts_filtered"
    dosyalar, ic_oran = secilecek_dosyalar(hf_dosyalar(repo), a.oran)
    y = Yazici(a.is_klasoru, kaynak)
    rng = random.Random(1)
    for f in dosyalar:
        print(f"[{kaynak}] {f} (belge oranı {ic_oran:.3f})", flush=True)
        yol = hf_indir(repo, f, os.path.join(a.is_klasoru, "_indir"))

        def isler():
            n_neg = 0
            for r in jsonl_oku(yol):
                y.say["okunan"] += 1
                if not T.ornekte_mi(r["id"], ic_oran):
                    continue
                lis = r.get("metadata", {}).get("license", "")
                if not lisans_acik(lis):
                    y.ele("lisans")
                    continue
                kayit = {"id": r["id"], "kaynak": kaynak, "dil": "en", "lisans": lis,
                         "url": f"https://arxiv.org/abs/{r['id']}", "yil": yil_bul(r.get("created")),
                         "text": r["text"]}
                if r["id"] in astro:
                    kayit["kategori"], kayit["birincil"] = astro[r["id"]]
                    yield "aday", kayit, kaynak, "en"
                elif n_neg < NEG_SINIR[kaynak] / len(dosyalar) and rng.random() < 0.05:
                    n_neg += 1
                    yield "neg", kayit, kaynak, "en"
        calistir(isler(), y, a.cekirdek)
        os.remove(yol)
    return y.kapat()


KITAP_KONU = re.compile(r"astronom|astrophys|cosmolog|planetary science|space science|solar system", re.I)


def kitap(a, kaynak):
    repo = f"{CP}/{kaynak}_filtered"
    oran = a.oran if kaynak == "doab" else a.kitap_oran
    dosyalar, ic_oran = secilecek_dosyalar(hf_dosyalar(repo), oran)
    y = Yazici(a.is_klasoru, kaynak)
    rng = random.Random(2)
    for f in dosyalar:
        print(f"[{kaynak}] {f} (belge oranı {ic_oran:.3f})", flush=True)
        yol = hf_indir(repo, f, os.path.join(a.is_klasoru, "_indir"))

        def isler():
            n_neg = 0
            for r in jsonl_oku(yol):
                y.say["okunan"] += 1
                m = r.get("metadata", {})
                kitap_id = m.get("book_url") or m.get("book_id") or m.get("url") or r["id"]
                if not T.ornekte_mi(kitap_id, ic_oran):
                    continue
                if not lisans_acik(m.get("license")):
                    y.ele("lisans")
                    continue
                yil = yil_bul(r.get("created"))
                if yil is None or yil < 2000:
                    y.ele("yil<2000")
                    continue
                t = r["text"]
                kayit = {"id": r["id"], "kaynak": kaynak, "dil": "en", "lisans": m.get("license"),
                         "url": m.get("url") or r["id"], "yil": yil, "baslik": m.get("title", ""),
                         "kitap": str(kitap_id), "text": t}
                konu = " ".join(str(m.get(k, "")) for k in ("subject", "title", "book_url")) + " " + r["id"]
                kitap_astro = bool(KITAP_KONU.search(konu))
                p = T.astro_puani(t, "en")
                if kitap_astro or p >= 5:
                    kayit["kitap_astro"] = kitap_astro
                    yield "aday", kayit, kaynak, "en"
                elif n_neg < NEG_SINIR[kaynak] / len(dosyalar) and (p <= 2 and rng.random() < 0.1 or
                                                                    T.astroloji_mi(t, "en")):
                    n_neg += 1
                    yield "neg", kayit, kaynak, "en"
        calistir(isler(), y, a.cekirdek)
        os.remove(yol)
    return y.kapat()


def wiki(a, dil):
    import pyarrow.parquet as pq
    kaynak = f"wiki_{dil}"
    repo = "wikimedia/wikipedia"
    dosyalar, ic_oran = secilecek_dosyalar(hf_dosyalar(repo, f"{VIKI}.{dil}/"),
                                           a.oran if dil == "en" else a.wiki_tr_oran)
    y = Yazici(a.is_klasoru, kaynak)
    rng = random.Random(3)
    lis = "CC BY-SA 4.0 (Vikipedi)"
    for f in dosyalar:
        print(f"[{kaynak}] {f} (belge oranı {ic_oran:.3f})", flush=True)
        yol = hf_indir(repo, f, os.path.join(a.is_klasoru, "_indir"))

        def isler():
            n_neg = 0
            pf = pq.ParquetFile(yol)
            for rg in range(pf.num_row_groups):
                tab = pf.read_row_group(rg, columns=["id", "url", "title", "text"]).to_pylist()
                for r in tab:
                    y.say["okunan"] += 1
                    if not T.ornekte_mi(r["id"], ic_oran):
                        continue
                    baslik, t = r["title"], r["text"]
                    if len(t) < 500 or re.search(r"anlam ayrımı|disambiguation", baslik, re.I):
                        continue
                    kayit = {"id": f"{dil}:{r['id']}", "kaynak": kaynak, "dil": dil, "lisans": lis,
                             "url": r["url"], "baslik": baslik, "text": f"{baslik}\n\n{t}"}
                    p = T.astro_puani(baslik + "\n" + t, dil)
                    if p >= 3:
                        yield "aday", kayit, kaynak, dil
                    elif T.astroloji_mi(t, dil):
                        yield "neg", kayit, kaynak, dil
                    elif n_neg < NEG_SINIR[kaynak] / len(dosyalar) and rng.random() < 0.08:
                        n_neg += 1
                        kayit["etiket"] = "zor" if p >= 1 else "genel"
                        yield "neg", kayit, kaynak, dil
        calistir(isler(), y, a.cekirdek)
        os.remove(yol)
    return y.kapat()


# ---------------------------------------------------------------- Common Pile'ın diğer açık lisanslı alt kümeleri
# Hepsi Common Pile'ın "filtered" sürümü: belge başına lisansı denetlenmiş (CC BY, CC BY-SA, CC0, kamu malı).
# ad: (repo, dosya seçici, ön koşul)
GENEL = {
    "pes2o": "peS2o_filtered",            # açık erişimli makaleler (Semantic Scholar, oa_license CC BY/CC0…)
    "stackexchange": "stackexchange_filtered",  # astronomy / space / physics siteleri (CC BY-SA)
    "wikimedia": "wikimedia_filtered",    # Wikibooks, Wikiversity, Wikinews (Vikipedi ayrıca alınıyor)
    "youtube": "youtube_filtered",        # CC BY lisanslı YouTube videolarının dökümleri
    "cccc": "cccc_filtered",              # Common Crawl'da CC lisans etiketi taşıyan sayfalar
    "news": "news_filtered",              # CC BY haber siteleri
    "oercommons": "oercommons_filtered",  # açık ders malzemeleri
}
SE_SITE = {"astronomy.stackexchange.com": "hepsi", "space.stackexchange.com": "terim",
           "physics.stackexchange.com": "terim", "earthscience.stackexchange.com": "terim"}
# Stack Exchange dosyaları siteye göre sıralı: astronomy 0000'da, physics 0007'de, space 0010'da.
SE_DOSYA = ["stackexchange-dolma-0000.json.gz", "stackexchange-dolma-0007.json.gz", "stackexchange-dolma-0010.json.gz"]
WIKIMEDIA_AL = ("wikibooks", "wikiversity", "wikinews")


def _meta(r):
    m = r.get("metadata") or {}
    if isinstance(m, str):
        try:
            import ast
            m = ast.literal_eval(m)
        except Exception:
            m = {}
    return m


def genel(a, kaynak):
    repo = f"{CP}/{GENEL[kaynak]}"
    tum = hf_dosyalar(repo)
    if kaynak == "stackexchange":
        dosyalar, ic_oran = [f for f in tum if os.path.basename(f) in SE_DOSYA], 1.0
    elif kaynak in ("news", "oercommons"):
        dosyalar, ic_oran = tum, 1.0
    else:
        dosyalar, ic_oran = secilecek_dosyalar(tum, a.oran)
    y = Yazici(a.is_klasoru, kaynak)
    rng = random.Random(4)
    for f in dosyalar:
        print(f"[{kaynak}] {f} (belge oranı {ic_oran:.3f})", flush=True)
        yol = hf_indir(repo, f, os.path.join(a.is_klasoru, "_indir"))

        def isler():
            n_neg = 0
            for r in jsonl_oku(yol):
                y.say["okunan"] += 1
                m = _meta(r)
                if not T.ornekte_mi(r.get("id"), ic_oran):
                    continue
                t = r.get("text") or ""
                if len(t) < 500:
                    continue
                lis = m.get("license") or m.get("oa_license") or ""
                if kaynak == "pes2o":
                    lis = {"CCBY": "CC BY", "CC0": "CC0", "CCBYSA": "CC BY-SA", "PUBLICDOMAIN": "Public Domain"}.get(
                        lis, lis)
                elif kaynak == "cccc":
                    lis = "CC (Common Crawl sayfasının kendi CC etiketi; Common Pile cccc)"
                if kaynak != "cccc" and not lisans_acik(lis):
                    y.ele("lisans")
                    continue
                url = m.get("url") or m.get("oa_url") or r.get("id")
                baslik = r.get("title") or ""
                ana = r.get("source", "")
                if kaynak == "wikimedia" and not any(w in ana for w in WIKIMEDIA_AL):
                    continue
                if kaynak == "youtube":
                    t = f"{baslik}\n\n{t}"
                site = m.get("site", "")
                if kaynak == "stackexchange" and site not in SE_SITE:
                    continue
                d, _ = T.dil_bul(t[:2000])
                if d != "en":          # bu alt kümeler neredeyse tamamen İngilizce
                    continue
                site = m.get("site", "")
                kayit = {"id": f"{kaynak}:{site + ':' if site else ''}{r.get('id')}", "kaynak": kaynak,
                         "dil": d, "lisans": lis, "url": url, "yil": yil_bul(str(m.get("year") or r.get("created"))),
                         "baslik": baslik, "text": t}
                if site:
                    kayit["site"] = site
                p = T.astro_puani(t, d)
                aday = p >= 4 or (kaynak == "stackexchange" and SE_SITE.get(site) == "hepsi")
                if aday:
                    yield "aday", kayit, kaynak, d
                elif n_neg < 4000 / len(dosyalar) and (p <= 2 and rng.random() < 0.05 or T.astroloji_mi(t, d)):
                    n_neg += 1
                    yield "neg", kayit, kaynak, d
        calistir(isler(), y, a.cekirdek)
        os.remove(yol)
    return y.kapat()


# ---------------------------------------------------------------- Common Corpus (PleIAs) bilim koleksiyonları
# 10.000 karışık parke dosyası (~4,3 TB). Yalnız açık erişimli bilimsel metin alınır: OpenAlex (CC BY ağırlıklı),
# arXiv ve Open-Science-Pile; lisans CC BY / CC BY-SA / CC0 / kamu malı; tarih 2000 ve sonrası; İngilizce/Türkçe.
CC_REPO = "PleIAs/common_corpus"
CC_KOLEKSIYON = {"OpenAlex", "arXiv", "Open-Science-Pile"}
CC_LISANS = {"CC-By", "CC-By-SA", "CC0", "Public Domain"}
CC_DIL = {"English": "en", "Turkish": "tr"}


def ccorpus(a):
    import pyarrow.parquet as pq
    tum = hf_dosyalar(CC_REPO, "common_corpus_")
    k, n = map(int, a.cc_dilim.split("/"))
    dilim = tum[k::n]
    if a.oran < 1:                       # dilimin içinden eşit aralıklı dosyalar
        adim = max(1, round(1 / a.oran))
        dilim = dilim[::adim]
    dilim = dilim[a.cc_atla:]
    bitis = time.time() + a.cc_sure_dk * 60 if a.cc_sure_dk else None
    print(f"[ccorpus] {len(tum):,} dosyanın {len(dilim):,} tanesi işlenecek (dilim {a.cc_dilim}, oran {a.oran})",
          flush=True)
    y = {"en": Yazici(a.is_klasoru, "ccorpus"), "tr": Yazici(a.is_klasoru, "ccorpus_tr")}
    rng = random.Random(5)
    neg_sinir = {"en": 8000, "tr": 4000}
    n_neg = Counter()
    islenen = 0
    for i, f in enumerate(dilim):
        if bitis and time.time() > bitis:
            print(f"[ccorpus] süre doldu: {islenen} dosya işlendi; kalan için --cc_atla {a.cc_atla + islenen}",
                  flush=True)
            break
        islenen += 1
        t0 = time.time()
        yol = hf_indir(CC_REPO, f, os.path.join(a.is_klasoru, "_indir"))
        try:
            tab = pq.read_table(yol, columns=["identifier", "collection", "license", "language", "date", "title",
                                              "text"]).to_pylist()
        except Exception as e:
            print(f"  {f} okunamadı: {e}", flush=True)
            os.remove(yol)
            continue
        os.remove(yol)

        def isler():
            for r in tab:
                d = CC_DIL.get(r["language"])
                if d is None or r["collection"] not in CC_KOLEKSIYON:
                    continue
                y[d].say["okunan"] += 1
                if r["license"] not in CC_LISANS:
                    y[d].ele("lisans")
                    continue
                if r["date"] is not None and r["date"] < 2000:
                    y[d].ele("yil<2000")
                    continue
                t = r["text"] or ""
                if len(t) < 500:
                    continue
                kayit = {"id": f"cc:{r['identifier']}", "kaynak": "ccorpus" if d == "en" else "ccorpus_tr",
                         "dil": d, "lisans": f"{r['license']} (Common Corpus / {r['collection']})",
                         "url": r["identifier"], "yil": r["date"], "baslik": r.get("title") or "",
                         "koleksiyon": r["collection"], "text": t}
                p = T.astro_puani(t, d)
                if p >= 4:
                    yield "aday", kayit, "pes2o", d       # makale temizliği (başlık bloğu, kaynakça)
                elif n_neg[d] < neg_sinir[d] and p <= 2 and rng.random() < 0.01:
                    n_neg[d] += 1
                    yield "neg", kayit, "pes2o", d

        with Pool(a.cekirdek, initializer=T.lid_yukle) as pool:
            for tur, r, neden in pool.imap_unordered(_isle, isler(), chunksize=4):
                d = None if r is None else r["dil"]
                if r is None:
                    y["en"].ele(f"{tur}:{neden}")
                elif tur == "aday":
                    y[d].aday(r)
                else:
                    y[d].neg(r)
        del tab
        if i % 10 == 0:
            print(f"  [{i + 1}/{len(dilim)}] {f}: {time.time() - t0:.0f} sn · EN aday {y['en'].say['aday']:,} "
                  f"({y['en'].say['aday_karakter'] / 1e6:.0f} M kr) · TR aday {y['tr'].say['aday']:,}", flush=True)
    s_en, s_tr = y["en"].kapat(), y["tr"].kapat()
    return {"dosya": islenen, "dosya_toplam": len(dilim), "cc_atla": a.cc_atla, "en": s_en, "tr": s_tr, "okunan": s_en["okunan"] + s_tr["okunan"], "aday": s_en["aday"] + s_tr["aday"],
            "neg": s_en["neg"] + s_tr["neg"], "aday_karakter": s_en["aday_karakter"] + s_tr["aday_karakter"]}



# ---------------------------------------------------------------- arXiv PDF (açık lisanslı, Common Pile'da olmayan)

GCS = "https://storage.googleapis.com/arxiv-dataset"
CC_ARXIV = ("creativecommons.org/licenses/by/", "creativecommons.org/licenses/by-sa/",
            "creativecommons.org/publicdomain/zero/")
# Yayımlanmış sürümü CC BY olabilen astronomi dergileri (makale başına Crossref'ten doğrulanır)
DERGI_DOI = ("10.3847/", "10.1093/mnras", "10.1051/0004-6361", "10.21105/astro", "10.3389/fspas", "10.3390/universe",
             "10.3390/galaxies", "10.1007/s10509", "10.1007/s11214", "10.1007/s11207", "10.1016/j.icarus",
             "10.1017/pasa", "10.1093/pasj", "10.1002/asna", "10.1088/1674-4527", "10.1088/1475-7516",
             "10.1111/maps", "10.1016/j.pss", "10.1016/j.ascom", "10.1007/s41116", "10.1007/s10686",
             "10.1016/j.newast", "10.1029/20", "10.1007/s11038", "10.1088/1538-3873")


def cc_acik_mi(url):
    u = (url or "").lower()
    return any(x in u for x in CC_ARXIV)


def crossref_lisans(doi):
    """Yayımlanmış sürümün (vor) ya da kabul edilmiş metnin (am) CC BY/BY-SA/CC0 lisansı varsa URL'sini döndürür."""
    import requests
    for deneme in range(4):
        try:
            g = requests.get(f"https://api.crossref.org/works/{doi}",
                             headers={"User-Agent": "draugr-astro-corpus/0.1 (open-license check)"}, timeout=60)
            if g.status_code == 404:
                return None
            if g.status_code == 200:
                for l in g.json()["message"].get("license", []):
                    if cc_acik_mi(l.get("URL")) and l.get("content-version") in ("vor", "am", "unspecified", None):
                        return l["URL"]
                return None
        except Exception:
            pass
        time.sleep(2 * (deneme + 1))
    return None


def _crossref_isle(x):
    aid, doi = x
    return aid, doi, crossref_lisans(doi)


def _pdf_isle(r):
    import requests
    import fitz
    aid = r["id"]
    yymm = aid.split(".")[0]
    try:
        j = requests.get("https://storage.googleapis.com/storage/v1/b/arxiv-dataset/o",
                         params={"prefix": f"arxiv/arxiv/pdf/{yymm}/{aid}v", "fields": "items(name)"}, timeout=60).json()
        adlar = sorted((x["name"] for x in j.get("items", [])), key=lambda n: int(re.search(r"v(\d+)\.pdf$", n).group(1)))
        if not adlar:
            return "aday", None, "pdf_yok"
        b = requests.get(f"{GCS}/{adlar[-1]}", timeout=120).content
        with fitz.open(stream=b, filetype="pdf") as doc:
            if doc.page_count > 120:
                return "aday", None, "cok_uzun"
            r["text"] = "\n".join(p.get_text() for p in doc)
    except Exception as e:
        return "aday", None, f"pdf_hata:{type(e).__name__}"
    return _isle(("aday", r, "pes2o", "en"))       # PDF metni: makale temizliği


KOMSU = ("physics.space-ph", "gr-qc", "hep-ph", "nucl-th", "nucl-ex", "physics.plasm-ph", "physics.pop-ph",
         "physics.ed-ph", "physics.hist-ph", "physics.ins-det", "physics.geo-ph", "hep-ex")


def arxiv_pdf(a, kaynak="arxiv_pdf"):
    """arXiv'deki astro-ph makaleleri: arXiv lisansı CC BY/BY-SA/CC0 olan ya da yayımlanmış sürümü Crossref'e göre
    CC BY olan (AAS 2022+, MNRAS 2024+, A&A vb.), Common Pile'da (arxiv_tam) olmayanlar. Metin arXiv'in herkese açık
    GCS arşivindeki son PDF sürümünden."""
    from multiprocessing.pool import ThreadPool
    haric = set()
    for f in [f for g in filter(None, (a.arxiv_haric or "").split(",")) for f in glob.glob(g, recursive=True)]:
        for line in gzip.open(f, "rt", encoding="utf-8"):
            haric.add(json.loads(line)["id"])
    print(f"[arxiv_pdf] Common Pile'da olan {len(haric):,} makale atlanacak", flush=True)
    y = Yazici(a.is_klasoru, kaynak)
    komsu = kaynak == "arxiv_komsu"     # astro-ph dışı komşu alanlar: özet + başlıkta astronomi geçenler
    lisansli, dergi = [], []
    with open(a.arxiv_meta, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            c = r["categories"].split()
            astro_mu = any(x.startswith("astro-ph") for x in c)
            if "/" in r["id"] or astro_mu == komsu:
                continue
            if komsu and (not any(x in c for x in KOMSU) or
                          T.astro_puani(r.get("title", "") + " " + r.get("abstract", ""), "en") < 2):
                continue
            y.say["okunan"] += 1
            if r["id"] in haric:
                y.ele("common_pile_var")
                continue
            if not T.ornekte_mi(r["id"], a.oran):
                continue
            kayit = {"id": r["id"], "kaynak": kaynak, "dil": "en", "url": f"https://arxiv.org/abs/{r['id']}",
                     "yil": int("20" + r["id"][:2]), "baslik": r.get("title", "").replace("\n", " "),
                     "kategori": r["categories"], "birincil": c[0].startswith("astro-ph")}
            lis = r.get("license") or ""
            doi = (r.get("doi") or "").split()[0].lower() if r.get("doi") else ""
            if cc_acik_mi(lis):
                kayit["lisans"] = f"{lis} (arXiv)"
                lisansli.append(kayit)
            elif not komsu and doi.startswith(DERGI_DOI) and kayit["yil"] >= 2016:
                kayit["doi"] = doi
                dergi.append(kayit)
            else:
                y.ele("lisans")
    print(f"[arxiv_pdf] arXiv lisansı açık {len(lisansli):,}; dergi DOI'si Crossref'te denetlenecek {len(dergi):,}",
          flush=True)
    d_by = {k["id"]: k for k in dergi}
    n_cc = 0
    with ThreadPool(6) as tp:
        for aid, doi, lis in tp.imap_unordered(_crossref_isle, [(k["id"], k["doi"]) for k in dergi], chunksize=4):
            if lis:
                d_by[aid]["lisans"] = f"{lis} (yayımlanmış sürüm doi:{doi}; metin arXiv sürümünden)"
                lisansli.append(d_by[aid])
                n_cc += 1
            else:
                y.ele("dergi_lisans_kapali")
    print(f"[arxiv_pdf] Crossref: {n_cc:,} dergi makalesi CC lisanslı; toplam indirilecek {len(lisansli):,}", flush=True)
    t0 = time.time()
    with Pool(a.cekirdek * 2, initializer=T.lid_yukle) as pool:
        for i, (tur, r, neden) in enumerate(pool.imap_unordered(_pdf_isle, lisansli, chunksize=2)):
            if r is None:
                y.ele(neden)
            else:
                y.aday(r)
            if i % 2000 == 0:
                print(f"  [{i:,}/{len(lisansli):,}] {time.time() - t0:.0f} sn · aday {y.say['aday']:,} "
                      f"({y.say['aday_karakter'] / 1e6:.0f} M kr)", flush=True)
            if a.cc_sure_dk and time.time() - t0 > a.cc_sure_dk * 60:
                print("[arxiv_pdf] süre doldu", flush=True)
                pool.terminate()
                break
    return y.kapat()


DERGI_ISSN = ("1538-4357", "2041-8213", "1538-3881", "1538-4365", "2632-3338", "1538-3873", "2515-5172",
              "1365-2966", "1745-3933", "2752-8200", "1432-0746", "1432-0754", "2218-1997", "2075-4434",
              "2296-987X", "1448-6083", "2053-051X", "1475-7516", "1090-2643", "1572-9672", "1614-4961",
              "1573-093X", "1572-946X", "1572-9508", "1674-4527", "1521-3994", "2565-6120", "1873-5088",
              "2169-9100", "1945-5100", "2095-9273")


def _baslik_anahtar(t):
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())[:120]


def crossref_cc_dergi(issn, cursor_sinir=400):
    """Bir derginin 2000+ yayınlarından CC BY/BY-SA/CC0 lisanslıları: {doi: (baslik_anahtar, lisans)}."""
    import requests
    out, cursor = {}, "*"
    for _ in range(cursor_sinir):
        for deneme in range(5):
            try:
                g = requests.get("https://api.crossref.org/works", timeout=90,
                                 headers={"User-Agent": "draugr-astro-corpus/0.1 (open-license check)"},
                                 params={"filter": f"issn:{issn},from-pub-date:2000,has-license:true",
                                         "select": "DOI,title,license", "rows": 1000, "cursor": cursor})
                if g.status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(5 * (deneme + 1))
        else:
            break
        m = g.json()["message"]
        for it in m.get("items", []):
            for l in it.get("license", []):
                if cc_acik_mi(l.get("URL")) and l.get("content-version") in ("vor", "am", "unspecified", None):
                    out[it["DOI"].lower()] = (_baslik_anahtar((it.get("title") or [""])[0]), l["URL"])
                    break
        if not m.get("items") or not m.get("next-cursor"):
            break
        cursor = m["next-cursor"]
    return issn, out


def arxiv_dergi(a, kaynak="arxiv_dergi"):
    """Dergi sürümü CC lisanslı olup arXiv kaydında DOI'si eksik ya da önceki taramada denetlenmemiş astro makaleleri:
    Crossref'ten derginin CC listesi alınır, arXiv kataloğuyla DOI ya da başlıkla eşlenir, metin arXiv PDF'inden."""
    from multiprocessing.pool import ThreadPool
    haric = set()
    for f in [f for g in filter(None, (a.arxiv_haric or "").split(",")) for f in glob.glob(g, recursive=True)]:
        for line in gzip.open(f, "rt", encoding="utf-8"):
            haric.add(json.loads(line)["id"])
    print(f"[{kaynak}] önceden alınmış {len(haric):,} makale atlanacak", flush=True)
    cc_doi, cc_baslik = {}, {}
    with ThreadPool(4) as tp:
        for issn, d in tp.imap_unordered(crossref_cc_dergi, DERGI_ISSN):
            print(f"  Crossref {issn}: CC {len(d):,}", flush=True)
            for doi, (b, lis) in d.items():
                cc_doi[doi] = lis
                if len(b) >= 20:
                    cc_baslik[b] = (doi, lis)
    print(f"[{kaynak}] Crossref CC toplam {len(cc_doi):,} DOI", flush=True)
    y = Yazici(a.is_klasoru, kaynak)
    liste = []
    with open(a.arxiv_meta, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if "/" in r["id"] or r["id"] in haric:
                continue
            c = r["categories"].split()
            astro_mu = any(x.startswith("astro-ph") for x in c)
            doi = (r.get("doi") or "").split()[0].lower() if r.get("doi") else ""
            eslesme = None
            if doi in cc_doi:
                eslesme = (doi, cc_doi[doi], "doi")
            else:
                b = _baslik_anahtar(r.get("title", "").replace("\n", " "))
                if b in cc_baslik:
                    eslesme = (*cc_baslik[b], "baslik")
            if not eslesme:
                continue
            if not astro_mu and T.astro_puani(r.get("title", "") + " " + r.get("abstract", ""), "en") < 2:
                y.ele("astro_degil")
                continue
            y.say["okunan"] += 1
            y.say[f"eslesme_{eslesme[2]}"] = y.say.get(f"eslesme_{eslesme[2]}", 0) + 1
            if not T.ornekte_mi(r["id"], a.oran):
                continue
            liste.append({"id": r["id"], "kaynak": kaynak, "dil": "en", "url": f"https://arxiv.org/abs/{r['id']}",
                          "yil": int("20" + r["id"][:2]), "baslik": r.get("title", "").replace("\n", " "),
                          "kategori": r["categories"], "birincil": c[0].startswith("astro-ph"),
                          "lisans": f"{eslesme[1]} (yayımlanmış sürüm doi:{eslesme[0]}; metin arXiv sürümünden)"})
    print(f"[{kaynak}] indirilecek {len(liste):,} (doi {y.say.get('eslesme_doi', 0):,}, başlık {y.say.get('eslesme_baslik', 0):,})",
          flush=True)
    t0 = time.time()
    with Pool(a.cekirdek * 2, initializer=T.lid_yukle) as pool:
        for i, (tur, r, neden) in enumerate(pool.imap_unordered(_pdf_isle, liste, chunksize=2)):
            if r is None:
                y.ele(neden)
            else:
                r["kaynak"] = kaynak
                y.aday(r)
            if i % 2000 == 0:
                print(f"  [{i:,}/{len(liste):,}] {time.time() - t0:.0f} sn · aday {y.say['aday']:,} "
                      f"({y.say['aday_karakter'] / 1e6:.0f} M kr)", flush=True)
            if a.cc_sure_dk and time.time() - t0 > a.cc_sure_dk * 60:
                print(f"[{kaynak}] süre doldu", flush=True)
                pool.terminate()
                break
    return y.kapat()


# ---------------------------------------------------------------- ana

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--is", dest="is_klasoru", required=True)
    ap.add_argument("--oran", type=float, default=1.0, help="arXiv, DOAB ve İngilizce Vikipedi'nin işlenecek payı")
    ap.add_argument("--kitap_oran", type=float, default=1.0, help="LibreTexts ve Pressbooks payı (küçükler)")
    ap.add_argument("--wiki_tr_oran", type=float, default=1.0, help="Türkçe Vikipedi payı (küçük)")
    ap.add_argument("--arxiv_meta", help="arxiv-metadata-oai-snapshot.json (Kaggle: Cornell-University/arxiv)")
    ap.add_argument("--kaynaklar", default="arxiv_tam,arxiv_ozet,libretexts,pressbooks,doab,wiki_en,wiki_tr,"
                                           "pes2o,stackexchange,wikimedia,youtube,cccc,news,oercommons")
    ap.add_argument("--cekirdek", type=int, default=os.cpu_count())
    ap.add_argument("--cc_dilim", default="0/1", help="Common Corpus dosya dilimi k/n (paralel çekirdekler için)")
    ap.add_argument("--arxiv_haric", default="", help="arxiv_pdf: bu dosyalardaki (glob) arXiv kimlikleri atlanır")
    ap.add_argument("--cc_atla", type=int, default=0, help="dilimin ilk N dosyasını atla (yarım kalan dilimi sürdürmek)")
    ap.add_argument("--cc_sure_dk", type=float, default=0, help="Common Corpus için süre sınırı (dk), 0 = sınırsız")
    a = ap.parse_args()
    os.makedirs(a.is_klasoru, exist_ok=True)
    T.lid_yukle()
    durum_yol = os.path.join(a.is_klasoru, "durum.json")
    durum = json.load(open(durum_yol)) if os.path.exists(durum_yol) else {}
    astro = None
    for k in a.kaynaklar.split(","):
        if k in durum:
            print(f"[{k}] daha önce bitti, atlandı", flush=True)
            continue
        t0 = time.time()
        if k in ("arxiv_tam", "arxiv_ozet"):
            if astro is None:
                meta = a.arxiv_meta or next(iter(glob.glob("/kaggle/input/**/arxiv-metadata-oai-snapshot.json",
                                                           recursive=True)), None)
                astro = astro_kimlikler(meta, a.is_klasoru)
            s = arxiv(a, k, astro)
        elif k in ("libretexts", "pressbooks", "doab"):
            s = kitap(a, k)
        elif k in ("arxiv_pdf", "arxiv_komsu"):
            if not a.arxiv_meta:
                a.arxiv_meta = next(iter(glob.glob("/kaggle/input/**/arxiv-metadata-oai-snapshot.json", recursive=True)))
            s = arxiv_pdf(a, k)
        elif k == "arxiv_dergi":
            if not a.arxiv_meta:
                a.arxiv_meta = next(iter(glob.glob("/kaggle/input/**/arxiv-metadata-oai-snapshot.json", recursive=True)))
            s = arxiv_dergi(a, k)
        elif k == "ccorpus":
            s = ccorpus(a)
        elif k in GENEL:
            s = genel(a, k)
        elif k.startswith("wiki_"):
            s = wiki(a, k.split("_")[1])
        else:
            raise SystemExit(f"bilinmeyen kaynak {k}")
        s["sure_sn"] = round(time.time() - t0)
        durum[k] = s
        json.dump(durum, open(durum_yol, "w"), ensure_ascii=False, indent=1)
        print(f"[{k}] bitti: {json.dumps(s, ensure_ascii=False)}", flush=True)
    for k, s in durum.items():
        print(f"{k:12s} okunan {s['okunan']:>9,}  aday {s['aday']:>7,}  neg {s['neg']:>6,}  "
              f"aday karakter {s['aday_karakter'] / 1e6:8.1f} M", flush=True)


if __name__ == "__main__":
    main()
