"""Draugr astronomi ön eğitim verisi, 2. aşama: fastText astronomi süzgeci (İngilizce ve Türkçe ayrı) ve seçim.

İnceleme döngüsü (örnekler temiz olana kadar tekrarlanır):

    python lm/astro_2_5b/astro_ft.py etiket --is IS --dil en      # etiketli örnekler (+ duzeltme_en.tsv)
    python lm/astro_2_5b/astro_ft.py egit   --is IS --dil en      # ft_en.bin, doğrulama isabet/kapsama
    python lm/astro_2_5b/astro_ft.py puanla --is IS --dil en      # her aday belgeye P(astro)
    python lm/astro_2_5b/astro_ft.py incele --is IS --dil en      # kaynak başına tutulan/atılan örnekler (md)
    # → örnekler okunur; yanlış etiketler duzeltme_<dil>.tsv'ye (kimlik<TAB>astro|diger), eşikler esik.json'a
    python lm/astro_2_5b/astro_ft.py sec    --is IS               # eşik + tekilleştirme + token sayımı → final/

`esik.json`: {"en": {"varsayilan": 0.5, "arxiv_tam": 0.4, …}, "tr": {…}}
"""
import argparse
import glob
import gzip
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import temizlik as T  # noqa: E402

POZ, NEG = "__label__astro", "__label__diger"
KELIME = re.compile(r"\w+", re.UNICODE)
# Tekilleştirmede öncelik: önce gelen kalır.
ONCELIK = ["libretexts", "pressbooks", "doab", "oercommons", "wiki_en", "wikimedia", "wiki_tr", "arxiv_tam", "arxiv_pdf", "arxiv_dergi", "arxiv_komsu", "pes2o",
           "arxiv_ozet", "stackexchange", "news", "youtube", "cccc", "web_en",
           "ceviri_libretexts", "ceviri_pressbooks", "ceviri_doab", "ceviri_wiki_en"]
PARCA = 300  # kelime


def oku(yol):
    if not os.path.exists(yol):
        return
    with gzip.open(yol, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def ft_metin(metin, dil):
    if dil == "tr":
        metin = metin.replace("I", "ı").replace("İ", "i")
    return KELIME.findall(metin.lower())


def parcalar(metin, dil, en_cok=6):
    k = ft_metin(metin, dil)
    if len(k) <= PARCA:
        return [" ".join(k)]
    n = min(en_cok, len(k) // PARCA)
    adim = (len(k) - PARCA) / max(1, n - 1)
    return [" ".join(k[int(i * adim): int(i * adim) + PARCA]) for i in range(n)]


def dosyalar(is_k, klasor, dil):
    out = []
    for yol in sorted(glob.glob(os.path.join(is_k, klasor, "*.jsonl.gz"))):
        ad = os.path.basename(yol)[: -len(".jsonl.gz")]
        if (dil == "tr") == (ad.endswith("_tr") or ad.startswith("ceviri")):
            out.append((ad, yol))
    return out


def duzeltmeler(is_k, dil):
    yol = os.path.join(is_k, f"duzeltme_{dil}.tsv")
    d = {}
    if os.path.exists(yol):
        for line in open(yol, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2 and not line.startswith("#"):
                d[p[0]] = p[1].strip()
    return d


# ---------------------------------------------------------------- 1. etiket

# Astronomi terimi geçen ama konusu kurgu/medya olan sayfalar (bilimkurgu dizisi, film, oyun, albüm…): zor negatif.
KURGU = {
    "en": re.compile(r"\b(film|movie|television series|tv series|episode|novel|video game|album|song|comic book|"
                     r"fictional|science fiction|anime|manga|rock band|rapper|singer|footballer|football club|"
                     r"racehorse|role-playing game|board game|novella|short story|musical|soundtrack)s?\b", re.I),
    "tr": re.compile(r"\b(film\b|filmi|filmdir|televizyon dizi|tv dizi|animasyon dizi|bilimkurgu dizi|roman\b|romanı|"
                     r"video oyun|bilgisayar oyun|oyun serisi|albüm|şarkı|çizgi roman|kurgusal|bilimkurgu|bilim kurgu|"
                     r"anime|manga|müzik grubu|futbolcu|futbol kulübü|yarış atı|müzikal|öyküsü|senaryo|oyuncu)", re.I),
}


SERI = re.compile(r"Stargate|Yıldız Geçidi|Star Trek|Uzay Yolu|Star Wars|Yıldız Savaşları|Doctor Who|Goa'uld|"
                  r"Battlestar|Babylon 5|Farscape|Marvel|DC Comics|Warhammer|Dune\b|Transformers", re.I)


def kurgu_mu(r, dil):
    t = r["text"]
    bas = t[len(r.get("baslik") or ""):][:350]
    b = r.get("baslik") or ""
    if r["kaynak"] == "cccc":      # wiki/oyun sayfaları: ilk 1500 karakter
        bas = t[:1500]
    return r["kaynak"].startswith(("wiki_", "cccc")) and bool(KURGU[dil].search(bas + " " + b) or
                                                             SERI.search(bas + " " + b) or
                                                             re.search(r"Mario|StrategyWiki|wiki the video game|"
                                                                       r"Bible Verses|Futurama", bas))


# Maddenin ilk cümlesi konuyu söyler: gökbilimci, gözlemevi, teleskop, uzay sondası, gök cismi türü.
GIRIS_POZ = {
    "en": re.compile(r"\b(astronomers?|astrophysicists?|cosmologists?|planetary scientists?|observatory|telescope|"
                     r"space probe|spacecraft|space telescope|constellation|galaxy|nebula|star cluster|asteroid|"
                     r"minor planet|comet|exoplanet|binary star|variable star|supernova|impact crater|moon of|"
                     r"natural satellite|meteor shower|solar eclipse|lunar eclipse)\b", re.I),
    "tr": re.compile(r"(gökbilimci|astronom|astrofizikçi|kozmolog|gezegen bilimci|gözlemevi|teleskop|uzay sondası|"
                     r"uzay aracı|takımyıldız|gökada|galaksi|bulutsu|yıldız kümesi|asteroit|küçük gezegen|"
                     r"kuyruklu yıldız|ötegezegen|çift yıldız|değişen yıldız|süpernova|çarpma krateri|doğal uydu|"
                     r"meteor yağmuru|güneş tutulması|ay tutulması)", re.I),
}


AYLAR = ("Ocak|Şubat|Mart|Nisan|Mayıs|Haziran|Temmuz|Ağustos|Eylül|Ekim|Kasım|Aralık|January|February|March|April|"
         "May|June|July|August|September|October|November|December")
TARIH_BASLIK = re.compile(rf"^(\d{{1,2}} ({AYLAR})|({AYLAR}) \d{{1,2}}|\d{{1,4}}( BC| AD| MÖ)?|\d{{1,4}}'?(ler|lar|s))$")
# Anlam ayrımı sayfası: "X may refer to:" gibi iki noktayla biten kalıp (düz metindeki "may also refer to the time"
# maddeyi elemesin) ya da açık "anlam ayrımı / disambiguation" etiketi.
ANLAM = re.compile(r"(may (also )?refer to|şunlara? (atıfta bulunabilir|karşılık gelebilir)|anlamlarına gelebilir|"
                   r"şunları ifade eder)\s*:|anlam ayrımı|disambiguation", re.I)


def liste_mi(r):
    """Tarih/yıl sayfaları ve anlam ayrımı sayfaları: gök olayları geçse de konu astronomi değil."""
    if not r["kaynak"].startswith("wiki_"):
        return False
    return bool(TARIH_BASLIK.match((r.get("baslik") or "").strip()) or ANLAM.search(r["text"][:600]))


def giris(r):
    t = r["text"][len(r.get("baslik") or ""):].lstrip()
    return t[:300]


def poz_mu(r, dil):
    k = r["kaynak"]
    if kurgu_mu(r, dil) or T.astroloji_mi(r["text"], dil) or liste_mi(r):
        return False
    if k.startswith("wiki_") and GIRIS_POZ[dil].search(giris(r)):
        return True
    if k in ("arxiv_tam", "arxiv_ozet", "arxiv_pdf", "arxiv_dergi"):
        return r.get("birincil", False)
    if k in ("libretexts", "pressbooks", "doab"):
        return r.get("kitap_astro", False) and r.get("puan", 0) >= 4
    if k.startswith("wiki_"):
        return r.get("puan", 0) >= (6 if dil == "en" else 5)
    if k.startswith("ceviri_"):
        return r.get("kaynak_p", 0) >= 0.9
    if k == "stackexchange":
        return r.get("site") == "astronomy.stackexchange.com" and r.get("puan", 0) >= 4
    return False


def etiket(a):
    rng = random.Random(0)
    duz = duzeltmeler(a.is_klasoru, a.dil)
    poz, neg = defaultdict(list), defaultdict(list)
    for ad, yol in dosyalar(a.is_klasoru, "aday", a.dil) + dosyalar(a.is_klasoru, "ceviri", a.dil):
        for r in oku(yol):
            e = duz.get(r["id"])
            if e == "astro" or (e is None and poz_mu(r, a.dil)):
                poz[ad].append(r["text"])
            elif e == "diger":
                neg["duzeltme"].append(r["text"])
            elif kurgu_mu(r, a.dil):
                neg[f"{ad}:kurgu"].append(r["text"])
            elif liste_mi(r):
                neg[f"{ad}:liste"].append(r["text"])
    for ad, yol in dosyalar(a.is_klasoru, "neg", a.dil):
        for r in oku(yol):
            e = duz.get(r["id"])
            hedef = poz[ad] if e == "astro" else neg[f"{ad}:{r.get('etiket', 'genel')}"]
            hedef.append(r["text"])
    satir = []
    for grup, etk in ((poz, POZ), (neg, NEG)):
        for ad, metinler in grup.items():
            rng.shuffle(metinler)
            sinir = a.kaynak_basina if etk == POZ else a.neg_basina
            if ad == "duzeltme" or ad.endswith((":astroloji", ":kurgu", ":zor", ":liste")):
                sinir = 3 * a.kaynak_basina
            metinler = metinler[:sinir]
            print(f"  {etk[9:]:6s} {ad:28s} {len(metinler):6,} belge", flush=True)
            for t in metinler:
                ps = parcalar(t, a.dil)
                for p in rng.sample(ps, min(2, len(ps))):
                    if len(p) > 100:
                        satir.append(f"{etk} {p}")
    rng.shuffle(satir)
    yol = os.path.join(a.is_klasoru, f"ft_{a.dil}_ornek.txt")
    open(yol, "w", encoding="utf-8").write("\n".join(satir) + "\n")
    print(f"[{a.dil}] {len(satir):,} satır → {yol} (poz {sum(s.startswith(POZ) for s in satir):,})", flush=True)


# ---------------------------------------------------------------- 2. eğit

def ft_yukle(yol):
    import fasttext
    fasttext.FastText.eprint = lambda *a, **k: None
    return fasttext.load_model(yol)


def olasilik(model, metin_parca):
    sonuc = model.f.predict(metin_parca, 2, 0.0, "strict")
    for p, e in sonuc:
        if e == POZ:
            return min(1.0, float(p))
    return 0.0


def egit(a):
    import fasttext
    satir = open(os.path.join(a.is_klasoru, f"ft_{a.dil}_ornek.txt"), encoding="utf-8").read().splitlines()
    n_val = max(300, len(satir) // 10)
    tr = os.path.join(a.is_klasoru, f"ft_{a.dil}_train.txt")
    open(tr, "w", encoding="utf-8").write("\n".join(satir[n_val:]) + "\n")
    m = fasttext.train_supervised(input=tr, epoch=a.tur, lr=0.2, wordNgrams=2, dim=64, minCount=3,
                                  bucket=2_000_000, loss="softmax", thread=os.cpu_count(), verbose=0)
    yol = os.path.join(a.is_klasoru, f"ft_{a.dil}.bin")
    m.save_model(yol)
    gercek, ol = [], []
    for s in satir[:n_val]:
        e, metin = s.split(" ", 1)
        gercek.append(e == POZ)
        ol.append(olasilik(m, metin))
    print(f"[{a.dil}] doğrulama ({n_val:,} parça, poz {sum(gercek):,}):")
    for esik in (0.3, 0.5, 0.7, 0.8, 0.9):
        tp = sum(g and p >= esik for g, p in zip(gercek, ol))
        fp = sum((not g) and p >= esik for g, p in zip(gercek, ol))
        fn = sum(g and p < esik for g, p in zip(gercek, ol))
        print(f"   eşik {esik:.1f}: isabet {tp / max(1, tp + fp):.3f}  kapsama {tp / max(1, tp + fn):.3f}")
    print(f"→ {yol}")


# ---------------------------------------------------------------- 3. puanla

def belge_p(model, metin, dil):
    ps = parcalar(metin, dil)
    return sum(olasilik(model, p) for p in ps) / len(ps)


def puanla(a):
    m = ft_yukle(os.path.join(a.is_klasoru, f"ft_{a.dil}.bin"))
    os.makedirs(os.path.join(a.is_klasoru, "puan"), exist_ok=True)
    for ad, yol in dosyalar(a.is_klasoru, "aday", a.dil) + dosyalar(a.is_klasoru, "ceviri", a.dil):
        n = 0
        with open(os.path.join(a.is_klasoru, "puan", ad + ".tsv"), "w") as fo:
            for r in oku(yol):
                fo.write(f"{r['id']}\t{belge_p(m, r['text'], a.dil):.4f}\n")
                n += 1
        print(f"  {ad}: {n:,} belge puanlandı", flush=True)


def puanlar(is_k, ad):
    yol = os.path.join(is_k, "puan", ad + ".tsv")
    d = {}
    if os.path.exists(yol):
        for line in open(yol):
            k, p = line.rstrip("\n").split("\t")
            d[k] = float(p)
    return d


def esikler(is_k):
    yol = os.path.join(is_k, "esik.json")
    e = {"en": {"varsayilan": 0.5}, "tr": {"varsayilan": 0.5}}
    if os.path.exists(yol):
        for d, v in json.load(open(yol)).items():
            e.setdefault(d, {}).update(v)
    return e


def tut_mu(e, dil, ad, r, p):
    if ad == "cccc" and kurgu_mu(r, dil):
        return False
    return _tut_mu(e, dil, ad, r, p)


def _tut_mu(e, dil, ad, r, p):
    """Son karar. Vikipedi'de ilk cümlesi gökbilimci/gök cismi/gözlemevi diyen ve kurgu olmayan madde için eşik
    'giris_esik' (varsayılan 0.3); diğerleri kaynağın eşiği."""
    if liste_mi(r):
        return False
    if ad.startswith("wiki_") and not kurgu_mu(r, dil) and GIRIS_POZ[dil].search(giris(r)):
        return p >= e[dil].get("giris_esik", 0.4)
    return p >= esik_al(e, dil, ad, r)


def esik_al(e, dil, ad, r=None):
    """Kaynağın eşiği; arXiv'de birincil kategorisi astro-ph olan ve olmayan için ayrı ('arxiv_tam:birincil')."""
    if r is not None and r.get("site") and f"{ad}:{r['site']}" in e[dil]:
        return e[dil][f"{ad}:{r['site']}"]
    if r is not None and r.get("kategori"):
        anahtar = f"{ad}:{'birincil' if r.get('birincil') else 'capraz'}"
        if anahtar in e[dil]:
            return e[dil][anahtar]
    return e[dil].get(ad, e[dil]["varsayilan"])


# ---------------------------------------------------------------- 4. incele

def _ozet(r, p, n=700):
    t = r["text"]
    bas = t[:n].replace("\n", " ⏎ ")
    orta = t[len(t) // 2: len(t) // 2 + 300].replace("\n", " ⏎ ") if len(t) > 2 * n else ""
    ek = f" · kategori {r.get('kategori')}" if r.get("kategori") else ""
    return (f"**{r['id']}** · P={p:.3f} · terim {r.get('puan', '-')}{ek} · {len(t):,} kr · "
            f"{r.get('baslik') or r.get('url', '')}\n\n> {bas}" + (f"\n>\n> … {orta}" if orta else "") + "\n")


def incele(a):
    rng = random.Random(a.tohum)
    e = esikler(a.is_klasoru)
    klasor = os.path.join(a.is_klasoru, "inceleme", f"{a.dil}_{a.etiket}")
    os.makedirs(klasor, exist_ok=True)
    for ad, yol in dosyalar(a.is_klasoru, "aday", a.dil) + dosyalar(a.is_klasoru, "ceviri", a.dil):
        ps = puanlar(a.is_klasoru, ad)
        es = esik_al(e, a.dil, ad)
        kayit = [(r, ps.get(r["id"], 0.0)) for r in oku(yol)]
        tut = [x for x in kayit if tut_mu(e, a.dil, ad, x[0], x[1])]
        at = [x for x in kayit if not tut_mu(e, a.dil, ad, x[0], x[1])]
        yakin_ust = sorted(tut, key=lambda x: x[1])[: a.n]
        yakin_alt = sorted(at, key=lambda x: -x[1])[: a.n]
        hist = Counter(min(9, int(p * 10)) for _, p in kayit)
        with open(os.path.join(klasor, ad + ".md"), "w", encoding="utf-8") as fo:
            fo.write(f"# {ad} ({a.dil}) · eşik {es} · {len(kayit):,} aday → tutulan {len(tut):,}, atılan {len(at):,}\n\n")
            fo.write("Dağılım (P onluk): " + " ".join(f"{i / 10:.1f}:{hist[i]}" for i in range(10)) + "\n\n")
            for baslik, grup in (("Rastgele TUTULAN", rng.sample(tut, min(a.n, len(tut)))),
                                 ("Eşiğin hemen üstü (tutulan)", yakin_ust),
                                 ("Eşiğin hemen altı (atılan)", yakin_alt),
                                 ("Rastgele ATILAN", rng.sample(at, min(a.n, len(at))))):
                fo.write(f"## {baslik}\n\n")
                for r, p in grup:
                    fo.write(_ozet(r, p) + "\n")
        print(f"  {ad}: {len(tut):,}/{len(kayit):,} tutuldu (eşik {es}) → {klasor}/{ad}.md", flush=True)


# ---------------------------------------------------------------- 5. seç

def _say(metin):
    return T.token_say(metin)


def _mh_say(x):
    return x, T.minhash(x["text"]), T.token_say(x["text"])


def sec(a):
    from datasketch import MinHashLSH
    from multiprocessing import Pool
    e = esikler(a.is_klasoru)
    rapor = {"esik": e, "kaynak": {}}
    cikti = os.path.join(a.is_klasoru, "final")
    os.makedirs(cikti, exist_ok=True)
    tam_kimlik = set()
    for ad_ in ("arxiv_tam", "arxiv_pdf", "arxiv_dergi", "arxiv_komsu"):
        yol_ = os.path.join(a.is_klasoru, "aday", f"{ad_}.jsonl.gz")
        if os.path.exists(yol_):
            for r in oku(yol_):
                tam_kimlik.add(r["id"])
    for dil in ("en", "tr"):
        kaynaklar = dosyalar(a.is_klasoru, "aday", dil) + dosyalar(a.is_klasoru, "ceviri", dil)
        kaynaklar.sort(key=lambda x: ONCELIK.index(x[0]) if x[0] in ONCELIK else 99)
        lsh = MinHashLSH(threshold=a.minhash_esik, num_perm=128)
        gorulen = set()
        for ad, yol in kaynaklar:
            ps = puanlar(a.is_klasoru, ad)
            es = esik_al(e, dil, ad)
            s = Counter()

            def adaylar():
                """Ucuz denetimler (eşik, astroloji, künye) burada; MinHash ve token sayımı süreç havuzunda."""
                for r in oku(yol):
                    s["aday"] += 1
                    p = ps.get(r["id"])
                    if p is None:
                        s["puansiz"] += 1
                        continue
                    if not tut_mu(e, dil, ad, r, p):
                        s["ft_alti"] += 1
                        continue
                    if T.astroloji_mi(r["text"], dil):
                        s["astroloji"] += 1
                        continue
                    if ad.startswith("ccorpus") or ad in ("arxiv_pdf", "arxiv_dergi", "arxiv_komsu"):
                        t2 = T.makale_bas_kes(r["text"], r.get("baslik") or "")
                        if t2 is None or len(t2) < 1000:
                            s["kunye_kesilemedi"] += 1
                            continue
                        r["text"] = T.kaynakca_pencere_sil(t2)
                    neden, t3 = T.son_temizlik(r, ad)
                    if t3 is None or len(t3) < 200:
                        s[neden or "kisa"] = s.get(neden or "kisa", 0) + 1
                        continue
                    r["text"] = t3
                    if ad == "arxiv_ozet" and r["id"] in tam_kimlik:
                        s["tam_metni_var"] += 1
                        continue
                    h = T.birebir_anahtar(r["text"])
                    if h in gorulen:
                        s["birebir_kopya"] += 1
                        continue
                    gorulen.add(h)
                    yield {"id": r["id"], "kaynak": ad, "dil": dil, "lisans": r.get("lisans"),
                           "url": r.get("url"), "p_astro": round(p, 3), "text": r["text"]}

            n_tut = 0
            with Pool(os.cpu_count(), initializer=T.sp_yukle) as pool, \
                    gzip.open(os.path.join(cikti, f"{ad}.jsonl.gz"), "wt", encoding="utf-8") as fo:
                for x, mh, n in pool.imap(_mh_say, adaylar(), chunksize=8):
                    if lsh.query(mh):
                        s["minhash_kopya"] += 1
                        continue
                    lsh.insert(f"{ad}:{n_tut}:{x['id']}", mh)
                    n_tut += 1
                    x["token"] = n
                    fo.write(json.dumps(x, ensure_ascii=False) + "\n")
                    s["karakter"] += len(x["text"])
                    s["kelime"] += len(x["text"].split())
                    s["token_draugr"] += n
            s["tutulan"] = n_tut
            rapor["kaynak"][ad] = {"dil": dil, "esik": es, **s}
            print(f"  [{dil}] {ad:20s} {json.dumps(dict(s), ensure_ascii=False)}", flush=True)
    top = Counter()
    for ad, s in rapor["kaynak"].items():
        top[s["dil"]] += s.get("token_draugr", 0)
    rapor["toplam_token"] = dict(top)
    rapor["tr_payi"] = top["tr"] / max(1, top["en"] + top["tr"])
    json.dump(rapor, open(os.path.join(a.is_klasoru, "rapor.json"), "w"), ensure_ascii=False, indent=1)
    print(f"Toplam: EN {top['en']:,}  TR {top['tr']:,} token (Draugr sözlüğü); TR payı {rapor['tr_payi']:.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adim", choices=["etiket", "egit", "puanla", "incele", "sec"])
    ap.add_argument("--is", dest="is_klasoru", required=True)
    ap.add_argument("--dil", default="en")
    ap.add_argument("--kaynak_basina", type=int, default=5000, help="kaynak başına en çok pozitif belge")
    ap.add_argument("--neg_basina", type=int, default=2500, help="kaynak/etiket başına en çok negatif belge")
    ap.add_argument("--tur", type=int, default=10)
    ap.add_argument("--n", type=int, default=10, help="incele: grup başına örnek")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--etiket", default="v1", help="incele klasörü adı")
    ap.add_argument("--minhash_esik", type=float, default=0.8)
    a = ap.parse_args()
    {"etiket": etiket, "egit": egit, "puanla": puanla, "incele": incele, "sec": sec}[a.adim](a)


if __name__ == "__main__":
    main()
