# Draugr sohbet (ince ayar) verisi: açık lisanslı soru-cevap kaynakları, fastText süzgeçleri, tek betik.
#
#   python sohbet_topla.py --sp draugr_sp.model --cikti /content/sohbet --isci 20 [--deneme]
#
# Aşamalar (hepsi bu betikte, sırayla):
#   1. hazirla   küçük tohum veriyle üç fastText modeli eğitilir: astro_en, astro_tr (konu), kalite_tr (doğal Türkçe)
#   2. topla     kaynaklar "iş"lere bölünür (dosya ya da bayt dilimi); ISCI kadar işçi paralel indirir, temizler,
#                fastText puanlar, Draugr token sayar, is/<ad>.jsonl.gz yazar. Biten iş yeniden yapılmaz.
#   3. birlestir tekrarlar atılır, kotalara göre seçilir, karisik_tr biçiminde train/val/test + ozet.json + inceleme.md
#
# Kaynaklar (yalnız açık lisans):
#   tr  instructurca   turkish-nlp-suite/InstrucTurca, CC BY-SA 4.0 (çeviri talimat verisi; kalite_tr ile süzülür)
#   tr  aya_tr         CohereLabs/aya_dataset Türkçe, Apache 2.0 (insan yazımı)
#   tr  oasst2_tr      OpenAssistant/oasst2 Türkçe, Apache 2.0 (insan yazımı)
#   en  oasst2_en      OpenAssistant/oasst2 İngilizce, Apache 2.0
#   en  nem_stem       nvidia/Nemotron-Post-Training-Dataset-v1 stem, CC BY 4.0 (düşünce izi atılır, soru başına 1 cevap)
#   en  lnem_science   nvidia/Llama-Nemotron-Post-Training-Dataset science, CC BY 4.0
#   en  lnem_chat      nvidia/Llama-Nemotron-Post-Training-Dataset chat, CC BY 4.0
#   en  se_<site>      Stack Exchange astronomy/space/physics (archive.org dökümü), CC BY-SA 4.0, kabul edilen/en iyi cevap
# Nemotron v1 "chat" bölümü kullanılmıyor: istemleri boş (LMSYS lisansı yüzünden çıkarılmış).
import argparse, gzip, hashlib, html, io, json, os, random, re, shutil, subprocess, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool

HF = "https://huggingface.co/datasets"
NEM = HF + "/nvidia/Nemotron-Post-Training-Dataset-v1/resolve/main/data/stem-{:05d}-of-00660.parquet"
LNEM = HF + "/nvidia/Llama-Nemotron-Post-Training-Dataset/resolve/main/SFT/{}"
ITURCA = HF + "/turkish-nlp-suite/InstrucTurca/resolve/main/data/train.jsonl"
AYA = HF + "/CohereLabs/aya_dataset/resolve/main/data/train-00000-of-00001.parquet"
OASST = HF + "/OpenAssistant/oasst2/resolve/main/2023-11-05_oasst2_ready.trees.jsonl.gz"
SE = "https://archive.org/download/stackexchange/{}.stackexchange.com.7z"
LID = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
BOYUT = {"itu": 4169654834, "sci": 6015668166}
DILIM = 250_000_000  # bayt dilimi (jsonl kaynakları)

LISANS = {
    "instructurca": "CC BY-SA 4.0 (turkish-nlp-suite/InstrucTurca)",
    "aya_tr": "Apache 2.0 (Cohere Aya dataset)",
    "oasst2_tr": "Apache 2.0 (OpenAssistant oasst2)", "oasst2_en": "Apache 2.0 (OpenAssistant oasst2)",
    "nem_stem": "CC BY 4.0 (NVIDIA Nemotron-Post-Training-Dataset-v1)",
    "lnem_science": "CC BY 4.0 (NVIDIA Llama-Nemotron-Post-Training-Dataset)",
    "lnem_chat": "CC BY 4.0 (NVIDIA Llama-Nemotron-Post-Training-Dataset)",
    "se_astronomy": "CC BY-SA 4.0 (Stack Exchange)", "se_space": "CC BY-SA 4.0 (Stack Exchange)",
    "se_physics": "CC BY-SA 4.0 (Stack Exchange)",
}

EN_KW = re.compile(r"\b(astronom\w*|astrophys\w*|galax\w+|nebula\w*|supernova\w*|black holes?|neutron stars?|white dwarfs?|"
                   r"exoplanet\w*|planet\w*|stars?|stellar|solar system|the sun|the moon|lunar|comet\w*|asteroid\w*|"
                   r"meteor\w*|telescope\w*|cosmolog\w*|big bang|light[- ]years?|orbit\w*|jupiter|saturn|mars|venus|"
                   r"neptune|uranus|pluto|eclipse\w*|constellation\w*|quasar\w*|pulsar\w*|redshift|milky way|"
                   r"dark matter|dark energy|spectroscop\w*|parallax|magnitude|kepler|hubble|nasa|satellite\w*)\b", re.I)
TR_KW = re.compile(r"(astronom|astrofizi|galaksi|bulutsu|nebula|süpernova|kara delik|karadelik|nötron yıldız|beyaz cüce|"
                   r"ötegezegen|gezegen|yıldız|güneş sistem|güneş'?(in|e|i|ten|te)?\b|teleskop|kozmoloji|büyük patlama|"
                   r"ışık yılı|yörünge|jüpiter|satürn|\bmars|venüs|merkür|neptün|uranüs|plüton|tutulma|takımyıldız|"
                   r"kuasar|pulsar|kızıla kayma|kuyruklu yıldız|asteroit|asteroid|meteor|samanyolu|karanlık madde|"
                   r"karanlık enerji|uydu|evren|uzay)", re.I)
KOD = re.compile(r"```|\bdef \w+\(|\bimport \w+|#include|\bpublic static\b|\bconsole\.log|</?\w+>|\bSELECT\b.*\bFROM\b|"
                 r"\bfunction\s*\(|=>\s*\{|;\s*\n", re.S)
KELIME = re.compile(r"\w+", re.U)
POZ, NEG = "__label__evet", "__label__hayir"

SORU_EN_COK, CEVAP_EN_COK, CEVAP_EN_AZ = 2500, 4000, 15


def kw(r, s):
    return len({m.group(0).lower() for m in r.finditer(s)})


def ft_satir(s, dil):
    if dil == "tr":
        s = s.replace("I", "ı").replace("İ", "i")
    return " ".join(KELIME.findall(s.lower())[:200])


def anahtar(s):
    return hashlib.md5(" ".join(KELIME.findall(s.lower()))[:300].encode()).hexdigest()[:16]


def indir(url, yol, aralik=None, deneme=6, varsa_gec=False):
    if varsa_gec and os.path.exists(yol) and os.path.getsize(yol) > 0:
        return yol
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    for i in range(deneme):
        cmd = ["curl", "-sSfL", "--retry", "3", "-o", yol, url]
        if aralik:
            cmd[1:1] = ["-r", f"{aralik[0]}-{aralik[1]}"]
        if subprocess.run(cmd).returncode == 0:
            return yol
        time.sleep(15 * (i + 1))
    raise RuntimeError("indirilemedi: " + url)


def temiz_cevap(a):
    a = a.split("</think>")[-1]
    a = re.sub(r"<think>.*", "", a, flags=re.S)
    return a.strip()


def html_metin(h):
    h = re.sub(r"<pre.*?</pre>", " ", h, flags=re.S)
    h = re.sub(r"<(br|/p|/li|/h\d)\s*/?>", "\n", h)
    h = re.sub(r"<li>", "- ", h)
    h = re.sub(r"<[^>]+>", "", h)
    return re.sub(r"\n{3,}", "\n\n", html.unescape(h)).strip()


# ------------------------------------------------------------------ fastText
class Suzgec:
    def __init__(self, klasor):
        import fasttext
        fasttext.FastText.eprint = lambda *a, **k: None
        self.m = {ad: fasttext.load_model(os.path.join(klasor, ad + ".bin")) for ad in ("astro_en", "astro_tr", "kalite_tr")
                  if os.path.exists(os.path.join(klasor, ad + ".bin"))}  # --yalniz-en: Türkçe modeller yok
        lid = os.path.join(klasor, "lid.176.ftz")
        self.lid = fasttext.load_model(lid) if os.path.exists(lid) else None

    def p(self, ad, metinler, dil):
        if not metinler:
            return []
        lab, pr = self.m[ad].predict([ft_satir(x, dil) for x in metinler], k=2)
        return [dict(zip(l, q)).get(POZ, 0.0) for l, q in zip(lab, pr)]

    def dil(self, metinler):
        if self.lid is None:
            return [None] * len(metinler)
        lab, _ = self.lid.predict([x.replace("\n", " ")[:500] for x in metinler])
        return [l[0].replace("__label__", "") for l in lab]


def egit(satirlar, yol):
    import fasttext
    satirlar = [x for x in satirlar if len(x.split()) >= 3]  # kelimesiz satır fastText'te NaN verir
    random.Random(0).shuffle(satirlar)
    n = max(200, len(satirlar) // 10)
    open(yol + ".val", "w").write("\n".join(satirlar[:n]) + "\n")
    open(yol + ".tr", "w").write("\n".join(satirlar[n:]) + "\n")
    # bucket küçük: model ~15 MB; işçiler ana süreçten fork ile aynı belleği paylaşır
    # fastText 0.9.3 aynı süreçte ikinci eğitimde rastgele "Encountered NaN" veriyor; her model ayrı süreçte eğitilir
    kod = ("import fasttext,sys;m=fasttext.train_supervised(sys.argv[1]+'.tr',dim=32,epoch=8,lr=0.1,wordNgrams=2,"
           "minCount=2,bucket=100000,thread=1,seed=int(sys.argv[2]),verbose=0);m.save_model(sys.argv[1])")
    for deneme in range(10):
        if subprocess.run([sys.executable, "-c", kod, yol, str(deneme)], capture_output=True).returncode == 0:
            break
    else:
        raise RuntimeError("fastText eğitilemedi: " + yol)
    m = fasttext.load_model(yol)
    print(f"  {os.path.basename(yol)}: eğitim {len(satirlar) - n}, doğrulama isabet {m.test(yol + '.val')[1]:.3f}", flush=True)


def hazirla(a):
    ft = os.path.join(a.cikti, "ft")
    if all(os.path.exists(os.path.join(ft, x + ".bin")) for x in (("astro_en",) if a.yalniz_en else ("astro_en", "astro_tr", "kalite_tr"))):
        print("fastText modelleri hazır", flush=True)
        return
    import pyarrow.parquet as pq
    tohum = os.path.join(a.cikti, "tohum")
    print("1/3 tohum veri iniyor ve fastText eğitiliyor", flush=True)
    try:
        indir(LID, os.path.join(ft, "lid.176.ftz"), deneme=1)
    except RuntimeError:
        print("  dil tanıma modeli inmedi, dil denetimi kapalı", flush=True)
    rnd = random.Random(1)
    # İngilizce konu: anahtar kelime ≥2 → evet, 0 → hayır (zayıf etiket; fastText bunu kelime listesi dışına genelleştirir)
    en_q = []
    for i in (0, 330):
        y = indir(NEM.format(i), os.path.join(tohum, f"stem{i}.parquet"), varsa_gec=True)
        for m in pq.read_table(y, columns=["messages"]).to_pydict()["messages"]:
            en_q.append(m[0]["content"])
    y = indir(LNEM.format("chat/chat.jsonl"), os.path.join(tohum, "lchat.jsonl"), (0, 60_000_000), varsa_gec=True)
    for l in open(y, encoding="utf-8", errors="ignore"):
        try:
            en_q.append(json.loads(l)["input"][0]["content"])
        except Exception:
            pass
    en_q = list({anahtar(q): q for q in en_q}.values())
    s = [f"{POZ} {ft_satir(q, 'en')}" for q in en_q if kw(EN_KW, q) >= 2]
    neg = [f"{NEG} {ft_satir(q, 'en')}" for q in en_q if kw(EN_KW, q) == 0]
    egit(s + rnd.sample(neg, min(len(neg), 6 * len(s))), os.path.join(ft, "astro_en.bin"))
    if a.yalniz_en:
        return
    # Türkçe
    y = indir(ITURCA, os.path.join(tohum, "itu.jsonl"), (0, 400_000_000), varsa_gec=True)
    itu = []
    for l in open(y, encoding="utf-8", errors="ignore"):
        try:
            d = json.loads(l)
            itu.append((d["Input"], d["Output"]))
        except Exception:
            pass
    aya = pq.read_table(indir(AYA, os.path.join(tohum, "aya.parquet"), varsa_gec=True)).to_pandas()
    aya = aya[aya.language_code == "tur"]
    dogal = [(q, c) for q, c in zip(aya.inputs, aya.targets)]
    for t in oasst_agaclar(indir(OASST, os.path.join(tohum, "oasst2.jsonl.gz"), varsa_gec=True), "tr"):
        dogal.append((t[0]["soru"], t[0]["cevap"]))
    tr_q = [q for q, _ in itu] + [q for q, _ in dogal]
    s = [f"{POZ} {ft_satir(q, 'tr')}" for q in tr_q if kw(TR_KW, q) >= 2]
    neg = [f"{NEG} {ft_satir(q, 'tr')}" for q in tr_q if kw(TR_KW, q) == 0]
    egit(s + rnd.sample(neg, min(len(neg), 6 * len(s))), os.path.join(ft, "astro_tr.bin"))
    # Türkçe kalite: insan yazımı (Aya + oasst) → evet, rastgele InstrucTurca → hayır.
    # Puan "insan yazımı doğal Türkçe soru-cevaba ne kadar benziyor" demek; çeviri kokan, kod ve şablon satırlar düşük alır.
    s = [f"{POZ} {ft_satir(q + ' ' + c, 'tr')}" for q, c in dogal]
    neg = [f"{NEG} {ft_satir(q + ' ' + c, 'tr')}" for q, c in rnd.sample(itu, min(len(itu), 3 * len(s)))]
    egit(s + neg, os.path.join(ft, "kalite_tr.bin"))
    shutil.rmtree(tohum, ignore_errors=True)


# ------------------------------------------------------------------ kaynak okuyucular → (kaynak, dil, [ {soru,cevap} ])
def oasst_agaclar(yol, dil):
    def yol_bul(d):
        turlar, dugum = [], d
        while dugum:
            soru = dugum["text"]
            cev = [c for c in dugum.get("replies", []) if c.get("role") == "assistant" and not c.get("deleted")]
            if not cev:
                break
            cev.sort(key=lambda c: (c.get("rank") is None, c.get("rank") or 0))
            turlar.append({"soru": soru, "cevap": cev[0]["text"]})
            sonraki = [c for c in cev[0].get("replies", []) if c.get("role") == "prompter" and not c.get("deleted")]
            dugum = sonraki[0] if sonraki else None
        return turlar
    for l in gzip.open(yol, "rt", encoding="utf-8"):
        d = json.loads(l)
        p = d.get("prompt") or {}
        if p.get("lang") == dil and not p.get("deleted"):
            t = yol_bul(p)
            if t:
                yield t


def oku_nem(i, gecici):
    import pyarrow.parquet as pq
    y = indir(NEM.format(i), os.path.join(gecici, f"stem{i}.parquet"))
    gor = set()
    try:
        for b in pq.ParquetFile(y).iter_batches(batch_size=2000, columns=["messages"]):
            for m in b.column(0).to_pylist():
                q = m[0]["content"]
                k = anahtar(q)
                if k in gor:
                    continue
                gor.add(k)
                yield "nem_stem", "en", [{"soru": q, "cevap": temiz_cevap(m[1]["content"])}]
    finally:
        os.remove(y)


def oku_jsonl_dilim(url, bas, son, gecici, ad):
    """[bas, son) aralığında BAŞLAYAN satırları okur (satır sonuna kadar biraz taşarak)."""
    y = os.path.join(gecici, f"{ad}_{bas}.jsonl")
    indir(url, y, (bas, son + 5_000_000))
    try:
        with open(y, "rb") as fh:
            konum = bas
            if bas > 0:
                konum += len(fh.readline())
            for l in fh:
                if konum >= son:
                    break
                konum += len(l)
                try:
                    yield json.loads(l)
                except Exception:
                    pass
    finally:
        os.remove(y)


def oku_itu(bas, son, gecici):
    for d in oku_jsonl_dilim(ITURCA, bas, son, gecici, "itu"):
        yield "instructurca", "tr", [{"soru": d["Input"], "cevap": d["Output"]}]


def oku_lnem(dosya, kaynak, bas, son, gecici):
    gor = set()
    for d in oku_jsonl_dilim(LNEM.format(dosya), bas, son, gecici, kaynak):
        g = d.get("input") or []
        if not g or g[-1].get("role") != "user":
            continue
        k = anahtar(g[-1]["content"])
        if k in gor:
            continue
        gor.add(k)
        turlar, q = [], None
        for m in g:
            if m["role"] == "user":
                q = m["content"]
            elif m["role"] == "assistant" and q is not None:
                turlar.append({"soru": q, "cevap": temiz_cevap(m["content"])})
                q = None
        turlar.append({"soru": g[-1]["content"], "cevap": temiz_cevap(d["output"])})
        yield kaynak, "en", turlar


def oku_se(site, gecici):
    import py7zr
    import xml.etree.ElementTree as ET
    y = indir(SE.format(site), os.path.join(gecici, f"{site}.7z"), deneme=3)
    hedef = os.path.join(gecici, site)
    with py7zr.SevenZipFile(y) as z:
        z.extract(path=hedef, targets=["Posts.xml"])
    os.remove(y)
    sorular, cevaplar = {}, defaultdict(list)
    for _, e in ET.iterparse(os.path.join(hedef, "Posts.xml")):
        if e.tag != "row":
            continue
        a = e.attrib
        if a.get("PostTypeId") == "1" and int(a.get("Score", 0)) >= 1:
            sorular[a["Id"]] = (a.get("Title", ""), a.get("Body", ""), a.get("AcceptedAnswerId"))
        elif a.get("PostTypeId") == "2":
            cevaplar[a.get("ParentId")].append((a["Id"], int(a.get("Score", 0)), a.get("Body", "")))
        e.clear()
    shutil.rmtree(hedef, ignore_errors=True)
    for qid, (baslik, govde, kabul) in sorular.items():
        c = cevaplar.get(qid)
        if not c:
            continue
        sec = next((x for x in c if x[0] == kabul), None)
        en_iyi = max(c, key=lambda x: x[1])
        if sec is None or en_iyi[1] > sec[1] + 2:
            sec = en_iyi
        if sec[1] < 1:
            continue
        q = baslik.strip() + "\n\n" + html_metin(govde)
        yield f"se_{site}", "en", [{"soru": q.strip(), "cevap": html_metin(sec[2])}]


def oku_aya(gecici):
    import pyarrow.parquet as pq
    y = indir(AYA, os.path.join(gecici, "aya.parquet"))
    t = pq.read_table(y).to_pandas()
    os.remove(y)
    for q, c in zip(t[t.language_code == "tur"].inputs, t[t.language_code == "tur"].targets):
        yield "aya_tr", "tr", [{"soru": q, "cevap": c}]


def oku_oasst(dil, gecici):
    y = indir(OASST, os.path.join(gecici, f"oasst_{dil}.jsonl.gz"))
    try:
        for t in oasst_agaclar(y, dil):
            yield f"oasst2_{dil}", dil, t
    finally:
        os.remove(y)


def isler(a):
    out = [("aya_tr",), ("oasst", "tr"), ("oasst", "en"), ("lnem_chat", 0, 300_000_000)]
    out += [("se", s) for s in ("astronomy", "space", "physics")]
    out += [("itu", b, min(b + DILIM, BOYUT["itu"])) for b in range(0, BOYUT["itu"], DILIM)]
    out += [("sci", b, min(b + DILIM, BOYUT["sci"])) for b in range(0, BOYUT["sci"], DILIM)]
    out += [("nem", i) for i in range(a.stem_dosya)]
    if a.deneme:  # her türden bir küçük iş
        out = [("aya_tr",), ("oasst", "tr"), ("oasst", "en"), ("lnem_chat", 0, 20_000_000), ("se", "astronomy"),
               ("itu", 0, 20_000_000), ("sci", 0, 20_000_000), ("nem", 0)]
    if a.yalniz_en:  # Türkçe kaynaklar hiç indirilmez
        out = [i for i in out if i[0] not in ("aya_tr", "itu") and i != ("oasst", "tr")]
    return out


def is_adi(i):
    return "_".join(str(x) for x in i)


def is_okuyucu(i, gecici):
    t = i[0]
    if t == "aya_tr":
        return oku_aya(gecici)
    if t == "oasst":
        return oku_oasst(i[1], gecici)
    if t == "lnem_chat":
        return oku_lnem("chat/chat.jsonl", "lnem_chat", i[1], i[2], gecici)
    if t == "sci":
        return oku_lnem("science/science.jsonl", "lnem_science", i[1], i[2], gecici)
    if t == "itu":
        return oku_itu(i[1], i[2], gecici)
    if t == "se":
        return oku_se(i[1], gecici)
    if t == "nem":
        return oku_nem(i[1], gecici)
    raise ValueError(i)


# ------------------------------------------------------------------ işçi
_S = _SP = None


def isci_baslat(ft, sp):
    global _S, _SP
    import sentencepiece as spm
    _S = Suzgec(ft)
    _SP = spm.SentencePieceProcessor(model_file=sp)


def uygun(turlar):
    for t in turlar:
        q, c = t["soru"].strip(), t["cevap"].strip()
        if not q or len(q) > SORU_EN_COK or not (CEVAP_EN_AZ <= len(c) <= CEVAP_EN_COK):
            return False
        if KOD.search(q) or KOD.search(c):
            return False
        t["soru"], t["cevap"] = q, c
    return True


def metin(turlar):
    return "\n".join(f"<|soru|>{t['soru']}\n<|cevap|>{t['cevap']}<|son|>" for t in turlar)


def is_yap(arg):
    i, cikti = arg
    ad = is_adi(i)
    son = os.path.join(cikti, "is", ad + ".jsonl.gz")
    if os.path.exists(son):
        return ad, json.load(open(son + ".sayac"))
    gecici = os.path.join(cikti, "gecici", ad)
    os.makedirs(gecici, exist_ok=True)
    say = Counter()
    t0 = time.time()
    tampon = []

    def bosalt(fh):
        if not tampon:
            return
        sorular = [t[2][0]["soru"] for t in tampon]
        dil = tampon[0][1]
        pa = _S.p("astro_" + dil, sorular, dil)
        pk = _S.p("kalite_tr", [t[2][0]["soru"] + " " + t[2][0]["cevap"] for t in tampon], "tr") if dil == "tr" else [None] * len(tampon)
        ld = _S.dil([t[2][0]["cevap"] for t in tampon])
        toks = _SP.encode([metin(t[2]) for t in tampon])
        for (kaynak, dl, tur), a_, k_, l_, tk in zip(tampon, pa, pk, ld, toks):
            if l_ is not None and l_ != dl:
                say["dil_yanlis"] += 1
                continue
            say["tutulan"] += 1
            say["token"] += len(tk)
            r = {"kaynak": kaynak, "dil": dl, "mesajlar": tur, "ft_astro": round(float(a_), 4),
                 "kw": kw(EN_KW if dl == "en" else TR_KW, tur[0]["soru"]), "token": len(tk),
                 "anahtar": anahtar(tur[0]["soru"])}
            if k_ is not None:
                r["ft_kalite"] = round(float(k_), 4)
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        tampon.clear()

    os.makedirs(os.path.dirname(son), exist_ok=True)
    with gzip.open(son + ".yarim", "wt", encoding="utf-8") as fh:
        for kaynak, dl, tur in is_okuyucu(i, gecici):
            say["okunan"] += 1
            if not uygun(tur):
                say["kural_atti"] += 1
                continue
            tampon.append((kaynak, dl, tur))
            if len(tampon) >= 2000:
                bosalt(fh)
        bosalt(fh)
    shutil.rmtree(gecici, ignore_errors=True)
    say["sn"] = round(time.time() - t0)
    json.dump(say, open(son + ".sayac", "w"))
    os.replace(son + ".yarim", son)
    return ad, say


def topla(a):
    ft = os.path.join(a.cikti, "ft")
    liste = isler(a)
    print(f"2/3 {len(liste)} iş, {a.isci} işçi", flush=True)
    t0 = time.time()
    toplam = Counter()
    hatalar = []
    isci_baslat(ft, a.sp)  # modeller ana süreçte bir kez yüklenir; fork edilen işçiler kopyalamadan paylaşır
    with Pool(a.isci, maxtasksperchild=8) as p:
        sonuc = p.imap_unordered(guvenli_is, [(i, a.cikti) for i in liste])
        for k, (ad, say) in enumerate(sonuc, 1):
            if "hata" in say:
                hatalar.append(ad)
                print(f"  ! {ad}: {say['hata']}", flush=True)
                continue
            toplam.update({x: say[x] for x in ("tutulan", "token")})
            print(f"  [{k}/{len(liste)}] {ad}: {say.get('tutulan', 0):,} örnek, {say.get('token', 0) / 1e6:.1f}M token, "
                  f"{say.get('sn', 0)} sn | toplam {toplam['token'] / 1e6:.0f}M token, {(time.time() - t0) / 60:.0f} dk", flush=True)
    if hatalar:
        print(f"  {len(hatalar)} iş hata verdi; hücreyi yeniden çalıştırmak yalnız bunları yeniden dener: {hatalar}", flush=True)
    return hatalar


def guvenli_is(arg):
    try:
        return is_yap(arg)
    except Exception as e:  # tek işin hatası bütün toplamayı durdurmasın
        return is_adi(arg[0]), {"hata": repr(e)[:300]}


# ------------------------------------------------------------------ birleştir
def birlestir(a):
    print("3/3 birleştirme", flush=True)
    kayit = []
    gor = set()
    sira = ["se_astronomy", "oasst2_tr", "aya_tr", "oasst2_en", "se_space", "se_physics", "lnem_science", "nem_stem",
            "lnem_chat", "instructurca"]  # tekrar olursa öndeki kalır
    dosyalar = sorted(os.listdir(os.path.join(a.cikti, "is")))
    satirlar = defaultdict(list)
    for f in dosyalar:
        if f.endswith(".jsonl.gz"):
            for l in gzip.open(os.path.join(a.cikti, "is", f), "rt", encoding="utf-8"):
                r = json.loads(l)
                satirlar[r["kaynak"]].append(r)
    for k in sira + [k for k in satirlar if k not in sira]:
        for r in satirlar.pop(k, []):
            if r["anahtar"] in gor:
                continue
            gor.add(r["anahtar"])
            # astronomi: fastText puanı eşiği geçmeli VE soruda en az bir astronomi kelimesi olmalı
            # (yalnız fastText, uzun film/makale bağlamlı soruları da astro sanıyor)
            # Stack Exchange astronomi sitesinin hepsi astronomidir (kelime/puan şartı aranmaz).
            r["astro"] = r["kaynak"] == "se_astronomy" or (
                r["kw"] >= 1 and r["ft_astro"] >= (a.esik_astro_tr if r["dil"] == "tr" else a.esik_astro_en))
            kayit.append(r)
    rnd = random.Random(0)
    rnd.shuffle(kayit)
    hedef = a.hedef * 1e6
    tr_hedef = hedef * a.tr_pay
    secilen = []
    tok = Counter()

    def al(r):
        secilen.append(r)
        tok[r["dil"]] += r["token"]

    # 1) astronomi: hepsi (her iki dil). InstrucTurca'da kalite eşiği yine geçerli.
    kalan = []
    for r in kayit:
        if r["astro"] and (r["kaynak"] != "instructurca" or r["ft_kalite"] >= a.esik_kalite_min):
            al(r)
        else:
            kalan.append(r)
    # 2) Türkçe genel: insan yazımı hepsi, sonra InstrucTurca kalite puanına göre yukarıdan, TR hedefine kadar
    tr = sorted([r for r in kalan if r["dil"] == "tr"],
                key=lambda r: (r["kaynak"] == "instructurca", -(r.get("ft_kalite") or 1)))
    for r in tr:
        if tok["tr"] >= tr_hedef:
            break
        if r["kaynak"] != "instructurca" or r["ft_kalite"] >= a.esik_kalite_min:
            al(r)
    # 3) İngilizce genel: insan yazımı (SE, oasst) önce, sonra Llama-Nemotron chat, sonra STEM; toplam hedefe kadar
    once = {"se_astronomy": 0, "se_physics": 0, "se_space": 0, "oasst2_en": 0, "lnem_chat": 1, "lnem_science": 2, "nem_stem": 3}
    en = sorted([r for r in kalan if r["dil"] == "en"], key=lambda r: (once.get(r["kaynak"], 4), -r["ft_astro"]))
    for r in en:
        if tok["tr"] + tok["en"] >= hedef:
            break
        al(r)
    rnd.shuffle(secilen)
    son = os.path.join(a.cikti, "final")
    os.makedirs(son, exist_ok=True)
    n_val = min(5000, max(200, len(secilen) // 100))
    bolum = {"val": secilen[:n_val], "test": secilen[n_val:2 * n_val], "train": secilen[2 * n_val:]}
    ozet = {}
    for b, rr in bolum.items():
        with gzip.open(os.path.join(son, f"{b}.jsonl.gz"), "wt", encoding="utf-8") as fh:
            for k, r in enumerate(rr):
                d = {"id": f"sft{b[0]}{k:07d}", "dil": r["dil"], "tur": "astro" if r["astro"] else "genel",
                     "durum": "kartsiz_genel_tr" if r["dil"] == "tr" else "kartsiz_genel", "kart": None,
                     "mesajlar": r["mesajlar"], "metin": metin(r["mesajlar"]), "kaynak": r["kaynak"],
                     "lisans": LISANS.get(r["kaynak"], ""), "ft_astro": r["ft_astro"], "ft_kalite": r.get("ft_kalite"),
                     "token": r["token"]}
                fh.write(json.dumps(d, ensure_ascii=False) + "\n")
        t = sum(r["token"] for r in rr)
        ozet[b] = {"satir": len(rr), "token": t,
                   "tr_pay_token": round(sum(r["token"] for r in rr if r["dil"] == "tr") / max(1, t), 3),
                   "astro_pay_token": round(sum(r["token"] for r in rr if r["astro"]) / max(1, t), 3)}
    kay = defaultdict(lambda: Counter())
    for r in secilen:
        k = kay[r["kaynak"]]
        k["satir"] += 1
        k["token"] += r["token"]
        k["astro_token"] += r["token"] if r["astro"] else 0
    havuz = Counter()
    for r in kayit:
        havuz[r["kaynak"]] += r["token"]
    ozet["kaynak"] = {k: {**v, "havuz_token": havuz[k], "lisans": LISANS.get(k, "")} for k, v in kay.items()}
    ozet["ayar"] = {"hedef_M": a.hedef, "tr_pay": a.tr_pay, "esik_astro_en": a.esik_astro_en,
                    "esik_astro_tr": a.esik_astro_tr, "esik_kalite_min": a.esik_kalite_min}
    json.dump(ozet, open(os.path.join(son, "ozet.json"), "w"), ensure_ascii=False, indent=1)
    # İnceleme: kaynak başına seçilen ve atılan örnekler
    with open(os.path.join(son, "inceleme.md"), "w", encoding="utf-8") as fh:
        sec_id = {id(r) for r in secilen}
        for k in sorted(havuz):
            fh.write(f"\n## {k}\n")
            rr = [r for r in kayit if r["kaynak"] == k]
            for etiket, alt in (("SEÇİLDİ", [r for r in rr if id(r) in sec_id]), ("ATILDI", [r for r in rr if id(r) not in sec_id])):
                for r in rnd.sample(alt, min(6, len(alt))):
                    m = r["mesajlar"][0]
                    fh.write(f"\n**{etiket}** astro={r['ft_astro']:.2f} kalite={r.get('ft_kalite')}\n\n> S: {m['soru'][:300]!r}\n>\n> C: {m['cevap'][:400]!r}\n")
    print(json.dumps({b: ozet[b] for b in bolum}, ensure_ascii=False), flush=True)
    for k, v in sorted(ozet["kaynak"].items(), key=lambda x: -x[1]["token"]):
        print(f"  {k:14} {v['satir']:>9,} satır {v['token'] / 1e6:8.1f}M token (astro {v['astro_token'] / 1e6:6.1f}M, havuz {v['havuz_token'] / 1e6:7.1f}M)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sp", required=True)
    ap.add_argument("--cikti", default="/content/sohbet")
    ap.add_argument("--isci", type=int, default=0, help="0: çekirdek sayısının 4 katı (iş çoğunlukla indirme)")
    ap.add_argument("--stem-dosya", type=int, default=300, help="Nemotron stem'den kaç dosya (her biri ~190 MB indirme; 660 en çok)")
    ap.add_argument("--hedef", type=float, default=1000, help="toplam Draugr token (milyon)")
    ap.add_argument("--tr-pay", type=float, default=0.35)
    ap.add_argument("--esik-astro-en", type=float, default=0.35)
    ap.add_argument("--esik-astro-tr", type=float, default=0.7)
    ap.add_argument("--esik-kalite-min", type=float, default=0.01, help="InstrucTurca'da bunun altı hiç alınmaz")
    ap.add_argument("--asama", default="hepsi", choices=["hepsi", "hazirla", "topla", "birlestir"])
    ap.add_argument("--deneme", action="store_true")
    ap.add_argument("--yalniz-en", action="store_true", help="yalnız İngilizce kaynaklar (Türkçe indirilmez, --tr-pay 0 olur)")
    a = ap.parse_args()
    if a.isci <= 0:
        a.isci = min(32, 4 * (os.cpu_count() or 2))
    # bellek sınırı: işçi başına ~0,6 GB (parquet parti + tampon); 2 GB pay bırakılır
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
        a.isci = max(1, min(a.isci, int((ram - 2) / 0.6)))
    except (ValueError, OSError):
        pass
    if a.deneme:
        a.hedef = min(a.hedef, 30)
    if a.yalniz_en:
        a.tr_pay = 0.0
    os.makedirs(a.cikti, exist_ok=True)
    if a.asama in ("hepsi", "hazirla"):
        hazirla(a)
    if a.asama in ("hepsi", "topla"):
        topla(a)
    if a.asama in ("hepsi", "birlestir"):
        birlestir(a)


if __name__ == "__main__":
    main()
