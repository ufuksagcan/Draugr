# Draugr ön eğitimi için genel konuşma verisi (yalnız açık lisanslı, web taraması yok).
# Colab CPU'da çalışır: kaynakları doğrudan internetten çeker, temizler, Draugr SentencePiece ile sayar,
# kotalara göre seçer, /content/konusma/final/*.jsonl.gz yazar ve Kaggle'a ufuksacan/draugr-konusma olarak yükler.
#
# Kaynaklar
#   tr  tbmm        TBMM tutanakları 1950–2018 (Turkronicles üstüne Demirtaş 2025, Zenodo 21529855), CC BY 4.0.
#                   2018–2023 kısmı ("tbmm_direct_scrape") açık lisanslı olmadığı için atılır.
#   tr  oasst2_tr   OpenAssistant oasst2 Türkçe ağaçlar, Apache 2.0
#   tr  aya_tr      Aya dataset Türkçe insan yazımı soru-cevap, Apache 2.0
#   en  dpi_diyalog Common Pile Data Provenance Initiative, yalnız insan yazımı diyalog alt kümeleri
#   en  oasst2_en   OpenAssistant oasst2 İngilizce, Apache 2.0
#   en  ubuntu_irc  Common Pile Ubuntu IRC, kamu malı
#   en  uk_hansard  Common Pile UK Hansard, Open Parliament Licence
import argparse, gzip, hashlib, json, os, random, re, subprocess, sys, time
from collections import Counter, defaultdict

HF = "https://huggingface.co/datasets"
ZENODO_TBMM = "https://zenodo.org/records/21529855/files/tbmm_speeches_v1.parquet?download=1"

# Draugr token kotaları (milyon). None = ne varsa hepsi.
KOTA = {
    "tbmm": 120, "oasst2_tr": None, "aya_tr": None,
    "dpi_diyalog": 60, "oasst2_en": None, "ubuntu_irc": 35, "uk_hansard": 20,
}
# DPI içinden alınan insan yazımı diyalog setleri; bir setin payı ALT_KOTA ile sınırlanır (tekrarlı şablon setleri)
DPI_SETLER = {
    "ds-AirDialogue": 12, "ds-MulDoGO": 8, "HelpSteer": None, "ds-Prosocial": None, "ds-Taskmaster1": None,
    "ds-Taskmaster2": None, "ds-Taskmaster3": None, "ds-wizard_of_wikipedia": None, "ds-wizard_of_internet": None,
    "ds-SGD": None, "ds-chitchat-dataset": None, "oasst-en-octopack": None, "ds-HDSA-Dialog": None,
    "ds-Disambiguation": None, "ds-MultiWOZ_2.1": None, "ds-DialogSum": None, "ds-ABCD": None, "ds-STAR": None,
    "ds-KETOD": None, "ds-CoQA": None, "ds-BiTOD": None, "ds-CraigslistBargains": None, "ds-ConvAI2": None,
    "ds-CaSiNo": None, "ds-TweetSumm": None,
}
LISANS = {
    "tbmm": "CC BY 4.0 (Turkronicles / Demirtaş 2025, TBMM tutanakları)",
    "oasst2_tr": "Apache 2.0 (OpenAssistant oasst2)", "oasst2_en": "Apache 2.0 (OpenAssistant oasst2)",
    "aya_tr": "Apache 2.0 (Cohere Aya dataset)", "ubuntu_irc": "Kamu malı (Ubuntu IRC, Common Pile)",
    "uk_hansard": "Open Parliament Licence (UK Hansard, Common Pile)",
}
PARCA = 8000           # bir belgenin en çok karakteri; uzun oturumlar konuşma sınırından bölünür
EN_AZ = 200            # bundan kısa belge atılır


def run(*a):
    print("$", " ".join(a), flush=True)
    subprocess.run(list(a), check=True)


def indir(url, yol):
    if os.path.exists(yol) and os.path.getsize(yol) > 0 and not os.path.exists(yol + ".yarim"):
        return yol
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    open(yol + ".yarim", "w").close()
    for deneme in range(6):
        try:
            run("wget", "-q", "-c", "-O", yol, url)
            os.remove(yol + ".yarim")
            return yol
        except subprocess.CalledProcessError:
            time.sleep(10 * (deneme + 1))
    raise RuntimeError(f"indirilemedi: {url}")


EPOSTA = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
BOSLUK = re.compile(r"[ \t\u00a0]+")
SATIRLAR = re.compile(r"\n{3,}")


def temizle(t):
    t = t.replace("\r", "")
    t = EPOSTA.sub("<e-posta>", t)
    t = BOSLUK.sub(" ", t)
    t = SATIRLAR.sub("\n\n", t)
    return t.strip()


def bol(parcalar, ayirici="\n"):
    """Konuşma birimlerini (satır/tur) PARCA karakteri aşmayacak belgelere toplar."""
    out, cur, n = [], [], 0
    for p in parcalar:
        if cur and n + len(p) > PARCA:
            out.append(ayirici.join(cur)); cur, n = [], 0
        cur.append(p[: PARCA * 2]); n += len(p) + len(ayirici)
    if cur:
        out.append(ayirici.join(cur))
    return out


class Sayac:
    def __init__(self, sp_yolu):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=sp_yolu)

    def say(self, metinler):
        return [len(x) for x in self.sp.encode(metinler, num_threads=os.cpu_count())]


class Yazici:
    """Bir kaynağın seçilmiş belgelerini yazar; birebir kopyaları atar, kotada durur."""
    def __init__(self, cikti, kaynak, dil, sayac, kota_m):
        self.kaynak, self.dil, self.sayac = kaynak, dil, sayac
        self.kota = None if kota_m is None else kota_m * 1e6
        self.f = gzip.open(os.path.join(cikti, f"{kaynak}.jsonl.gz"), "wt", encoding="utf-8")
        self.gorulen, self.tampon = set(), []
        self.s = Counter()
        self.alt_token = Counter()

    @property
    def doldu(self):
        return self.kota is not None and self.s["token"] >= self.kota

    def ekle(self, text, **meta):
        self.s["aday"] += 1
        text = temizle(text)
        if len(text) < EN_AZ:
            self.s["kisa"] += 1; return
        h = hashlib.md5(re.sub(r"\W+", "", text.lower()).encode()).digest()
        if h in self.gorulen:
            self.s["kopya"] += 1; return
        self.gorulen.add(h)
        self.tampon.append((text, meta))
        if len(self.tampon) >= 2000:
            self.bosalt()

    def bosalt(self):
        if not self.tampon:
            return
        tok = self.sayac.say([t for t, _ in self.tampon])
        for (text, meta), n in zip(self.tampon, tok):
            if self.doldu:
                break
            alt = meta.get("alt")
            if alt and ALT_KOTA.get(alt) and self.alt_token[alt] >= ALT_KOTA[alt] * 1e6:
                self.s["alt_kota"] += 1; continue
            self.s["tutulan"] += 1; self.s["token"] += n; self.s["karakter"] += len(text)
            if alt:
                self.alt_token[alt] += n
            r = {"id": f"{self.kaynak}:{self.s['tutulan']}", "kaynak": self.kaynak, "dil": self.dil,
                 "lisans": meta.pop("lisans", LISANS.get(self.kaynak, "")), **meta, "text": text}
            self.f.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.tampon = []

    def kapat(self):
        self.bosalt(); self.f.close()
        d = dict(self.s); d["dil"] = self.dil
        if self.alt_token:
            d["alt_token"] = dict(self.alt_token)
        print(f"  {self.kaynak}: {d.get('tutulan', 0):,} belge, {d.get('token', 0) / 1e6:.1f}M token", flush=True)
        return d


ALT_KOTA = {}


def jsonl_gz(yol):
    with gzip.open(yol, "rt", encoding="utf-8") as f:
        for l in f:
            if l.strip():
                yield json.loads(l)


# ---------------------------------------------------------------- İngilizce
def dpi(a, y):
    ALT_KOTA.update({k: v for k, v in DPI_SETLER.items() if v})
    dosyalar = [f"dpi-common-pile-000{i}.json.gz" for i in range(3)]
    belgeler = []
    for d in dosyalar:
        yol = indir(f"{HF}/common-pile/data_provenance_initiative_filtered/resolve/main/{d}", f"{a.indir}/dpi/{d}")
        for r in jsonl_gz(yol):
            m = r.get("metadata", {})
            ds = m.get("dataset_id")
            if ds not in DPI_SETLER:
                continue
            belgeler.append((r["text"], ds, "; ".join(m.get("license") or [])))
            if a.deneme and len(belgeler) > 3000:
                break
    random.Random(1).shuffle(belgeler)          # alt setler kotaya dengeli girsin
    for t, ds, lis in belgeler:
        if y.doldu:
            break
        y.ekle(t, alt=ds, lisans=lis or "Common Pile DPI (açık lisans)")


def oasst2_agaclar(a):
    yol = indir(f"{HF}/OpenAssistant/oasst2/resolve/main/2023-11-05_oasst2_ready.trees.jsonl.gz",
                f"{a.indir}/oasst2/ready.trees.jsonl.gz")
    for r in jsonl_gz(yol):
        yield r


def oasst2_yollar(kok):
    """Her ağaçtan en iyi sıralı yol + ilk turdaki diğer yanıtlardan birer yol (farklı konuşmalar)."""
    def sirali(m):
        return sorted(m.get("replies") or [], key=lambda x: (x.get("rank") is None, x.get("rank") or 0))
    def in_(m):
        yol = [m]
        while True:
            c = sirali(m)
            if not c:
                return yol
            m = c[0]; yol.append(m)
    yollar = []
    for ilk in sirali(kok)[:3]:
        yollar.append([kok] + in_(ilk))
    return yollar


def oasst2(a, y, dil):
    rol = {"en": ("User", "Assistant"), "tr": ("Kullanıcı", "Asistan")}[dil]
    for r in oasst2_agaclar(a):
        kok = r.get("prompt") or {}
        if kok.get("lang") != dil:
            continue
        for yol in oasst2_yollar(kok):
            if len(yol) < 2:
                continue
            satir = [f"{rol[0] if m['role'] == 'prompter' else rol[1]}: {m['text'].strip()}" for m in yol]
            y.ekle("\n\n".join(satir), url=f"oasst2:{r.get('message_tree_id')}")


IRC = re.compile(r"^\[\d\d:\d\d(?::\d\d)?\] <([^>]{1,40})> (.*)$")


def ubuntu(a, y):
    dosyalar = [f"ubuntu-chat-dolma-000{i}.json.gz" for i in range(3)]
    p = 1.0 if a.deneme else 0.06              # ~1,3B token içinden rastgele ~%6 kanal-gün → kota
    rnd = random.Random(2)
    for d in dosyalar:
        if y.doldu:
            break
        yol = indir(f"{HF}/common-pile/ubuntu_irc_filtered/resolve/main/{d}", f"{a.indir}/ubuntu/{d}")
        for r in jsonl_gz(yol):
            if y.doldu:
                break
            if rnd.random() > p:
                continue
            satirlar = []
            for s in r["text"].split("\n"):
                m = IRC.match(s.strip())
                if m and m.group(2).strip():
                    satirlar.append(f"{m.group(1)}: {m.group(2).strip()}")
            if len(satirlar) < 10 or len({s.split(':', 1)[0] for s in satirlar}) < 3:
                continue
            md = r.get("metadata", {})
            for i, t in enumerate(bol(satirlar)):
                y.ekle(f"#{md.get('channel', '').lstrip('#')} {r.get('created', '')}\n{t}", url=md.get("url"))


def hansard(a, y):
    dosyalar = [f"uk_hansard-000{i}.json.gz" for i in range(4)]
    rnd = random.Random(3)
    p = 1.0 if a.deneme else 0.03
    for d in dosyalar:
        if y.doldu:
            break
        yol = indir(f"{HF}/common-pile/uk_hansard_filtered/resolve/main/{d}", f"{a.indir}/hansard/{d}")
        for r in jsonl_gz(yol):
            if y.doldu:
                break
            if rnd.random() > p:
                continue
            paragraflar = [s for s in r["text"].split("\n") if s.strip()]
            # tablo satırlarını at (sayı ağırlıklı ya da sekmeli)
            paragraflar = [s for s in paragraflar if "\t" not in s and sum(c.isdigit() for c in s) < 0.2 * len(s)]
            for t in bol(paragraflar):
                y.ekle(t, url=r.get("id"))


# ---------------------------------------------------------------- Türkçe
def aya(a, y):
    import pyarrow.parquet as pq
    yol = indir(f"{HF}/CohereLabs/aya_dataset/resolve/main/data/train-00000-of-00001.parquet",
                f"{a.indir}/aya/train.parquet")
    t = pq.read_table(yol, columns=["inputs", "targets", "language_code"]).to_pylist()
    for r in t:
        if r["language_code"] == "tur":
            y.ekle(f"Kullanıcı: {r['inputs'].strip()}\n\nAsistan: {r['targets'].strip()}")


TR_BUYUK = str.maketrans({"I": "ı", "İ": "i"})


def tr_ad(s):
    s = (s or "").strip().translate(TR_BUYUK).lower()
    return " ".join(w[:1].replace("i", "İ").upper() + w[1:] for w in s.split())


ROL_AD = {"chairman": "Başkan", "minister": "Bakan", "pm": "Başbakan"}
SAYFA_BASI = re.compile(r"[–-]\s*\d+\s*[–-]\s*TBMM\s+B\s*:\s*\d+[^\n]{0,40}?O\s*:\s*\d+[\d–\-]*\S*")
TR_KELIME = re.compile(r"[a-zçğıöşüâîû]+")
TBMM_ESIK = 0.88      # belgedeki kelimelerin sözlükte (sık kelime) bulunma payı; OCR'ı bozuk sayfalar altta kalır


def tbmm_duz(s):
    """PDF/OCR kalıntıları: yumuşak tire ile bölünmüş kelimeler, satır içi kırılmalar, sayfa başlıkları."""
    s = re.sub(r"\u00ad\s*", "", s)
    s = re.sub(r"(\w)-\n(\w)", r"\1\2", s)
    s = re.sub(r"(?<![.:!?;])\n(?!\n)", " ", s)
    return SAYFA_BASI.sub(" ", s)


def tbmm(a, y):
    import pyarrow.parquet as pq, pyarrow.compute as pc
    yol = indir(ZENODO_TBMM, f"{a.indir}/tbmm/tbmm_speeches_v1.parquet")
    pf = pq.ParquetFile(yol)
    # 1. geçiş: açık lisanslı (turkronicles) oturumların kelime sayısı → kotaya göre oturum oranı
    t = pq.read_table(yol, columns=["file_id", "source", "word_count"])
    t = t.filter(pc.equal(t["source"], "turkronicles"))
    kelime = defaultdict(int)
    for fid, wc in zip(t["file_id"].to_pylist(), t["word_count"].to_pylist()):
        kelime[fid] += wc or 0
    toplam = sum(kelime.values())
    print(f"  tbmm: {len(kelime):,} açık lisanslı oturum, {toplam / 1e6:.0f}M kelime", flush=True)
    # token/kelime oranı Draugr SP ile örnekten
    ornek = pf.read_row_group(0, columns=["speech_text"]).slice(0, 3000)["speech_text"].to_pylist()
    ornek = [s for s in ornek if s]
    oran = sum(y.sayac.say(ornek)) / max(1, sum(len(s.split()) for s in ornek))
    hedef = (y.kota or float("inf")) * 2.0             # OCR/uzunluk atımları için pay; fazlası kotada kesilir
    p = min(1.0, hedef / (toplam * oran))
    if a.deneme:
        p = 0.002
    sira = {f: int(hashlib.md5(f.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF for f in kelime}
    secili = {f for f, h in sira.items() if h < p}
    print(f"  tbmm: token/kelime {oran:.2f}, oturum oranı {p:.3f} → {len(secili):,} oturum", flush=True)
    # 2. geçiş: seçili oturumlar, tur sırasıyla
    kol = ["file_id", "speech_id_within_doc", "speaker_name_raw", "speaker_role_raw", "speech_text",
           "source", "tarih", "word_count"]
    t = pq.read_table(yol, columns=kol)
    import pyarrow as pa
    t = t.set_column(t.schema.get_field_index("speech_text"), "speech_text",
                     pc.cast(t["speech_text"], pa.large_string()))   # 2 GB sınırı (offset overflow)
    t = t.filter(pc.is_in(t["file_id"], value_set=__import__("pyarrow").array(sorted(secili))))
    # oturumlar rastgele (hash) sırada: kota dolunca kesilen kısım belli bir döneme yığılmaz
    t = t.append_column("sira", pa.array([sira[f] for f in t["file_id"].to_pylist()], pa.float64()))
    t = t.sort_by([("sira", "ascending"), ("file_id", "ascending"), ("speech_id_within_doc", "ascending")])
    # OCR kalitesi için sözlük: seçili oturumlardan rastgele 40 bin tur
    import collections
    sozluk = collections.Counter()
    n = t.num_rows
    for i in random.Random(4).sample(range(n), min(n, 40000)):
        sozluk.update(TR_KELIME.findall(tbmm_duz(t["speech_text"][i].as_py() or "").lower()))
    sozluk = {w for w, c in sozluk.items() if c >= 3}

    def kalite(metin):
        w = TR_KELIME.findall(metin.lower())
        return 1.0 if len(w) < 40 else sum(x in sozluk for x in w) / len(w)

    onceki, turlar, tarih = None, [], None

    def yaz():
        if not turlar:
            return
        bas = f"TBMM Genel Kurulu tutanağı, {tarih}\n\n" if tarih else ""
        for i, parca in enumerate(bol(turlar, "\n\n")):
            if kalite(parca) < TBMM_ESIK:
                y.s["ocr_bozuk"] += 1; continue
            y.ekle((bas if i == 0 else "") + parca, url=f"tbmm:{onceki}")

    for b in t.to_batches(max_chunksize=20000):
        for r in b.to_pylist():
            if r["file_id"] != onceki:
                yaz(); turlar = []; onceki = r["file_id"]
                tarih = str(r["tarih"])[:10] if r["tarih"] is not None else None
            if y.doldu:
                return
            metin = tbmm_duz(r["speech_text"] or "").strip()
            if not metin or (r["word_count"] or 0) > 6000:      # ek/kanun metni yapışmış turlar
                continue
            ad = tr_ad(r["speaker_name_raw"]) or ROL_AD.get(r["speaker_role_raw"] or "", "Konuşmacı")
            if (r["speaker_role_raw"] or "") == "chairman" and not r["speaker_name_raw"]:
                ad = "Başkan"
            turlar.append(f"{ad}: {metin}")
    yaz()


KAYNAKLAR = {  # ad: (dil, işlev)
    "oasst2_tr": ("tr", lambda a, y: oasst2(a, y, "tr")),
    "aya_tr": ("tr", aya),
    "tbmm": ("tr", tbmm),
    "oasst2_en": ("en", lambda a, y: oasst2(a, y, "en")),
    "dpi_diyalog": ("en", dpi),
    "ubuntu_irc": ("en", ubuntu),
    "uk_hansard": ("en", hansard),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", default="/content/konusma")
    ap.add_argument("--indir", default="/content/konusma_ham")
    ap.add_argument("--sp", default="/content/draugr/model/draugr_sp.model")
    ap.add_argument("--kaynak", nargs="*", default=list(KAYNAKLAR))
    ap.add_argument("--deneme", action="store_true", help="her kaynaktan küçük örnek, kota 1M")
    ap.add_argument("--kota", nargs="*", default=[], help="kaynak=milyon_token, ör. tbmm=150")
    a = ap.parse_args()
    for k in a.kota:
        ad, m = k.split("=")
        KOTA[ad] = None if m in ("", "hepsi") else float(m)
    final = os.path.join(a.cikti, "final"); os.makedirs(final, exist_ok=True)
    sayac = Sayac(a.sp)
    rapor_yol = os.path.join(a.cikti, "rapor.json")
    rapor = json.load(open(rapor_yol)) if os.path.exists(rapor_yol) else {}
    for ad in a.kaynak:
        dil, f = KAYNAKLAR[ad]
        print(f"== {ad} ({dil})", flush=True)
        t0 = time.time()
        y = Yazici(final, ad, dil, sayac, 1 if a.deneme else KOTA[ad])
        f(a, y)
        rapor[ad] = y.kapat(); rapor[ad]["sure_dk"] = round((time.time() - t0) / 60, 1)
        json.dump(rapor, open(rapor_yol, "w"), ensure_ascii=False, indent=1)
    top = Counter()
    for d in rapor.values():
        top[d["dil"]] += d.get("token", 0)
    print("TOPLAM:", {k: f"{v / 1e6:.1f}M" for k, v in top.items()}, f"= {sum(top.values()) / 1e6:.1f}M token")
    # inceleme için her kaynaktan 30 rastgele örnek
    inc = os.path.join(a.cikti, "inceleme"); os.makedirs(inc, exist_ok=True)
    for ad in rapor:
        yol = os.path.join(final, f"{ad}.jsonl.gz")
        if not os.path.exists(yol):
            continue
        rs = [r for _, r in zip(range(20000), jsonl_gz(yol))]
        random.Random(0).shuffle(rs)
        with open(os.path.join(inc, f"{ad}.md"), "w") as f:
            for r in rs[:30]:
                f.write(f"## {r['id']}  ({r.get('alt') or r.get('url') or ''})\n\n{r['text'][:2500]}\n\n")


if __name__ == "__main__":
    main()
