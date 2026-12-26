"""Büyük açık web derlemlerinden astronomi metnini fastText sınıflandırıcıyla süzer (DCLM / FineWeb-Edu yöntemi).

Dört adım; hepsi kaldığı yerden sürer, Colab'da `lm/colab/draugr_fasttext_veri.ipynb` sırayla çalıştırır:

    python lm/fasttext_suz.py ornek --is /content/ft                  # 1. etiketli örnekler (Vikipedi + web)
    python lm/fasttext_suz.py egit  --is /content/ft                  # 2. dil başına bir fastText modeli
    python lm/fasttext_suz.py suz   --is DRIVE/ft --dil en --hedef_kelime 300_000_000   # 3. web'i tara
    python lm/fasttext_suz.py birlestir --is DRIVE/ft --dil en --cikti DRIVE/ham/suzulmus  # 4. tekilleştir

1. Pozitif örnekler: Vikipedi'nin anahtar sözcük puanı yüksek (≥ 5 farklı astronomi terimi) maddeleri ve varsa
   Drive'daki ek astronomi metinleri (OpenStax, arXiv astro-ph özetleri…). Negatifler: astronomi dışı Vikipedi
   maddeleri, rastgele web belgeleri, yalnızca "yıldız"/"star" gibi bir iki terim geçen "zor" web belgeleri
   (futbol yıldızı, Yıldız soyadı…) ve astroloji/burç yazıları (gezegen adları geçtiği için en tehlikeli karışıklık).
2. fastText (kelime + 2'li kelime öbekleri) dil başına ayrı eğitilir; doğrulama bölümünde eşik başına isabet ve
   kapsama yazılır.
3. İngilizce için FineWeb-Edu, Türkçe için FineWeb-2 (ikisi de ODC-By 1.0) parke dosyaları tek tek indirilir, her
   belge puanlanır, eşiği geçenler `parcalar/<dil>/` altına yazılır, dosya silinir. Biten dosyalar `durum_<dil>.json`'a
   işlenir; oturum koparsa aynı komut kaldığı dosyadan sürer. Hedef kelimeye ulaşınca durur.
4. Birebir ve neredeyse aynı (MinHash, Jaccard ≥ 0,8) belgeler atılır; Vikipedi kopyası olan web sayfaları da
   (ham klasöründe Vikipedi astronomi dosyaları varsa). Çıktı `web_<dil>_astro.jsonl.gz`: derlem.py ile aynı biçim,
   paketle.py doğrudan okur; ortak.py'deki karışımda kendi ağırlığı var.

Metin üretilmez, çevrilmez: yalnızca kaynağın kendi metni seçilir. Yıldız sayıları yine yalnızca kartlardan gelir.
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from derlem import ASTRO_EN_RE, ASTRO_TR_RE, VIKI_SURUM, viki_temizle  # noqa: E402

WEB = {
    "en": dict(repo="HuggingFaceFW/fineweb-edu", yol="sample/100BT", kaynak="fineweb_edu", lisans="ODC-By 1.0"),
    "tr": dict(repo="HuggingFaceFW/fineweb-2", yol="data/tur_Latn/train", kaynak="fineweb_2", lisans="ODC-By 1.0"),
}
# İngilizce için tüm FineWeb-Edu'yu taramak: DRAUGR_WEB_EN_YOL=data (varsayılan: 100 milyar parçalık örnek).
if os.environ.get("DRAUGR_WEB_EN_YOL"):
    WEB["en"]["yol"] = os.environ["DRAUGR_WEB_EN_YOL"]
# Başka bir İngilizce web kaynağı: DRAUGR_WEB_EN=finefineweb → m-a-p/FineFineWeb astronomy/ (jsonl, FineWeb'den
# konuya göre ayrılmış; README'ye göre ~5,4B token; yaklaşık %30'u uzay sanayii/ürün sayfası, fastText ve sıkı
# süzgeç bunları ayıklar).
if os.environ.get("DRAUGR_WEB_EN") == "finefineweb":
    WEB["en"] = dict(repo="m-a-p/FineFineWeb", yol="astronomy", kaynak="finefineweb_astro",
                     lisans="Apache-2.0 (FineWeb ODC-By 1.0 türevi)")
ANAHTAR = {"en": ASTRO_EN_RE, "tr": ASTRO_TR_RE}
ASTROLOJI = {
    "en": [re.compile(p, re.I) for p in [r"horoscope", r"astrolog", r"zodiac sign", r"natal chart", r"birth chart",
                                         r"\btarot\b", r"sun sign", r"rising sign", r"mercury retrograde"]],
    "tr": [re.compile(p, re.I) for p in [r"\bburc", r"\bburç", r"astroloji", r"astrolog", r"yükselen", r"horoskop",
                                         r"doğum haritası", r"natal harita", r"\btarot\b", r"\bfal\b", r"retrosu"]],
}
ETIKET_POZ, ETIKET_NEG = "__label__astro", "__label__diger"
KELIME = re.compile(r"\w+", re.UNICODE)


# ---------------------------------------------------------------- ortak yardımcılar

def puan(desenler, metin, bas=3000):
    """Metnin başında geçen farklı terim sayısı."""
    m = metin[:bas]
    return sum(1 for p in desenler if p.search(m))


def ft_metin(metin, dil, en_cok=800):
    """fastText girdisi: küçük harf, yalnızca kelimeler, tek satır."""
    if dil == "tr":
        metin = metin.replace("I", "ı").replace("İ", "i")
    return " ".join(KELIME.findall(metin.lower())[:en_cok])


def anahtar(metin):
    return hashlib.md5(re.sub(r"\W+", " ", metin.lower()).strip().encode()).hexdigest()[:16]


def yeterli_mi(metin):
    """Hafif kalite süzgeci (FineWeb zaten Gopher/C4 süzgeçlerinden geçmiş)."""
    if len(metin) < 400:
        return False
    k = metin.split()
    if len(k) < 60:
        return False
    ort = sum(len(w) for w in k) / len(k)
    if not 3 <= ort <= 12:
        return False
    harf = sum(c.isalpha() for c in metin) / len(metin)
    return harf >= 0.6


def akis(ad, ayar=None):
    from datasets import load_dataset
    return load_dataset(ad, ayar, split="train", streaming=True)


def ft_yukle(yol):
    import fasttext
    fasttext.FastText.eprint = lambda *a, **k: None  # eski API uyarısını sustur
    return fasttext.load_model(yol)


def ft_olasilik(model, metin):
    """P(astro). model.f.predict kullanılır: fasttext'in Python sarmalayıcısı numpy 2 ile hata veriyor."""
    sonuc = model.f.predict(metin, 2, 0.0, "strict")
    for p, etiket in sonuc:
        if etiket == ETIKET_POZ:
            return min(1.0, float(p))
    return 0.0


# ---------------------------------------------------------------- 1. örnekler

def ek_metinler(klasor, dil):
    """Drive'daki ek astronomi metinleri (GOREV.md biçimi, kontrol.py'den geçmiş)."""
    if not klasor or not os.path.isdir(klasor):
        return
    for yol in sorted(glob.glob(os.path.join(klasor, "**", "*.jsonl*"), recursive=True)):
        if "sonra_karar" in yol:
            continue
        op = gzip.open if yol.endswith(".gz") else open
        with op(yol, "rt", encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("dil") == dil and r.get("konu", "astronomi") == "astronomi" and len(r.get("text", "")) >= 300:
                    yield r["text"]


def ornek(a):
    rng = random.Random(0)
    os.makedirs(a.is_klasoru, exist_ok=True)
    for dil in a.diller.split(","):
        hedef = os.path.join(a.is_klasoru, f"ornek_{dil}.txt")
        if os.path.exists(hedef):
            print(f"{hedef} var, atlandı.")
            continue
        des, ast = ANAHTAR[dil], ASTROLOJI[dil]
        poz, neg_viki, neg_web, neg_zor, neg_astroloji = [], [], [], [], []
        t0 = time.time()

        print(f"[{dil}] Vikipedi taranıyor (en çok {a.viki_tarama:,} madde)…", flush=True)
        for i, r in enumerate(akis("wikimedia/wikipedia", f"{VIKI_SURUM}.{dil}")):
            if i >= a.viki_tarama or (len(poz) >= a.poz and len(neg_viki) >= a.poz):
                break
            t = viki_temizle(r["text"])
            if len(t) < 400 or "anlam ayrımı" in r["title"].lower():
                continue
            p = puan(des, r["title"] + "\n" + t)
            if p >= 5 and puan(ast, t) < 2 and len(poz) < a.poz:
                poz.append(t)
            elif p <= 1 and len(neg_viki) < a.poz and rng.random() < 0.3:
                neg_viki.append(t)
        n_viki = len(poz)
        for t in ek_metinler(a.ek, dil):
            if len(poz) >= n_viki + a.poz // 2:
                break
            poz.append(t)
        print(f"[{dil}] pozitif: {n_viki:,} Vikipedi + {len(poz) - n_viki:,} ek metin "
              f"({time.time() - t0:.0f} sn)", flush=True)

        w = WEB[dil]
        print(f"[{dil}] {w['repo']} başından negatif örnekler…", flush=True)
        for i, r in enumerate(akis(w["repo"], "tur_Latn" if dil == "tr" else "sample-10BT")):
            if i >= a.web_tarama or (len(neg_web) >= a.poz and len(neg_zor) >= a.poz // 2
                                     and len(neg_astroloji) >= a.poz // 4):
                break
            t = r["text"]
            if len(t) < 300:
                continue
            p, pa = puan(des, t), puan(ast, t)
            if pa >= 2 and len(neg_astroloji) < a.poz // 4:
                neg_astroloji.append(t)
            elif p == 0 and len(neg_web) < a.poz:
                neg_web.append(t)
            elif 1 <= p <= 2 and len(neg_zor) < a.poz // 2:
                neg_zor.append(t)
        neg = neg_viki + neg_web + neg_zor + neg_astroloji
        print(f"[{dil}] negatif: Vikipedi {len(neg_viki):,}, web {len(neg_web):,}, zor {len(neg_zor):,}, "
              f"astroloji {len(neg_astroloji):,}", flush=True)
        satirlar = [f"{ETIKET_POZ} {ft_metin(t, dil)}" for t in poz] + [f"{ETIKET_NEG} {ft_metin(t, dil)}" for t in neg]
        rng.shuffle(satirlar)
        with open(hedef + ".tmp", "w", encoding="utf-8") as fh:
            fh.write("\n".join(s for s in satirlar if len(s) > 40) + "\n")
        os.replace(hedef + ".tmp", hedef)
        print(f"[{dil}] → {hedef}: {len(satirlar):,} satır", flush=True)


# ---------------------------------------------------------------- 2. eğitim

def egit(a):
    import fasttext
    for dil in a.diller.split(","):
        yol = os.path.join(a.is_klasoru, f"ornek_{dil}.txt")
        satirlar = open(yol, encoding="utf-8").read().splitlines()
        n_val = max(200, len(satirlar) // 10)
        tr, va = os.path.join(a.is_klasoru, f"ft_{dil}_train.txt"), os.path.join(a.is_klasoru, f"ft_{dil}_val.txt")
        open(tr, "w", encoding="utf-8").write("\n".join(satirlar[n_val:]) + "\n")
        open(va, "w", encoding="utf-8").write("\n".join(satirlar[:n_val]) + "\n")
        model = fasttext.train_supervised(input=tr, epoch=a.tur, lr=0.2, wordNgrams=2, dim=64, minCount=3,
                                          bucket=2_000_000, loss="softmax", thread=os.cpu_count(), verbose=0)
        gercek, olasilik = [], []
        for s in satirlar[:n_val]:
            etiket, _, metin = s.partition(" ")
            gercek.append(etiket == ETIKET_POZ)
            olasilik.append(ft_olasilik(model, metin))
        print(f"[{dil}] doğrulama: {n_val:,} örnek ({sum(gercek):,} pozitif)")
        print("   eşik  isabet  kapsama   (isabet: 'astro' dediklerinin ne kadarı gerçekten astro)")
        for esik in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
            sec = [g for g, p in zip(gercek, olasilik) if p >= esik]
            isabet = sum(sec) / max(1, len(sec))
            kapsama = sum(sec) / max(1, sum(gercek))
            print(f"   {esik:.2f}  {isabet:6.1%}  {kapsama:7.1%}")
        # Sıkıştırılmış model (.ftz): süzmede her işçi kendi kopyasını yükler, 500 MB yerine birkaç MB.
        model.quantize(input=tr, retrain=True, cutoff=300_000, qnorm=True, thread=os.cpu_count())
        uyusma = sum((ft_olasilik(model, s.partition(" ")[2]) >= 0.5) == g for s, g in zip(satirlar[:n_val], gercek))
        cikti = os.path.join(a.is_klasoru, f"astro_{dil}.ftz")
        model.save_model(cikti)
        print(f"[{dil}] model → {cikti} ({os.path.getsize(cikti) / 1e6:.1f} MB; sıkıştırılmış hâliyle doğrulukta "
              f"%{100 * uyusma / n_val:.1f})", flush=True)


# ---------------------------------------------------------------- 3. süzme

def parke_listesi(dil, yerel=None):
    if yerel:
        return sorted(glob.glob(os.path.join(yerel, "**", "*.parquet"), recursive=True)
                      + glob.glob(os.path.join(yerel, "**", "*.jsonl"), recursive=True))
    from huggingface_hub import HfApi
    w = WEB[dil]
    dosyalar = sorted(f.path for f in HfApi().list_repo_tree(w["repo"], path_in_repo=w["yol"], repo_type="dataset",
                                                             recursive=True) if f.path.endswith((".parquet", ".jsonl")))
    if not dosyalar:
        raise SystemExit(f"{w['repo']}/{w['yol']} altında parke dosyası bulunamadı; WEB sözlüğündeki yolu düzeltin.")
    # Sabit tohumla karıştır: farklı Common Crawl dökümlerinden çeşitlilik, derlem.py'nin web_tr için okuduğu
    # ilk dosyalarla daha az çakışma.
    random.Random(42).shuffle(dosyalar)
    if os.environ.get("DRAUGR_TERS") == "1":  # ikinci oturum listeyi sondan tarar, ilkiyle çakışmaz
        dosyalar.reverse()
    return dosyalar


_model = None


def _isci_baslat(model_yolu):
    global _model
    _model = ft_yukle(model_yolu)


def _dosya_isle(is_):
    """Bir parke dosyasını indir, puanla, eşiği geçenleri yaz, dosyayı sil. (sıra, ad, sayılar) döndürür."""
    import pyarrow.parquet as pq
    sira, yol, dil, esik, parca_klasoru, yerel, gecici = is_
    w = WEB[dil]
    if yerel:
        dosya = yol
    else:
        from huggingface_hub import hf_hub_download
        for deneme in range(5):
            try:
                dosya = hf_hub_download(w["repo"], yol, repo_type="dataset", local_dir=os.path.join(gecici, str(sira)))
                break
            except Exception as e:  # ağ hatası: bekle, yeniden dene
                if deneme == 4:
                    return sira, yol, {"hata": str(e)[:200]}
                time.sleep(10 * (deneme + 1))
    ast = ASTROLOJI[dil]
    from web_sikilik import sikilik
    sayi = {"belge": 0, "secilen": 0, "kelime": 0, "astroloji": 0}
    hedef = os.path.join(parca_klasoru, f"{w['kaynak']}_{sira:05d}.jsonl.gz")

    def gruplar():
        if dosya.endswith(".jsonl"):
            d = {"text": [], "url": []}
            with open(dosya, encoding="utf-8") as fh:
                for satir in fh:
                    r = json.loads(satir)
                    d["text"].append(r.get("text"))
                    d["url"].append(r.get("url"))
                    if len(d["text"]) == 4096:
                        yield d
                        d = {"text": [], "url": []}
            if d["text"]:
                yield d
            return
        pf = pq.ParquetFile(dosya)
        sutunlar = [c for c in ("text", "url", "id") if c in pf.schema_arrow.names]
        for grup in pf.iter_batches(batch_size=4096, columns=sutunlar):
            yield grup.to_pydict()

    with gzip.open(hedef + ".tmp", "wt", encoding="utf-8", compresslevel=3) as fo:
        for d in gruplar():
            for j, t in enumerate(d["text"]):
                sayi["belge"] += 1
                if not t or not yeterli_mi(t):
                    continue
                p = ft_olasilik(_model, ft_metin(t, dil))
                if p < esik:
                    continue
                if puan(ast, t) >= 2:
                    sayi["astroloji"] += 1
                    continue
                url = d["url"][j] if "url" in d else None
                if dil == "en":
                    neden, t2 = sikilik(t, url or "")
                    if neden:
                        sayi[neden] = sayi.get(neden, 0) + 1
                        continue
                    t = t2
                kayit = {"text": t.strip(), "url": url, "skor": round(p, 4),
                         "kaynak": w["kaynak"], "lisans": w["lisans"], "dil": dil}
                fo.write(json.dumps(kayit, ensure_ascii=False) + "\n")
                sayi["secilen"] += 1
                sayi["kelime"] += len(t.split())
    os.replace(hedef + ".tmp", hedef)
    if not yerel:
        os.remove(dosya)
    return sira, yol, sayi


def suz(a):
    from multiprocessing import Pool
    dil = a.dil
    model_yolu = os.path.join(a.is_klasoru, f"astro_{dil}.ftz")
    parca_klasoru = os.path.join(a.is_klasoru, "parcalar", dil)
    os.makedirs(parca_klasoru, exist_ok=True)
    durum_yolu = os.path.join(a.is_klasoru, f"durum_{dil}.json")
    durum = json.load(open(durum_yolu)) if os.path.exists(durum_yolu) else {"biten": {}, "esik": a.esik}
    if durum.get("esik") != a.esik:
        print(f"Uyarı: önceki dosyalar {durum.get('esik')} eşiğiyle süzülmüştü, yenileri {a.esik} ile süzülecek.")
    dosyalar = parke_listesi(dil, a.yerel)
    toplam = lambda: sum(s.get("kelime", 0) for s in durum["biten"].values())  # noqa: E731
    bekleyen = [(i, y) for i, y in enumerate(dosyalar) if y not in durum["biten"]]
    if a.en_cok_dosya:
        bekleyen = bekleyen[: max(0, a.en_cok_dosya - len(durum["biten"]))]
    print(f"[{dil}] {len(dosyalar):,} dosya, {len(durum['biten']):,} bitmiş, şimdiye kadar {toplam():,} kelime; "
          f"hedef {a.hedef_kelime:,}", flush=True)
    if toplam() >= a.hedef_kelime or not bekleyen:
        print("Hedefe ulaşılmış ya da taranacak dosya kalmamış.")
        return
    # İşçiler başlamadan süzgeci burada bir kez yükle: fasttext kurulu değilse ya da model yoksa havuz sonsuza dek
    # çöken işçi açmasın, hemen anlaşılır bir hatayla dursun.
    if not os.path.exists(model_yolu):
        raise SystemExit(f"Süzgeç yok: {model_yolu}. Önce 'ornek' ve 'egit' adımlarını çalıştırın.")
    ft_yukle(model_yolu)
    gecici = a.gecici or os.path.join("/tmp", f"ft_parke_{dil}")
    isler = [(i, y, dil, a.esik, parca_klasoru, a.yerel, gecici) for i, y in bekleyen]
    t0, taranan = time.time(), 0
    with Pool(a.isci, initializer=_isci_baslat, initargs=(model_yolu,)) as havuz:
        for sira, yol, sayi in havuz.imap_unordered(_dosya_isle, isler):
            if "hata" in sayi:
                print(f"  {yol}: indirilemedi ({sayi['hata']}); sonraki çalıştırmada yeniden denenecek", flush=True)
                continue
            durum["biten"][yol] = sayi
            durum["esik"] = a.esik
            json.dump(durum, open(durum_yolu + ".tmp", "w"), indent=0)
            os.replace(durum_yolu + ".tmp", durum_yolu)
            taranan += sayi["belge"]
            hiz = taranan / (time.time() - t0)
            print(f"  {os.path.basename(yol)}: {sayi['belge']:,} belge → {sayi['secilen']:,} astro "
                  f"(%{100 * sayi['secilen'] / max(1, sayi['belge']):.2f}, {sayi['astroloji']} astroloji atıldı; "
                  f"sıkı süzgeç: {', '.join(f'{k} {v}' for k, v in sayi.items() if k not in ('belge', 'secilen', 'kelime', 'astroloji'))}) | "
                  f"toplam {toplam():,} kelime | {hiz:,.0f} belge/sn", flush=True)
            if toplam() >= a.hedef_kelime:
                print("Hedef kelimeye ulaşıldı.", flush=True)
                havuz.terminate()
                break
            if os.environ.get("DRAUGR_SURE_DK") and time.time() - t0 > 60 * float(os.environ["DRAUGR_SURE_DK"]):
                print("Süre sınırına ulaşıldı; kalan dosyalar sonraki çalıştırmaya.", flush=True)
                havuz.terminate()
                break
    print(f"[{dil}] bitti: {toplam():,} kelime, {(time.time() - t0) / 60:.0f} dk", flush=True)


# ---------------------------------------------------------------- 4. tekilleştirme

def _minhash(metin, num_perm):
    from datasketch import MinHash
    k = KELIME.findall(metin.lower())[:2000]
    m = MinHash(num_perm=num_perm, seed=1)
    m.update_batch([" ".join(k[i:i + 5]).encode() for i in range(max(1, len(k) - 4))])
    return m


_bir_dil, _bir_perm = "en", 64


def _birlestir_isci(dil, num_perm):
    global _bir_dil, _bir_perm
    _bir_dil, _bir_perm = dil, num_perm


def _birlestir_hazirla(satir):
    """İşçide: satırı çöz, (İngilizcede) sıkı süzgeç, tam kopya anahtarı ve MinHash imzası."""
    r = json.loads(satir)
    if _bir_dil == "en":  # ilk toplamanın (eski_*) sayfaları da aynı sıkı süzgeçten geçsin
        from web_sikilik import sikilik
        neden, t2 = sikilik(r["text"], r.get("url") or "")
        if neden:
            return neden, None, None, None
        r["text"] = t2
    return "", r, anahtar(r["text"]), _minhash(r["text"], _bir_perm)


def birlestir(a):
    from datasketch import MinHashLSH
    dil = a.dil
    parcalar = sorted(glob.glob(os.path.join(a.is_klasoru, "parcalar", dil, "*.jsonl.gz")))
    lsh = MinHashLSH(threshold=0.8, num_perm=a.num_perm)
    gorulen = set()
    say = {"okunan": 0, "birebir": 0, "benzer": 0, "viki_kopyasi": 0, "yazilan": 0, "kelime": 0}
    # Vikipedi'nin kendisi zaten derlemde: onun kopyası olan web sayfaları atılır.
    for ad in (f"wiki_{dil}_astro",):
        yol = os.path.join(a.ham, ad + ".jsonl.gz") if a.ham else ""
        if yol and os.path.exists(yol):
            with gzip.open(yol, "rt", encoding="utf-8") as fh:
                for i, line in enumerate(fh):
                    t = json.loads(line)["text"]
                    lsh.insert(f"v{i}", _minhash(t.split("\n\n", 1)[-1], a.num_perm))
            print(f"  {ad}: {i + 1:,} madde LSH'ye eklendi", flush=True)
    os.makedirs(a.cikti, exist_ok=True)
    hedef = os.path.join(a.cikti, f"web_{dil}_astro.jsonl.gz")
    # Ağır iş (sıkı süzgeç + MinHash imzası) işçi havuzunda paralel; LSH karşılaştırması sırayla ana süreçte.
    from multiprocessing import Pool
    with gzip.open(hedef + ".tmp", "wt", encoding="utf-8", compresslevel=3) as fo, \
            Pool(a.isci, initializer=_birlestir_isci, initargs=(dil, a.num_perm)) as havuz:
        for p in parcalar:
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                for neden, r, k, m in havuz.imap(_birlestir_hazirla, fh, chunksize=256):
                    say["okunan"] += 1
                    if neden:
                        say["sikilik_" + neden] = say.get("sikilik_" + neden, 0) + 1
                        continue
                    if k in gorulen:
                        say["birebir"] += 1
                        continue
                    gorulen.add(k)
                    es = lsh.query(m)
                    if es:
                        say["viki_kopyasi" if any(e.startswith("v") for e in es) else "benzer"] += 1
                        continue
                    lsh.insert(k, m)
                    fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                    say["yazilan"] += 1
                    say["kelime"] += len(r["text"].split())
            print(f"  {os.path.basename(p)}: {say}", flush=True)
    os.replace(hedef + ".tmp", hedef)
    json.dump(say, open(os.path.join(a.cikti, f"web_{dil}_astro_ozet.json"), "w"), indent=1)
    print(f"[{dil}] → {hedef}: {json.dumps(say)}", flush=True)


def gozden_gecir(a):
    """Eşiğin çevresinden rastgele örnekler: insan gözüyle kontrol için."""
    rng = random.Random(1)
    parcalar = sorted(glob.glob(os.path.join(a.is_klasoru, "parcalar", a.dil, "*.jsonl.gz")))
    kayitlar = []
    for p in parcalar[:20]:
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            kayitlar += [json.loads(line) for line in fh]
    for alt, ust in ((a.esik, 0.9), (0.9, 0.99), (0.99, 1.01)):
        grup = [r for r in kayitlar if alt <= r["skor"] < ust]
        print(f"\n===== skor {alt:.2f}-{min(ust, 1):.2f}: {len(grup):,} belge, 5 örnek =====")
        for r in rng.sample(grup, min(5, len(grup))):
            print(f"\n[{r['skor']}] {r.get('url')}\n{r['text'][:500]}…")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    alt = ap.add_subparsers(dest="adim", required=True)

    def ekle(ad):
        p = alt.add_parser(ad)
        p.add_argument("--is", dest="is_klasoru", required=True, help="çalışma klasörü (Drive'da olmalı)")
        return p

    p = ekle("ornek")
    p.add_argument("--diller", default="en,tr")
    p.add_argument("--poz", type=int, default=40_000, help="dil başına en çok pozitif örnek")
    p.add_argument("--viki_tarama", type=int, default=2_000_000)
    p.add_argument("--web_tarama", type=int, default=600_000)
    p.add_argument("--ek", default="", help="ek astronomi metinleri klasörü (Draugr/ham/ek)")
    p = ekle("egit")
    p.add_argument("--diller", default="en,tr")
    p.add_argument("--tur", type=int, default=8)
    p = ekle("suz")
    p.add_argument("--dil", required=True, choices=["en", "tr"])
    p.add_argument("--esik", type=float, default=0.8)
    p.add_argument("--hedef_kelime", type=int, default=300_000_000)
    p.add_argument("--isci", type=int, default=os.cpu_count())
    p.add_argument("--en_cok_dosya", type=int, default=0, help="taranacak en çok dosya (0 = sınırsız)")
    p.add_argument("--yerel", default="", help="Hugging Face yerine bu klasördeki parke dosyaları")
    p.add_argument("--gecici", default="", help="indirilen parke dosyaları için yerel disk (Drive değil)")
    p = ekle("birlestir")
    p.add_argument("--dil", required=True, choices=["en", "tr"])
    p.add_argument("--cikti", required=True, help="ham klasörü: web_<dil>_astro.jsonl.gz buraya yazılır")
    p.add_argument("--ham", default="", help="derlem.py çıktısı: Vikipedi kopyalarını atmak için")
    p.add_argument("--num_perm", type=int, default=64)
    p.add_argument("--isci", type=int, default=os.cpu_count())
    p = ekle("gozden_gecir")
    p.add_argument("--dil", required=True, choices=["en", "tr"])
    p.add_argument("--esik", type=float, default=0.8)
    a = ap.parse_args()
    {"ornek": ornek, "egit": egit, "suz": suz, "birlestir": birlestir, "gozden_gecir": gozden_gecir}[a.adim](a)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # Hugging Face akışının arka plan iş parçacıkları süreci açık tutmasın
