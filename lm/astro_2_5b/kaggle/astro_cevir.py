# Draugr astronomi ön eğitim verisi · Kaggle 2. çekirdek (GPU T4 x2): 1. çekirdeğin çıktısından İngilizce kitap ve
# Vikipedi metnini Türkçeye çevirir, Türkçe fastText süzgecini yeniden eğitir, seçimi yeniler.
import glob, gzip, json, os, shutil, subprocess, sys
HEDEF = int(os.environ.get("HEDEF_TOKEN", "3000000"))   # GPU başına çevrilecek İngilizce token
SURE = os.environ.get("SURE_DK", "70")
# Girdi çekirdeklerinden yalnız bu adaylar alınır (boş = hepsi); büyük kaynaklar (arxiv_tam, ccorpus) çeviri
# çekirdeğinde puanlanmaz, birleştirme çekirdeğinin işi.
ADAY_SEC = os.environ.get("ADAY_SEC", "")
CEVIR = os.environ.get("CEVIR", "libretexts,pressbooks,doab,wiki_en,arxiv_ozet")
DAL = "claude/project-thread-my5rxh"
def run(*a, bekle=True):
    print("$", " ".join(a), flush=True)
    return subprocess.run(list(a), check=True) if bekle else subprocess.Popen(list(a))
run("pip", "install", "-q", "datasketch", "sentencepiece", "ctranslate2", "sacremoses", "nvidia-cublas-cu12")
# CTranslate2 CUDA 12 kitaplıklarını pip'in nvidia paketlerinde arar
import site
lib = [d for sp in site.getsitepackages() for d in glob.glob(f"{sp}/nvidia/*/lib")]
os.environ["LD_LIBRARY_PATH"] = ":".join(lib + [os.environ.get("LD_LIBRARY_PATH", "")])
print("LD_LIBRARY_PATH +", lib, flush=True)
try:
    import fasttext  # noqa
except ImportError:
    run("pip", "install", "-q", "fasttext-wheel")
T = "/kaggle/temp"; os.makedirs(T, exist_ok=True)
D = f"{T}/draugr"
if not os.path.exists(D):
    run("git", "clone", "-q", "--depth", "1", "-b", DAL, "https://github.com/ufuksagcan/Draugr.git", D)
onceki = glob.glob("/kaggle/input/**/astro/durum.json", recursive=True)
assert onceki, "toplama çekirdeğinin çıktısı bulunamadı"
IS = f"{T}/astro"
for o in onceki:                      # birden çok toplama çekirdeği: aday/neg dosyaları birleşir (adlar ayrı)
    kok = os.path.dirname(o)
    for alt in ("aday", "neg"):
        os.makedirs(f"{IS}/{alt}", exist_ok=True)
        for f in glob.glob(f"{kok}/{alt}/*.jsonl.gz"):
            ad = os.path.basename(f).split(".")[0]
            if ADAY_SEC and ad not in ADAY_SEC.split(",") and alt == "aday":
                continue
            shutil.copy(f, f"{IS}/{alt}/")
for f in glob.glob(f"{D}/lm/astro_2_5b/ayar/*"):
    shutil.copy(f, IS)
os.environ["DRAUGR_SP"] = f"{D}/model/draugr_sp.model"
os.environ["PYTHONUNBUFFERED"] = "1"
P = f"{D}/lm/astro_2_5b"
# İnceleme döngüsünde güncellenen kurallar/etiketlerle EN ve TR süzgeçlerini yeniden eğit, seçimi yenile
for dil in ("en", "tr"):
    for adim in ("etiket", "egit", "puanla"):
        run(sys.executable, f"{P}/astro_ft.py", adim, "--is", IS, "--dil", dil)
    run(sys.executable, f"{P}/astro_ft.py", "incele", "--is", IS, "--dil", dil, "--etiket", "son")
run(sys.executable, f"{P}/astro_ft.py", "sec", "--is", IS)
# Modeli bir kez CTranslate2'ye çevir (iki süreç aynı anda çevirmesin)
run(sys.executable, "-c", f"import sys; sys.path.insert(0,'{P}'); import astro_cevir_tr as C; C.Cevirmen(0,'{IS}')")
ps = [run(sys.executable, f"{P}/astro_cevir_tr.py", "--is", IS, "--gpu", str(g), "--parca", f"{g}/2",
          "--hedef_token", str(HEDEF), "--sure_dk", SURE, "--kaynaklar", CEVIR,
          bekle=False) for g in (0, 1)]
for p in ps:
    assert p.wait() == 0
# Parçaları birleştir
for f in sorted(glob.glob(f"{IS}/ceviri/ceviri_*.0.jsonl.gz")):
    hedef = f.replace(".0.jsonl.gz", ".jsonl.gz")
    with open(hedef, "wb") as fo:
        for parca in sorted(glob.glob(f.replace(".0.jsonl.gz", ".*.jsonl.gz"))):
            if parca != hedef:
                fo.write(open(parca, "rb").read()); os.remove(parca)
for adim in ("etiket", "egit", "puanla"):
    run(sys.executable, f"{P}/astro_ft.py", adim, "--is", IS, "--dil", "tr")
run(sys.executable, f"{P}/astro_ft.py", "incele", "--is", IS, "--dil", "tr", "--etiket", "v1_ceviri")
run(sys.executable, f"{P}/astro_ft.py", "sec", "--is", IS)
W = "/kaggle/working/astro"; os.makedirs(W, exist_ok=True)
for ad in ("ceviri", "puan", "inceleme", "final"):
    if os.path.exists(f"{IS}/{ad}"):
        shutil.copytree(f"{IS}/{ad}", f"{W}/{ad}", dirs_exist_ok=True)
for f in glob.glob(f"{IS}/*.json") + glob.glob(f"{IS}/ft_*.bin") + glob.glob(f"{IS}/*.tsv"):
    shutil.copy(f, W)
print(open(f"{IS}/rapor.json").read())
