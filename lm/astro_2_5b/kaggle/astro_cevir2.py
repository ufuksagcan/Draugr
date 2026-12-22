# Draugr astronomi ön eğitim verisi · Kaggle çeviri turu 2+ (GPU T4 x2).
# Girdi: birleştirme çekirdeğinin çıktısı (final/ = süzülmüş, tekilleştirilmiş İngilizce). Daha önce çevrilmiş belgeler
# (final/ceviri_*) atlanır. Çıktı yalnız ceviri/ — Türkçe süzgeç ve seçim bir sonraki birleştirmede yapılır.
import glob, os, shutil, subprocess, sys
HEDEF = 400_000_000           # GPU başına en çok İngilizce token (süre sınırı önce gelir)
SURE = "640"                  # dakika
CEVIR = "wiki_en,wikimedia,arxiv_ozet,ccorpus"
DAL = "claude/project-thread-my5rxh"
def run(*a, bekle=True):
    print("$", " ".join(a), flush=True)
    return subprocess.run(list(a), check=True) if bekle else subprocess.Popen(list(a))
run("pip", "install", "-q", "sentencepiece", "ctranslate2", "sacremoses", "nvidia-cublas-cu12")
import site
lib = [d for sp in site.getsitepackages() for d in glob.glob(f"{sp}/nvidia/*/lib")]
os.environ["LD_LIBRARY_PATH"] = ":".join(lib + [os.environ.get("LD_LIBRARY_PATH", "")])
try:
    import fasttext  # noqa
except ImportError:
    run("pip", "install", "-q", "fasttext-wheel")
T = "/kaggle/temp"; os.makedirs(T, exist_ok=True)
D = f"{T}/draugr"
if not os.path.exists(D):
    run("git", "clone", "-q", "--depth", "1", "-b", DAL, "https://github.com/ufuksagcan/Draugr.git", D)
onceki = glob.glob("/kaggle/input/**/astro/rapor.json", recursive=True)
assert onceki, "birleştirme çekirdeğinin çıktısı bulunamadı"
KOK = os.path.dirname(onceki[0])
IS = f"{T}/astro"; os.makedirs(f"{IS}/final", exist_ok=True)
for ad in CEVIR.split(","):
    f = f"{KOK}/final/{ad}.jsonl.gz"
    if os.path.exists(f):
        os.symlink(f, f"{IS}/final/{ad}.jsonl.gz")
os.environ["DRAUGR_SP"] = f"{D}/model/draugr_sp.model"
os.environ["PYTHONUNBUFFERED"] = "1"
P = f"{D}/lm/astro_2_5b"
run(sys.executable, "-c", f"import sys; sys.path.insert(0,'{P}'); import astro_cevir_tr as C; C.Cevirmen(0,'{IS}')")
ps = [run(sys.executable, f"{P}/astro_cevir_tr.py", "--is", IS, "--gpu", str(g), "--parca", f"{g}/2",
          "--hedef_token", str(HEDEF), "--sure_dk", SURE, "--kaynaklar", CEVIR,
          "--onceki", f"{KOK}/final/ceviri_*.jsonl.gz", bekle=False) for g in (0, 1)]
for p in ps:
    assert p.wait() == 0
W = "/kaggle/working/astro"; os.makedirs(f"{W}/ceviri", exist_ok=True)
for f in sorted(glob.glob(f"{IS}/ceviri/ceviri_*.0.jsonl.gz")):
    hedef = f"{W}/ceviri/" + os.path.basename(f).replace(".0.jsonl.gz", ".t2.jsonl.gz")
    with open(hedef, "wb") as fo:
        for parca in sorted(glob.glob(f.replace(".0.jsonl.gz", ".*.jsonl.gz"))):
            fo.write(open(parca, "rb").read())
for f in glob.glob(f"{IS}/ceviri/istatistik.*.json"):
    shutil.copy(f, f"{W}/ceviri/")
open(f"{W}/durum.json", "w").write("{}")   # birleştirme çekirdeği girdi klasörünü durum.json/rapor.json'dan bulur
