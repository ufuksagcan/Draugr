# Draugr astronomi ön eğitim verisi · Kaggle çeviri turu 2+ (GPU T4 x2).
# Girdi: birleştirme çekirdeğinin çıktısı (final/ = süzülmüş, tekilleştirilmiş İngilizce). Daha önce çevrilmiş belgeler
# (final/ceviri_*) atlanır. Çıktı yalnız ceviri/ — Türkçe süzgeç ve seçim bir sonraki birleştirmede yapılır.
import glob, os, shutil, subprocess, sys
HEDEF = 400_000_000           # GPU başına en çok İngilizce token (süre sınırı önce gelir)
SURE = "640"                  # dakika
CEVIR = "wiki_en,wikimedia,arxiv_ozet,ccorpus"
CPU_PARCA = ""                # ör. "2/5": GPU yerine CPU'da (int8, beam 2) belgelerin 2/5 dilimi; boş = iki GPU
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
if CPU_PARCA:
    isler = [("-1", CPU_PARCA, "2")]
else:
    run(sys.executable, "-c", f"import sys; sys.path.insert(0,'{P}'); import astro_cevir_tr as C; C.Cevirmen(0,'{IS}')")
    isler = [(str(g), f"{g}/2", "3") for g in (0, 1)]
ps = [run(sys.executable, f"{P}/astro_cevir_tr.py", "--is", IS, "--gpu", g, "--parca", parca, "--beam", beam,
          "--hedef_token", str(HEDEF), "--sure_dk", SURE, "--kaynaklar", CEVIR,
          "--onceki", f"{KOK}/final/ceviri_*.jsonl.gz", bekle=False) for g, parca, beam in isler]
for p in ps:
    assert p.wait() == 0
W = "/kaggle/working/astro"; os.makedirs(f"{W}/ceviri", exist_ok=True)
ek = "c" + CPU_PARCA.split("/")[0] if CPU_PARCA else "t2"
adlar = {os.path.basename(f).split(".")[0] for f in glob.glob(f"{IS}/ceviri/ceviri_*.jsonl.gz")}
for ad in sorted(adlar):
    with open(f"{W}/ceviri/{ad}.{ek}.jsonl.gz", "wb") as fo:
        for parca in sorted(glob.glob(f"{IS}/ceviri/{ad}.*.jsonl.gz")):
            fo.write(open(parca, "rb").read())
for f in glob.glob(f"{IS}/ceviri/istatistik.*.json"):
    shutil.copy(f, f"{W}/ceviri/")
open(f"{W}/durum.json", "w").write("{}")   # birleştirme çekirdeği girdi klasörünü durum.json/rapor.json'dan bulur
