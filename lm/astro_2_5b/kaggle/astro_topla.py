# Draugr astronomi ön eğitim verisi · Kaggle 1. çekirdek (CPU): topla → temizle → fastText (EN, TR) → seç.
# Ayar: ORAN=0.01 deneme (%1); 1.0 tam çalışma. Girdi veri seti: Cornell-University/arxiv (kataloğun kendisi).
import glob, json, os, shutil, subprocess, sys
ORAN = float(os.environ.get("ORAN", "0.01"))
DAL = "claude/project-thread-my5rxh"
def run(*a):
    print("$", " ".join(a), flush=True)
    subprocess.run(list(a), check=True)
run("pip", "install", "-q", "datasketch", "sentencepiece", "huggingface_hub", "pyarrow")
try:
    import fasttext  # noqa
except ImportError:
    try:
        run("pip", "install", "-q", "fasttext-wheel")
    except subprocess.CalledProcessError:
        run("pip", "install", "-q", "fasttext")
T = "/kaggle/temp"; os.makedirs(T, exist_ok=True)
D = f"{T}/draugr"
if not os.path.exists(D):
    run("git", "clone", "-q", "--depth", "1", "-b", DAL, "https://github.com/ufuksagcan/Draugr.git", D)
IS = f"{T}/astro"; os.makedirs(IS, exist_ok=True)
for f in glob.glob(f"{D}/lm/astro_2_5b/ayar/*"):
    shutil.copy(f, IS)
os.environ["DRAUGR_SP"] = f"{D}/model/draugr_sp.model"
os.environ["PYTHONUNBUFFERED"] = "1"
P = f"{D}/lm/astro_2_5b"
meta = glob.glob("/kaggle/input/**/arxiv-metadata-oai-snapshot.json", recursive=True)
assert meta, "arXiv kataloğu bulunamadı"
run(sys.executable, f"{P}/astro_veri_topla.py", "--is", IS, "--oran", str(ORAN), "--arxiv_meta", meta[0])
W = "/kaggle/working/astro"; os.makedirs(W, exist_ok=True)
def kopyala():
    for ad in ("aday", "neg", "puan", "inceleme", "final"):
        if os.path.exists(f"{IS}/{ad}"):
            shutil.copytree(f"{IS}/{ad}", f"{W}/{ad}", dirs_exist_ok=True)
    for f in glob.glob(f"{IS}/*.json") + glob.glob(f"{IS}/*.tsv") + glob.glob(f"{IS}/ft_*.bin"):
        shutil.copy(f, W)
kopyala()   # toplama bitti: süzgeç adımları çökerse de adaylar kalsın
for dil in ("en", "tr"):
    for adim in ("etiket", "egit", "puanla", "incele"):
        run(sys.executable, f"{P}/astro_ft.py", adim, "--is", IS, "--dil", dil)
run(sys.executable, f"{P}/astro_ft.py", "sec", "--is", IS)
kopyala()
print(open(f"{IS}/rapor.json").read())
