# Draugr: İngilizce temiz soru-cevapları Türkçeye çevirme (Qwen4-35B-A3B, llama.cpp, Kaggle T4 x2)
# 1) GPU kontrolü ve ayarlar
import subprocess, time, os, json, re, glob
T0 = time.time()
SURE_SINIRI_DK = 11*60 + 15   # Kaggle oturumu 12 sa; üretim bu süreyi (defterin başından) aşarsa durur
MAKS_TOKEN = 600
PORT = 8081
DUSUNME = False
smi = subprocess.run(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout.strip()
print(smi); assert smi, "GPU yok: Accelerator'ı GPU T4 x2 yap."
gpular = [[x.strip() for x in l.split(",")] for l in smi.splitlines()]
toplam_gb = sum(int(m) for _, m in gpular)/1024
assert toplam_gb >= 24, f"Toplam GPU belleği {toplam_gb:.0f} GB: model sığmaz. Accelerator'ı GPU T4 x2 yap (P100 tek kart yetmez)."
KUANT = "Q8_0" if toplam_gb >= 70 else "Q4_K_M"
PARALEL = 32 if toplam_gb >= 70 else 16
cuda_ver = re.search(r"CUDA Version:\s*([\d.]+)", subprocess.run(["nvidia-smi"],capture_output=True,text=True).stdout).group(1)
print(f"{len(gpular)} GPU · toplam {toplam_gb:.0f} GB · sürücü CUDA {cuda_ver} · model {KUANT} · paralel {PARALEL}")
SURE_SINIRI_DK = 11*60
MAKS_TOKEN = 900
GIRDI = [json.loads(l) for l in open(glob.glob("/kaggle/input/**/ceviri_girdi.jsonl", recursive=True)[0])]
print(len(GIRDI), "çift")
# 3) llama.cpp hazır CUDA derlemesi (sürücüden yeni olmayan en yeni CUDA sürümü)
import urllib.request, tarfile
rels = json.load(urllib.request.urlopen("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"))
surucu_cuda = tuple(int(x) for x in cuda_ver.split(".")[:2])
def sec(rel):
    names = {a["name"]: a["browser_download_url"] for a in rel["assets"]}
    adaylar = [n for n in names if re.search(r"bin-ubuntu-cuda-(\d+)\.(\d+)-x64\.tar\.gz$", n) and not n.startswith("cudart")]
    def sur(n): m = re.search(r"cuda-(\d+)\.(\d+)", n); return (int(m.group(1)), int(m.group(2)))
    uygun = sorted([n for n in adaylar if sur(n) <= surucu_cuda], key=sur, reverse=True)
    if not uygun: return None
    n = uygun[0]; cr = [m for m in names if m.startswith("cudart") and n.split("bin-")[1] in m]
    return rel["tag_name"], names[n], (names[cr[0]] if cr else None)
tag, url_bin, url_rt = next(s for s in map(sec, rels) if s)
print("llama.cpp:", tag, url_bin)
os.makedirs("/tmp/llama", exist_ok=True)
for u in [url_bin, url_rt]:
    if not u: continue
    p = "/tmp/" + u.split("/")[-1]; urllib.request.urlretrieve(u, p); tarfile.open(p).extractall("/tmp/llama")
SERVER = glob.glob("/tmp/llama/**/llama-server", recursive=True)[0]
LIBDIR = os.path.dirname(SERVER); os.chmod(SERVER, 0o755)
libdirler = sorted({os.path.dirname(x) for x in glob.glob("/tmp/llama/**/*.so*", recursive=True)})
libdirler += [d for d in ["/usr/local/cuda/lib64", "/usr/local/nvidia/lib64", "/usr/lib64-nvidia", "/usr/lib/x86_64-linux-gnu"] if os.path.isdir(d)]
try:
    import nvidia, pathlib
    for base in nvidia.__path__: libdirler += [str(x) for x in pathlib.Path(base).glob("*/lib") if x.is_dir()]
except Exception: pass
ENV = dict(os.environ, LD_LIBRARY_PATH=":".join([LIBDIR] + libdirler + [os.environ.get("LD_LIBRARY_PATH","")]))
v = subprocess.run([SERVER, "--list-devices"], capture_output=True, text=True, env=ENV)
print((v.stdout + v.stderr)[-800:])
assert "CUDA" in (v.stdout + v.stderr), "llama.cpp GPU'yu görmüyor (CPU'ya düşer)."
# 4) Modeli indir (diske; /kaggle/working'e değil)
subprocess.run(["pip","-q","install","-U","huggingface_hub[hf_xet]","requests"],check=True)
from huggingface_hub import snapshot_download
t = time.time()
snapshot_download("ggml-org/Qwen4-35B-A3B-GGUF", allow_patterns=[f"Qwen4-35B-A3B-{KUANT}*.gguf"], local_dir="/tmp/model")
MODEL = sorted(glob.glob(f"/tmp/model/Qwen4-35B-A3B-{KUANT}*.gguf"))[0]
print("model:", MODEL, f"· indirme {time.time()-t:.0f} sn")
# 5) llama-server'ı başlat (iki GPU'ya bölünür); bellek yetmezse paraleli yarıya indirip yeniden dener
import requests
CTX_SLOT = 3072
def baslat(paralel):
    log = open("/tmp/server.log", "w")
    p = subprocess.Popen([SERVER, "-m", MODEL, "-ngl", "99", "-fa", "on", "-np", str(paralel),
                          "-c", str(paralel*CTX_SLOT), "--jinja", "--host", "127.0.0.1", "--port", str(PORT),
                          "--no-webui"], stdout=log, stderr=subprocess.STDOUT, env=ENV, start_new_session=True)
    t = time.time()
    while time.time()-t < 900:
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200: return p
        except Exception: pass
        if p.poll() is not None: return None
        time.sleep(5)
    p.kill(); return None
while True:
    srv = baslat(PARALEL)
    if srv: break
    print(open("/tmp/server.log").read()[-1500:])
    assert PARALEL > 4, "llama-server açılamadı."
    PARALEL //= 2; print("yeniden deneniyor, paralel =", PARALEL)
g = open("/tmp/server.log").read()
print([l for l in g.splitlines() if "offloaded" in l][-1:], "· paralel", PARALEL)
print(subprocess.run(["nvidia-smi","--query-gpu=memory.used","--format=csv"],capture_output=True,text=True).stdout)
SISTEM = ("Sen İngilizceden Türkçeye çeviri yapan bir astronomsun. Sana bir soru ve cevabı verilecek. "
          "İkisini doğal, akıcı, günlük Türkçeye çevir. Anlamı, sayıları ve birimleri aynen koru; bilgi ekleme, çıkarma. "
          "Türkçe gökbilim terimlerini kullan (ör. light-year → ışık yılı, white dwarf → beyaz cüce, galaxy → gökada ya da galaksi, "
          "Milky Way → Samanyolu, neutron star → nötron yıldızı). Ondalık ayırıcı virgül, binlik ayırıcı nokta olsun (3.5 → 3,5; 384,400 → 384.400). "
          "Sorudaki yazım hatalarını düzelt. Markdown kullanma. "
          'Yalnızca şu JSON\'u yaz: {"soru": "...", "cevap": "..."}')
def cevir(s):
    govde = {"messages": [{"role": "system", "content": SISTEM},
                          {"role": "user", "content": json.dumps({"soru": s["soru"], "cevap": s["cevap"]}, ensure_ascii=False)}],
             "temperature": 0.2, "top_p": 0.8, "top_k": 20, "max_tokens": MAKS_TOKEN,
             "response_format": {"type": "json_object"},
             "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}
    hata = None
    for deneme in range(3):
        try:
            r = requests.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=govde, timeout=900).json()
            m = r["choices"][0]["message"]; j = json.loads(m["content"])
            return dict(id=s["id"], bolum=s["bolum"], soru_en=s["soru"], cevap_en=s["cevap"], soru=j["soru"].strip(), cevap=j["cevap"].strip(),
                        bitis=r["choices"][0].get("finish_reason"), token=r.get("usage", {}).get("completion_tokens"))
        except Exception as e:
            hata = repr(e)[:300]; time.sleep(2)
    return dict(id=s["id"], bolum=s["bolum"], hata=hata)
for s in GIRDI[:3]:
    print(cevir(s))
from concurrent.futures import ThreadPoolExecutor, as_completed
CIKTI = "/kaggle/working/ceviri_tr.jsonl"
t = time.time(); n = 0
with open(CIKTI, "w") as f, ThreadPoolExecutor(PARALEL) as ex:
    isler = [ex.submit(cevir, s) for s in GIRDI]
    durdu = False
    for fut in as_completed(isler):
        if fut.cancelled(): continue
        c = fut.result(); f.write(json.dumps(c, ensure_ascii=False) + "\n"); f.flush(); n += 1
        if n % 500 == 0: print(f"{n}/{len(GIRDI)} · {(time.time()-t)/60:.0f} dk", flush=True)
        if (time.time()-T0)/60 > SURE_SINIRI_DK and not durdu:
            durdu = True
            for x in isler: x.cancel()
iyi = sum(1 for l in open(CIKTI) if '"cevap"' in l)
print("bitti:", iyi, "/", len(GIRDI), f"{(time.time()-T0)/3600:.1f} sa")
import signal
try: os.killpg(srv.pid, signal.SIGTERM)
except Exception: pass
