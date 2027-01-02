# sohbet4_ai'yi fastText ile tur tur temizler (yalnız CPU).
# Her tur: kural işaretleri (kirli kalıplar) → zayıf etiket; fastText "kirli mi" modeli eğitilir;
# işaretli satırlar ve p_kirli >= eşik olanlar atılır. Kart seti satırlarına dokunulmaz.
#   python sohbet_ft_temizle.py --girdi <sohbet4_ai> --cikti <klasor> --tur 3 --esik 0.9
import argparse, glob, gzip, json, os, random, re, subprocess, sys
from collections import Counter, defaultdict

KELIME = re.compile(r"\w+", re.U)
DOKUNMA = {"kart_seti"}  # kart kullanım seti ayrı denetlendi
ATLA_KAYNAK = {"ai_openhermes"}  # FLAN/çeviri kalıntısı, örneklerde çoğu kirli
INSAN = {"se_astronomy", "se_physics", "se_space", "oasst2_en"}

I = re.IGNORECASE
YABANCI = re.compile(r"[\u0400-\u04ff\u0590-\u06ff\u0900-\u0dff\u0e00-\u0eff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
KURAL = {
    # kimlik sızıntısı: model başka bir asistan olduğunu söylemesin
    "kimlik": re.compile(r"^\W*(?:Hey |Hi |Hello )?(?:Qwen|ChatGPT|GPT|Claude|Bard|Gemini)\b|\b(?:I am|I'm|as) (?:ChatGPT|GPT-?[34]|Qwen|Claude|Bard|Gemini|an? (?:AI|artificial intelligence)(?: language model| assistant| model)?|a (?:large )?language model)\b|"
                         r"\b(?:developed|created|trained|made) by (?:OpenAI|Alibaba|Anthropic|Google|Meta)\b|\bOpenAI\b|Alibaba Cloud|\bmy (?:training data|knowledge cut-?off)\b", I),
    # ret / kaçamak
    "ret": re.compile(r"\bI (?:don't|do not) have (?:access|real-time|the ability|personal|any (?:information|data|specific)|information|enough information|browsing)\b|"
                      r"\bas of my (?:last )?(?:knowledge|training|update)\b|\bknowledge cut-?off\b|\bI (?:can't|cannot|am unable to|'m unable to) (?:browse|access|provide real-time|predict|see)\b|"
                      r"\b(?:I'm|I am) not (?:sure|aware|able|familiar)\b|\bI (?:couldn't|could not) find\b|\bwithout more (?:context|information)\b|"
                      r"\b(?:please |could you )?(?:provide|clarify|share) (?:more|additional) (?:context|details|information)\b|\bit is (?:not possible|impossible) (?:for me|to determine)\b", I),
    # bağlama dayalı (metin/makale verilmiş) soru kalıntısı
    "baglam": re.compile(r"\b(?:the|this|given|provided) (?:article|text|passage|context|document|paragraph|excerpt|input|statement|information|data) (?:does ?n[o']t|did ?n[o']t|is not|isn't|provided|given|above|mentions|states|says)\b|"
                         r"\b(?:based on|according to|from) the (?:given|provided|above|passage|text|article|context)\b|\bthe (?:given|provided) (?:text|passage|article|context)\b", I),
    # uydurma anlık bilgi
    "anlik": re.compile(r"\b(?:the )?current (?:time|date|weather|temperature) (?:is|in)\b|\btoday is (?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|[A-Z][a-z]+ \d)|"
                        r"\bas of (?:today|now|this writing)\b|\bat the time of (?:writing|this writing)\b", I),
    # şablon / doldurulacak yer
    "sablon": re.compile(r"\[(?:Your|Insert|Company|Name|Recipient|Date|Address|Product|Client|City|Phone|Email)[^\]]{0,30}\]|<(?:Your|Insert)[^>]{0,30}>", I),
    "url": re.compile(r"https?://|www\.\w", I),
    "kaynakca": re.compile(r"(?m)^\s*(?:References|Sources|Citations|Bibliography)\s*:?\s*$|\[\d{1,2}\](?:\s*\[\d{1,2}\])*", I),
    "sik": re.compile(r"(?m)^\s*\(?[A-Da-d][.)]\s+\S.*\n\s*\(?[B-Eb-e][.)]\s+\S|\b(?:correct|right) (?:answer|option) is\s*\(?[A-Ea-e]\b|\bthe answer is\s*\(?[A-E]\)", I),
    "sik_ic": re.compile(r"\b[A-Da-d][.)] [^\n]{1,120}?\s[B-Eb-e][.)] [^\n]{1,120}?\s[C-Ec-e][.)] |\bOptions:\s*(?:\n|-)|\bLet's (?:give|think)|\bHmmm?,? let me think", I),
    "liste_str": re.compile(r"^\s*\[['\"]"),
    "adim": re.compile(r"^\s*Step 1:"),
    "kod": re.compile(r"```|\bdef \w+\(|#include|console\.log|\bpublic static\b"),
    "formul": re.compile(r"\\\(|\\\[|\\frac|\\sqrt|\\begin|\$\$|\\boxed"),
    "dolgu_baslangic": re.compile(r"^(?:Sure|Certainly|Of course|Absolutely|Great question|Good question)[!,.]", I),
}


def yazi(r):
    return " ".join(KELIME.findall(" \n ".join(t["soru"] + " " + t["cevap"] for t in r["mesajlar"]).lower())[:250])


def isaretler(r):
    src = r.get("kaynak") or ""
    out = []
    for t in r["mesajlar"]:
        a, q = t["cevap"], t["soru"]
        for ad, rx in KURAL.items():
            if ad in ("url", "kaynakca", "formul", "ret") and src in INSAN:
                continue  # insan cevaplarında bağlantı, kaynak, formül ve çekince doğal
            if ad == "dolgu_baslangic":
                continue  # yalnız sayılır, satır atılmaz (aşağıda kırpılır)
            if ad == "sik_ic":
                if rx.search(q):
                    out.append(ad)
                continue
            if rx.search(a) or (ad in ("sik", "baglam", "kimlik") and rx.search(q)):
                out.append(ad)
        # tekrar eden satırlar (dejenerasyon)
        s = [x.strip() for x in a.split("\n") if len(x.strip()) > 20]
        if s and max(Counter(s).values()) >= 3:
            out.append("tekrar")
        # kesik cevap
        son = a.strip().split("\n")[-1].strip()
        if src not in INSAN and not re.search(r"[.!?)\"'”’:;*]$", son) and not re.match(r"^(?:\d+[.)]|[-*•])\s", son):
            out.append("kesik")
        if len(YABANCI.findall(a + q)) > 0.01 * len(a + q):
            out.append("yabanci_yazi")
    return sorted(set(out))


def dolgu_kirp(r):
    for t in r["mesajlar"]:
        a = t["cevap"]
        a2 = re.sub(r"^(?:Sure|Certainly|Of course|Absolutely|Great question|Good question)[!,.]\s*(?:Here(?:'s| is| are)[^.:\n]{0,80}[.:]\s*)?", "", a, flags=I)
        a2 = re.sub(r"\s*(?:I hope (?:this|that) helps|Let me know if you (?:have|need)|Feel free to (?:ask|reach)|Is there anything else)[^\n]*$", "", a2, flags=I)
        if len(a2.split()) >= 8:
            t["cevap"] = a2[:1].upper() + a2[1:]


def ft_egit(satir, yol):
    random.Random(0).shuffle(satir)
    n = max(500, len(satir) // 30)
    open(yol + ".val", "w").write("\n".join(satir[:n]) + "\n")
    open(yol + ".tr", "w").write("\n".join(satir[n:]) + "\n")
    kod = ("import fasttext,sys;m=fasttext.train_supervised(sys.argv[1]+'.tr',dim=32,epoch=6,lr=0.1,wordNgrams=2,minCount=3,"
           "bucket=400000,thread=4,seed=1,verbose=0);m.save_model(sys.argv[1]);n,p,r=m.test(sys.argv[1]+'.val');print(n,round(p,4))")
    c = subprocess.run([sys.executable, "-c", kod, yol], capture_output=True, text=True)
    if c.returncode:
        raise RuntimeError(c.stderr[-2000:])
    return c.stdout.strip()


AYAR = [(2, 32, 6), (3, 32, 8), (2, 64, 10)]  # tur başına (wordNgrams, dim, epoch): farklı bakışlar


def _isaret_yazi(m):
    r = {"kaynak": m[-1]["k"], "mesajlar": m[:-1]}
    return isaretler(r), yazi(r)


def ft_egit_ayar(satir, yol, ng, dim, ep):
    random.Random(0).shuffle(satir)
    n = max(500, len(satir) // 30)
    open(yol + ".val", "w").write("\n".join(satir[:n]) + "\n")
    open(yol + ".tr", "w").write("\n".join(satir[n:]) + "\n")
    kod = (f"import fasttext,sys;m=fasttext.train_supervised(sys.argv[1]+'.tr',dim={dim},epoch={ep},lr=0.1,wordNgrams={ng},minCount=3,"
           "bucket=400000,thread=4,seed=1,verbose=0);m.save_model(sys.argv[1]);n,p,r=m.test(sys.argv[1]+'.val');print(n,round(p,4))")
    c = subprocess.run([sys.executable, "-c", kod, yol], capture_output=True, text=True)
    if c.returncode:
        raise RuntimeError(c.stderr[-2000:])
    return c.stdout.strip()


def _oku(dosyalar):
    for f in dosyalar:
        for l in (gzip.open(f, "rt") if f.endswith(".gz") else open(f)):
            yield l


def _isle(l):
    """Tek satır: (id, kaynak, durum, neden_on, yazi). durum: S sabit, A atla, K kural, C canlı."""
    r = json.loads(l)
    k = r.get("kaynak")
    if k in DOKUNMA:
        return r.get("id"), k, "S", "", "", 0
    if k in ATLA_KAYNAK:
        return r.get("id"), k, "A", "kaynak atlandı", "", 0
    dolgu_kirp(r)
    h = hash(" ".join(KELIME.findall(r["mesajlar"][0]["cevap"].lower())[:60]))
    isa = isaretler(r)
    return r.get("id"), k, ("K" if isa else "C"), ("kural:" + isa[0] if isa else ""), yazi(r), h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--girdi", required=True, help="train*.jsonl(.gz) ya da sohbet/train*.jsonl içeren klasör")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--tur", type=int, default=3)
    ap.add_argument("--esik", type=float, default=0.9)
    ap.add_argument("--esik_insan", type=float, default=0.98)
    ap.add_argument("--isci", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.cikti, exist_ok=True)
    import fasttext
    from multiprocessing import Pool
    fasttext.FastText.eprint = lambda *x, **k: None
    dosyalar = sorted(glob.glob(os.path.join(a.girdi, "train*.jsonl*")) + glob.glob(os.path.join(a.girdi, "sohbet", "train*.jsonl*")))
    # 1. geçiş: kurallar + yazı (yazı diske, bellekte yalnız küçük kayıtlar)
    kay, cevap_id, on = [], {}, Counter()
    yazi_yol = os.path.join(a.cikti, "_yazi.txt")
    with open(yazi_yol, "w") as yf, Pool(a.isci) as havuz:
        for i, (rid, k, d, neden, yz, h) in enumerate(havuz.imap(_isle, _oku(dosyalar), chunksize=500)):
            if d in ("K", "C"):
                if h in cevap_id and cevap_id[h] != rid:
                    d, neden = "T", "tekrar cevap"
                else:
                    cevap_id.setdefault(h, rid)
            if neden:
                on[neden] += 1
            kay.append([d, neden, k, 0.0])
            yf.write((yz or "bos").replace("\n", " ") + "\n")
    del cevap_id
    rapor = {"girdi": len(kay), "dosyalar": dosyalar, "kurallar": dict(on.most_common()), "turlar": []}
    print(json.dumps(rapor["kurallar"], ensure_ascii=False), flush=True)
    neg_yol = os.path.join(a.cikti, "_neg.txt")
    with open(neg_yol, "w") as nf:
        for (d, *_), yz in zip(kay, open(yazi_yol)):
            if d in ("K", "T") and len(yz.split()) >= 5:
                nf.write("__label__kirli " + yz)
    n_neg = sum(1 for _ in open(neg_yol))
    for tur in range(1, a.tur + 1):
        ng, dim, ep = AYAR[(tur - 1) % len(AYAR)]
        rng = random.Random(tur)
        canli = sum(1 for x in kay if x[0] == "C")
        oran = min(1.0, 3 * n_neg / max(1, canli))
        satir = [l.rstrip("\n") for l in open(neg_yol)]
        for x, yz in zip(kay, open(yazi_yol)):
            if x[0] == "C" and rng.random() < oran and len(yz.split()) >= 5:
                satir.append("__label__temiz " + yz.rstrip("\n"))
        yol = os.path.join(a.cikti, f"kirli_t{tur}.bin")
        dogruluk = ft_egit_ayar(satir, yol, ng, dim, ep)
        n_poz = len(satir) - n_neg
        del satir
        m = fasttext.load_model(yol)
        n_at = 0
        for x, yz in zip(kay, open(yazi_yol)):
            if x[0] != "C":
                continue
            lab, p = m.predict(yz.rstrip("\n") or "bos", k=2)
            pk = float(dict(zip(lab, p)).get("__label__kirli", 0.0))
            x[3] = max(x[3], round(pk, 4))
            if pk >= (a.esik_insan if x[2] in INSAN else a.esik):
                x[0], x[1] = "F", f"fasttext t{tur}"
                n_at += 1
        rapor["turlar"].append({"tur": tur, "ayar": [ng, dim, ep], "ft": dogruluk, "poz": n_poz, "neg": n_neg,
                                "atilan": n_at, "kalan": sum(1 for x in kay if x[0] in ("C", "S"))})
        print(json.dumps(rapor["turlar"][-1], ensure_ascii=False), flush=True)
    # 3. geçiş: yaz
    tk, ak, ornek = Counter(), Counter(), defaultdict(list)
    rng = random.Random(1)
    k, n_yaz, parca = 0, 0, 200_000
    g = gzip.open(os.path.join(a.cikti, "train_00.jsonl.gz"), "wt")
    at = gzip.open(os.path.join(a.cikti, "atilan.jsonl.gz"), "wt")
    for x, l in zip(kay, _oku(dosyalar)):
        r = json.loads(l)
        if x[0] in ("C", "S"):
            if x[0] == "C":
                dolgu_kirp(r)
                r["p_kirli"] = x[3]
            if n_yaz and n_yaz % parca == 0:
                g.close()
                k += 1
                g = gzip.open(os.path.join(a.cikti, f"train_{k:02d}.jsonl.gz"), "wt")
            g.write(json.dumps(r, ensure_ascii=False) + "\n")
            n_yaz += 1
            tk[f"{r.get('kaynak')}|{r.get('tur')}"] += 1
        else:
            r["_neden"], r["p_kirli"] = x[1], x[3]
            at.write(json.dumps(r, ensure_ascii=False) + "\n")
            ak[f"{r.get('kaynak')}|{x[1]}"] += 1
            o = ornek[x[1]]
            if len(o) < 10:
                o.append(r)
            elif rng.random() < 0.01:
                o[rng.randrange(10)] = r
    g.close()
    at.close()
    os.remove(yazi_yol)
    rapor.update(cikti=n_yaz, kalan_kaynak=dict(tk.most_common()), atilan_kaynak=dict(ak.most_common()))
    json.dump(rapor, open(os.path.join(a.cikti, "temizlik_ozet.json"), "w"), ensure_ascii=False, indent=1)
    with open(os.path.join(a.cikti, "inceleme.md"), "w") as f:
        for n, rs in sorted(ornek.items()):
            f.write(f"\n## {n} ({on.get(n) or sum(v for kk, v in ak.items() if kk.endswith('|' + n))})\n")
            for r in rs:
                t = r["mesajlar"][0]
                f.write(f"\n- [{r.get('kaynak')}/{r.get('tur')} p={r.get('p_kirli')}] Q: {t['soru'][:200]!r}\n  A: {t['cevap'][:400]!r}\n")


if __name__ == "__main__":
    main()
