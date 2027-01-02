# sohbet4_ai'yi fastText ile tur tur temizler (yalnız CPU).
# Her tur: kural işaretleri (kirli kalıplar) → zayıf etiket; fastText "kirli mi" modeli eğitilir;
# işaretli satırlar ve p_kirli >= eşik olanlar atılır. Kart seti satırlarına dokunulmaz.
#   python sohbet_ft_temizle.py --girdi <sohbet4_ai> --cikti <klasor> --tur 3 --esik 0.9
import argparse, glob, gzip, json, os, random, re, subprocess, sys
from collections import Counter, defaultdict

KELIME = re.compile(r"\w+", re.U)
DOKUNMA = {"kart_seti"}  # kart kullanım seti ayrı denetlendi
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--girdi", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--tur", type=int, default=3)
    ap.add_argument("--esik", type=float, default=0.9)
    ap.add_argument("--esik_insan", type=float, default=0.98)
    a = ap.parse_args()
    os.makedirs(a.cikti, exist_ok=True)
    import fasttext
    fasttext.FastText.eprint = lambda *x, **k: None
    satirlar = []
    for f in sorted(glob.glob(os.path.join(a.girdi, "train_*.jsonl.gz"))):
        for l in gzip.open(f, "rt"):
            satirlar.append(json.loads(l))
    rapor = {"girdi": len(satirlar), "turlar": []}
    atilan = []
    canli = [r for r in satirlar if r.get("kaynak") not in DOKUNMA]
    sabit = [r for r in satirlar if r.get("kaynak") in DOKUNMA]
    for r in canli:
        dolgu_kirp(r)
    for tur in range(1, a.tur + 1):
        isa = [isaretler(r) for r in canli]
        say = Counter(x for s in isa for x in s)
        poz, neg = [], []
        rng = random.Random(tur)
        for r, s in zip(canli, isa):
            t = yazi(r)
            if len(t.split()) < 5:
                continue
            if s:
                neg.append("__label__kirli " + t)
            elif rng.random() < 0.5:
                poz.append("__label__temiz " + t)
        poz = poz[: 3 * len(neg)]
        yol = os.path.join(a.cikti, f"kirli_t{tur}.bin")
        dogruluk = ft_egit(poz + neg, yol)
        m = fasttext.load_model(yol)
        kalan, tur_at = [], Counter()
        for r, s in zip(canli, isa):
            lab, p = m.predict(yazi(r) or "bos", k=2)
            pk = dict(zip(lab, p)).get("__label__kirli", 0.0)
            r["p_kirli"] = round(float(pk), 4)
            esik = a.esik_insan if r.get("kaynak") in INSAN else a.esik
            if s:
                neden = "kural:" + s[0]
            elif pk >= esik:
                neden = "fasttext"
            else:
                kalan.append(r)
                continue
            tur_at[neden] += 1
            r["_neden"], r["_tur"] = neden, tur
            atilan.append(r)
        rapor["turlar"].append({"tur": tur, "isaret": dict(say), "ft": dogruluk, "poz": len(poz), "neg": len(neg),
                                "atilan": dict(tur_at), "kalan": len(kalan) + len(sabit)})
        print(json.dumps(rapor["turlar"][-1], ensure_ascii=False), flush=True)
        canli = kalan
    son = canli + sabit
    random.Random(0).shuffle(son)
    k, parca = 0, 200_000
    for i in range(0, len(son), parca):
        with gzip.open(os.path.join(a.cikti, f"train_{k:02d}.jsonl.gz"), "wt") as g:
            for r in son[i:i + parca]:
                g.write(json.dumps(r, ensure_ascii=False) + "\n")
        k += 1
    with gzip.open(os.path.join(a.cikti, "atilan.jsonl.gz"), "wt") as g:
        for r in atilan:
            g.write(json.dumps(r, ensure_ascii=False) + "\n")
    tk = Counter((r.get("kaynak"), r.get("tur")) for r in son)
    ak = Counter((r.get("kaynak"), r["_neden"]) for r in atilan)
    rapor.update(cikti=len(son), kalan_kaynak={f"{x[0]}|{x[1]}": n for x, n in tk.most_common()},
                 atilan_kaynak={f"{x[0]}|{x[1]}": n for x, n in ak.most_common()})
    json.dump(rapor, open(os.path.join(a.cikti, "temizlik_ozet.json"), "w"), ensure_ascii=False, indent=1)
    # inceleme: her neden için rastgele örnek
    by = defaultdict(list)
    for r in atilan:
        by[r["_neden"]].append(r)
    with open(os.path.join(a.cikti, "inceleme.md"), "w") as f:
        for n, rs in sorted(by.items()):
            f.write(f"\n## {n} ({len(rs)})\n")
            for r in random.Random(1).sample(rs, min(8, len(rs))):
                t = r["mesajlar"][0]
                f.write(f"\n- [{r.get('kaynak')}/{r.get('tur')} p={r['p_kirli']}] Q: {t['soru'][:200]!r}\n  A: {t['cevap'][:400]!r}\n")


if __name__ == "__main__":
    main()
