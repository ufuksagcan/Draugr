"""Çoktan seçmeli soruyu açık uçluya çevirir; çevrilemiyorsa None (soru atılır).

Kurallar: şıklar silinir; "which of the following …" kökü düz soruya çevrilir; şıksız anlamı kalmayan (NOT/EXCEPT,
"statement", "option") ve cevabı hesap/sayı olan sorular atılır. Cevap Nemotron'un açıklamasıdır: şık çözümlemesi ve
şık harfi geçen cümleler silinir, doğru şıkkın içeriği kalan açıklamada geçmiyorsa soru atılır.
"""
import re

SIK = re.compile(r"(?:^|\n|(?<=[?.:]))\s*\(?([A-J])[:.)]\s+(.*?)(?=(?:\n\s*\(?[A-J][:.)]\s)|\Z)", re.S)
OLUMSUZ = re.compile(r"\bNOT\b|\bEXCEPT\b|\bexcept\b|\bleast\b|\bincorrect\b|\bfalse\b|\bLEAST\b|\bnot (?:a|an|true|correct)\b")
ARTIK = re.compile(r"\bfollowing\b|\boptions?\b|\babove\b|\bbelow:|\bstatements?\b|\bchoices?\b|\bselect\b|\bchoose\b|\bthese\b|"
                   r"\bcorrect (?:answer|order|sequence)\b|\btrue\b|\bcorrect\b|_{2,}", re.I)
BOLUM = re.compile(r"(?im)^\W*(?:analysis of|analyzing|evaluat|other options|the other options|other choices|examining|let'?s (?:evaluate|analy|examine)|"
                   r"option [A-J]\b|options?\b|[A-J][:.)]\s|\(?[A-J]\)|[-*•]\s*[A-J]\s*(?:\(|and\b|is\b|-|–|—)|incorrect|why (?:the )?other|key (?:points|considerations):?$|in summary of)")
CUMLE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\\(])")
HARFLI = re.compile(r"\b[Oo]ptions?\b|\b[Cc]hoices?\b|\([A-J]\)|\b[Aa]nswer\b|\b[Ss]tatements? [A-J]\b|\b[Tt]h(?:e|is) (?:question|problem)\b|[Tt]o (?:address|determine|answer|solve) (?:this|the|which)\b|\b[Aa]mong the\b|\blisted\b|\bprovided\b|"
                    r"\bdistractors?\b|\b[A-J] is (?:in)?correct\b|\bfollowing\b|[Tt]he other (?:statements|factors|answers)")
DOGRU = [re.compile(p) for p in (
    r"[Aa]nswer(?: is)?:?\s*\**\\?\(?(?:\\boxed\{)?\(?([A-J])\b", r"\\boxed\{\s*(?:\\text\{)?\(?([A-J])\)?\s*\}?",
    r"[Oo]ption\s*\**\(?([A-J])\)?\**[^.]{0,40}?\b(?:is (?:the )?(?:most |best )?(?:correct|accurate|appropriate)|correctly|accurately|best|directly|aligns)",
    r"(?m)^\W*([A-J])\W{1,5}[Cc]orrect\b", r"\*\*[^*]{2,80}\(([A-J])\)\*\*[^.]{0,40}(?:correct|best|most)")]
DUR = set("the a an of in to and or is are was be by with for on at from that this it its as which their they can has have more than due into between such will would not".split())


def _soru(kok):
    kok = re.sub(r"\s+", " ", kok).strip()
    if OLUMSUZ.search(kok):
        return None
    parca = CUMLE.split(kok)
    s, once = parca[-1], parca[:-1]
    m = re.match(r"(?i)which (?:one )?(?:of the following )?(?:statements?|options?|descriptions?|explanations?)?\s*(?:about .*? )?(?:best |most accurately |correctly |accurately )+"
                 r"(describes?|explains?|characterizes?|represents?|defines?) (.+?)\?$", s)
    if m:
        f, n = m.group(1).lower(), m.group(2)
        ek = re.match(r"(?i)(why|how|what) ", n)
        s = ("Explain " + n + ".") if f.startswith("explain") or ek else "Describe " + n + "."
    else:
        m = re.match(r"(?i)(in |according to |based on )?(.*?)which (?:one )?of the following ((?:(?!is |are |was |were |would |could |can |does |do |has |have |will |must |should |best |most )\w[\w-]* ){1,4})?"
                     r"(is|are|was|were|would|could|can|has|have|will|must|should|best|most|does|do)\b(.*)$", s)
        if m:
            bas, ad, fiil, kalan = (m.group(1) or "") + m.group(2), (m.group(3) or "").strip(), m.group(4), m.group(5)
            ad = {"criteria": "criterion", "phenomena": "phenomenon", "species": "species", "hypotheses": "hypothesis"}.get(ad, ad)
            if fiil in ("best", "most", "does", "do") and not ad:
                return None
            if ad.endswith("ies"):
                ad = ad[:-3] + "y"
            elif ad.endswith(("sses", "shes", "ches", "xes")):
                ad = ad[:-2]
            elif re.search(r"[^s]s$", ad) and not ad.endswith(("us", "is")):
                ad = ad[:-1]
            s = f"{bas}{'which ' + ad if ad else 'what'} {fiil}{kalan}"
            s = s[0].upper() + s[1:]
    q = " ".join(once + [s]).strip()
    if ARTIK.search(q) or len(q) < 20 or len(q) > 500 or not q.endswith(("?", ".")):
        return None
    return q


def _koklar(t):
    return {w[:6] for w in re.findall(r"[a-z]{3,}", t.lower()) if w not in DUR}


def cevir(soru, cevap):
    """(soru, cevap, None) ya da (None, None, neden)"""
    if re.search(r"\*\*\s*(?:not|least|except|incorrect|false)\s*\*\*", soru, re.I):
        return None, None, "şıksız anlamsız"
    soru, ham, cevap = soru.replace("**", ""), cevap, cevap.replace("**", "")
    b = SIK.search(soru)
    siklar = {h: re.sub(r"\s+", " ", t).strip() for h, t in SIK.findall(soru)}
    if not b or len(siklar) < 3:
        return None, None, "şık ayrılamadı"
    q = _soru(soru[:b.start()] + (soru[b.start()] if soru[b.start()] in "?.:" else ""))
    if not q:
        return None, None, "şıksız anlamsız"
    harf = next((m[-1] for p in DOGRU for m in [p.findall(ham)] if m), None)
    if harf not in siklar:
        return None, None, "doğru şık bilinmiyor"
    dogru = siklar[harf]
    if not _koklar(dogru) or len(re.findall(r"\d", dogru)) > 0.25 * len(dogru):
        return None, None, "sayı/hesap cevabı"
    b = BOLUM.search(cevap)
    c = cevap[:b.start()] if b else cevap
    pr = []
    for p in c.split("\n\n"):
        t = " ".join(x for x in CUMLE.split(p.strip()) if not HARFLI.search(x)).strip()
        if t and not re.fullmatch(r"\W*[^.]{0,60}:\W*", t):
            pr.append(t)
    c = "\n\n".join(pr).strip()
    c = re.sub(r"(?m)^#+\s*", "", c)
    c = re.sub(r"^(?:Explanation|Reasoning|Solution):\s*", "", c)
    c = re.sub(r"\b(is|are) [A-J][:.]\s+", r"\1 ", c)
    if c.count("\\[") != c.count("\\]") or c.count("\\(") != c.count("\\)") or c.count("$$") % 2:
        return None, None, "açıklama yetersiz"
    if len(c) < 200 or re.match(r"(?:1\.|[-*•])\s+(?:This|It|These|That)\b", c) or re.search(r"(?m)^\W*[A-J]\W", c) or not c.endswith((".", "!", ")")) or re.match(r"(?i)(however|therefore|thus|while|this|these|it|they|additionally|conversely)\b", c):
        return None, None, "açıklama yetersiz"
    k = _koklar(dogru)
    if len(k & _koklar(c)) < 0.6 * len(k):
        return None, None, "doğru cevap açıklamada yok"
    return q, c, None
