"""Astronomi ön eğitim verisi için ortak temizlik araçları.

Her belge aynı sırayla geçer: Unicode düzeltme → kaynağa özel kırpma (kaynakça, teşekkür, yazar/kurum başlığı,
şekil/tablo satırları) → LaTeX sadeleştirme → kalıp (boilerplate) satırları → kalite ölçüleri → dil tanıma →
astroloji / hukuk metni eleme. Tekilleştirme (birebir + MinHash) seçim aşamasında, bütün kaynaklar birlikteyken
yapılır (`astro_ft.py sec`).
"""
import hashlib
import os
import re
import unicodedata

# ---------------------------------------------------------------- anahtar sözcükler (ön süzgeç, fastText etiketleri)

ASTRO = {
    "en": [r"constellation", r"galax", r"nebula", r"exoplanet", r"planet", r"supernova", r"black holes?",
           r"pulsar", r"telescope", r"observator", r"astronom", r"astrophys", r"light[- ]years?", r"parsecs?",
           r"magnitude", r"spectral (type|class|line)", r"solar system", r"asteroid", r"comet", r"orbit",
           r"milky way", r"star cluster", r"white dwarf", r"red giant", r"main[- ]sequence", r"luminosit",
           r"quasar", r"redshift", r"solar mass", r"stellar", r"\bstars?\b", r"cosmolog", r"interstellar",
           r"neutron star", r"accretion", r"dark matter", r"the sun\b", r"\bmoon\b", r"eclipse", r"photometr",
           r"spectroscop", r"gravitational wave", r"protostar", r"circumstellar", r"cosmic"],
    "tr": [r"takımyıldız", r"gökada", r"galaksi", r"bulutsu", r"nebula", r"ötegezegen", r"gezegen", r"süpernova",
           r"kara ?delik", r"pulsar", r"atarca", r"teleskop", r"gözlemevi", r"astronom", r"gökbilim",
           r"astrofizi", r"ışık yılı", r"parsek", r"kadir", r"tayf", r"güneş sistemi", r"asteroit",
           r"kuyruklu yıldız", r"meteor", r"yörünge", r"samanyolu", r"yıldız kümesi", r"beyaz cüce",
           r"kırmızı dev", r"anakol", r"ışınım", r"kızılötesi", r"kuasar", r"kırmızıya kayma", r"güneş kütlesi",
           r"yıldız", r"kozmoloj", r"yıldızlararası", r"nötron yıldızı", r"karanlık madde", r"tutulma", r"evren"],
}
ASTRO_RE = {d: [re.compile(p, re.I) for p in v] for d, v in ASTRO.items()}

ASTROLOJI = {
    "en": [r"horoscope", r"astrolog", r"zodiac sign", r"natal chart", r"birth chart", r"\btarot\b", r"sun sign",
           r"rising sign", r"mercury (is )?retrograde", r"your sign", r"\bascendant\b"],
    "tr": [r"\bburc", r"\bburç", r"astroloji", r"astrolog", r"yükselen", r"horoskop", r"doğum haritası",
           r"natal harita", r"\btarot\b", r"\bfal\b", r"retrosu"],
}
ASTROLOJI_RE = {d: [re.compile(p, re.I) for p in v] for d, v in ASTROLOJI.items()}

HUKUK = {
    "en": [r"\bhereinafter\b", r"\bpursuant to\b", r"\bwhereas\b", r"\bliability\b", r"\bindemnif",
           r"\bwarrant(y|ies)\b", r"\blicensee\b", r"\blicensor\b", r"terms of (use|service)", r"\bstatute\b",
           r"\bplaintiff\b", r"\bdefendant\b", r"\bjurisdiction\b", r"\bshall not\b"],
    "tr": [r"\bmadde \d+", r"\byönetmelik\b", r"\bkanun\b", r"\bdavacı\b", r"\bdavalı\b", r"\bhükümler",
           r"\bmahkeme\b", r"\byürürlü", r"\btebliğ\b", r"\bresmî gazete", r"\bresmi gazete"],
}
HUKUK_RE = {d: [re.compile(p, re.I) for p in v] for d, v in HUKUK.items()}


def terim_sayisi(desenler, metin, bas=6000):
    """Metnin başında geçen farklı terim sayısı."""
    m = metin[:bas]
    return sum(1 for p in desenler if p.search(m))


def astro_puani(metin, dil):
    return terim_sayisi(ASTRO_RE[dil], metin)


def astroloji_mi(metin, dil):
    """Astroloji / burç metni: iki farklı astroloji terimi ya da başlıkta/ilk cümlede astroloji."""
    bas = metin[:300]
    return terim_sayisi(ASTROLOJI_RE[dil], metin, bas=20000) >= 2 or any(p.search(bas) for p in ASTROLOJI_RE[dil][:2]
                                                                        + ASTROLOJI_RE[dil][2:4])


def hukuk_mu(metin, dil):
    """Sözleşme, yönetmelik, lisans metni: hukuk terimleri yoğunsa."""
    m = metin[:20000]
    n = sum(len(p.findall(m)) for p in HUKUK_RE[dil])
    return terim_sayisi(HUKUK_RE[dil], m, bas=20000) >= 4 and n / max(1, len(m.split())) > 0.004


# ---------------------------------------------------------------- LaTeX

LATEX_SEMBOL = {
    r"\mu": "μ", r"\sigma": "σ", r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ", r"\Delta": "Δ",
    r"\lambda": "λ", r"\nu": "ν", r"\tau": "τ", r"\theta": "θ", r"\phi": "φ", r"\pi": "π", r"\rho": "ρ",
    r"\epsilon": "ε", r"\varepsilon": "ε", r"\eta": "η", r"\omega": "ω", r"\Omega": "Ω", r"\chi": "χ",
    r"\kappa": "κ", r"\xi": "ξ", r"\psi": "ψ", r"\zeta": "ζ", r"\Lambda": "Λ", r"\Sigma": "Σ", r"\Phi": "Φ",
    r"\sim": "~", r"\approx": "≈", r"\simeq": "≃", r"\lesssim": "≲", r"\gtrsim": "≳", r"\la": "≲", r"\ga": "≳",
    r"\leq": "≤", r"\le": "≤", r"\geq": "≥", r"\ge": "≥", r"\times": "×", r"\pm": "±", r"\mp": "∓",
    r"\odot": "⊙", r"\sun": "⊙", r"\oplus": "⊕", r"\earth": "⊕", r"\prime": "′", r"\circ": "°", r"\deg": "°",
    r"\propto": "∝", r"\infty": "∞", r"\rightarrow": "→", r"\to": "→", r"\cdot": "·", r"\ll": "≪", r"\gg": "≫",
    r"\ne": "≠", r"\neq": "≠", r"\AA": "Å", r"\farcs": "″.", r"\arcsec": "″", r"\arcmin": "′", r"\%": "%",
    r"\,": " ", r"\;": " ", r"\!": "", r"\ ": " ", r"\quad": " ", r"\qquad": " ", r"\left": "", r"\right": "",
    r"\langle": "⟨", r"\rangle": "⟩", r"\partial": "∂", r"\nabla": "∇", r"\sqrt": "√", r"\ell": "ℓ",
    r"\hbar": "ħ", r"\dot": "", r"\star": "⋆", r"\ast": "*",
}
_SEMBOL_RE = re.compile("|".join(re.escape(k) for k in sorted(LATEX_SEMBOL, key=len, reverse=True)) + r"(?![a-zA-Z])")
_SARMA = re.compile(r"\\(?:mathrm|rm|text|textrm|mathit|it|mathbf|bf|textbf|mathcal|cal|operatorname|hbox|mbox|"
                    r"emph|textit|textsc|mathsf|boldsymbol|bm|rm|mathbb|tilde|hat|bar|overline|widetilde|"
                    r"widehat|vec|underline)\s*\{([^{}]*)\}")
_FRAC = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_KOMUT = re.compile(r"\\[a-zA-Z]+\*?")
_INLINE = re.compile(r"(?<![\\$])\$([^$]{1,600}?)\$(?!\$)")
_YARIM = re.compile(r"(?<![\\$])\$[^$\n]*\\[a-zA-Z][^$\n]*$", re.M)   # kapanmamış formül artığı
_DISPLAY = re.compile(r"\$\$.*?\$\$|\\\[.*?\\\]|\\begin\{(equation|align|eqnarray|gather|multline|displaymath)"
                      r"\*?\}.*?\\end\{\1\*?\}", re.S)
_ATIF = re.compile(r"\\(?:cite[pt]?|citealt|citealp|citeauthor|citeyear|ref|eqref|label|footnote|url|href)"
                   r"\s*(\[[^\]]*\])?\{[^{}]*\}")


def _matematik(ic):
    """Kısa satır içi formülü okunur metne çevirir; çevrilemezse None."""
    s = _ATIF.sub("", ic)
    for _ in range(3):
        s = _SARMA.sub(r"\1", s)
        s = _FRAC.sub(r"\1/\2", s)
    s = _SEMBOL_RE.sub(lambda m: LATEX_SEMBOL[m.group(0)], s)
    s = re.sub(r"\^\{([^{}]*)\}", r"^\1", s)
    s = re.sub(r"_\{([^{}]*)\}", r"_\1", s)
    s = s.replace("{}", "")
    s = re.sub(r"[{}]", "", s)
    if _KOMUT.search(s):
        return None
    s = re.sub(r"\s+", " ", s).strip()
    # alt simge işaretini kısa durumda sadeleştir: M_⊙ → M⊙, S_850 → S850
    s = re.sub(r"(\w)_(⊙|⊕)", r"\1\2", s)
    s = re.sub(r"(\w)_(\w{1,4})\b", r"\1\2", s)
    return s


def latex_sadele(metin):
    """Satır içi $…$ → okunur metin; gösterim formülleri ve çevrilemeyenler atılır, atıf/etiket komutları silinir."""
    metin = re.sub(r"\\PageIndex\{[^{}]*\}", "", metin)
    metin = re.sub(r"\\\((.{0,600}?)\\\)", lambda m: "$" + m.group(1).replace("$", "") + "$", metin, flags=re.S)
    metin = _DISPLAY.sub(" ", metin)
    metin = _ATIF.sub("", metin)

    def degis(m):
        r = _matematik(m.group(1))
        return r if r is not None else "\x00"   # çevrilemeyen formül işareti
    metin = _INLINE.sub(degis, metin)
    metin = _YARIM.sub("\x00", metin)
    metin = re.sub(r"\$\s*\$", "", metin)
    # Kalan çıplak LaTeX komutları (\it, \textbf{…} …)
    for _ in range(2):
        metin = _SARMA.sub(r"\1", metin)
    metin = _SEMBOL_RE.sub(lambda m: LATEX_SEMBOL[m.group(0)], metin)
    return metin


# ---------------------------------------------------------------- kaynağa özel kırpma

KAYNAKCA_BASLIK = re.compile(
    r"^\s*(#+\s*)?(\d+(\.\d+)*\.?\s*)?(References|Bibliography|REFERENCES|Literature Cited|Works Cited|"
    r"Acknowledge?ments?|ACKNOWLEDGE?MENTS?|Kaynakça|Kaynaklar|Teşekkür|Notes and references|"
    r"Further [Rr]eading|External links|See also|Dış bağlantılar|Ayrıca bakınız|Notlar|Data availability|"
    r"Data Availability|Author contributions|Funding|Conflicts? of interest)\s*:?\s*$", re.M)
KAYNAK_SATIRI = re.compile(
    r"^\s*(\[\d+\]|\d+\.\s+[A-Z][a-z]+,\s+[A-Z]\.|[A-Z][a-zA-Z\-' ]+,\s+[A-Z]\.(\s?[A-Z]\.)*,?\s.*\b(19|20)\d\d[a-z]?\b)"
)
DERGI = re.compile(r"\b(ApJ|ApJS|ApJL|MNRAS|A&A|AJ|PASP|ARA&A|Nature|Science|PRD|PRL|Icarus|"
                   r"arXiv:\d{4}\.\d{4,5})\b,?\s*\d*")


EK_BASLIK = re.compile(r"^\s*(#+\s*)?(Appendix|APPENDIX|Ek\s+[A-Z0-9])\b.{0,80}$", re.M)


def kaynakca_kes(metin):
    """İlk 'Kaynakça / Teşekkür / Veri erişimi' başlığından sonrasını kes (belgenin en az %40'ı kalırsa).
    Ardından gelen ekler (Appendix) korunmaz: çoğunlukla tablo/denklem yığını."""
    for desen, sinir in ((KAYNAKCA_BASLIK, 0.4), (EK_BASLIK, 0.5)):
        for m in desen.finditer(metin):
            if m.start() >= sinir * len(metin):
                metin = metin[: m.start()]
                break
    return metin


def kaynak_satirlarini_at(satirlar):
    """Kaynakça girdisine benzeyen satırlar (yazar, yıl, dergi, cilt, sayfa)."""
    out = []
    for s in satirlar:
        if KAYNAK_SATIRI.match(s) and (len(DERGI.findall(s)) >= 1 or re.search(r"\b(19|20)\d\d\b.*\d+,\s*\d+", s)):
            continue
        out.append(s)
    return out


def arxiv_bas_kes(metin):
    """Başlık ile özet arasındaki yazar/kurum/e-posta bloğunu atar; '# Başlık' kalır."""
    m = re.search(r"^#{1,6}\s*Abstract\s*$", metin, re.M | re.I)
    if not m or m.start() > 6000:
        return metin
    ilk = metin.split("\n", 1)[0]
    baslik = ilk if ilk.startswith("#") else ""
    return (baslik + "\n\n" if baslik else "") + metin[m.start():]


MAKALE_BAS = re.compile(r"(?:^|(?<=\s))(Abstract|ABSTRACT|A\s?B\s?S\s?T\s?R\s?A\s?C\s?T|Summary|SUMMARY|"
                        r"(?:1|I)\.?\s+(?:Introduction|INTRODUCTION))\b")
ON_KALIP = re.compile(r"To cite this version:|Citation for published version|HAL Id:|ETH Library|"
                      r"Full list of author information|\*?Correspondence:", re.I)


def makale_bas_kes(metin, baslik=""):
    """PDF'ten çıkmış makalede (Common Corpus) özet/giriş başlığından önceki künye, yazar ve kurum bloğunu atar.
    Başlık kayıttan bilindiğinden başa eklenir."""
    sinir = min(5000, len(metin) // 5)
    m = MAKALE_BAS.search(metin[:sinir])
    if m and m.start() > 0:
        metin = metin[m.start():]
    elif ON_KALIP.search(metin[:300]):
        return None                       # künye var ama özet bulunamadı: güvenle kesilemez
    satirlar = [s for s in metin.split("\n") if not ON_KALIP.search(s[:200])]
    metin = "\n".join(satirlar).strip()
    if baslik and not metin.startswith(baslik[:40]):
        metin = baslik.strip() + "\n\n" + metin
    return metin


# ---------------------------------------------------------------- satır düzeyi kalıp temizliği

KALIP = [re.compile(p, re.I) for p in [
    r"^last updated", r"save as pdf", r"^page id \d+", r"^\s*(figure|fig\.|table|şekil|tablo)\s*\d+[.:]?\s*$",
    r"<email_address>", r"<[a-z_]+>", r"^\s*(this|the) (work|book|chapter|page) is licensed under",
    r"creative commons", r"^\s*©", r"copyright", r"all rights reserved", r"click here", r"^\s*share this",
    r"^\s*print this", r"download (the )?pdf", r"^\s*(previous|next)( page| chapter)?\s*$", r"^\s*table of contents",
    r"^\s*(home|menu|search|login|log in|sign in)\s*$", r"access for free at", r"openstax\.org/",
    r"^\s*(keywords?|subject headings?|pacs( numbers)?)\s*[:.]", r"^\s*\*?\s*corresponding author",
    r"^\s*e-?mail\s*:", r"^\s*https?://\S+\s*$", r"^\s*doi\s*:", r"^\s*isbn", r"^\s*received .* accepted",
    r"^\s*\(?\s*(received|accepted|published)\s*:?\s", r"^\s*preprint", r"licen[cs]e:?\s*cc[- ]by",
    r"^\s*(attributions?|atıf)\s*:?\s*$", r"^\s*\[\s*edit\s*\]", r"^\s*\^", r"^\s*\|.*\|\s*$",
    r"^[\s*•\-–]+$", r"this content was downloaded from", r"to cite this article", r"view the article online",
    r"related content", r"recent citations", r"you may also like", r"^\s*open access\s*$", r"^\w[\w ,\-]*:\s[^—]{0,60}—.*:\s", r"^[^.]{0,200}( — [^.—]{1,60}){2,}$",
    r"slugcomment", r"^\s*\(?[A-Z]?\d{1,3}[a-z]?\)\s*$", r"^\s*(where|with|and)\s*,?\s*$",
]]
# Teşekkür / veri kullanım paragrafları (başlıksız gelenler)
TESEKKUR = re.compile(r"^(we (would like to |are grateful|gratefully|warmly )?(thank|acknowledge)|"
                      r"(this|the) (research|work|publication|paper|study) (has )?(made|makes) use of|"
                      r"(this|the) (research|work) (was|is|has been) (partially |partly )?(supported|funded)|"
                      r"funding for (the )?sdss|based on observations (made|obtained) with|colleagues have commented|"
                      r"[a-z. ]{0,40}acknowledges? (support|financial|funding)|support for this work was provided)", re.I)


def kalip_satir_mi(s):
    t = s.strip()
    if not t:
        return False
    if any(p.search(t) for p in KALIP):
        return True
    harf = sum(c.isalpha() for c in t)
    if len(t) > 20 and harf / len(t) < 0.45:            # sayı/sembol yığını, tablo artığı
        return True
    if t.count("\x00") >= 2 or (t.count("\x00") == 1 and len(t) < 120):
        return True
    return False


def satir_temizle(metin):
    satirlar = metin.split("\n")
    satirlar = kaynak_satirlarini_at(satirlar)
    out = [s for s in satirlar if not kalip_satir_mi(s)]
    t = "\n".join(out)
    t = t.replace("\x00", "")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" +([,.;:)])", r"\1", t)
    t = re.sub(r"\(\s*[;,]?\s*\)", "", t)                 # silinen atıftan kalan boş parantez
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def paragraflari_birlestir(metin):
    """Satır sonlarıyla bölünmüş paragrafları birleştirir (başlıklar ayrı kalır)."""
    paras = re.split(r"\n\s*\n", metin)
    out = []
    for p in paras:
        satir = [s.strip() for s in p.split("\n") if s.strip()]
        if not satir:
            continue
        if TESEKKUR.match(satir[0]):
            continue
        satir = [re.sub(r"^[*•\-]\s*[•]?\s*", "", x) if re.match(r"^[*•]\s", x) else x for x in satir]
        if len(satir) == 1 or satir[0].startswith("#"):
            out.append("\n".join(satir))
        else:
            out.append(" ".join(satir))
    return "\n\n".join(out)


def pdf_duzelt(metin):
    """PDF'ten çıkarılmış metin: satır sonu tirelerini birleştir, cümle ortasında kırılan satırları birleştir."""
    satir = metin.split("\n")
    dolu = [x for x in satir if x.strip()]
    if not dolu or sum(len(x) for x in dolu) / len(dolu) > 140:
        return metin                                   # zaten paragraf düzeninde
    metin = re.sub(r"(\w)-\n(\w)", r"\1\2", metin)
    out = []
    for x in metin.split("\n"):
        x = x.rstrip()
        if out and out[-1] and x and not re.search(r"[.!?:;]\s*$", out[-1]) and not x.lstrip().startswith("#") \
                and (x[:1].islower() or len(out[-1]) > 50):
            out[-1] = out[-1] + " " + x.strip()
        else:
            out.append(x)
    return "\n".join(out)


def normallestir(metin):
    metin = unicodedata.normalize("NFC", metin)
    metin = "".join(c for c in metin if c in "\n\t" or unicodedata.category(c)[0] != "C")
    return metin.replace("\u00ad", "").replace("\ufeff", "")


# ---------------------------------------------------------------- kalite

def cumle_tekrar_sil(metin):
    """PDF çıkarımında yinelenen başlık/kurum/anahtar sözcük cümlelerini (ilk geçiş kalır) ve sayfa altlıklarını siler."""
    metin = re.sub(r"\b[A-Z]?\d+, page \d+ of \d+\b", " ", metin)
    metin = re.sub(r"(?<=\d)\. (?=\d)", ".", metin)                       # "0. 34" → "0.34"
    metin = re.sub(r"\b((?:[A-Za-z] ){3,}[A-Za-z])\b", lambda m: m.group(1).replace(" ", ""), metin)  # A B S T R A C T
    gorulen, out = set(), []
    for p in metin.split("\n\n"):
        parca = re.split(r"(?<=[.!?])\s+", p)
        tut = []
        for c in parca:
            k = c.strip().lower()
            if len(k) > 30 and k in gorulen:
                continue
            sozcuk = c.split()
            if sozcuk:                                   # tablo artığı: sayı/sembol ağırlıklı cümle
                sayisal = sum(1 for w in sozcuk if not re.search(r"[A-Za-zÀ-ÿ]{2,}", w))
                if len(sozcuk) >= 6 and sayisal / len(sozcuk) > 0.4:
                    continue
            gorulen.add(k)
            tut.append(c)
        if tut:
            out.append(" ".join(tut))
    return "\n\n".join(out)


def kalite(metin, pdf=False):
    """Gopher benzeri ölçüler; (geçti_mi, neden). pdf=True: satır yerine noktalama yoğunluğuna bakılır."""
    if len(metin) < 500:
        return False, "kisa"
    k = metin.split()
    if len(k) < 80:
        return False, "kisa"
    ort = sum(len(w) for w in k) / len(k)
    if not 3 <= ort <= 10:
        return False, "kelime_boyu"
    harf = sum(c.isalpha() for c in metin) / len(metin)
    if harf < (0.6 if pdf else 0.65):
        return False, "harf_orani"
    satir = [s for s in metin.split("\n") if s.strip()]
    if satir and len(set(satir)) / len(satir) < 0.7:
        return False, "tekrar_satir"
    uc = [" ".join(k[i:i + 3]) for i in range(0, len(k) - 2)]
    if uc:
        from collections import Counter
        en = Counter(uc).most_common(1)[0][1]
        if en * 3 / len(k) > 0.15 and len(k) > 200:
            return False, "tekrar_3gram"
    if pdf:
        if len(re.findall(r"[.!?](\s|$)", metin)) / len(k) < 0.02:
            return False, "cumle_yok"
    else:
        noktalama = sum(1 for s in satir if s.rstrip()[-1:] in ".!?:;\"”)")
        if len(satir) >= 10 and noktalama / len(satir) < 0.25:
            return False, "cumle_yok"
    return True, ""


# ---------------------------------------------------------------- dil tanıma

_LID = None


def lid_yukle(yol=None):
    """fastText lid.176 (CC BY-SA 3.0). Kaggle'da dl.fbaipublicfiles.com'dan, yoksa HF'deki lid218e."""
    global _LID
    if _LID is not None:
        return _LID
    import fasttext
    fasttext.FastText.eprint = lambda *a, **k: None
    adaylar = [yol, os.environ.get("LID_MODEL"), "/kaggle/temp/lid.176.bin", "/tmp/lid.176.bin",
               "/tmp/lid218e.bin"]
    for a in adaylar:
        if a and os.path.exists(a):
            _LID = fasttext.load_model(a)
            return _LID
    import urllib.request
    try:
        urllib.request.urlretrieve("https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin",
                                   "/tmp/lid.176.bin")
        _LID = fasttext.load_model("/tmp/lid.176.bin")
    except Exception:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download("facebook/fasttext-language-identification", "model.bin")
        _LID = fasttext.load_model(p)
    return _LID


def dil_bul(metin, n=3000):
    """(dil, olasılık); dil 'en', 'tr' ya da başka kısa kod."""
    m = lid_yukle()
    t = metin[:n].replace("\n", " ")
    return _tahmin(m, t)


def _tahmin(m, t):
    sonuc = m.f.predict(t, 1, 0.0, "strict")
    if not sonuc:
        return "?", 0.0
    p, etiket = sonuc[0]
    e = etiket.replace("__label__", "")
    e = {"eng_Latn": "en", "tur_Latn": "tr"}.get(e, e.split("_")[0][:3])
    return e, float(p)


def dil_payi(metin, dil, parca=1500):
    """Belgenin parçalara bölünüp kaçının hedef dilde olduğu (karışık dilli belgeleri yakalar)."""
    if len(metin) <= parca:
        e, p = dil_bul(metin)
        return 1.0 if e == dil and p > 0.5 else 0.0
    adim = max(parca, len(metin) // 8)
    toplam = uyan = 0
    for i in range(0, len(metin), adim):
        e, p = dil_bul(metin[i:i + parca])
        toplam += 1
        uyan += e == dil and p > 0.5
    return uyan / max(toplam, 1)


YIL = re.compile(r"\b(?:19[5-9]\d|20[0-4]\d)[a-z]?\b")
BAS = re.compile(r"\b[A-Z][a-zA-Z'’\-]+,? (?:[A-Z]\.? ?-?){1,3}(?=[,( ]|$)|\b[A-Z]\. ?(?:[A-Z]\. ?)*[A-Z][a-z]+")
SAYI = re.compile(r"^\(?\d+[\),.:;–-]*\d*\)?[,.;:]?$")
def kaynakca_pencere_sil(metin, pencere=50):
    """PDF metninde kaynakça girdilerinden oluşan parçaları atar: 50 kelimelik pencerede yıl + yazar adı (Soyad A., A. Soyad)
    ve çıplak sayı yoğunluğu yüksekse pencere düşer."""
    out = []
    for p in metin.split("\n\n"):
        w = p.split()
        if len(w) < 12:
            out.append(p); continue
        kalan = []
        for i in range(0, len(w), pencere):
            parca = w[i:i + pencere]
            s = " ".join(parca); n = len(parca)
            y = len(YIL.findall(s)); b = len(BAS.findall(s)); z = sum(1 for x in parca if SAYI.match(x))
            if n >= 12 and (y / n > 0.04 and (b + y + z) / n > 0.30):
                continue
            kalan.append(s)
        if kalan:
            out.append(" ".join(kalan))
    return "\n\n".join(out)


# ---------------------------------------------------------------- ana temizlik

def temizle(metin, kaynak, dil):
    """Bir belgeyi temizler. (temiz_metin | None, neden)."""
    t = normallestir(metin)
    if kaynak.startswith("pes2o"):
        t = unicodedata.normalize("NFKC", t)        # ﬁ ﬂ bağ harfleri
    if kaynak.startswith(("arxiv", "pes2o")):
        t = "\n".join(x for x in t.split("\n") if not kalip_satir_mi(x))   # tablo/sayı satırları birleşmeden
        t = pdf_duzelt(t)
        t = arxiv_bas_kes(t)
    t = kaynakca_kes(t)
    t = latex_sadele(t)
    t = satir_temizle(t)
    t = paragraflari_birlestir(t)
    t = re.sub(r"(?m)^#{1,6}\s*", "", t)                   # markdown başlık işaretleri
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    t = re.sub(r"(?<!\w)_([^_\n]+)_(?!\w)", r"\1", t)
    pdf = kaynak.startswith("pes2o")
    if pdf:
        t = cumle_tekrar_sil(t)
        t = kaynakca_pencere_sil(t)
    ok, neden = kalite(t, pdf=pdf)
    if not ok:
        return None, neden
    if astroloji_mi(t, dil):
        return None, "astroloji"
    if hukuk_mu(t, dil):
        return None, "hukuk"
    pay = dil_payi(t, dil)
    if pay < (0.6 if pdf else 0.85):
        return None, "dil"
    return t, ""


# ---------------------------------------------------------------- tekilleştirme ve sayım

def birebir_anahtar(metin):
    return hashlib.md5(re.sub(r"\W+", " ", metin.lower()).strip().encode()).hexdigest()


def minhash(metin, perm=128):
    from datasketch import MinHash
    k = re.findall(r"\w+", metin.lower())
    m = MinHash(num_perm=perm, seed=1)
    m.update_batch([" ".join(k[i:i + 5]).encode() for i in range(0, max(1, len(k) - 4))])
    return m


_SP = None


def sp_yukle(yol=None):
    global _SP
    if _SP is None:
        import sentencepiece as spm
        yol = yol or os.environ.get("DRAUGR_SP") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..", "model", "draugr_sp.model")
        _SP = spm.SentencePieceProcessor(model_file=yol)
    return _SP


def token_say(metin):
    return len(sp_yukle().encode(metin))


def ornekte_mi(kimlik, oran):
    """Kimliğe göre kararlı örnekleme: aynı oran hep aynı belgeleri seçer."""
    if oran >= 1:
        return True
    h = int(hashlib.md5(str(kimlik).encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < oran


# ---------------------------------------------------------------- son temizlik (Gemini incelemesi, 26 Ara)

KARA_ALAN = re.compile(r"waset\.org|omicsonline|libertariannews|thunderbolts\.info|holoscience|electric-?universe|"
                       r"electric-cosmos|plasma-?universe\.com|siderealtimes|viewzone|godlikeproductions", re.I)
SOZDE = re.compile(r"\b(UFOs?|Nibiru|Planet X|SCP[- ]\d|Anunnaki|ancient aliens?|flat earth|reptilians?|"
                   r"electric universe|hollow earth|chemtrails?)\b", re.I)
PDF_SABLON = re.compile(r"(Draft version [A-Z][a-z]+ \d{1,2}, \d{4}\s*)?Typeset using L\s?A\s?T\s?E\s?X[^\n]{0,60}?"
                        r"(AASTeX\s?\d*|style( in AASTeX\s?\d*)?)|Astronomy & Astrophysics manuscript no\.\s*\S+\s+[A-Z][a-z]+ \d{1,2}, \d{4}|"
                        r"MNRAS\s+0{2,3},\s*1[–-]\d+\s*\(\d{4}\)|Preprint \d+ [A-Z][a-z]+ \d{4} Compiled using MNRAS "
                        r"LATEX style file v\d\.\d")
WIKI_GEZINTI = re.compile(r"^\s*(<<.*\|.*>>|<<.*|.*>>|\d\)\.\./.*|.*type=\"[^\"]*\"\}?.*|[+-] (Yes|No)\b.*|\{ .* \}.*)\s*$",
                          re.M)
SE_YORUM = re.compile(r"^\s*(@\w+\b.*|.*\b(Recommend closing|voting to close|I'm voting to close|"
                      r"Welcome to (Astronomy|Space Exploration|Physics) ?(SE|Stack Exchange)|"
                      r"please (edit|clarify) your question)\b.*)\s*$", re.M | re.I)


KARA_KIMLIK = {"cc:https://openalex.org/W4380724012"}   # hakemsiz sözde bilim, bozuk PDF (ccorpus_tr)


def birlesik_isaret_orani(metin):
    """PDF'ten bozuk çıkan Türkçe/aksanlı metin: harfin ardından ayrı duran birleştirici işaret (fizi ̆gin)."""
    n = sum(1 for ch in metin if 0x300 <= ord(ch) <= 0x36F)
    return n / max(1, len(metin))


def son_temizlik(r, ad):
    """Seçimden önce son süzgeç: None = belgeyi at (neden, metin). Metin gerekirse temizlenmiş olarak döner."""
    import unicodedata
    t = unicodedata.normalize("NFC", r["text"])
    if r.get("id") in KARA_KIMLIK:
        return "kara_liste", None
    if birlesik_isaret_orani(t) > 0.003:
        return "pdf_bozuk", None
    if ad in ("cccc", "youtube", "news", "web_en") and (KARA_ALAN.search(r.get("url") or "") or KARA_ALAN.search(t[:3000])):
        return "kara_liste", None
    if ad in ("cccc", "youtube") and SOZDE.search((r.get("baslik") or "") + " " + t[:2000]):
        return "sozde_bilim", None
    if ad.startswith(("arxiv_pdf", "arxiv_dergi", "arxiv_komsu", "ccorpus")):
        t = PDF_SABLON.sub(" ", t)
    if ad in ("wikimedia", "ceviri_wikimedia"):
        t = WIKI_GEZINTI.sub("", t)
    if ad == "stackexchange":
        t = SE_YORUM.sub("", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return "", t
