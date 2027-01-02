# Draugr sohbet verisi: yapay zekâ asistanı soru-cevapları, açık uçlu, fastText ile süzülmüş (Kaggle CPU çekirdeği).
#
#   python ai_sohbet_topla.py --tohum /kaggle/input/draugr-ai-sohbet-tohum --cikti /kaggle/working [--oran 0.02]
#
# Amaç: sohbet4'te çoktan seçmeli sorular atılınca kaybolan hacmi (~150M Draugr parçası) açık uçlu, gerçekten
# cevaplı asistan sohbetleriyle doldurmak. Çıktı sohbet4 biçiminde (id, dil, tur, durum, kart, mesajlar[{soru,cevap}], kaynak).
#
# Kaynaklar (açık lisans):
#   wildchat   allenai/WildChat-4.8M, ODC-BY. Gerçek kullanıcı soruları, ChatGPT cevapları (86 parquet).
#   magpie     HuggingFaceTB/smoltalk smol-magpie-ultra, Apache 2.0 (Llama 3.1 405B cevapları; kalite etiketi var).
#   ultrachat  HuggingFaceH4/ultrachat_200k train_sft, MIT.
#   everyday   HuggingFaceTB/smoltalk everyday-conversations, Apache 2.0 (selamlaşma, günlük konuşma).
#
# Aşamalar:
#   1. cikar   her parquet ayrı işte okunur; kurallarla (dil, kod, formül, şık, ret, görev türü, uzunluk) elenir;
#              kalan turlar + zayıf etiketler aday/<is>.jsonl.gz'ye yazılır. Biten iş yeniden yapılmaz.
#   2. egit    iki fastText: astro (konu; pozitif insan yazımı astronomi soru-cevapları, negatif rastgele adaylar +
#              zor negatifler) ve acik (açık uçlu bilgi sorusu mu; zayıf etiketlerden). Her model ayrı alt süreçte.
#   3. sec     puanla, tekilleştir, sınav sorularını çıkar, kullanıcı başına sınır, kaynak kotaları, train/val/test,
#              ozet.json + inceleme.md (kaynak × konu başına rastgele örnekler).
import argparse, gzip, hashlib, json, os, random, re, subprocess, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool

HF = "https://huggingface.co/datasets"
KAYNAK = {
    "wildchat": [f"{HF}/allenai/WildChat-4.8M/resolve/main/data/train-{i:05d}-of-00086.parquet" for i in range(86)],
    "magpie": [f"{HF}/HuggingFaceTB/smoltalk/resolve/main/data/smol-magpie-ultra/train-{i:05d}-of-00006.parquet" for i in range(6)],
    "ultrachat": [f"{HF}/HuggingFaceH4/ultrachat_200k/resolve/main/data/train_sft-0000{i}-of-00003-{h}.parquet"
                  for i, h in enumerate(["a3ecf92756993583", "0a1804bcb6ae68c6", "ee46ed25cfae92c6"])],
    "everyday": [f"{HF}/HuggingFaceTB/smoltalk/resolve/main/data/everyday-conversations/train-00000-of-00001.parquet"],
    # 2. tur (milyar hedefi): açık lisanslı büyük kaynaklar
    "ultrachat_tam": [f"{HF}/openbmb/UltraChat/resolve/main/train_{i}.jsonl" for i in range(10)],
    "orca_odqa": [f"{HF}/microsoft/orca-agentinstruct-1M-v1/resolve/main/data/open_domain_qa-0000{i}-of-00002.parquet" for i in range(2)],
    "openorca": [f"{HF}/Open-Orca/OpenOrca/resolve/main/1M-GPT4-Augmented.parquet",
                 f"{HF}/Open-Orca/OpenOrca/resolve/main/3_5M-GPT3_5-Augmented.parquet"],
    # Magpie, Qwen cevaplı (ad şartı yok): 2.5-72B "Built with Qwen" notu ister, Qwen2-7B Apache 2.0
    "magpie_q25": [f"{HF}/Magpie-Align/Magpie-Qwen2.5-Pro-1M-v0.1/resolve/main/data/train-{i:05d}-of-00016.parquet" for i in range(16)],
    "orca_fermi": [f"{HF}/microsoft/orca-agentinstruct-1M-v1/resolve/main/data/fermi-00000-of-00001.parquet"],
    "magpie_q2air": [f"{HF}/Magpie-Align/Magpie-Qwen2-Air-3M-v0.1/resolve/main/data/train-{i:05d}-of-00028.parquet" for i in range(28)],
    # 4. tur (astronomi hacmi, yalnız CPU)
    "magpie_q2pro": [f"{HF}/Magpie-Align/Magpie-Qwen2-Pro-1M-v0.1/resolve/main/data/train-{i:05d}-of-00009.parquet" for i in range(9)],
    "gooaq": [f"{HF}/sentence-transformers/gooaq/resolve/main/pair/train-{i:05d}-of-00002.parquet" for i in range(2)],
    "mot_science": [f"{HF}/HuggingFaceTB/smoltalk2/resolve/main/SFT/Mixture_of_Thoughts_science_no_think-00000-of-00001.parquet"],
    "ot3": [f"{HF}/HuggingFaceTB/smoltalk2/resolve/main/SFT/OpenThoughts3_1.2M_no_think_no_think-{i:05d}-of-00003.parquet" for i in range(3)],
    "openhermes": [f"{HF}/HuggingFaceTB/smoltalk2/resolve/main/SFT/OpenHermes_2.5_no_think-{i:05d}-of-00002.parquet" for i in range(2)],
    # 5. tur: Ufuk'un onayladığı ana astronomi kaynakları
    "rqa": [f"{HF}/nvidia/Nemotron-Pretraining-Specialized-v1/resolve/main/Nemotron-Pretraining-RQA/part_{i:06d}.parquet" for i in range(175)],
    "se_astro": [f"{HF}/HuggingFaceH4/stack-exchange-preferences/resolve/main/data/astronomy.stackexchange.com/train-00000-of-00001.parquet"],
    "se_space": [f"{HF}/HuggingFaceH4/stack-exchange-preferences/resolve/main/data/space.stackexchange.com/train-00000-of-00001.parquet"],
    "se_earth": [f"{HF}/HuggingFaceH4/stack-exchange-preferences/resolve/main/data/earthscience.stackexchange.com/train-00000-of-00001.parquet"],
    "se_physics": [f"{HF}/HuggingFaceH4/stack-exchange-preferences/resolve/main/data/physics.stackexchange.com/train-{i:05d}-of-00005.parquet" for i in range(5)],
}
SE_KAYNAK = {"se_astro", "se_space", "se_earth", "se_physics"}
CEVAP_UST = {"rqa": 1100}  # RQA cevapları uzun; asıl sınır 2k pencere (--en_cok_parca)
# RQA: Qwen biçimi "Question: … <düşünme> Answer: …"; gpt-oss biçimi "<soru> We need … <cevap>"
RQA_DUSUNME = re.compile(r"\n\s*\n(?=(?:Okay|Ok|Alright|Hmm+|Well|So,|Let me|Let's|First,|I need|We need|We have|We must|We are|We should|The user|This is a|Got it)\b)")
RQA_CEVAP_OSS = re.compile(r"\n\s*\n(?=\*\*(?:Answer|Solution|Final answer|Final Answer)\b|#{1,3} |---\s*\n|\*\*\(?a\)|\*\*1\.)")
KAYNAKCA_KES = re.compile(r"\n\s*(?:#+\s*|\*\*)?(?:References|Sources|Further [Rr]eading|Bibliography|Key references|References for[^\n]{0,40})\s*:?\**\s*\n", re.I)
RQA_ORNEK = []  # ayrıştırılamayan gpt-oss metinlerinden örnek (inceleme için)


def html_metin(h):
    import html as _h
    h = re.sub(r"(?is)<pre[^>]*>.*?</pre>", "\n```kod```\n", h)
    h = re.sub(r"(?is)<a [^>]*>(.*?)</a>", r"\1", h)
    h = re.sub(r"(?is)<li[^>]*>", "\n- ", h)
    h = re.sub(r"(?is)<(?:br|/p|/h\d|/li|/blockquote|hr)[^>]*>", "\n", h)
    h = re.sub(r"(?s)<[^>]+>", "", h)
    h = _h.unescape(h)
    h = re.sub(r"https?://\S+", "", h)
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", h)).strip()
# Llama lisanslı (modelin adı "Llama" ile başlamalı): yalnız --llama ile
LLAMA_KAYNAK = {
    "magpie_l31": [f"{HF}/Magpie-Align/Magpie-Llama-3.1-Pro-1M-v0.1/resolve/main/data/train-{i:05d}-of-00011.parquet" for i in range(11)],
}
ASTRO_KIP = False  # --yalniz_astro: yalnız astronomi adayı (anahtar kelimeli) yazılır, kategori süzgeçleri gevşer
MAGPIE_PRO_TUR = {"Information seeking", "Advice seeking", "Reasoning", "Brainstorming", "Planning"}
# OpenOrca FLAN şablonları: bağlam/şık/görev kalıpları
FLAN = re.compile(r"(?i)premise|hypothesis|\boptions\b|choose|select|pick|possible answers|answer the following|"
                  r"context:|article:|passage|read the|title:|\bq:|translate|sentence \d|step[- ]by[- ]step|multi-choice|"
                  r"what is the answer|write (?:a|an)|given the|extract|based on the|generate|review|sentiment|classify|"
                  r"true or false|fill in|complete the|the answer to|question:|answer:|\bA:|summar|paragraph|\btext\b|"
                  r"how do you say|in english|in french|in german|in spanish|said in|build a|movie plot|reasoning for|think carefully|"
                  r"stream of consciousness|does the sentence|is the statement|final exam|question \d|explain your|justify|rationale|"
                  r"\?\?|\.\.\.|is \"|does \"|yes or no|\bclaim\b|a good answer|how would you|what might|what could be|[^\x00-\x7f]")
LISANS = {"ultrachat_tam": "MIT (openbmb/UltraChat)", "orca_odqa": "CDLA-Permissive-2.0 (microsoft/orca-agentinstruct-1M-v1)",
          "orca_fermi": "CDLA-Permissive-2.0 (microsoft/orca-agentinstruct-1M-v1)",
          "openorca": "MIT (Open-Orca/OpenOrca)", "magpie_l31": "Llama 3.1 Community License (Magpie-Align)",
          "magpie_q25": "Qwen License (Qwen2.5-72B-Instruct cevapları; 'Built with Qwen' notu)", "magpie_q2air": "Apache 2.0 (Qwen2-7B-Instruct cevapları)",
          "wildchat": "ODC-BY (allenai/WildChat-4.8M)", "magpie": "Apache 2.0 (HuggingFaceTB/smoltalk smol-magpie-ultra)",
          "magpie_q2pro": "Tongyi Qianwen License (Qwen2-72B-Instruct cevapları; ticari serbest, 100M MAU sınırı, atıf)",
          "gooaq": "Apache 2.0 (allenai/gooaq; Google snippet cevapları)",
          "mot_science": "Apache 2.0 (open-r1/Mixture-of-Thoughts; DeepSeek-R1 cevapları MIT)",
          "ot3": "Apache 2.0 (open-thoughts/OpenThoughts3; QwQ-32B cevapları Apache)",
          "openhermes": "teknium/OpenHermes-2.5 (GPT-4 cevapları, gri nokta)",
          "rqa": "CC BY 4.0 (nvidia/Nemotron-Pretraining-Specialized-v1 RQA; Qwen3-235B-Thinking / gpt-oss-120b cevapları, Apache 2.0)",
          "se_astro": "CC BY-SA 4.0 (HuggingFaceH4/stack-exchange-preferences, insan yazımı)",
          "se_space": "CC BY-SA 4.0 (HuggingFaceH4/stack-exchange-preferences, insan yazımı)",
          "se_earth": "CC BY-SA 4.0 (HuggingFaceH4/stack-exchange-preferences, insan yazımı)",
          "se_physics": "CC BY-SA 4.0 (HuggingFaceH4/stack-exchange-preferences, insan yazımı)",
          "ultrachat": "MIT (HuggingFaceH4/ultrachat_200k)", "everyday": "Apache 2.0 (HuggingFaceTB/smoltalk everyday-conversations)"}
MAGPIE_TUR = {"information-seeking", "advice-seeking", "reasoning", "brainstorming", "planning"}

EN_KW = re.compile(r"\b(astronom\w*|astrophys\w*|galax(?:y|ies)|nebula\w*|supernova\w*|black holes?|neutron stars?|white dwarfs?|"
                   r"red giants?|brown dwarfs?|exoplanet\w*|planets?|planetary|stars?|stellar|solar system|the sun|sun's|sunlight|"
                   r"the moon|moons|lunar|comets?|asteroids?|meteor\w*|telescopes?|cosmolog\w*|cosmic|big bang|light[- ]years?|"
                   r"orbit\w*|jupiter|saturn|mars|venus|mercury|neptune|uranus|pluto|eclipses?|constellations?|quasars?|pulsars?|"
                   r"redshift|milky way|dark matter|dark energy|spectroscop\w*|parallax|hubble|jwst|james webb|nasa|esa|"
                   r"spacecraft|astronauts?|space station|universe|interstellar|kuiper|oort|sirius|betelgeuse|andromeda)\b", re.I)
# anahtar kelimeyi tutturan ama astronomi olmayanlar (gercek_sorular raporundaki çürükler)
ZOR_NEG = re.compile(r"\b(astrolog\w*|horoscope|zodiac|birth chart|natal|tarot|star sign|rising sign|mbti|enneagram|hogwarts|"
                     r"galaxy s\d+|samsung|redshift (?:render|shader|database|cluster)|amazon redshift|aws|neptune (?:db|graph)|quasar (?:build|framework|cli)|"
                     r"star wars|star trek|rockstar|five[- ]star|star rating|\d[- ]stars?\b|stardew|starbucks|sun microsystems|"
                     r"mars (?:bar|inc)|fanfic\w*|homeworld|worldbuilding|fictional|my (?:planet|world|story|novel)|spaceengine|"
                     r"stellaris|minecraft|kerbal|no man's sky|anime|pokemon|roblox|freedom planet|sonic|naruto|genshin|lilac|react(?:s|ed|ing)? to|crossover|my au|imagine|brawl stars|\w*balls|to eclipse|eclipsed|hypothetical|what if|dystopian|alternate history)\b", re.I)
KOD = re.compile(r"```|\bdef \w+\(|\bimport \w+|#include|\bpublic (?:static|class)\b|console\.log|</?[a-z]+[ >]|\bSELECT\b.*\bFROM\b|"
                 r"\bfunction\s*\(|=>\s*\{|;\s*\n|\bvar \w+ =|\bprint\(|\bSyntaxError|Traceback \(most|\$ (?:pip|npm|sudo)|\{\s*\"\w+\":", re.S)
FORMUL = re.compile(r"\\\(|\\\[|\\frac|\\sqrt|\\begin|\$\$|\\cdot|\\times|\\boxed|\^\{|_\{")
SIK = re.compile(r"(?:^|\n)\s*\(?[A-Ea-e][.):]\s+\S.*(?:\n\s*\(?[A-Ea-e][.):]\s+\S.*){2,}|\b(?:which of the following|select the (?:correct|best)|"
                 r"choose the (?:correct|best)|which statement|true or false|options?:|answer choices)\b|\bA\)\s.*\bB\)\s", re.I)
RET = re.compile(r"\b(?:I'?m sorry|I am sorry|I apologi[sz]e|I (?:can ?not|can't|cannot|won't|am unable|'m unable|am not able|'m not able)|"
                 r"as an AI|as a language model|an AI language model|I'?m (?:just )?an AI|I do not have (?:access|personal|the ability|real-time)|"
                 r"I don't have (?:access|personal|the ability|real-time)|my (?:knowledge|training) (?:cutoff|cut-off|data)|"
                 r"as of my (?:last|knowledge)|I (?:have|had) no personal|I'?m not aware of|I am not aware of|I do not have (?:any )?information|"
                 r"(?:can|could) you (?:please )?(?:provide|specify|clarify|give me) (?:me )?(?:with )?(?:more|the|which|what)|I'm not able to|not able to provide|unable to provide|consult (?:a|with a) (?:professional|doctor))", re.I)
# açık uçlu bilgi sorusu olmayan görevler: sert ele + acik fastText'ine negatif
GOREV = re.compile(r"^\W*(?:please\s+)?(?:(?:can|could|would) you\s+(?:please\s+)?)?(?:write|rewrite|re-write|paraphrase|summari[sz]e|translate|"
                   r"generate|create|compose|draft|continue|complete|edit|proofread|correct|improve|make (?:a|an|me)|give me (?:a|an|\d+) "
                   r"(?:list|story|poem|name|title|slogan|tweet|caption|prompt)|act as|pretend|imagine you|roleplay|role-play|you are (?:a|an)|"
                   r"let's play|reply to|respond to|format|convert|list \d+|brainstorm (?:names|titles)|design a|plan a)\b", re.I)
YARATICI = re.compile(r"\b(?:story|poem|poetry|lyrics|song|haiku|limerick|screenplay|script|fanfic\w*|novel|chapter|episode|scene|"
                      r"react(?:s|ed|ing)? to|crossover|fan ?fic|my au|roleplay|role[- ]play|table of contents|emojis?|under \d+ (?:characters|words)|dystopian|dialogue|essay|cover letter|resume|email|e-mail|tweet|instagram|caption|slogan|midjourney|stable diffusion|"
                      r"prompt generator|seo|keywords|rpg|dungeon|character named|rap battle|joke about)\b", re.I)
SORU_BAS = re.compile(r"^\W*(?:what|why|how|when|where|who|which|whose|is|are|was|were|do|does|did|can|could|should|would|will|"
                      r"explain|describe|tell me (?:about|how|why|what)|what's|whats|hows|why's|is it true|define|compare)\b", re.I)
MD_BASLIK = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
MD_KALIN = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
MD_MADDE = re.compile(r"(?m)^\s*[*•]\s+")
KELIME = re.compile(r"\w+", re.U)
EN_DUR = set("the a an of to in is are and that it for on with as this be by or what how why can you do does from at i not but was were has have".split())
POZ, NEG = "__label__evet", "__label__hayir"
SORU_EN_COK, CEVAP_EN_AZ, CEVAP_EN_COK, TUR_EN_COK = 1500, 12, 600, 4


def norm(s):
    return " ".join(KELIME.findall(s.lower()))


def anahtar(s):
    return hashlib.md5(norm(s)[:300].encode()).hexdigest()[:16]


def ft_satir(s):
    return " ".join(KELIME.findall(s.lower())[:200])


def ingilizce(s):
    if not s:
        return False
    asc = sum(c.isascii() for c in s) / len(s)
    w = KELIME.findall(s.lower())
    return asc > 0.95 and (len(w) < 15 or sum(x in EN_DUR for x in w) / len(w) > 0.08)


def md_temizle(a):
    a = MD_BASLIK.sub("", a)
    a = MD_KALIN.sub(lambda m: m.group(1) or m.group(2), a)
    a = MD_MADDE.sub("- ", a)
    a = re.sub(r"(?<!\*)\*(?!\s)([^*\n]+?)\*(?!\*)", r"\1", a)
    return re.sub(r"\n{3,}", "\n\n", a).strip()


ACILIS = re.compile(r"^(?:As an AI(?: language model)?|As a language model|I'?m (?:just )?an AI(?: language model)?|Being an AI)[^.]{0,160}?"
                    r"(?:,\s*(?:but|however)\s*,?\s*|\.\s*(?:However|But),?\s*)", re.I)


def acilis_sil(a):
    m = ACILIS.match(a)
    if not m:
        return a
    a = a[m.end():].lstrip()
    return a[:1].upper() + a[1:]


def tur_neden(q, a, ust=None):
    """Bir soru-cevap turunu sert kurallarla değerlendirir; geçerse None, yoksa atılma nedeni."""
    if not q or not a:
        return "boş"
    if len(q) < 8 or len(q) > SORU_EN_COK:
        return "soru uzunluğu"
    n = len(a.split())
    if n < CEVAP_EN_AZ or n > (ust or CEVAP_EN_COK):
        return "cevap uzunluğu"
    if not ingilizce(q) or not ingilizce(a[:2000]):
        return "dil"
    if KOD.search(q) or KOD.search(a):
        return "kod"
    if len(FORMUL.findall(q + a)) > 2:
        return "formül"
    if SIK.search(q):
        return "şık"
    if RET.search(a[:400]):
        return "ret/kaçamak"
    if re.search(r"https?://", a) and len(re.findall(r"https?://", a)) > 1:
        return "link"
    return None


def zayif_acik(q):
    """acik fastText'i için zayıf etiket: 1 açık uçlu bilgi sorusu, 0 görev/yaratıcı, None belirsiz."""
    if GOREV.search(q) or YARATICI.search(q):
        return 0
    if SORU_BAS.search(q) and q.rstrip().endswith("?") and len(q) < 400:
        return 1
    return None


# ------------------------------------------------------------------ 1. çıkar
def satirlar(kaynak, yol):
    if kaynak == "ultrachat_tam":
        for l in open(yol, errors="replace"):
            try:
                d = json.loads(l)["data"]
            except (ValueError, KeyError, TypeError):
                continue
            yield {"mesaj": [{"role": "user" if i % 2 == 0 else "assistant", "content": x} for i, x in enumerate(d)], "model": "gpt-3.5-turbo"}
        return
    import pyarrow.parquet as pq
    f = pq.ParquetFile(yol)
    cols = {"wildchat": ["conversation_hash", "conversation", "language", "toxic", "redacted", "hashed_ip", "model"],
            "magpie": ["messages", "category", "quality"], "ultrachat": ["prompt_id", "messages"],
            "everyday": ["messages"], "orca_odqa": ["messages"], "orca_fermi": ["messages"], "openorca": ["question", "response"],
            "magpie_q2pro": ["conversations", "task_category", "input_quality", "llama_guard_2", "language"],
            "rqa": ["text", "metadata"], "se_astro": ["qid", "question", "answers"], "se_space": ["qid", "question", "answers"],
            "se_earth": ["qid", "question", "answers"], "se_physics": ["qid", "question", "answers"],
            "gooaq": ["question", "answer"], "mot_science": ["messages"], "ot3": ["messages"], "openhermes": ["messages"],
            "magpie_q25": ["conversations", "task_category", "input_quality", "llama_guard_2", "language"],
    "magpie_q2air": ["conversations", "task_category", "input_quality", "llama_guard_2", "language"],
            "magpie_l31": ["conversations", "task_category", "input_quality", "llama_guard_2", "language"]}[kaynak]
    cols = [c for c in cols if c in f.schema_arrow.names]
    for b in f.iter_batches(batch_size=2000, columns=cols):
        for r in b.to_pylist():
            if kaynak == "wildchat":
                if r.get("toxic") or r.get("redacted") or (r.get("language") or "") != "English":
                    continue
                msg = [{"role": m["role"], "content": m["content"]} for m in r["conversation"]]
                yield {"mesaj": msg, "kim": r.get("hashed_ip"), "model": r.get("model"), "kid": r.get("conversation_hash")}
            elif kaynak == "magpie":
                if (r.get("quality") or "good") not in ("good", "excellent") or (r.get("category") or "") not in MAGPIE_TUR:
                    continue
                yield {"mesaj": r["messages"], "model": "llama-3.1-405b-instruct", "alt": r.get("category")}
            elif kaynak in ("orca_odqa", "orca_fermi"):
                yield {"mesaj": [m for m in json.loads(r["messages"]) if m["role"] != "system" or m["content"].strip()], "model": "gpt-4"}
            elif kaynak == "openorca":
                q = (r["question"] or "").strip()
                if len(q) > (500 if ASTRO_KIP else 300) or "\n" in q or FLAN.search(q):
                    continue
                yield {"mesaj": [{"role": "user", "content": q}, {"role": "assistant", "content": r["response"] or ""}], "model": "gpt-4/gpt-3.5"}
            elif kaynak == "rqa":
                t = r["text"] or ""
                if ASTRO_KIP and not EN_KW.search(t[:2000]) and random.random() > 0.03:
                    continue
                mdl = (r.get("metadata") or {}).get("models_used") or ""
                if t.startswith("Question:"):
                    i = t.rfind("\nAnswer:")
                    if i < 0:
                        yield {"mesaj": [], "model": "rqa_ayrisamadi"}
                        continue
                    q, a = t[9:i], t[i + 8:]
                    d = RQA_DUSUNME.search(q)
                    if not d:
                        yield {"mesaj": [], "model": "rqa_ayrisamadi"}
                        continue
                    q = q[: d.start()]
                else:
                    d = RQA_DUSUNME.search(t)
                    c = RQA_CEVAP_OSS.search(t, d.end()) if d else None
                    if not c:
                        if len(RQA_ORNEK) < 5:
                            RQA_ORNEK.append(t[-3000:])
                        yield {"mesaj": [], "model": "rqa_ayrisamadi"}
                        continue
                    q, a = t[: d.start()], t[c.end():]
                k = KAYNAKCA_KES.search(a)
                if k:
                    a = a[: k.start()]
                yield {"mesaj": [{"role": "user", "content": q.strip()}, {"role": "assistant", "content": a.strip()}], "model": mdl}
            elif kaynak in SE_KAYNAK:
                if "<img" in (r["question"] or ""):
                    continue
                cv = [x for x in (r["answers"] or []) if (x.get("pm_score") or 0) >= 2]
                if not cv:
                    continue
                en = max(cv, key=lambda x: (x.get("selected") or False, x.get("pm_score") or 0))
                yield {"mesaj": [{"role": "user", "content": html_metin(r["question"] or "")},
                                 {"role": "assistant", "content": html_metin(en.get("text") or "")}],
                       "model": "insan", "kid": f"{kaynak}:{r.get('qid')}"}
            elif kaynak == "gooaq":
                q, a = (r["question"] or "").strip(), (r["answer"] or "").strip()
                a = re.sub(r"^(?:[A-Z][a-z]{2} \d{1,2}, \d{4}|\d{1,2} [A-Z][a-z]{2} \d{4})\s*[—-]\s*", "", a)  # "Jan 5, 2021 — "
                if a.endswith("…") or a.endswith("..."):  # kesik snippet: son tam cümleye kadar
                    a = a[: a.rstrip(".…").rfind(". ") + 1].strip()
                if not q.endswith("?"):
                    q = q[:1].upper() + q[1:] + "?"
                else:
                    q = q[:1].upper() + q[1:]
                yield {"mesaj": [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "model": "google-snippet"}
            elif kaynak in ("mot_science", "ot3", "openhermes"):
                msg = []
                for m in r["messages"]:
                    c = re.sub(r"(?s)<think>.*?</think>", "", m.get("content") or "").strip()
                    msg.append({"role": m["role"], "content": c})
                yield {"mesaj": msg, "model": {"mot_science": "deepseek-r1", "ot3": "qwq-32b"}.get(kaynak, "gpt-4")}
            elif kaynak in ("magpie_l31", "magpie_q25", "magpie_q2air", "magpie_q2pro"):
                if (not ASTRO_KIP and r.get("task_category") not in MAGPIE_PRO_TUR) or \
                        r.get("task_category") in ("Coding & Debugging", "Math", "Role playing", "Creative writing", "Editing") or \
                        r.get("input_quality") not in (("average", "good", "excellent") if ASTRO_KIP else ("good", "excellent")) or \
                        not str(r.get("llama_guard_2") or "safe").startswith("safe") or r.get("language") not in (None, "EN"):
                    continue
                yield {"mesaj": [{"role": "user" if c["from"] == "human" else "assistant", "content": c["value"]} for c in r["conversations"]],
                       "model": {"magpie_l31": "llama-3.1-70b-instruct", "magpie_q25": "qwen2.5-72b-instruct", "magpie_q2pro": "qwen2-72b-instruct"}.get(kaynak, "qwen2-7b-instruct")}
            else:
                yield {"mesaj": r["messages"], "model": "gpt-3.5-turbo" if kaynak == "ultrachat" else "llama-3.1-70b-instruct"}


def cikar_is(args):
    try:
        return _cikar_is(args)
    except Exception as e:  # bir dosyanın hatası tüm toplamayı düşürmesin
        return f"{args[0]}_{args[3]:03d}", {"HATA " + type(e).__name__ + ": " + str(e)[:200]: 1}


def _cikar_is(args):
    kaynak, url, klasor, sira = args
    ad = f"{kaynak}_{sira:03d}"
    cik = os.path.join(klasor, "aday", ad + ".jsonl.gz")
    if os.path.exists(cik):
        return ad, json.load(open(cik + ".say"))
    os.makedirs(os.path.dirname(cik), exist_ok=True)
    yol = os.path.join("/kaggle/tmp" if os.path.isdir("/kaggle") else "/tmp", ad + (".jsonl" if url.endswith(".jsonl") else ".parquet"))
    for i in range(6):
        if subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", yol, url]).returncode == 0:
            break
        time.sleep(20 * (i + 1))
    else:
        return ad, {"HATA indirilemedi": 1}
    say = Counter()
    gec = cik + ".gec"
    with gzip.open(gec, "wt") as g:
        for r in satirlar(kaynak, yol):
            say["sohbet"] += 1
            if r.get("model") == "rqa_ayrisamadi":
                say["at: rqa ayrışmadı"] += 1
                continue
            m = [x for x in r["mesaj"] if x["role"] in ("user", "assistant")]
            if any(x["role"] == "system" for x in r["mesaj"]):
                say["at: sistem istemi"] += 1
                continue
            turlar = []
            for i in range(0, len(m) - 1, 2):
                if m[i]["role"] != "user" or m[i + 1]["role"] != "assistant" or len(turlar) >= TUR_EN_COK:
                    break
                q, a = (m[i]["content"] or "").strip(), acilis_sil(md_temizle((m[i + 1]["content"] or "").strip()))
                neden = tur_neden(q, a, CEVAP_UST.get(kaynak))
                if neden:
                    if not turlar:
                        say["at: " + neden] += 1
                    break
                turlar.append({"soru": q, "cevap": a})
            if not turlar:
                continue
            q0 = turlar[0]["soru"]
            if GOREV.search(q0) and YARATICI.search(q0):
                say["at: yaratıcı görev"] += 1
                continue
            kw0 = len({x.group(0).lower() for x in EN_KW.finditer(q0)})
            if ASTRO_KIP and kw0 == 0 and random.random() > 0.03:  # %3'ü fastText negatifi için kalır
                continue
            say["aday"] += 1
            r.pop("mesaj")
            r.update(kaynak=kaynak, mesajlar=turlar, kw=len({x.group(0).lower() for x in EN_KW.finditer(q0)}),
                     zor=bool(ZOR_NEG.search(q0)), zacik=zayif_acik(q0))
            g.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.remove(yol)
    if RQA_ORNEK:
        json.dump(RQA_ORNEK, open(cik + ".ornek.json", "w"))
    os.replace(gec, cik)
    json.dump(say, open(cik + ".say", "w"))
    return ad, say


# ------------------------------------------------------------------ 2. fastText
def ft_egit(satir, yol):
    satir = [x for x in satir if len(x.split()) >= 4]
    random.Random(0).shuffle(satir)
    n = max(300, len(satir) // 20)
    open(yol + ".val", "w").write("\n".join(satir[:n]) + "\n")
    open(yol + ".tr", "w").write("\n".join(satir[n:]) + "\n")
    # fastText 0.9.3 aynı süreçte ikinci eğitimde rastgele NaN verebiliyor: ayrı süreç
    kod = ("import fasttext,sys;m=fasttext.train_supervised(sys.argv[1]+'.tr',dim=32,epoch=8,lr=0.1,wordNgrams=2,minCount=2,"
           "bucket=200000,thread=4,seed=1,verbose=0);m.save_model(sys.argv[1]);n,p,r=m.test(sys.argv[1]+'.val');print(n,round(p,4))")
    c = subprocess.run([sys.executable, "-c", kod, yol], capture_output=True, text=True)
    if c.returncode:
        raise RuntimeError(c.stderr[-2000:])
    return c.stdout.strip()


def aday_oku(klasor):
    for f in sorted(os.listdir(os.path.join(klasor, "aday"))):
        if f.endswith(".jsonl.gz"):
            for l in gzip.open(os.path.join(klasor, "aday", f), "rt"):
                yield json.loads(l)


def egit(klasor, tohum, rng):
    os.makedirs(os.path.join(klasor, "ft"), exist_ok=True)
    poz = []
    for l in open(os.path.join(tohum, "astro_tohum.jsonl")):
        r = json.loads(l)
        poz.append(f"{POZ} " + ft_satir(r["soru"]))
    rastgele, zor, acik = [], [], {0: [], 1: []}
    for r in aday_oku(klasor):
        q = r["mesajlar"][0]["soru"]
        if r["zor"] and r["kw"]:
            zor.append(f"{NEG} " + ft_satir(q))
        elif r["kw"] == 0 and rng.random() < (1.0 if ASTRO_KIP else 0.05):
            rastgele.append(f"{NEG} " + ft_satir(q))
        if r["zacik"] is not None and rng.random() < 0.2:
            acik[r["zacik"]].append(("__label__evet " if r["zacik"] else "__label__hayir ") + ft_satir(q))
    rastgele = rastgele[: 3 * len(poz)]
    bilgi = {"astro": ft_egit(poz + rastgele + zor * 3, os.path.join(klasor, "ft", "astro.bin")),
             "astro_satir": [len(poz), len(rastgele), len(zor)]}
    k = min(len(acik[0]), len(acik[1]), 400_000)
    bilgi["acik"] = ft_egit(acik[1][:k] + acik[0][:k], os.path.join(klasor, "ft", "acik.bin"))
    bilgi["acik_satir"] = [k, k]
    return bilgi


# ------------------------------------------------------------------ 3. seç
def sec(klasor, tohum, a):
    import fasttext, sentencepiece as spm
    fasttext.FastText.eprint = lambda *x, **k: None
    ma, mo = (fasttext.load_model(os.path.join(klasor, "ft", n + ".bin")) for n in ("astro", "acik"))
    sp = spm.SentencePieceProcessor(model_file=os.path.join(tohum, "draugr_sp.model"))
    sinav = {anahtar(q) for q in json.load(open(os.path.join(tohum, "sinav_sorulari.json")))}

    def p(m, s):
        l, q = m.predict(ft_satir(s), k=2)
        return float(dict(zip(l, q)).get(POZ, 0.0))

    gorulen, kisi, kisi_astro = set(), Counter(), Counter()
    say, havuz = Counter(), defaultdict(list)
    for r in aday_oku(klasor):
        q0 = r["mesajlar"][0]["soru"]
        k = anahtar(q0)
        if k in sinav:
            say["at: sınav sorusu"] += 1
            continue
        if k in gorulen:
            say["at: tekrar"] += 1
            continue
        gorulen.add(k)
        if not (SORU_BAS.search(q0) or "?" in q0) or GOREV.search(q0):
            say["at: soru biçiminde değil"] += 1
            continue
        pa, po = p(ma, q0), p(mo, q0)
        esik = a.esik_astro_wildchat if r["kaynak"] == "wildchat" else a.esik_astro
        astro = pa >= esik and r["kw"] > 0 and not r["zor"]
        if po < a.esik_acik and not (astro and po >= a.esik_acik_astro):
            say["at: açık uçlu değil (fastText)"] += 1
            continue
        if r.get("kim"):
            if kisi[r["kim"]] >= a.kisi_sinir or (astro and kisi_astro[r["kim"]] >= a.kisi_astro_sinir):
                say["at: kullanıcı sınırı"] += 1
                continue
            kisi[r["kim"]] += 1
            kisi_astro[r["kim"]] += astro
        tok = sum(len(sp.encode(t["soru"])) + len(sp.encode(t["cevap"])) + 4 for t in r["mesajlar"])
        if tok > a.en_cok_parca:
            say["at: 2k pencereye sığmıyor"] += 1
            continue
        tur = "astro" if astro else "genel"
        havuz[(r["kaynak"], tur)].append({"id": "ai" + k, "dil": "en", "tur": tur, "durum": "kartsiz_" + tur, "kart": None,
                                          "mesajlar": r["mesajlar"], "kaynak": "ai_" + r["kaynak"], "model": r.get("model"),
                                          "p_astro": round(pa, 3), "p_acik": round(po, 3), "parca": tok})
    # astronominin tamamı alınır; genel veri tek bütçe, yüksek p_acik önce, kaynak başına üst pay
    secilen, butce = [], a.genel_butce_M * 1e6
    ust = defaultdict(lambda: 1.0, everyday=0.03)
    genel, top, ktop = [], 0, Counter()
    for (kay, tur), lst in sorted(havuz.items()):
        (secilen if tur == "astro" else genel).extend(lst)
    genel.sort(key=lambda x: -x["p_acik"])
    for x in genel:
        kay = x["kaynak"][3:]
        if top >= butce or ktop[kay] >= butce * ust[kay]:
            say[f"at: {kay} genel kotası"] += 1
            continue
        top += x["parca"]
        ktop[kay] += x["parca"]
        secilen.append(x)
    rng = random.Random(0)
    rng.shuffle(secilen)
    n = len(secilen)
    parca = {"test": secilen[:1000], "val": secilen[1000:2000], "train": secilen[2000:]}
    os.makedirs(os.path.join(klasor, "ai_sohbet"), exist_ok=True)
    for ad, lst in parca.items():
        with gzip.open(os.path.join(klasor, "ai_sohbet", ad + ".jsonl.gz"), "wt") as g:
            for x in lst:
                g.write(json.dumps(x, ensure_ascii=False) + "\n")
    tablo = defaultdict(lambda: [0, 0])
    for x in secilen:
        t = tablo[(x["kaynak"], x["tur"])]
        t[0] += 1
        t[1] += x["parca"]
    ozet = {"ayar": vars(a), "sayac": dict(say), "satir": n, "parca_M": round(sum(x["parca"] for x in secilen) / 1e6, 2),
            "tur_sayisi_ort": round(sum(len(x["mesajlar"]) for x in secilen) / max(n, 1), 2),
            "kaynak_tur": {f"{k[0]}/{k[1]}": {"satir": v[0], "parca_M": round(v[1] / 1e6, 2)} for k, v in sorted(tablo.items())},
            "lisans": LISANS}
    json.dump(ozet, open(os.path.join(klasor, "ai_sohbet", "ozet.json"), "w"), ensure_ascii=False, indent=1)
    with open(os.path.join(klasor, "ai_sohbet", "inceleme.md"), "w") as f:
        f.write("# Rastgele örnekler (kaynak × konu başına 15)\n\n")
        grup = defaultdict(list)
        for x in secilen:
            grup[(x["kaynak"], x["tur"])].append(x)
        for k, lst in sorted(grup.items()):
            f.write(f"\n## {k[0]} / {k[1]} ({len(lst)} satır)\n\n")
            for x in rng.sample(lst, min(15, len(lst))):
                f.write(f"- p_astro {x['p_astro']} p_acik {x['p_acik']} model {x['model']}\n")
                for t in x["mesajlar"][:2]:
                    f.write(f"  - **S:** {t['soru'][:400]!r}\n  - **C:** {t['cevap'][:700]!r}\n")
    return ozet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tohum", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--oran", type=float, default=1.0, help="deneme için her kaynaktan alınacak dosya oranı")
    ap.add_argument("--isci", type=int, default=4)
    ap.add_argument("--esik_astro", type=float, default=0.6)
    ap.add_argument("--esik_astro_wildchat", type=float, default=0.85)
    ap.add_argument("--esik_acik", type=float, default=0.5)
    ap.add_argument("--esik_acik_astro", type=float, default=0.3)
    ap.add_argument("--kisi_sinir", type=int, default=40)
    ap.add_argument("--kisi_astro_sinir", type=int, default=6)
    ap.add_argument("--en_cok_parca", type=int, default=1900)
    ap.add_argument("--genel_butce_M", type=float, default=3000.0)
    ap.add_argument("--llama", action="store_true", help="Llama lisanslı Magpie setlerini de ekle")
    ap.add_argument("--yalniz_astro", action="store_true", help="yalnız astronomi sohbetleri (genel bütçe 0 olur)")
    ap.add_argument("--kaynaklar", default="", help="virgüllü liste; boşsa hepsi")
    a = ap.parse_args()
    global ASTRO_KIP
    if a.yalniz_astro:
        ASTRO_KIP, a.genel_butce_M = True, 0.0
    isler = []
    kaynak = dict(KAYNAK, **(LLAMA_KAYNAK if a.llama else {}))
    if a.kaynaklar:
        kaynak = {k: v for k, v in kaynak.items() if k in a.kaynaklar.split(",")}
    for kay, urls in kaynak.items():
        k = max(1, round(len(urls) * a.oran))
        isler += [(kay, u, a.cikti, i) for i, u in enumerate(urls[:k])]
    t0 = time.time()
    toplam = Counter()
    with Pool(a.isci) as p:
        for ad, say in p.imap_unordered(cikar_is, isler):
            toplam.update(say)
            print(f"[{time.time() - t0:6.0f} sn] {ad}: aday {say.get('aday', 0)} / {say.get('sohbet', 0)}", flush=True)
    json.dump(dict(toplam), open(os.path.join(a.cikti, "cikar_sayac.json"), "w"), ensure_ascii=False, indent=1)
    print("çıkarma:", dict(toplam.most_common()), flush=True)
    bilgi = egit(a.cikti, a.tohum, random.Random(0))
    print("fastText:", bilgi, flush=True)
    json.dump(bilgi, open(os.path.join(a.cikti, "ft_bilgi.json"), "w"))
    oz = sec(a.cikti, a.tohum, a)
    print(json.dumps({k: oz[k] for k in ("satir", "parca_M", "kaynak_tur", "sayac")}, ensure_ascii=False, indent=1))
    print(f"bitti, {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
