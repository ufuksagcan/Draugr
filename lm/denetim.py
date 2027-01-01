"""Cevabın karta uygunluğu: verify.py'nin yakalamadığı sayısız hatalar.

verify.py yalnızca sayılara bakar. Bu modül cevaptaki şunları da denetler:
  - dil: Türkçe soruya İngilizce cümle (ya da tersi) karışmış mı;
  - parantez: açılan her parantez kapanmış mı (yarım kalmış cümle belirtisi);
  - konu dayanağı: cevap kartta hiç olmayan bir konudan söz ediyor mu
    (örneğin kartta kimyasal ölçüm yokken "[M/H] = 0.00");
  - yanlış "yok": kartta uzaklık varken "uzaklık ölçümü yok" demek gibi.

    sorunlar(cevap, soru, facts) → [] ise cevap temiz.
"""
import re

KIMYA = {"mh", "mh_s", "fem", "alpha", "ca", "si", "ti", "mg", "feh"} | {
    f"{e}_fe" for e in ("ni", "cr", "ti", "si", "mn", "ca", "v", "co", "sc", "mg", "na", "c", "cu", "k", "y", "n",
                        "zn", "al", "ba", "o")}  # son ikisi: Poltergeist tahmini (kartta "pg" altında)

# (ad, cevapta arandığı kalıp, kartta en az biri bulunması gereken anahtarlar)
KONULAR = [
    ("takimyildiz", r"takımyıldızında|constellation [A-Z]", {"con"}),
    ("kimya", r"\[M/H\]|\[[A-Z][a-z]?/Fe\]|metal|Kimyasal yapı|element oranları|Chemical make-up|element ratios", KIMYA | {"yoldas"}),
    ("evrim", r"FLAME|evrim modeli \(|evolution model \(", {"lumf", "mass", "age"}),
    ("kutle", r"Güneş kütlesi|solar mass", {"mass", "m_logg", "son", "kutle_milyar", "sfr", "m", "lm", "lhi", "yoldas"}),
    ("yas", r"milyar yıllık bir yaş|age of about", {"age"}),
    ("yaricap", r"yarıçapı|radius", {"rad", "yaricap_yaysn", "rs_km"}),
    ("poltergeist", r"Poltergeist", {"pg"}),
    ("phobetor", r"Phobetor", {"kaynak"}),
    ("hiz", r"yaklaşıyor|uzaklaşıyor|approaching us|moving away from us|km/s", {"rv", "z"}),
    ("es", r"RUWE|eşi olabilir|unseen companion", {"ruwe"}),
    ("degisken", r"parlaklığında değişim|changes in this star's brightness", {"var"}),
    ("uzaklik", r"ışık yılı|light years?\b|parsek|parsecs?\b", {"dist_ly", "dist_pc", "dist_fot_ly", "ly", "d", "z", "lb", "size_ly"}),
]

# Kartta veri varken söylenmemesi gereken "yok" cümleleri (sohbet_verisi.YOK ile aynı metinler)
YOKLAR = [
    (r"güvenilir bir uzaklık ölçümü yok|no reliable distance", {"dist_ly", "dist_pc"}),
    (r"cisim için bir uzaklık ölçümü yok|no distance for this object", {"ly", "d"}),
    (r"cismin kütlesi yok|no mass for this object", {"m", "mass", "lm"}),
    (r"cismin yaşı yok|no age for this object", {"age"}),
    (r"ölçülmüş bir yüzey sıcaklığı yok|no measured surface temperature", {"teff"}),
    (r"yarıçapı için bir ölçüm yok|has no radius", {"rad"}),
    (r"kütle değeri yok|gives no mass", {"mass"}),
    (r"yıldızın yaşı yok|gives no age", {"age"}),
    (r"kimyasal yapıya dair bir ölçüm yok|no measurement of its chemical", KIMYA),
    (r"dikine hız ölçümü yok|no radial velocity", {"rv"}),
    (r"değişen yıldız işareti yok|does not flag it as a variable", {"var"}),
    (r"takımyıldızı yazmıyor|does not give this star's constellation", {"con"}),
    (r"eşe işaret eden bir bulgu yok|points to an unseen companion", set()),
    (r"kartta Poltergeist tahmini yok|no Poltergeist estimate", {"pg"}),
    (r"kart bunu söylemiyor|the card doesn't say", set()),
    (r"uzaklık tahmini yok|no distance estimate", {"z"}),
    (r"kütle tahmini yok|no mass estimate", {"kutle_milyar"}),
]

# Karttan değil genel bilgiden söz eden açıklama cümleleri (konu dayanağı aranmaz)
GENEL = re.compile(r"light years of depth|nearest star to the Sun|Güneş'e en yakın yıldız|evolution model or the surface gravity|evrim modeli ya da yüzey çekimiyle")

EN = {"the", "is", "its", "it", "you", "are", "about", "as", "in", "of", "and", "this", "than", "times",
      "star", "light", "years", "sun's", "looking", "gives", "card", "has", "no", "does", "not", "away", "rich",
      "how", "what", "what's", "which", "why", "who", "do", "can", "much", "many", "far", "hot", "big", "old",
      "temperature", "distance", "size", "brightness", "colour", "color", "metallicity", "tell", "me", "hello", "hi",
      "hey", "good", "evening", "morning", "describe", "summarise", "give", "write", "recommend", "joke", "weather"}
TR = {"bu", "bir", "ve", "yok", "kartta", "yıldız", "yıldızın", "yaklaşık", "uzakta", "katı", "göre",
      "ne", "kaç", "mı", "mi", "mu", "mü", "kadar", "nasıl", "hangi", "var", "yıldızı", "neyden", "çift",
      "uzak", "uzaklığı", "sıcak", "sıcaklığı", "adı", "rengi", "boyutu", "anlat", "merhaba", "selam", "neden",
      "parlak", "parsek", "kelvin", "renk", "biçimi", "bunlar", "kesin"}
TR_HARF = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
TR_OZEL = re.compile(r"[ğışĞİŞ]")  # ö, ü, ç yabancı yıldız adlarında da geçer (Boötes)


def anahtarlar(facts, out=None):
    out = set() if out is None else out
    if isinstance(facts, dict):
        for k, v in facts.items():
            if v is not None and v != "":
                out.add(k)
            anahtarlar(v, out)
    return out


def _metinler(facts):
    """Karttaki yazı değerleri (yıldız adı gibi): dil denetiminde sayılmaz."""
    if isinstance(facts, dict):
        for v in facts.values():
            yield from _metinler(v)
    elif isinstance(facts, str):
        yield facts


def dil(metin, esitte="tr"):
    """Metnin dili. İpucu yoksa (ör. "Hello") esitte; site kendi dilini, eğitim verisi sohbetin dilini verir."""
    kel = re.findall(r"[^\W\d_]+(?:'[a-z]+)?", metin.lower())
    tr = sum(k in TR for k in kel) + 2 * len(TR_HARF.findall(metin))
    en = sum(k in EN for k in kel)
    return esitte if tr == en else "tr" if tr > en else "en"


# ---- Element özeti: "kalsiyum (Güneş'tekinden fazla, [Ca/Fe] = 0,21 ± 0,03)" -----------------------------
# Sayı kartta olsa bile yön ve ad yanlış olabilir (sohbet_v3 ölçümü: [Ca/Fe] = 0,01'e "fazla", 0,09'a "az").
# Özet yalnızca |değer| ≥ ESIK olan elementleri "belirgin fark" diye anar (sohbet2.element_ozeti).
ELEMENT = {"Ni": ("nikel", "nickel"), "Cr": ("krom", "chromium"), "Ti": ("titanyum", "titanium"), "Si": ("silisyum", "silicon"),
           "Mn": ("mangan", "manganese"), "Ca": ("kalsiyum", "calcium"), "V": ("vanadyum", "vanadium"), "Co": ("kobalt", "cobalt"),
           "Sc": ("skandiyum", "scandium"), "Mg": ("magnezyum", "magnesium"), "Na": ("sodyum", "sodium"), "C": ("karbon", "carbon"),
           "Cu": ("bakır", "copper"), "K": ("potasyum", "potassium"), "Y": ("itriyum", "yttrium"), "N": ("azot", "nitrogen"),
           "Zn": ("çinko", "zinc"), "Al": ("alüminyum", "aluminium"), "Ba": ("baryum", "barium"), "O": ("oksijen", "oxygen")}
ELEMENT_ESIK = 0.15
ELEMENT_YON = re.compile(r"([^\W\d_]+) \((Güneş'tekinden fazla|Güneş'tekinden az|more than in the Sun|less than in the Sun), "
                         r"\[([A-Z][a-z]?)/Fe\] = (-?\d+[.,]\d+)")


def element_sorunlari(cevap):
    s = []
    for ad, yon, e, v in ELEMENT_YON.findall(cevap):
        v = float(v.replace(",", "."))
        fazla = yon in ("Güneş'tekinden fazla", "more than in the Sun")
        if e in ELEMENT and ad.lower() not in ELEMENT[e]:
            s.append("element adı yanlış")
        if (fazla and v <= 0) or (not fazla and v >= 0):
            s.append("element yönü yanlış")
        if abs(v) < ELEMENT_ESIK:
            s.append("belirgin olmayan farkı belirgin dedi")
    return s



# Model element özetini (hangisi belirgin farklı) güvenilir yazamıyor: 20 sayıyı karşılaştırmak bir hesap işi.
# Cevaptaki özet cümlesi karttaki Poltergeist değerlerinden kuralla yeniden yazılır (sohbet2.element_ozeti ile aynı
# kural). Sayıların kendisi yine karttan; yalnızca "hangisi belirgin" seçimi koddan gelir.
OZET_TR = re.compile(r"(?:çoğu Güneş'teki oranda; en belirgin fark [^\W\d_]+ \([^)]*\)(?: ve [^\W\d_]+ \([^)]*\))*"
                     r"|hepsinin oranı Güneş'tekine çok yakın)")
OZET_EN = re.compile(r"(?:most are in the Sun's proportions; the clearest difference is [^\W\d_]+ \([^)]*\)"
                     r"(?: and [^\W\d_]+ \([^)]*\))*|all of them are in proportions very close to the Sun's)")


def _sayi2(x, d):
    s = f"{x:,.2f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".") if d == 0 else s


def element_ozet_metni(pg, d):
    """Kartın Poltergeist element oranlarından özet (d: 0 tr, 1 en); 5'ten az element varsa None."""
    els = [k[:-3] for k in pg if k.endswith("_fe") and not k.endswith("_e") and k != "feh"]
    if len(els) < 5:
        return None
    oran = []
    for x in els:
        sem = x[0].upper() + x[1:]
        if sem not in ELEMENT:
            continue
        v = pg[x + "_fe"]
        ham = f"[{sem}/Fe] = {_sayi2(v, d)}" + (f" ± {_sayi2(pg[x + '_fe_e'], d)}" if x + "_fe_e" in pg else "")
        oran.append((sem, v, ham))
    farkli = sorted((o for o in oran if abs(o[1]) >= ELEMENT_ESIK), key=lambda o: -abs(o[1]))[:2]
    if not farkli:
        return "hepsinin oranı Güneş'tekine çok yakın" if d == 0 else "all of them are in proportions very close to the Sun's"
    parca = []
    for e, v, ham in farkli:
        yon = ("Güneş'tekinden fazla" if v > 0 else "Güneş'tekinden az") if d == 0 else \
              ("more than in the Sun" if v > 0 else "less than in the Sun")
        parca.append(f"{ELEMENT[e][d]} ({yon}, {ham})")
    if d == 0:
        return f"çoğu Güneş'teki oranda; en belirgin fark {' ve '.join(parca)}"
    return f"most are in the Sun's proportions; the clearest difference is {' and '.join(parca)}"


def ozet_duzelt(cevap, facts):
    """Cevaptaki Poltergeist element özetini karttan hesaplananla değiştirir (yoksa cevap aynen döner)."""
    pg = facts.get("pg") if isinstance(facts, dict) else None
    if not pg:
        return cevap
    for d, r in ((0, OZET_TR), (1, OZET_EN)):
        dogru = element_ozet_metni(pg, d)
        if dogru:
            cevap = r.sub(lambda m: dogru, cevap)
    return cevap


def sorunlar(cevap, soru, facts, esitte="tr"):
    var = anahtarlar(facts)
    if not re.fullmatch(r"[A-Z][A-Za-z]{2}", str(facts.get("con", ""))):
        var.discard("con")  # bazı kartlarda takımyıldız alanı bozuk ("372"); şablon da onu yok sayar
    s = []
    temiz = cevap
    for m in _metinler(facts):
        if len(m) > 1:
            temiz = temiz.replace(m, " ")
    hedef = dil(soru, esitte)
    kel = re.findall(r"[^\W\d_]+(?:'[a-z]+)?", temiz.lower())
    if hedef == "tr" and sum(k in EN for k in kel) >= 3:
        s.append("dil: Türkçe cevapta İngilizce")
    if hedef == "en" and (TR_OZEL.search(temiz) or sum(k in TR for k in kel) >= 2):
        s.append("dil: İngilizce cevapta Türkçe")
    for a, b in ("()", "[]"):
        if cevap.count(a) != cevap.count(b):
            s.append("parantez kapanmamış")
            break
    for cumle in re.split(r"(?<=[.!?])\s+|\n", cevap):
        if any(re.search(p, cumle) for p, _ in YOKLAR) or GENEL.search(cumle):
            continue
        for ad, p, gerek in KONULAR:
            if re.search(p, cumle) and not (gerek & var):
                s.append(f"kartta olmayan konu: {ad}")
    for p, gerek in YOKLAR:
        if re.search(p, cevap) and (gerek & var):
            s.append("kartta olan bir şeye 'yok' dedi")
    return s + element_sorunlari(cevap)


# ---- Konu dışı sorular -------------------------------------------------------------------
# Model yalnızca kart sohbeti gördü; "Merhaba" ya da "Türkiye'nin başkenti" gibi sorulara kartla
# ilgisiz bir cümle döndürüyor. Bu yüzden soru yıldızla ilgili değilse model hiç çalıştırılmaz.
SELAM = re.compile(r"^\W*(merhaba|selam|selamlar|günaydın|iyi (akşamlar|günler|geceler)|nasılsın|naber|kimsin|sen kimsin|"
                   r"hello|hi|hey|good (morning|evening)|how are you|who are you)\b", re.I)
YILDIZ = re.compile(
    r"yıldız|kart|uzak|\bışı|sıcak|derece|kelvin|parla|kadir|büyük|boyut|yarıçap|kütle|ağır|yaş|metal|kimya|neyden|oluş|"
    r"yaklaş|hız|\beşi\b|çift|değiş|takımyıldız|tayf|\btürü?\b|görebil|görün|görül|gökyüzü|çıplak göz|"
    r"^\W*anlat\b|, anlat|(yıldızı|cismi|bunu|kartı) anlat|özetle|bahset|\badı\b|adını|isim|güneş|nasıl bir|"
    r"ne biliniyor|^\W*(bu|bu cisim) ne\b|^\W*ne bu\b|içinde ne|parsek|rengi|"
    r"gezegen|patla|renk|kırmızı|mavi|teleskop|gitmek|ulaş|kara delik|galaksi|kuasar|bulutsu|küme|sarmal|cisim|"
    r"nesne|poltergeist|phobetor|çekim|log g|ölçüm|tahmin|kesin|biçim|şekl|sonunda ne|"
    r"\bstar|\bcard|\bfar\b|distance|light|\bhot|temperature|bright|magnitude|\bbig|size|radius|mass|\bold\b|"
    r"\bage\b|luminos|metal|made of|chemical|moving|velocity|companion|binary|variable|constellation|spectral|\btype|"
    r"\bsee\b|naked eye|visible|\bsky|describe|summar|called|named|\bname\b|tell me about|tell me more|tell me what|"
    r"\bsun\b|what kind|what is known|^\W*what is this|what's in it|parsec|planet|explode|colou?r|telescope|"
    r"\blife\b|black hole|galax|quasar|nebula|cluster|spiral|object|spectrum|gravity|estimate|measured|values|"
    r"numbers|shape|look like|\bform|get there|redshift|kırmızıya kay|travel|what will happen|become|"
    r"pulsar|magnetar|nötron|dönüyor|dönme|spin|olay ufku|horizon|yoldaş|keşf|discover|süpernova|supernova|kalıntı|"
    r"remnant|radyo|radio|üye|member|neutron|manyetik|magnetic|enerji|energy|dolunay|full moon|samanyolu|milky way|"
    r"aydınlat|light up|glow|parlat|ortasında|middle|"
    r"bakıyorum|looking at|\bbu ne\b|\bne bu\b|kim bu|\bçap[ıi]?\b|wide|canlı|yaşam|\blive\b|coming|toward|flicker|"
    r"zamandır|been around|alone|partner|bulurum|find it|\bz\b|girsek|girersek|gitsek|yanına|uçsak|\bfl[yew]+\b|"
    r"close to|which one is this|what is this|what is it\b|image|görüntü|resim|speed|kara deli|distant|\bturn|inside|"
    r"\bboyu|güven|trust|gidebil|\bad\b|\bend\b|\bbu\b.*\bne\b|doğru mu geliyor|uzay aracı|varırız|gökte|yer kaplı|keşif|yörünge|içinden|yanıp sön|ilişkili|related|"
    r"periyod|orbit|element|\boran|bolluğ|abundanc|ratios?\b|nikel|nickel", re.I)


# Sohbetin ortasında gelen kısa ara sorular ("Neden?", "Bu çok mu?", "Teşekkürler"): önceki cevaba bağlıdır, kendi
# başına yıldız sözcüğü taşımaz. Yalnızca önceden konuşulmuş bir kart varken (gecmis=True) yıldız sorusu sayılır.
TAKIP = re.compile(
    r"neden|niye|niçin|nasıl|nere|nedir|ne demek|anlamı|açıkla|anlat|ayrıntı|biraz daha|başka|peki|yani|gerçekten|"
    r"emin|güven|kesin|doğru mu|çok mu|az mı|fazla mı|normal mi|karşılaştır|neyle|kıyasla|gibi|kadar mı|"
    r"teşekkür|tşk|sağ ?ol|eyvallah|anladım|tamam|süper|harika|ilginç|vay|"
    r"kim|ne zaman|hangi|kaç|nerede|orada|oraya|içine|içinde|yanına|gitsek|girsek|uçsak|canlı|yaşam|hayat|sonu|"
    r"ölü|bulan|keşf|ad[ıi]|isim|"
    r"\bwhy\b|\bhow\b|\bwhat\b|\bwhere\b|\bwho\b|\bwhen\b|which|explain|mean|really|sure|trust|reliable|accurate|"
    r"compare|\bmuch\b|\bmany\b|\ba lot\b|is that|thank|thanks|cheers|\bok\b|okay|great|interesting|wow|got it|"
    r"inside|\bfly\b|\bgo\b|\bwent\b|\blife\b|alive|fate|\bend\b|discover|found|\bname\b|\bz\b|tell|more|else", re.I)
# Ara soru sözcükleri taşısa da kartla ilgisi olmayan istekler ("Hava nasıl?", "Bir fıkra anlat")
KESIN_DISI = re.compile(
    r"başkent|capital|şiir|poem|\bhava\b|weather|\bmaç|football|futbol|fıkra|joke|python|\bkod|\bcode\b|program|"
    r"telefon|phone|tarif|recipe|\d+\s*[-+*/x]\s*\d+|film|movie|şarkı|song|siyaset|politic|haber|\bnews\b|çevir|"
    r"translate|ödev|homework|yemek|\bfood\b", re.I)


_KATLA = str.maketrans("çğıöşüÇĞİÖŞÜâîû", "cgiosuCGIOSUaiu")


def katla(metin):
    """Türkçe harfleri ASCII'ye indirir: "yaricapi" yazan da "yarıçapı" yazan gibi anlaşılsın."""
    return metin.translate(_KATLA)


YILDIZ_K = re.compile(katla(YILDIZ.pattern), re.I)
TAKIP_K = re.compile(katla(TAKIP.pattern), re.I)
KESIN_DISI_K = re.compile(katla(KESIN_DISI.pattern), re.I)
SELAM_K = re.compile(katla(SELAM.pattern), re.I)


def konu_disi(soru, gecmis=False, esitte="tr"):
    """None: yıldız sorusu. Yoksa kullanıcıya gösterilecek hazır cevap. gecmis: bu kartla daha önce konuşuldu mu."""
    tr = dil(soru, esitte) == "tr"
    k = katla(soru)
    if YILDIZ.search(soru) or YILDIZ_K.search(k) or (
            gecmis and TAKIP_K.search(k) and not KESIN_DISI_K.search(k)):
        return None
    if SELAM.search(soru) or SELAM_K.search(k):
        return ("Merhaba! Ben Draugr. Karttaki yıldızı ya da gök cismini anlatabilirim: uzaklığını, büyüklüğünü ya da "
                "ne olduğunu sorabilirsin." if tr else
                "Hello! I'm Draugr. I can tell you about the star or object on this card: ask how far away or how big "
                "it is, or what it is.")
    return ("Ben yalnızca bu karttaki yıldız ya da gök cismi hakkında konuşabiliyorum. Örneğin \"Ne kadar uzak?\" ya da "
            "\"Bu ne?\" diye sorabilirsin." if tr else
            "I can only talk about the star or object on this card. You could ask, for example, \"How far away is it?\" "
            "or \"What is this?\"")


# ---- Konu uyumu: soru tek bir konuyu soruyorsa cevap o konuda olmalı -----------------------------------
# %99,7 ölçümü yalnızca uydurmayı yakalıyordu; "uzaklığı ne kadar" sorusuna yarıçap cevabı ya da "uzaklığını söyle"
# isteğine kartın tamamı denetimden geçiyordu (UFUK'un sitedeki Azha konuşması). Soru konusu kuralla bulunur
# (yalnızca tek konu açıkça seçilebiliyorsa), cevapta o konunun izi aranır ve başka konulara taşma sayılır.
SORU_KONU = [
    ("anlat", r"\banlat|bahset|özetle|her şey|\btell me about\b|\bdescribe\b|\bsummar"),
    ("uzaklik", r"uzak|mesafe|ışık yılı|kaç parsek|\bfar\b|distance|light ?years?\b"),
    ("parlaklik", r"parlak|kadir|magnitude|\bbright"),
    ("sicaklik", r"sıcak|derece|kelvin|\bhot\b|temperature"),
    ("tur", r"tayf|spektral|\btip\b|\btipi?\b|\brengi\b|\brenk|spectral|\btype\b|colou?r"),
    ("takimyildiz", r"takımyıldız|gökyüzünde nerede|gökte nerede|constellation|where is it in the sky"),
    ("isinim", r"ışınım|ışık saçı|luminos|güneş'ten parlak|than the sun|shine more"),
    # aşağıdakiler yalnızca karışıklığı ayırmak için: eşleşen soru çok konulu sayılır ve denetlenmez
    ("hiz", r"yaklaş|uzaklaş|towards us|away\b|hız|speed|velocity|moving"),
    ("poltergeist", r"poltergeist|tayfından|spectrum tell"),
    ("radyo", r"radyo|radio"),
    ("ikili", r"\bbir de\b|\band its\b|\band the\b"),
]
CEVAP_KONU = {
    "uzaklik": r"ışık yılı|parsek|light years?|parsecs?|uzaklı|distance|kırmızıya kayma|redshift",
    "parlaklik": r"kadir|\bmag\b|[Mm]agnitude|parlaklı|brightness",
    "sicaklik": r"\d K\b|kelvin|sıcaklı|temperature",
    "tur": r"[Tt]ayf türü|spectral type|tipi? (?:bir )?yıldız|-type star",
    "takimyildiz": r"takımyıldız|constellation|Look towards|^In [A-Z]|[A-Z][a-z]+ \([A-Z][a-z]{2}\)",
    "isinim": r"[Iı]şınım|ışık yayıyor|katı kadar ışık|times the Sun's|as much light|luminosity|Sun's visible light|görsel ışığının",
    "yaricap": r"yarıçap|radius",
    "kutle": r"kütle|\bmass",
    "yas": r"yaş|\bage\b|years old",
}
_SORU_KONU = [(k, re.compile(katla(p), re.I)) for k, p in SORU_KONU]
_CEVAP_KONU = {k: re.compile(p) for k, p in CEVAP_KONU.items()}


def soru_konusu(soru):
    """Sorunun tek konusu (kuralla), açık değilse None. 'anlat' önceliklidir."""
    s = katla(soru.replace("İ", "i").replace("I", "ı").lower())
    bulunan = [k for k, r in _SORU_KONU if r.search(s)]
    if "anlat" in bulunan:
        return "anlat"
    return bulunan[0] if len(bulunan) == 1 else None


def cevap_konulari(cevap):
    return {k for k, r in _CEVAP_KONU.items() if r.search(cevap)}


def konu_sorunlari(cevap, soru):
    """Soru tek bir konuyu soruyorsa: cevapta o konu olmalı, en çok iki başka konuya taşabilir."""
    k = soru_konusu(soru)
    if k not in CEVAP_KONU:     # anlat, çok konulu ya da ayırt edici olmayan soru
        return []
    var = cevap_konulari(cevap)
    s = []
    if k not in var:
        s.append(f"soru {k}, cevap başka konuda")
    if len(var - {k}) >= 3:
        s.append(f"soru {k}, cevap kartın tamamını anlatıyor")
    return s


# ---- Soruyu eğitimdeki biçime çevirme ---------------------------------------------------------------
# Model eğitim kalıplarındaki sorularda çok iyi (%99,7), ama "uzaklığını söyle", "uzaklık?", "kaç ışık yılı
# ötede" gibi görmediği biçimlerde konuyu karıştırıyor. Soru konusu kuralla açıkça bulunabiliyorsa modele
# o konunun eğitimdeki soru biçimi verilir; kullanıcı kendi sorusunu görür. Bulunamazsa soru olduğu gibi gider.
KANONIK = {
    "uzaklik": ("Ne kadar uzak?", "How far away is it?"),
    "parlaklik": ("Ne kadar parlak?", "How bright is it?"),
    "sicaklik": ("Yüzey sıcaklığı kaç derece?", "What is its surface temperature?"),
    "tur": ("Tayf türü ne?", "What is its spectral type?"),
    "takimyildiz": ("Hangi takımyıldızda?", "Which constellation is it in?"),
    "isinim": ("Işınım gücü ne kadar?", "What is its luminosity?"),
    "anlat": ("Bu yıldızı anlat.", "Tell me about this star."),
}


def kanonik_soru(soru, esitte="tr", yildiz=True):
    """Modele gidecek soru: konusu açık ve yıldız kartıysa eğitimdeki biçim, yoksa sorunun kendisi."""
    k = soru_konusu(soru)
    if not yildiz or k not in KANONIK:
        return soru
    return KANONIK[k][0 if dil(soru, esitte) == "tr" else 1]
