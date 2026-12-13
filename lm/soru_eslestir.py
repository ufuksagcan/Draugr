"""Kullanıcının sorusunu modelin eğitimde gördüğü bir soru kalıbına çevirir ve cevabın soruyla ilgili olup
olmadığını denetler.

Draugr küçük bir model (42M): soruyu anlamaz, eğitimde gördüğü kalıplara benzetir. "Işık hızında ne kadar
sürede varırım?" gibi eğitimde hiç geçmeyen bir cümle, ilgisiz bir cevaba ya da "kart söylemiyor"a gidiyordu.
Burada kurallarla sorunun niyeti bulunur:
  - niyet tek ve açıksa model, eğitimde gördüğü kalıp soruyla çağrılır (kullanıcıya özgün soru görünür);
  - cevap o konunun cümlesini içermiyorsa (uzaklık sorusuna sıcaklık satırı gibi) cevap geçersiz sayılır ve
    yeniden üretilir.
Kalıp sorular hem eğitim verisi v2'de (sohbet_verisi.py) hem v3'te (sohbet2.py) bulunanlardan seçildi.

    niyet("ışık hızında ne kadar sürede varırım")  → "isik_yolu"
    kalip("isik_yolu", "tr")                       → "Gördüğüm ışık ne kadar eski?"
    konuya_uygun("isik_yolu", cevap)               → True / False
"""
import re

I = re.I

# (niyet, soru kalıbı); sıra önemli: özel olan önce
NIYETLER = [
    ("isik_yolu", re.compile(r"(ışık hız|ışık hızı|ışıkla|ışık süratiyle|speed of light|light ?speed|at light|"
                             r"ışığı(nın)? .*(kaç yıl|ne zaman|ne kadar eski|ne kadar sür)|light .*(how old|how long|when)|"
                             r"(how long|how many years).*\blight\b|light (take|travel)|light to (get|reach))", I)),
    ("yolculuk", re.compile(r"(gitmek|gidersek|gitsek|gidebilir|varır|varmak|varabilir|ulaşır|ulaşmak|ulaşabilir|"
                            r"yolculuk|roket|uzay aracı|uzay gemisi|travel|get there|go there|spacecraft|spaceship|rocket|reach it)", I)),
    ("gezegen", re.compile(r"(gezegen|planet|ötegezegen|exoplanet)", I)),
    ("poltergeist", re.compile(r"(poltergeist|tayfından ne|spectrum tell)", I)),
    ("degisken", re.compile(r"(değiş|yanıp sön|variable|brightness change|change in brightness)", I)),
    ("hiz", re.compile(r"(yaklaş|uzaklaş|dikine hız|radial|towards us|toward us|away from us|moving)", I)),
    ("uzaklik", re.compile(r"(uzak|uzaklı|mesafe|ne kadar ötede|kaç ışık yılı|ışık yılı|parsek|distance|how far|far away|light ?years? away|parsec)", I)),
    ("sicaklik", re.compile(r"(sıcak|sıcaklı|kaç derece|derecesi|kelvin|temperature|how hot|how warm)", I)),
    ("kutle", re.compile(r"(kütle|ağırlı|ne kadar ağır|ağır mı|\bağır\b|kaç kilo|\bmass|massive|heavy|weigh)", I)),
    ("yas", re.compile(r"(kaç yaşında|yaşlı mı|genç mi|older|younger|yaşı ne|ne kadar yaşlı|kaç yıllık|ne zaman oluş|ne zaman doğ|how old is (it|the star|this)|\bage\b)", I)),
    ("yaricap", re.compile(r"(büyüklü|ne kadar büyük|büyük mü|kaç kat büyük|yarıçap|\bçapı|boyut|how big|radius|\bsize|bigger)", I)),
    ("takimyildiz", re.compile(r"(takımyıldız|constellation|gökte nerede|gökyüzünde nerede|nerede bulurum|\bkonumu|where in the sky|where is it)", I)),
    ("kimya", re.compile(r"(metal|kimya|neyden oluş|nelerden oluş|made of|chemical|composition)", I)),
    ("gorunur", re.compile(r"(çıplak göz|gözle gör|görebilir miyim|görülebilir|görünür mü|dürbün|teleskop|"
                           r"naked eye|can i see|visible|binocular|telescope)", I)),
    ("evre", re.compile(r"(\bdev mi|cüce mi|\bdev yıldız|süperdev|anakol|ana kol|ışınım sınıfı|yaşam evre|ömrünün|"
                        r"giant|dwarf|main sequence|luminosity class|life ?cycle|stage of)", I)),
    ("parlaklik", re.compile(r"(kaç kadir|parlaklığı|ne kadar parlak|magnitude|how bright)", I)),
    ("tur", re.compile(r"(tayf|ne tür|hangi tür|türü ne|\brengi|ne renk|neden .*renk|colou?r|spectral|what type|what kind of star)", I)),
]

KALIP = {
    "gezegen": ("Gezegeni var mı?", "Does it have planets?"),
    "poltergeist": ("Poltergeist ne diyor?", "What does Poltergeist say?"),
    "degisken": ("Parlaklığı değişiyor mu?", "Does its brightness change?"),
    "hiz": ("Bize yaklaşıyor mu, uzaklaşıyor mu?", "Is it moving towards us or away?"),
    "isik_yolu": ("Gördüğüm ışık ne kadar eski?", "How old is the light I am seeing?"),
    "yolculuk": ("Ona gitmek ne kadar sürer?", "How long would it take to get there?"),
    "uzaklik": ("Kaç ışık yılı uzakta?", "How many light years away is it?"),
    "sicaklik": ("Ne kadar sıcak?", "How hot is it?"),
    "kutle": ("Kütlesi ne kadar?", "What is its mass?"),
    "yas": ("Kaç yaşında?", "How old is it?"),
    "yaricap": ("Ne kadar büyük?", "How big is it?"),
    "takimyildiz": ("Hangi takımyıldızda?", "Which constellation is it in?"),
    "kimya": ("Metal bolluğu ne kadar?", "How metal-rich is it?"),
    "parlaklik": ("Ne kadar parlak?", "How bright is it?"),
    "gorunur": ("Ne kadar parlak?", "How bright is it?"),
    "evre": ("Hangi tür yıldız?", "What colour is it?"),
    "tur": ("Hangi tür yıldız?", "What colour is it?"),
}

# Cevap bu konudan söz ediyor mu? (anlatım cümlelerindeki kalıplar ve "kartta yok" cevapları)
CEVAP = {
    "isik_yolu": r"yola çıktı|yıl önce|kaç yılda|yılda var|yılda ulaş|years? ago|left the star|set out|takes about|"
                 r"to reach us|ışık bile|even light|uzaklık ölçümü yok|no reliable distance|uzaklık tahmini yok|no distance",
    "yolculuk": r"Voyager|yıl sürer|yılda var|years? to get|would take|ışık bile|even light|varılamaz|could ever get|"
                r"uzaklık ölçümü yok|no reliable distance|kart bunu söylemiyor|card doesn't say",
    "uzaklik": r"ışık yılı|parsek|light years?|parsecs?|uzaklı|distance|kırmızıya kay|redshift",
    "poltergeist": r"Poltergeist",
    "gezegen": r"gezegen|planet|kart bunu söylemiyor|card doesn't say",
    "degisken": r"değiş|variab|brightness",
    "hiz": r"yaklaşıyor|uzaklaşıyor|dikine hız|km|approaching|moving away|radial",
    "sicaklik": r"\d\s*K\b|sıcaklı|temperature|sıcaklık",
    "kutle": r"kütle|mass",
    "yas": r"yaş|\bage\b|milyar yıl|billion years|years old|kart bunu söylemiyor|card doesn't say",
    "yaricap": r"yarıçap|radius|büyük|bigger|yay saniye|yay dakika|arcsec|arcmin|genişli|across",
    "takimyildiz": r"takımyıldız|constellation",
    "kimya": r"M/H|Fe/H|metal|element|kimya|chemical",
    "gorunur": r"parlaklı|brightness|çıplak göz|dürbün|teleskop|naked eye|binocular|telescope|kadir|magnitude",
    "evre": r"anakol|dev|cüce|giant|dwarf|main sequence|ışınım sınıfı|luminosity class",
    "parlaklik": r"kadir|\bmag\b|parlaklı|brightness|bright",
    "tur": r"tayf|spectral|tipi|type|renk|colou?r|kırmızı|mavi|sarı|turuncu|beyaz|red|blue|yellow|orange|white",
}
CEVAP = {k: re.compile(v, I) for k, v in CEVAP.items()}


# Derin gök kartlarının kendi soruları: bunlar yıldız kalıbına çevrilmez (gökteki boyut, gerçek boyut, olay ufku…)
ATLA = re.compile(r"(gökyüzünde ne kadar|gökte ne kadar|dolunay|full moon|look in the sky|gerçekte|genişliğinde|"
                  r"samanyolu|milky way|really|olay ufku|event horizon|radyo|radio|aydınlat|lights up|yanına|içine|"
                  r"içinden|ne tür bir şey|bir \{o\}|what type is it|türü ne\?$|element)", I)
ANLAT = re.compile(r"(anlat|bahset|özetle|ne biliniyor|tell me|describe|summari[sz]e|what is known)", I)


def anlat_mi(soru):
    return bool(ANLAT.search(soru))


def dokum_mu(cevap, soru):
    """Soru tek bir şey sorarken cevap kartın anlatımını mı döküyor? (birden çok anlatım satırı ya da kimlik
    cümlesiyle başlayan cevap)"""
    if anlat_mi(soru):
        return False
    if cevap.count("\n") >= 2:
        return True
    return bool(re.match(r"(Şu an baktığın|You are looking at)", cevap)) and niyet(soru) is not None


def niyet(soru):
    """Sorunun tek ve açık niyeti (yoksa ya da birden çoksa None)."""
    if ATLA.search(soru):
        return None
    bulunan = []
    for ad, p in NIYETLER:
        if p.search(soru):
            bulunan.append(ad)
    if not bulunan:
        return None
    # bu niyetler başka kalıpları da tutar ("uzaklaşıyor" uzaklığı, "ışık hızında" yolculuğu): özel olan kazanır
    if bulunan[0] in ("gezegen", "poltergeist", "degisken", "hiz", "isik_yolu", "yolculuk"):
        return bulunan[0]
    return bulunan[0] if len(bulunan) == 1 else None


def kalip(ad, dil):
    return KALIP[ad][0 if dil == "tr" else 1]


def konuya_uygun(ad, cevap):
    return ad is None or bool(CEVAP[ad].search(cevap))


def ilgili_cumleler(ad, anlatim, kart=None):
    """Kartın doğrulanmış şablon anlatımından bu konunun cümleleri. Kart verilirse, sorulmayan bilgiyi en az
    taşıyan cümleler seçilir (kartın doğru yerini okumak, kartı dökmek değil)."""
    if not ad or not anlatim:
        return ""
    cumleler = [c.strip() for c in re.split(r"(?<=[.)])\s+(?=[A-ZÇĞİÖŞÜ\[])|\n", anlatim)
                if c.strip() and CEVAP[ad].search(c)]
    if kart is not None and cumleler:
        fazla = [fazladan(ad, c, kart) for c in cumleler]
        cumleler = [c for c, f in zip(cumleler, fazla) if f == min(fazla)]
    return " ".join(cumleler)


# --- Fazladan bilgi cezası -------------------------------------------------------------------------
# Kart alanı → konu. Cevaptaki bir sayı yalnızca sorulmayan konuların alanlarıyla eşleşiyorsa
# "fazladan kart bilgisi" sayılır. Model kartı dökerek değil, doğru yeri okuyarak puan almalı.
ALAN_KONU = {
    "dist_ly": "uzaklik", "dist_pc": "uzaklik", "plx": "uzaklik", "eplx": "uzaklik", "dist_err_pct": "uzaklik",
    "z": "uzaklik", "isik_yolu_gyr": "uzaklik", "X": "uzaklik", "Y": "uzaklik", "Z": "uzaklik",
    "teff": "sicaklik", "teff_s": "sicaklik", "teff_e": "sicaklik",
    "mass": "kutle", "kutle_milyar": "kutle",
    "age": "yas",
    "rad": "yaricap", "yaricap_yaysn": "yaricap", "boyut_yaydk": "yaricap", "eksen_orani": "yaricap",
    "mh": "kimya", "mh_s": "kimya", "fem": "kimya", "alpha": "kimya", "ca": "kimya", "si": "kimya",
    "ti": "kimya", "mg": "kimya", "feh": "kimya", "feh_e": "kimya",
    "g": "parlaklik", "mag": "parlaklik", "v": "parlaklik", "absmag": "parlaklik", "lum_v_sun": "parlaklik",
    "lumf": "parlaklik",
    "bprp": "tur", "bv": "tur", "logg": "tur", "logg_s": "tur", "logg_e": "tur",
    "rv": "hiz", "sfr": "tur", "sersic": "tur",
}
# Bir konunun cevabında doğal olarak geçebilen komşu konular (ör. ışık yolculuğu uzaklığı kullanır)
KOMSU = {
    "isik_yolu": {"uzaklik"}, "yolculuk": {"uzaklik"}, "uzaklik": set(), "poltergeist": {"kimya", "sicaklik", "tur"},
    "tur": {"sicaklik", "evre"}, "sicaklik": {"tur"}, "evre": {"tur", "sicaklik"},
    "gorunur": {"parlaklik"}, "kimya": set(), "degisken": {"parlaklik"},
}


def _alan_konulari(kart):
    """{değer: {konu}}: kartın sayısal alanları, konularıyla."""
    import json as _j
    if isinstance(kart, str):
        kart = _j.loads(kart)
    out = []

    def gez(x, ad=""):
        if isinstance(x, dict):
            for k, v in x.items():
                gez(v, k)
        elif isinstance(x, (list, tuple)):
            for v in x:
                gez(v, ad)
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            konu = ALAN_KONU.get(ad) or ("kimya" if ad.endswith(("_fe", "_fe_e")) else None)
            if konu:
                out.append((float(x), konu))
                if ad.endswith("_pct"):
                    out.append((float(x) / 100, konu))
    gez(kart)
    return out


def fazladan(ad, cevap, kart):
    """Cevapta sorulmayan kaç ayrı konunun kart değeri var? (anlatım istenmişse ya da niyet yoksa 0)"""
    if ad is None:
        return 0
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
    from verify import numbers
    alanlar = _alan_konulari(kart)
    izinli = {ad} | KOMSU.get(ad, set())
    fazla = set()
    for tok, vals, bas in numbers(cevap, konum=True):
        if bas > 0 and cevap[bas - 1].isalpha():           # ad parçası ("B0.5V", "M31")
            continue
        if all(abs(v) < 10 and v == int(v) for v in vals):     # ondalıksız küçük sayılar belirsiz: sayılmaz
            continue
        konular = set()
        m = re.search(r"[.,](\d{1,2})$", tok)
        dec = len(m.group(1)) if m and not re.search(r"\d[.,]\d{3}$", tok) else 0
        for v in vals:
            for k, konu in alanlar:
                tol = max(abs(k) * 0.006, 0.5 * 10 ** -dec * 1.001)
                if abs(abs(v) - abs(k)) <= tol:
                    konular.add(konu)
        if konular and not (konular & izinli):
            fazla |= konular
    return len(fazla)


def odak_puani(ad, cevap, kart, dogrulandi, soru=""):
    """1: soruyu doğrulanmış cevapla yanıtladı ve yalnızca sorulan yeri okudu. Her fazladan konu 0,25 kırar;
    kart dökümü ya da konu dışı cevap 0."""
    if not dogrulandi or not konuya_uygun(ad, cevap) or dokum_mu(cevap, soru):
        return 0.0
    return max(0.0, 1.0 - 0.25 * fazladan(ad, cevap, kart))


# --- Kodla cevap: kalıp sorularda kartın doğru alanı doğrudan yazılır (model yok, uydurma riski yok) ---------
def _sayi(x, dil, ondalik=None):
    if ondalik is None:
        ondalik = 0 if abs(x) >= 100 else (1 if abs(x) >= 10 else 2)
    s = f"{x:,.{ondalik}f}"
    if dil == "tr":
        s = s.replace(",", "_").replace(".", ",").replace("_", ".")
    return s


def _al(kart, *adlar):
    d = kart.get("derived", {}) if isinstance(kart.get("derived"), dict) else {}
    for a in adlar:
        for kaynak in (d, kart):
            v = kaynak.get(a)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
    return None


RENK = {"O": ("mavi", "blue"), "B": ("mavi-beyaz", "blue-white"), "A": ("beyaz", "white"),
        "F": ("sarımsı beyaz", "yellowish-white"), "G": ("sarı", "yellow"), "K": ("turuncu", "orange"),
        "M": ("kırmızı", "red")}
EVRE = {"V": ("anakol (cüce) yıldızı; Güneş gibi çekirdeğinde hidrojen yakıyor", "main-sequence (dwarf) star, burning hydrogen in its core like the Sun"),
        "IV": ("altdev; anakoldan ayrılmaya başlamış", "subgiant, starting to leave the main sequence"),
        "III": ("dev; çekirdeğindeki hidrojen bitmiş, şişmiş", "giant: it has run out of core hydrogen and swollen up"),
        "II": ("parlak dev", "bright giant"), "I": ("süperdev", "supergiant"),
        "Ia": ("süperdev", "supergiant"), "Ib": ("süperdev", "supergiant")}
KIYAS = re.compile(r"(güneş|sun)\S*.*(daha|mı|mi|mu|mü|than|\?)|(daha|than).*(güneş|sun)", I)


def _gunes_kiyas(ad, x, tr):
    """Güneş'le kıyas cümlesi (Güneş değerleri sayı olarak yazılmaz: kartta yoklar)."""
    ref = {"sicaklik": 5772, "kutle": 1.0, "yaricap": 1.0, "yas": 4.6}[ad]
    buyuk = x > ref * 1.05
    kucuk = x < ref * 0.95
    k = {"sicaklik": (("Güneş'ten daha sıcak", "Güneş'ten daha soğuk", "Güneş'e yakın sıcaklıkta"),
                      ("hotter than the Sun", "cooler than the Sun", "about as hot as the Sun")),
         "kutle": (("Güneş'ten daha ağır", "Güneş'ten daha hafif", "Güneş'le hemen hemen aynı kütlede"),
                   ("more massive than the Sun", "less massive than the Sun", "about as massive as the Sun")),
         "yaricap": (("Güneş'ten daha büyük", "Güneş'ten daha küçük", "Güneş'le hemen hemen aynı büyüklükte"),
                     ("bigger than the Sun", "smaller than the Sun", "about the size of the Sun")),
         "yas": (("Güneş'ten daha yaşlı", "Güneş'ten daha genç", "Güneş'le yaşıt sayılır"),
                 ("older than the Sun", "younger than the Sun", "about the same age as the Sun"))}[ad][0 if tr else 1]
    return k[0] if buyuk else (k[1] if kucuk else k[2])


def kod_cevap(ad, kart, dil, soru=""):
    c = _kod_cevap(ad, kart, dil)
    if c and ad in ("sicaklik", "kutle", "yaricap", "yas") and KIYAS.search(soru) and "yok" not in c and "no " not in c:
        import json as _j
        k = _j.loads(kart) if isinstance(kart, str) else kart
        x = _al(k, {"sicaklik": "teff", "kutle": "mass", "yaricap": "rad", "yas": "age"}[ad])
        if x is not None:
            kiyas = _gunes_kiyas(ad, x, dil == "tr")
            c = (f"{kiyas[0].upper() + kiyas[1:]}. " if dil == "tr" else f"It is {kiyas}. ") + c
    return c


def _kod_cevap(ad, kart, dil):
    """Sayısal konularda kartın ilgili alanından tek cümlelik cevap; alan yoksa "kartta yok". Sayısal olmayan
    konular için None (anlatım cümlesi kullanılır)."""
    import json as _j
    if isinstance(kart, str):
        kart = _j.loads(kart)
    tr = dil == "tr"
    yok = {"uzaklik": ("Kartta güvenilir bir uzaklık ölçümü yok.", "The card has no reliable distance measurement."),
           "sicaklik": ("Kartta sıcaklık ölçümü yok.", "The card has no temperature measurement."),
           "kutle": ("Kartta kütle tahmini yok.", "The card has no mass estimate."),
           "yas": ("Kartta yaş tahmini yok.", "The card has no age estimate."),
           "yaricap": ("Kartta yarıçap ölçümü yok.", "The card has no radius measurement."),
           "hiz": ("Kartta dikine hız ölçümü yok.", "The card has no radial velocity measurement.")}
    if ("dso" in str(kart.get("tip", "")) or "boyut_yaydk" in kart or "kutle_milyar" in kart
            or "kind" in kart or "kaynak" in kart):    # derin gök/kompakt (site kartı "kind" taşır) ve Phobetor kartı
        return None                                       # derin gök kartları kendi anlatımlarını kullanır
    if ad in ("uzaklik", "isik_yolu", "yolculuk"):
        ly, pc = _al(kart, "dist_ly"), _al(kart, "dist_pc")
        if ly is None:
            return yok["uzaklik"][0 if tr else 1]
        L = _sayi(ly, dil, 0)
        if ad == "uzaklik":
            P = f" ({_sayi(pc, dil, 1)} parsek)" if pc and tr else (f" ({_sayi(pc, dil, 1)} parsecs)" if pc else "")
            return f"Yaklaşık {L} ışık yılı uzakta{P}." if tr else f"It is about {L} light years away{P}."
        if ad == "isik_yolu":
            return (f"Şu an gördüğün ışık bu yıldızdan yaklaşık {L} yıl önce yola çıktı." if tr else
                    f"The light you see now left this star about {L} years ago.")
        return (f"Işık hızıyla bile yaklaşık {L} yıl sürer, çünkü yıldız {L} ışık yılı uzakta." if tr else
                f"Even at the speed of light it would take about {L} years, since the star is {L} light years away.")
    if ad == "sicaklik":
        t = _al(kart, "teff")
        if t is None:
            return yok[ad][0 if tr else 1]
        return (f"Yüzey sıcaklığı yaklaşık {_sayi(t, dil, 0)} K." if tr else
                f"Its surface temperature is about {_sayi(t, dil, 0)} K.")
    if ad == "kutle":
        m = _al(kart, "mass")
        if m is None:
            return yok[ad][0 if tr else 1]
        return (f"Gaia'nın evrim modeline göre kütlesi yaklaşık {_sayi(m, dil, 2)} Güneş kütlesi." if tr else
                f"Gaia's evolution model gives it a mass of about {_sayi(m, dil, 2)} solar masses.")
    if ad == "yas":
        a = _al(kart, "age")
        if a is None:
            return yok[ad][0 if tr else 1]
        return (f"Gaia'nın evrim modeline göre yaklaşık {_sayi(a, dil, 1)} milyar yaşında." if tr else
                f"Gaia's evolution model puts its age at about {_sayi(a, dil, 1)} billion years.")
    if ad == "yaricap":
        r = _al(kart, "rad")
        if r is None:
            return yok[ad][0 if tr else 1]
        return (f"Yarıçapı Güneş'inkinin yaklaşık {_sayi(r, dil, 2)} katı." if tr else
                f"Its radius is about {_sayi(r, dil, 2)} times the Sun's.")
    if ad == "hiz":
        v = _al(kart, "rv")
        if v is None:
            return yok[ad][0 if tr else 1]
        yon_tr, yon_en = ("bize yaklaşıyor", "approaching us") if v < 0 else ("bizden uzaklaşıyor", "moving away from us")
        return (f"Saniyede yaklaşık {_sayi(abs(v), dil, 1)} km hızla {yon_tr} (dikine hız)." if tr else
                f"It is {yon_en} at about {_sayi(abs(v), dil, 1)} km per second (radial velocity).")
    if ad in ("parlaklik", "gorunur"):
        g = _al(kart, "v", "g", "mag")
        if g is None:
            return ("Kartta parlaklık ölçümü yok." if tr else "The card has no brightness measurement.")
        G = _sayi(g, dil, 1)
        if ad == "gorunur":
            if g < 6:
                return (f"Görünür parlaklığı {G} kadir: karanlık bir gökte çıplak gözle görülebilir." if tr else
                        f"Its apparent magnitude is {G}: visible to the naked eye under a dark sky.")
            if g < 9:
                return (f"Görünür parlaklığı {G} kadir: çıplak gözle görülmez ama dürbünle görülebilir." if tr else
                        f"Its apparent magnitude is {G}: too faint for the naked eye, but visible in binoculars.")
            return (f"Görünür parlaklığı {G} kadir: görmek için teleskop gerekir." if tr else
                    f"Its apparent magnitude is {G}: you need a telescope to see it.")
        m = _al(kart, "absmag")
        ek = (f" Uzaklığı hesaba katılınca mutlak kadiri ≈ {_sayi(m, dil, 2)}." if tr else
              f" Allowing for its distance, its absolute magnitude is ≈ {_sayi(m, dil, 2)}.") if m is not None else ""
        return (f"Görünür parlaklığı {G} kadir (küçük sayı daha parlak demek).{ek}" if tr else
                f"Its apparent magnitude is {G} (smaller numbers mean brighter).{ek}")
    if ad == "kimya":
        mh = _al(kart, "mh", "feh")
        if mh is None:
            return None
        if mh < -0.3:
            y = ("Güneş'ten metalce fakir; eski kuşak yıldızlara benziyor", "metal-poor compared with the Sun, like older-generation stars")
        elif mh > 0.2:
            y = ("Güneş'ten metalce zengin", "metal-rich compared with the Sun")
        else:
            y = ("Güneş'e benzer metal bolluğunda", "similar to the Sun in metal content")
        return (f"Metal bolluğu [M/H] = {_sayi(mh, dil, 2)}: {y[0]}." if tr else
                f"Its metallicity is [M/H] = {_sayi(mh, dil, 2)}: {y[1]}.")
    if ad in ("tur", "evre"):
        d = kart.get("derived", {}) if isinstance(kart.get("derived"), dict) else {}
        sp = kart.get("sp") if isinstance(kart.get("sp"), str) else None
        cls = (d.get("cls") or (sp[:1] if sp else None))
        lc = d.get("lum_class")
        if ad == "evre":
            if lc not in EVRE:
                return ("Kartta ışınım sınıfı yok, dev mi cüce mi söyleyemiyorum." if tr else
                        "The card has no luminosity class, so I can't tell whether it is a giant or a dwarf.")
            return (f"Işınım sınıfı {lc}: {EVRE[lc][0]}." if tr else f"Luminosity class {lc}: a {EVRE[lc][1]}.")
        if not cls or cls[:1] not in RENK:
            return None
        ad_ = sp if sp and len(sp) > 1 else cls[:1]
        r = RENK[cls[:1]]
        e = f", {EVRE[lc][0].split(';')[0].replace(' (cüce)', '')}" if tr and lc in EVRE else (f", a {EVRE[lc][1].split(',')[0].split(':')[0].replace(' (dwarf)', '')}" if lc in EVRE else "")
        return (f"Tayf türü {ad_}: {r[0]} renkli bir {cls[:1]} tipi yıldız{e}." if tr else
                f"Spectral type {ad_}: {'an' if r[1][0] in 'aeiou' else 'a'} {r[1]} {cls[:1]}-type star{e}.")
    return None
