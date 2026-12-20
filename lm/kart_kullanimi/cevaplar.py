"""Kart kullanan cevaplar: sorunun gerektirdiği alan(lar) + kısa genel astronomi açıklaması.

Kural: cevap kartı kopyalamaz. Yalnızca sorunun istediği değer(ler)i söyler, onu bilinen bir şeyle
(Güneş, Dünya, çıplak göz sınırı…) kıyaslar ya da ne anlama geldiğini açıklar. Kartta olmayan bir sayı
yazılırsa o sayı karttaki değerden hesaplanmıştır ve "≈" ya da "hesapla/kabaca" diye işaretlenir.
Sorunun istediği alan kartta yoksa `eksik_cevap` kullanılır: sayı uydurulmaz, alanın neden olmayabileceği
ve nasıl ölçüldüğü anlatılır.
"""
import math
import os
import re

GUNES_TEFF = 5772
VOYAGER_KM_S = 17.0
KM_ISIK_YILI = 9.4607e12
AU_ISIK_YILI = 63241.1


# ---------------------------------------------------------------- sayı biçimi
def n(x, dil, ondalik=None):
    """Türkçede 3.340 ve 0,19; İngilizcede 3,340 ve 0.19."""
    if ondalik is None:
        a = abs(x)
        ondalik = 0 if a >= 100 else 1 if a >= 10 else 2 if a >= 0.1 else 3
    s = f"{x:,.{ondalik}f}"
    if dil == "tr":
        s = s.replace(",", "_").replace(".", ",").replace("_", ".")
    return s


def kaba(x, dil):
    """Çok büyük sayılar: 2,4 milyar / 2.4 billion; küçükler iki anlamlı basamağa yuvarlanır."""
    if x >= 1e15:
        us = int(math.floor(math.log10(x)))
        ust = str(us).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
        return f"{n(x / 10 ** us, dil, 1)} × 10{ust}"
    for esik, tr, en in ((1e12, "trilyon", "trillion"), (1e9, "milyar", "billion"), (1e6, "milyon", "million")):
        if x >= esik:
            v = x / esik
            return f"{n(v, dil, 0 if v >= 100 else 1)} {tr if dil == 'tr' else en}"
    if x >= 1000:
        b = 10 ** (int(math.log10(x)) - 1)
        return n(round(x / b) * b, dil, 0)
    return n(x, dil)


def L(dil, tr, en):
    return tr if dil == "tr" else en


# ---------------------------------------------------------------- takımyıldız adları (src/draugr.js'ten)
def _con_adlari():
    yol = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "draugr.js")
    js = open(yol, encoding="utf-8").read()
    cikti = {}
    for ad in ("CON_TR", "CON_EN"):
        govde = re.search(ad + r" = \{(.*?)\};", js, re.S).group(1)
        cikti[ad] = dict(re.findall(r"(\w+): \"([^\"]+)\"", govde))
    return cikti["CON_TR"], cikti["CON_EN"]


CON_TR, CON_EN = _con_adlari()

SINIF = {
    "O": ("çok sıcak, mavi bir O tipi", "a very hot, blue O-type"),
    "B": ("sıcak, mavi-beyaz bir B tipi", "a hot, blue-white B-type"),
    "A": ("beyaz bir A tipi", "a white A-type"),
    "F": ("sarımsı beyaz bir F tipi", "a yellowish-white F-type"),
    "G": ("Güneş gibi sarımsı bir G tipi", "a yellowish G-type, like the Sun,"),
    "K": ("turuncu bir K tipi", "an orange K-type"),
    "M": ("kırmızımsı, serin bir M tipi", "a reddish, cool M-type"),
}
RENK = {
    "O": ("mavi", "blue"), "B": ("mavi-beyaz", "blue-white"), "A": ("beyaz", "white"),
    "F": ("sarımsı beyaz", "yellowish white"), "G": ("sarımsı beyaz, Güneş gibi", "yellowish white, like the Sun"),
    "K": ("turuncu", "orange"), "M": ("turuncu-kırmızı", "orange-red"),
}
EVRE = {
    "V": ("anakol yıldızı: çekirdeğinde hâlâ hidrojeni helyuma çeviriyor, Güneş gibi", "a main-sequence star: still turning hydrogen into helium in its core, like the Sun"),
    "IV": ("altdev: çekirdeğindeki hidrojen bitmek üzere ya da bitmiş, yıldız şişmeye başlamış", "a subgiant: the hydrogen in its core is running out or gone, and the star has started to swell"),
    "III": ("dev: çekirdek hidrojeni bitmiş, dış katmanları şişmiş", "a giant: its core hydrogen is used up and its outer layers have puffed up"),
    "I": ("süperdev: çok kütleli, çok şişkin ve çok güçlü bir yıldız", "a supergiant: a very massive, very bloated and very powerful star"),
}


def kart_alan(k, alan):
    if alan.startswith("d."):
        return (k.get("derived") or {}).get(alan[2:])
    return k.get(alan)


def sinif(k):
    return kart_alan(k, "d.cls") or (k.get("sp") or "")[:1] or None


def isim(k, dil):
    return f"Gaia DR3 {k['gaia']}"


# ---------------------------------------------------------------- konu başına gereken alanlar
GEREK = {
    "anlat": [], "uzaklik": ["d.dist_ly"], "isik_yolu": ["d.dist_ly"], "yolculuk": ["d.dist_ly"],
    "km_uzaklik": ["d.dist_ly"], "paralaks": ["plx", "eplx"], "olcum_guven": ["plx", "eplx"],
    "parlaklik": ["g"], "gorunurluk": ["g"], "mutlak_parlaklik": ["g", "d.dist_pc"], "sicaklik": ["teff"],
    "renk": ["d.cls"], "tepe_dalga": ["teff"], "tayf": ["d.cls"], "evre": ["d.lum_class"], "dev_mi": ["d.lum_class"],
    "gunes_benzeri": ["teff"], "yuzey_cekimi": ["logg"], "yaricap": ["rad"], "hacim": ["rad"], "kutle": ["mass"],
    "yogunluk": ["mass", "rad"], "isinim": ["lumf"], "yasanabilir": ["lumf"], "yas": ["age"],
    "omur": ["mass", "d.lum_class"], "kader": ["mass"], "dikine_hiz": ["rv"], "ozhareket": ["pmra", "pmdec"],
    "teget_hiz": ["pmra", "pmdec", "d.dist_pc"], "cift": ["ruwe"], "degisen": ["var"], "metal": ["mh"],
    "konum": ["ra", "dec"], "takimyildiz": ["con"], "kimlik": ["gaia"], "kaynak": [], "tahmin_mi": [],
    "gezegen": ["__yok__"], "gunes_kiyas": ["teff", "rad"],
}


def uygun_mu(konu, k):
    if konu == "omur" and kart_alan(k, "d.lum_class") != "V":
        return False
    return all(kart_alan(k, a) is not None for a in GEREK[konu])


# ---------------------------------------------------------------- tek cümlelik parçalar
def p_uzaklik(k, dil):
    ly, pc = kart_alan(k, "d.dist_ly"), kart_alan(k, "d.dist_pc")
    return L(dil, f"yaklaşık {n(ly, dil)} ışık yılı ({n(pc, dil, 0)} parsek)", f"about {n(ly, dil)} light years ({n(pc, dil, 0)} parsecs)")


def p_tur(k, dil):
    c, lc = sinif(k), kart_alan(k, "d.lum_class")
    if lc in ("III", "I", "IV"):
        ad = {"III": ("dev", "giant"), "I": ("süperdev", "supergiant"), "IV": ("altdev", "subgiant")}[lc]
        renk = RENK[c][0 if dil == "tr" else 1].split(",")[0] if c else ""
        return L(dil, f"{renk} bir {ad[0]} ({c} tipi)", f"a {renk} {ad[1]} ({c}-type)") if c else L(dil, f"bir {ad[0]}", f"a {ad[1]}")
    return L(dil, f"{SINIF[c][0]} yıldız", f"{SINIF[c][1]} star") if c else None


# ---------------------------------------------------------------- konular
def c_anlat(k, dil, r):
    parcalar = []
    con = k.get("con")
    bas = L(dil, f"Bu, {isim(k, dil)}", f"This is {isim(k, dil)}")
    if con:
        bas += L(dil, f"; {CON_TR.get(con, con)} takımyıldızında", f", in the constellation {CON_EN.get(con, con)}")
    parcalar.append(bas + ".")
    secenek = []
    if p_tur(k, dil):
        neye = L(dil, "Sıcaklığına ve yüzey çekimine göre" if kart_alan(k, "d.lum_class") else "Sıcaklığına göre",
                 "From its temperature and surface gravity" if kart_alan(k, "d.lum_class") else "From its temperature")
        secenek.append(f"{neye} {p_tur(k, dil)}." if dil == "tr" else f"{neye} it is {p_tur(k, dil)}.")
    if kart_alan(k, "d.dist_ly"):
        secenek.append(L(dil, f"Bizden {p_uzaklik(k, dil)} uzakta; gördüğün ışık o kadar yıl önce yola çıktı.",
                         f"It lies {p_uzaklik(k, dil)} away, so the light you see set off that many years ago."))
    if k.get("rad") and k.get("rad") > 0:
        rad = k["rad"]
        secenek.append(L(dil, f"Yarıçapı Güneş'in yaklaşık {n(rad, dil)} katı" + (", yani Güneş'ten büyük." if rad > 1.15 else ", yani Güneş'ten küçük." if rad < 0.85 else ", Güneş'e yakın bir boyut."),
                         f"Its radius is about {n(rad, dil)} times the Sun's" + (", so it is bigger than the Sun." if rad > 1.15 else ", so it is smaller than the Sun." if rad < 0.85 else ", close to the Sun's size.")))
    if k.get("age"):
        secenek.append(L(dil, f"Gaia'nın FLAME modeline göre yaklaşık {n(k['age'], dil, 1)} milyar yaşında (Güneş 4,6 milyar).",
                         f"Gaia's FLAME model puts its age at about {n(k['age'], dil, 1)} billion years (the Sun is 4.6 billion)."))
    if k.get("rv") is not None and abs(k["rv"]) > 30:
        secenek.append(L(dil, f"Saniyede {n(abs(k['rv']), dil, 1)} km hızla bize {'yaklaşıyor' if k['rv'] < 0 else 'uzaklaşıyor'}.",
                         f"It is {'approaching' if k['rv'] < 0 else 'moving away from'} us at {n(abs(k['rv']), dil, 1)} km/s."))
    if k.get("var"):
        secenek.append(L(dil, "Gaia parlaklığında değişim kaydetmiş; değişen bir yıldız olabilir.", "Gaia recorded changes in its brightness, so it may be a variable star."))
    if k.get("g") is not None and not secenek:
        secenek.append(c_gorunurluk(k, dil, r))
    r.shuffle(secenek)
    parcalar += secenek[:3]
    if len(secenek) > 3:
        parcalar.append(L(dil, "Başka bir şeyini merak edersen sor.", "Ask if you want to know more about any of it."))
    return " ".join(parcalar)


def c_uzaklik(k, dil, r):
    ly = kart_alan(k, "d.dist_ly")
    ac = r.choice([
        L(dil, "Bu uzaklık Gaia'nın paralaks ölçümünden geliyor: Dünya Güneş'in etrafında dönerken yıldızın gökteki konumu çok az kayar, o kayma ne kadar küçükse yıldız o kadar uzaktır.",
          "This comes from Gaia's parallax: as Earth orbits the Sun the star shifts very slightly on the sky, and the smaller the shift, the farther the star."),
        L(dil, "Bir ışık yılı, ışığın bir yılda aldığı yol, yaklaşık 9,5 trilyon km.", "A light year is the distance light covers in a year, about 9.5 trillion km."),
        L(dil, "Karşılaştırma için: bize en yakın yıldız Proxima Centauri 4,2 ışık yılı uzakta.", "For comparison, the nearest star, Proxima Centauri, is 4.2 light years away."),
        L(dil, "Samanyolu'nun çapı 100 bin ışık yılı civarında; bu uzaklığı onunla kıyaslayabilirsin.", "The Milky Way is roughly 100,000 light years across, if you want a yardstick."),
    ])
    yakin = L(dil, " Galaktik ölçekte yakın sayılır." if ly < 300 else " Bu, galaksi içinde orta bir uzaklık." if ly < 5000 else " Galaksi ölçeğinde bile uzak bir yıldız.",
              " That counts as close on a galactic scale." if ly < 300 else " That is a middling distance within the galaxy." if ly < 5000 else " Far away even by galactic standards.")
    ek = ""
    if kart_alan(k, "d.dist_err_pct"):
        ek = L(dil, f" Paralaks hatası yaklaşık %{kart_alan(k, 'd.dist_err_pct')}, yani bu sayıyı kabaca al.",
               f" The parallax error is about {kart_alan(k, 'd.dist_err_pct')}%, so treat it as rough.")
    return L(dil, f"Bu yıldız {p_uzaklik(k, dil)} uzakta.", f"This star is {p_uzaklik(k, dil)} away.") + yakin + ek + " " + ac


def c_isik_yolu(k, dil, r):
    ly = kart_alan(k, "d.dist_ly")
    yil = n(ly, dil)
    ac = r.choice([
        L(dil, "Yani yıldızı bugünkü haliyle değil, ışığın yola çıktığı andaki haliyle görüyorsun.", "So you see the star not as it is today but as it was when that light left it."),
        L(dil, "Işık saniyede yaklaşık 300 bin km gider, ama yıldızlar arası uzaklıklarda bu bile yıllar sürer.", "Light travels about 300,000 km every second, yet over stellar distances even that takes years."),
        L(dil, "Yıldız bu süre içinde değişmiş olsa bile, haberi bize ancak o kadar yıl sonra ulaşır.", "Even if the star had changed in that time, the news would only reach us that many years later."),
    ])
    tarih = ""
    if ly >= 2000:
        donem = [(1e6, "Dünya'da henüz insan yoktu", "there were no humans on Earth yet"),
                 (3e5, "bizim türümüz, Homo sapiens, henüz ortaya çıkmamıştı ya da yeni çıkıyordu", "our species, Homo sapiens, had not yet appeared or was only just appearing"),
                 (12000, "insanlar avcı-toplayıcıydı; tarım bile başlamamıştı", "humans were hunter-gatherers; farming hadn't even begun"),
                 (5500, "yazı henüz icat edilmemişti", "writing hadn't been invented yet"),
                 (2000, "Dünya'da Antik Çağ yaşanıyordu", "Earth was in antiquity")]
        for esik, tr, en in donem:
            if ly >= esik:
                tarih = L(dil, f" O ışık yola çıktığında {tr}.", f" When that light set off, {en}.")
                break
    return L(dil, f"Bu yıldızın ışığı bize yaklaşık {yil} yılda ulaşıyor, çünkü yıldız yaklaşık {yil} ışık yılı uzakta.",
             f"Its light takes about {yil} years to reach us, because the star is about {yil} light years away.") + tarih + " " + ac


def c_yolculuk(k, dil, r):
    ly = kart_alan(k, "d.dist_ly")
    yil = ly * KM_ISIK_YILI / VOYAGER_KM_S / 3.156e7
    return L(dil,
             f"Yıldız {p_uzaklik(k, dil)} uzakta. Bugüne kadarki en hızlı uzak yolcumuz Voyager 1 saniyede yaklaşık 17 km gidiyor; bu hızla yolculuk kabaca {kaba(yil, dil)} yıl sürerdi (hesap, ≈). "
             + r.choice(["Karşılaştırma için insanlık tarihi yalnızca birkaç bin yıllık.", "Bu yüzden bugünkü teknolojiyle başka yıldızlara gitmek mümkün değil; ışık hızına yakın araçlar gerekirdi.", "Işık bile bu yolu yıllarca gidiyor, roketler on binlerce kat daha yavaş."]),
             f"The star is {p_uzaklik(k, dil)} away. Our fastest far-travelling probe, Voyager 1, moves at about 17 km/s; at that speed the trip would take roughly {kaba(yil, dil)} years (calculated, ≈). "
             + r.choice(["For comparison, recorded human history is only a few thousand years long.", "That is why reaching other stars is out of reach for today's technology; it would take craft moving near the speed of light.", "Even light needs years for this trip, and rockets are tens of thousands of times slower."]))


def c_km_uzaklik(k, dil, r):
    ly = kart_alan(k, "d.dist_ly")
    km = ly * KM_ISIK_YILI
    au = ly * AU_ISIK_YILI
    return L(dil,
             f"Yaklaşık {n(ly, dil)} ışık yılı, kabaca {kaba(km, dil)} km eder (1 ışık yılı ≈ 9,46 trilyon km). Bu, Dünya-Güneş uzaklığının yaklaşık {kaba(au, dil)} katı (≈, hesap). "
             + r.choice(["Bu yüzden yıldız uzaklıkları için km yerine ışık yılı ya da parsek kullanılır.", "Güneş'e olan uzaklığımız ışıkla sadece 8 dakika; bu yıldıza ise yıllar."]),
             f"About {n(ly, dil)} light years is roughly {kaba(km, dil)} km (1 light year ≈ 9.46 trillion km). That is about {kaba(au, dil)} times the Earth-Sun distance (≈, calculated). "
             + r.choice(["That is why star distances are given in light years or parsecs rather than km.", "Sunlight reaches us in just 8 minutes; light from this star takes years."]))


def c_paralaks(k, dil, r):
    plx, e = k["plx"], k["eplx"]
    t = L(dil, f"Gaia'nın ölçtüğü paralaks {n(plx, dil)} ± {n(e, dil)} miliyay saniyesi (mas).",
          f"Gaia measured a parallax of {n(plx, dil)} ± {n(e, dil)} milliarcseconds (mas).")
    if plx > 0 and e / plx < 0.2:
        t += L(dil, f" Uzaklık kabaca 1000 / paralaks parsek: bu da {n(1000 / plx, dil, 0)} parsek civarı.",
               f" Distance is roughly 1000 / parallax in parsecs, which gives about {n(1000 / plx, dil, 0)} parsecs.")
    else:
        t += L(dil, " Hata payı değere göre büyük olduğu için bundan güvenilir bir uzaklık çıkmıyor.",
               " The error is large compared with the value, so no reliable distance follows from it.")
    return t + " " + r.choice([
        L(dil, "Paralaks, Dünya yörüngesinin iki ucundan bakınca yıldızın gökte kayma açısının yarısıdır.", "Parallax is half the angle a star appears to shift when seen from opposite sides of Earth's orbit."),
        L(dil, "Bir miliyay saniyesi, 2 km öteden bakılan bir saç telinin kalınlığından bile küçük bir açıdır.", "A milliarcsecond is a smaller angle than a hair's width seen from 2 km away."),
    ])


def c_olcum_guven(k, dil, r):
    plx, e = k["plx"], k["eplx"]
    if plx <= 0:
        return L(dil, f"Paralaks {n(plx, dil)} ± {n(e, dil)} mas; sıfır ya da negatif bir paralaks uzaklık vermez. Bu yıldız için uzaklığı güvenilir sayamayız.",
                 f"The parallax is {n(plx, dil)} ± {n(e, dil)} mas; a zero or negative parallax gives no distance. We can't treat a distance for this star as reliable.")
    yuzde = 100 * e / plx
    t = L(dil, f"Paralaksın hata payı değerin yaklaşık %{n(yuzde, dil, 0 if yuzde >= 10 else 1)}'i.", f"The parallax error is about {n(yuzde, dil, 0 if yuzde >= 10 else 1)}% of the value.")
    if yuzde < 5:
        t += L(dil, " Bu çok iyi bir ölçüm; uzaklık birkaç yüzde içinde doğru.", " That is a very good measurement; the distance is good to a few percent.")
    elif yuzde < 20:
        t += L(dil, " Kullanılabilir, ama uzaklık birkaç on yüzde oynayabilir.", " Usable, but the distance could be off by tens of percent.")
    else:
        t += L(dil, " Bu kadar büyük hata payıyla uzaklık güvenilir değil.", " With an error this large the distance is not reliable.")
    if k.get("ruwe") and k["ruwe"] > 1.4:
        t += L(dil, f" Ayrıca RUWE {n(k['ruwe'], dil)}: 1,4'ün üstü, konum çözümünün iyi oturmadığını, belki bir eş olduğunu gösterir.",
               f" Also, RUWE is {n(k['ruwe'], dil)}: above 1.4 means the position fit is poor, possibly because of a companion.")
    return t


def gorunur_cumle(g, dil):
    if g <= 6:
        return L(dil, "karanlık bir gökyüzünde çıplak gözle görülebilir (göz sınırı 6 kadir civarı)", "visible to the naked eye under a dark sky (the eye's limit is around magnitude 6)")
    if g <= 9:
        return L(dil, "çıplak gözle görülmez ama dürbünle seçilir", "too faint for the naked eye but easy in binoculars")
    if g <= 13:
        return L(dil, "küçük bir amatör teleskopla görülebilir", "within reach of a small amateur telescope")
    if g <= 16:
        return L(dil, "ancak büyükçe bir amatör teleskopla ve karanlık bir gökte, ya da fotoğrafla yakalanır", "only for a fairly large amateur telescope under dark skies, or with a camera")
    return L(dil, "büyük teleskoplar ya da uzun pozlamalı fotoğraf gerektirir", "a job for large telescopes or long-exposure photographs")


def c_parlaklik(k, dil, r):
    g = k["g"]
    return L(dil, f"Gaia G bandında görünür parlaklığı {n(g, dil, 2)} kadir.", f"Its apparent brightness in Gaia's G band is magnitude {n(g, dil, 2)}.") + " " + r.choice([
        L(dil, "Kadir ölçeği ters işler: sayı büyüdükçe yıldız sönükleşir, 5 kadir fark 100 kat parlaklık farkıdır.", "The magnitude scale runs backwards: bigger numbers are fainter, and 5 magnitudes is a factor of 100 in brightness."),
        L(dil, "Gökyüzünün en parlak yıldızı Sirius −1,5 kadir, çıplak gözün sınırı 6 kadir civarı.", "The brightest star in the sky, Sirius, is magnitude −1.5; the naked-eye limit is about 6."),
    ]) + L(dil, f" Bu yüzden bu yıldız {gorunur_cumle(g, dil)}.", f" So this star is {gorunur_cumle(g, dil)}.")


def c_gorunurluk(k, dil, r):
    g = k["g"]
    t = L(dil, f"Parlaklığı G = {n(g, dil, 2)} kadir, yani {gorunur_cumle(g, dil)}.", f"Its brightness is G = {n(g, dil, 2)} mag, so it is {gorunur_cumle(g, dil)}.")
    return t + " " + r.choice([
        L(dil, "Şehir ışıkları sınırı birkaç kadir düşürür, o yüzden karanlık bir yer çok fark eder.", "City lights cost you a few magnitudes, so a dark site makes a big difference."),
        L(dil, "Gaia'nın G bandı gözün gördüğü V parlaklığına yakındır ama kırmızı yıldızlarda gözle biraz daha sönük görünebilir.", "Gaia's G band is close to the visual magnitude, though red stars can look a little fainter to the eye."),
        L(dil, "Gökte yerini bulmak için koordinatlarını bir gök haritası uygulamasına girebilirsin.", "To find it, you can enter its coordinates in a sky-chart app."),
    ])


def c_mutlak(k, dil, r):
    g, pc = k["g"], kart_alan(k, "d.dist_pc")
    m = g - 5 * math.log10(pc) + 5
    t = L(dil, f"Görünür parlaklığı {n(g, dil, 2)} kadir, uzaklığı {n(pc, dil, 0)} parsek. Buradan mutlak parlaklık M ≈ {n(m, dil, 1)} çıkar (hesap; aradaki toz yok sayıldı).",
          f"Its apparent magnitude is {n(g, dil, 2)} and its distance {n(pc, dil, 0)} parsecs. That gives an absolute magnitude of M ≈ {n(m, dil, 1)} (calculated; dust in between ignored).")
    t += L(dil, " Güneş'inki yaklaşık 4,7; " + ("yani bu yıldız doğası gereği Güneş'ten daha parlak." if m < 4.2 else "yani bu yıldız doğası gereği Güneş'ten daha sönük." if m > 5.2 else "yani gerçek parlaklığı Güneş'e yakın."),
           " The Sun's is about 4.7, " + ("so this star is intrinsically brighter than the Sun." if m < 4.2 else "so this star is intrinsically fainter than the Sun." if m > 5.2 else "so its true brightness is close to the Sun's."))
    return t + " " + L(dil, "Mutlak parlaklık, yıldızı 10 parsek uzaklığa koysaydık görünecek parlaklıktır.", "Absolute magnitude is how bright the star would look from 10 parsecs.")


def c_sicaklik(k, dil, r):
    t = k["teff"]
    kiyas = L(dil, "Güneş'ten sıcak" if t > GUNES_TEFF + 200 else "Güneş'ten serin" if t < GUNES_TEFF - 200 else "Güneş'e çok yakın",
              "hotter than the Sun" if t > GUNES_TEFF + 200 else "cooler than the Sun" if t < GUNES_TEFF - 200 else "very close to the Sun's")
    return L(dil, f"Yüzey sıcaklığı yaklaşık {n(t, dil, 0)} K, yani {kiyas} (Güneş 5.772 K).", f"Its surface temperature is about {n(t, dil, 0)} K, {kiyas} (the Sun is 5,772 K).") + " " + r.choice([
        L(dil, "Bu değer Gaia'nın düşük çözünürlüklü tayfından (GSP-Phot modeli) geliyor; birkaç yüz kelvin oynayabilir.", "This value comes from Gaia's low-resolution spectrum (the GSP-Phot model) and can be off by a few hundred kelvin."),
        L(dil, f"Santigrata çevirmek için 273 çıkarılır: yaklaşık {n(t - 273, dil, 0)} °C; bu ölçekte fark önemsiz.", f"To convert to Celsius subtract 273: about {n(t - 273, dil, 0)} °C, a negligible difference at this scale."),
        L(dil, "Bu, yıldızın görünen yüzeyinin (fotosfer) sıcaklığı; çekirdek milyonlarca derecedir.", "That is the temperature of the visible surface (photosphere); the core is millions of degrees."),
    ])


def c_renk(k, dil, r):
    c = sinif(k)
    renk = RENK[c][0 if dil == "tr" else 1]
    t = L(dil, f"{c} tipi bir yıldız olduğu için rengi {renk}.", f"As a {c}-type star its colour is {renk}.")
    if k.get("teff"):
        t += L(dil, f" Rengi sıcaklığından geliyor: yüzeyi yaklaşık {n(k['teff'], dil, 0)} K.", f" The colour comes from its temperature: the surface is about {n(k['teff'], dil, 0)} K.")
    return t + " " + r.choice([
        L(dil, "Sıcak yıldızlar ışıklarının çoğunu mavi tarafta, serin yıldızlar kırmızı tarafta saçar; tıpkı ısıtılan bir demirin önce kızarıp sonra beyazlaşması gibi.", "Hot stars put out most of their light at the blue end and cool ones at the red end, like a heated iron bar glowing red and then white."),
        L(dil, "Gözümüz sönük yıldızlarda rengi iyi seçemez; renk en iyi teleskopla ya da fotoğrafta görülür.", "Our eyes are poor at seeing colour in faint stars; it shows best in a telescope or a photo."),
    ]) + (L(dil, f" Gaia'nın BP−RP rengi {n(k['bprp'], dil)}; büyüdükçe yıldız kırmızılaşır (toz da kızartabilir).", f" Gaia's BP−RP colour is {n(k['bprp'], dil)}; the larger it is, the redder the star (dust can redden it too).") if k.get("bprp") is not None and r.random() < 0.5 else "")


def c_tepe(k, dil, r):
    t = k["teff"]
    lam = 2.898e6 / t
    bolge = L(dil, "morötesinde" if lam < 380 else "görünür ışıkta" if lam < 750 else "kızılötesinde", "in the ultraviolet" if lam < 380 else "in visible light" if lam < 750 else "in the infrared")
    return L(dil, f"Wien yasasıyla (tepe dalga boyu ≈ 2.898.000 / sıcaklık nm) {n(t, dil, 0)} K'lik bir yüzey için tepe yaklaşık {n(lam, dil, 0)} nm, yani {bolge} (hesap, ≈). Güneş'in tepesi 500 nm civarı, yeşil-mavi.",
             f"By Wien's law (peak wavelength ≈ 2,898,000 / temperature nm), a {n(t, dil, 0)} K surface peaks at about {n(lam, dil, 0)} nm, {bolge} (calculated, ≈). The Sun peaks near 500 nm, in the green-blue.")


def c_tayf(k, dil, r):
    c = sinif(k)
    kaynak = L(dil, "Gaia'nın ESP-HS tayf sınıflamasına göre", "from Gaia's ESP-HS spectral classification") if k.get("sp") else L(dil, "sıcaklığından tahmin edildi", "estimated from its temperature")
    return L(dil, f"Tayf türü {c}: {SINIF[c][0]} yıldız ({kaynak}).", f"Its spectral type is {c}: {SINIF[c][1]} star ({kaynak}).") + " " + r.choice([
        L(dil, "Sınıflar en sıcaktan en serine O, B, A, F, G, K, M diye sıralanır; Güneş G tipidir.", "The classes run from hottest to coolest as O, B, A, F, G, K, M; the Sun is G-type."),
        L(dil, "Harf, tayftaki soğurma çizgilerinin hangileri güçlü olduğuna, yani yüzey sıcaklığına göre verilir.", "The letter reflects which absorption lines dominate the spectrum, which really means the surface temperature."),
        L(dil, "Samanyolu'ndaki yıldızların çoğu K ve M tipidir; O ve B tipleri çok nadir ama çok parlaktır.", "Most stars in the Milky Way are K and M types; O and B stars are rare but very luminous."),
    ])


def c_evre(k, dil, r):
    lc = kart_alan(k, "d.lum_class")
    t = L(dil, f"Bu yıldız bir {EVRE[lc][0]}.", f"This is {EVRE[lc][1]}.")
    if k.get("logg") is not None:
        t += L(dil, f" Bunu yüzey çekiminden (log g = {n(k['logg'], dil)}) çıkarıyoruz.", f" We infer this from its surface gravity (log g = {n(k['logg'], dil)}).")
    return t + " " + r.choice([
        L(dil, "Yıldızlar ömürlerinin yaklaşık %90'ını anakolda geçirir.", "Stars spend about 90% of their lives on the main sequence."),
        L(dil, "Yüzey çekimi düştükçe yıldız şişmiş demektir: devlerde log g 3'ün altına iner.", "Lower surface gravity means a puffed-up star: giants drop below log g of 3."),
    ])


def c_dev_mi(k, dil, r):
    lc = kart_alan(k, "d.lum_class")
    c = sinif(k) or ""
    if lc in ("III", "I"):
        cevap = L(dil, f"Evet, bu bir {'süperdev' if lc == 'I' else 'dev'}" + (f" ({c} tipi)." if c else "."), f"Yes, it is a {'supergiant' if lc == 'I' else 'giant'}" + (f" ({c}-type)." if c else "."))
        if c in ("K", "M"):
            cevap += L(dil, " Serin ve şişkin olduğu için 'kırmızı dev' sınıfına girer.", " Being cool and bloated, it counts as a 'red giant'.")
    elif lc == "IV":
        cevap = L(dil, "Tam bir dev değil: altdev, yani anakoldan ayrılıp şişmeye yeni başlamış.", "Not quite a giant: a subgiant, just leaving the main sequence and starting to swell.")
    else:
        cevap = L(dil, f"Hayır, bu bir cüce, yani anakol yıldızı" + (f" ({c} tipi)." if c else "."), f"No, it is a dwarf, meaning a main-sequence star" + (f" ({c}-type)." if c else "."))
        if c == "M":
            cevap += L(dil, " Serin ve küçük olduğu için kırmızı cüce denir.", " Being small and cool, it is called a red dwarf.")
    if k.get("logg") is not None:
        cevap += L(dil, f" Ayırt eden şey yüzey çekimi: log g = {n(k['logg'], dil)} (Güneş 4,44; devler 3'ün altında).", f" The giveaway is surface gravity: log g = {n(k['logg'], dil)} (the Sun is 4.44; giants are below 3).")
    return cevap


def c_gunes_benzeri(k, dil, r):
    t = k["teff"]
    lc = kart_alan(k, "d.lum_class")
    fark = t - GUNES_TEFF
    if abs(fark) <= 300 and lc in (None, "V"):
        cevap = L(dil, f"Oldukça Güneş'e benziyor: yüzeyi {n(t, dil, 0)} K, Güneş'ten sadece {n(abs(fark), dil, 0)} K {'sıcak' if fark > 0 else 'serin'}.",
                  f"It is fairly Sun-like: its surface is {n(t, dil, 0)} K, only {n(abs(fark), dil, 0)} K {'hotter' if fark > 0 else 'cooler'} than the Sun.")
    else:
        cevap = L(dil, f"Pek değil: yüzeyi {n(t, dil, 0)} K, Güneş'ten {n(abs(fark), dil, 0)} K {'sıcak' if fark > 0 else 'serin'}.",
                  f"Not really: its surface is {n(t, dil, 0)} K, {n(abs(fark), dil, 0)} K {'hotter' if fark > 0 else 'cooler'} than the Sun.")
        if lc in ("III", "I", "IV"):
            cevap += L(dil, " Üstelik anakolu terk etmiş, Güneş'ten farklı bir evrede.", " On top of that it has left the main sequence, so it is at a different stage from the Sun.")
    if k.get("rad"):
        cevap += L(dil, f" Yarıçapı Güneş'in {n(k['rad'], dil)} katı.", f" Its radius is {n(k['rad'], dil)} times the Sun's.")
    return cevap + " " + L(dil, "Güneş ikizi denmesi için sıcaklık, yüzey çekimi ve metal bolluğunun hepsi Güneş'e çok yakın olmalı.", "To be called a solar twin, temperature, gravity and metallicity all need to be very close to the Sun's.")


def c_yuzey_cekimi(k, dil, r):
    lg = k["logg"]
    kat = 10 ** lg / 981.0
    return L(dil, f"Yüzey çekimi log g = {n(lg, dil)} (cgs). Güneş'inki 4,44, Dünya'nınki yaklaşık 2,99. Bu, yüzeyde Dünya'nın yaklaşık {n(kat, dil, 0 if kat >= 100 else 1 if kat >= 1 else 2)} katı bir çekim demek (hesap, ≈).",
             f"Its surface gravity is log g = {n(lg, dil)} (cgs). The Sun's is 4.44 and Earth's about 2.99. That means a pull about {n(kat, dil, 0 if kat >= 100 else 1 if kat >= 1 else 2)} times Earth's at the surface (calculated, ≈).") + " " + L(dil,
             "Değer düşükse yıldız şişkindir, yani bir devdir; yüksekse sıkı bir cücedir." if lg >= 3.5 else "Bu düşük değer yıldızın şişkin olduğunu, yani bir dev olduğunu gösterir.",
             "A low value means a puffed-up giant, a high one a compact dwarf." if lg >= 3.5 else "This low value shows the star is bloated, a giant.")


def c_yaricap(k, dil, r):
    rad = k["rad"]
    km = rad * 696000
    dunya = rad * 109
    t = L(dil, f"Yarıçapı Güneş'in yaklaşık {n(rad, dil)} katı, kabaca {kaba(km, dil)} km (≈). Çapına yan yana yaklaşık {n(dunya, dil, 0)} Dünya sığar.",
          f"Its radius is about {n(rad, dil)} times the Sun's, roughly {kaba(km, dil)} km (≈). About {n(dunya, dil, 0)} Earths would fit across it.")
    if rad > 83:
        t += L(dil, " Güneş'in yerinde olsa Merkür'ün yörüngesini (0,39 AU) yutardı.", " In the Sun's place it would swallow Mercury's orbit (0.39 AU).")
    return t + " " + L(dil, "Bu yarıçap Gaia'nın FLAME modelinden, yıldızın parlaklığı ve sıcaklığından hesaplanmış.", "This radius comes from Gaia's FLAME model, worked out from the star's luminosity and temperature.")


def c_hacim(k, dil, r):
    rad = k["rad"]
    v = rad ** 3
    if v >= 1:
        t = L(dil, f"Yarıçapı Güneş'in {n(rad, dil)} katı; hacim yarıçapın küpüyle büyür, yani içine yaklaşık {kaba(v, dil)} Güneş sığar (≈).",
              f"Its radius is {n(rad, dil)} times the Sun's; volume goes as the cube of the radius, so about {kaba(v, dil)} Suns would fit inside (≈).")
    else:
        t = L(dil, f"Yarıçapı Güneş'in {n(rad, dil)} katı; hacmi Güneş'inkinin yalnızca {n(v, dil)} katı (≈, yarıçapın küpü).",
              f"Its radius is {n(rad, dil)} times the Sun's; its volume is only {n(v, dil)} times the Sun's (≈, the cube of the radius).")
    return t + L(dil, f" Dünya cinsinden: yaklaşık {kaba(v * 1.3e6, dil)} Dünya hacmi (Güneş'e 1,3 milyon Dünya sığar).", f" In Earths: about {kaba(v * 1.3e6, dil)} Earth volumes (the Sun holds 1.3 million Earths).")


def c_kutle(k, dil, r):
    m = k["mass"]
    t = L(dil, f"Kütlesi yaklaşık {n(m, dil)} Güneş kütlesi, kabaca {n(m * 2.0, dil, 1)} × 10³⁰ kg (≈).", f"Its mass is about {n(m, dil)} solar masses, roughly {n(m * 2.0, dil, 1)} × 10³⁰ kg (≈).")
    t += " " + L(dil, "Bu değer Gaia'nın FLAME modelinden; yıldızın parlaklığı ve sıcaklığı evrim izlerine oturtularak bulunur, doğrudan tartılmaz.", "This comes from Gaia's FLAME model: the star's luminosity and temperature are matched to evolution tracks; it is not weighed directly.")
    return t + " " + r.choice([
        L(dil, "Kütle bir yıldızın en belirleyici özelliğidir: ne kadar parlayacağını, ne kadar yaşayacağını ve nasıl öleceğini o belirler.", "Mass is a star's most decisive property: it sets how bright it shines, how long it lives and how it dies."),
        L(dil, "Ağır yıldızlar yakıtlarını çok daha hızlı yakar, bu yüzden kısa yaşar.", "Heavier stars burn their fuel much faster and so live shorter lives."),
    ])


def c_yogunluk(k, dil, r):
    m, rad = k["mass"], k["rad"]
    rho = m / rad ** 3
    gcm3 = rho * 1.41
    t = L(dil, f"Kütlesi {n(m, dil)} Güneş, yarıçapı {n(rad, dil)} Güneş; ortalama yoğunluk kütle / yarıçap³ ile Güneş'in yaklaşık {n(rho, dil)} katı, yani {n(gcm3, dil)} g/cm³ civarı (hesap, ≈; Güneş 1,41 g/cm³, su 1).",
          f"Its mass is {n(m, dil)} Suns and radius {n(rad, dil)} Suns; mean density as mass / radius³ is about {n(rho, dil)} times the Sun's, around {n(gcm3, dil)} g/cm³ (calculated, ≈; the Sun is 1.41 g/cm³, water 1).")
    if gcm3 < 0.001:
        t += L(dil, " Bu, odadaki havadan bile seyrek: devlerin dış katmanları inanılmaz incedir, kütlenin çoğu küçük çekirdektedir.", " That is thinner than the air in a room: giants have incredibly tenuous outer layers, with most of the mass in a small core.")
    return t


def c_isinim(k, dil, r):
    lf = k["lumf"]
    t = L(dil, f"Işınım gücü Güneş'in yaklaşık {n(lf, dil)} katı.", f"Its luminosity is about {n(lf, dil)} times the Sun's.")
    t += L(dil, " Yani Güneş'ten " + ("çok daha güçlü bir ışık kaynağı." if lf > 10 else "biraz daha güçlü." if lf > 1.2 else "daha az enerji saçıyor." if lf < 0.8 else "pek farkı yok."),
           " So it is " + ("a far more powerful light source than the Sun." if lf > 10 else "a bit more powerful than the Sun." if lf > 1.2 else "putting out less energy than the Sun." if lf < 0.8 else "much like the Sun."))
    return t + " " + r.choice([
        L(dil, "Işınım gücü, uzaklıktan bağımsız olarak yıldızın saniyede saldığı toplam enerjidir; Gaia'nın FLAME modeli bunu parlaklık ve uzaklıktan hesaplar.", "Luminosity is the total energy a star emits each second, independent of distance; Gaia's FLAME model works it out from brightness and distance."),
        L(dil, "Işınım, yarıçapın karesi ve sıcaklığın dördüncü kuvvetiyle büyür; küçük bir sıcaklık farkı büyük bir güç farkı yaratır.", "Luminosity scales with the radius squared and temperature to the fourth power, so a small temperature difference means a big power difference."),
    ])


def c_yasanabilir(k, dil, r):
    lf = k["lumf"]
    ic, dis = math.sqrt(lf / 1.1), math.sqrt(lf / 0.53)
    t = L(dil, f"Işınım gücü Güneş'in {n(lf, dil)} katı. Sıvı suya izin veren kuşak ışınımın kareköküyle ölçeklenir: kabaca {n(ic, dil)} ile {n(dis, dil)} AU arası (hesap, ≈; Güneş için yaklaşık 0,95-1,4 AU).",
          f"Its luminosity is {n(lf, dil)} times the Sun's. The liquid-water zone scales with the square root of luminosity: roughly {n(ic, dil)} to {n(dis, dil)} AU (calculated, ≈; about 0.95-1.4 AU for the Sun).")
    lc = kart_alan(k, "d.lum_class")
    if lc in ("III", "I", "IV"):
        t += L(dil, " Ama yıldız anakoldan ayrıldığı için parlaklığı değişiyor; bu kuşak uzun süre aynı yerde kalmaz.", " But since the star has left the main sequence its brightness is changing, so the zone won't stay put for long.")
    return t + " " + L(dil, "Bu yalnızca bir uzaklık tahmini; bu yıldızda gezegen olup olmadığını kart söylemiyor.", "This is only a distance estimate; the card doesn't say whether this star has planets.")


def c_yas(k, dil, r):
    a = k["age"]
    kiyas = L(dil, "Güneş'ten (4,6 milyar yaş) yaşlı" if a > 5.2 else "Güneş'ten (4,6 milyar yaş) genç" if a < 4.0 else "Güneş'le (4,6 milyar yaş) aşağı yukarı yaşıt",
              "older than the Sun (4.6 billion years)" if a > 5.2 else "younger than the Sun (4.6 billion years)" if a < 4.0 else "about the same age as the Sun (4.6 billion years)")
    yas = L(dil, f"{n(a * 1000, dil, 0)} milyon" if a < 1 else f"{n(a, dil, 1)} milyar", f"{n(a * 1000, dil, 0)} million" if a < 1 else f"{n(a, dil, 1)} billion")
    return L(dil, f"Gaia'nın FLAME modeline göre yaklaşık {yas} yaşında, yani {kiyas}.", f"Gaia's FLAME model puts it at about {yas} years old, {kiyas}.") + " " + r.choice([
        L(dil, "Yıldız yaşı doğrudan ölçülemez; sıcaklık ve parlaklık evrim modelleriyle karşılaştırılır, bu yüzden hata payı genelde bir-iki milyar yıldır.", "A star's age can't be measured directly; temperature and luminosity are compared with evolution models, so the uncertainty is usually a billion years or two."),
        L(dil, "Anakoldaki yıldızlarda yaş tahmini zordur, çünkü yıldız uzun süre pek değişmez.", "Ages are hard for main-sequence stars, because they barely change for a long time."),
    ])


def c_omur(k, dil, r):
    m = k["mass"]
    t_ms = 10.0 * m ** -2.5
    tt = L(dil, f"{kaba(t_ms * 1e9, dil)} yıl", f"{kaba(t_ms * 1e9, dil)} years")
    t = L(dil, f"Kütlesi {n(m, dil)} Güneş kütlesi. Anakol ömrü kabaca 10 milyar yıl × kütle^−2,5 ile ölçeklenir: bu yıldız için yaklaşık {tt} (≈, kaba hesap).",
          f"Its mass is {n(m, dil)} solar masses. Main-sequence lifetime scales roughly as 10 billion years × mass^−2.5: for this star about {tt} (≈, rough estimate).")
    if k.get("age"):
        kalan = t_ms - k["age"]
        if kalan > 0:
            t += L(dil, f" FLAME yaşı {n(k['age'], dil, 1)} milyar yıl olduğuna göre önünde kabaca {kaba(kalan * 1e9, dil)} yıl var.", f" With a FLAME age of {n(k['age'], dil, 1)} billion years, it has roughly {kaba(kalan * 1e9, dil)} years left.")
    return t + " " + L(dil, "Güneş'in toplam anakol ömrü 10 milyar yıl civarı; hafif yıldızlar çok daha uzun yaşar.", "The Sun's main-sequence life is about 10 billion years; lighter stars live far longer.")


def c_kader(k, dil, r):
    m = k["mass"]
    if m < 0.5:
        son = L(dil, "Bu kadar hafif bir yıldız patlamaz. Yakıtını trilyonlarca yıl boyunca yavaşça yakar ve sonunda sessizce bir beyaz cüceye dönüşür; evren henüz bunu görecek kadar yaşlı değil.",
                "A star this light won't explode. It burns its fuel slowly over trillions of years and eventually fades into a white dwarf; the universe isn't old enough yet for any to have done so.")
    elif m < 8:
        son = L(dil, "Patlamaz. Hidrojeni bitince kırmızı deve dönüşür, dış katmanlarını bir gezegenimsi bulutsu olarak savurur ve geride bir beyaz cüce kalır. Güneş'i de aynı son bekliyor.",
                "It won't explode. When its hydrogen runs out it becomes a red giant, sheds its outer layers as a planetary nebula and leaves a white dwarf behind. The same fate awaits the Sun.")
    else:
        son = L(dil, "Evet, bu kütlede bir yıldız ömrünün sonunda büyük olasılıkla süpernova olarak patlar ve geride bir nötron yıldızı ya da karadelik bırakır.",
                "Yes, a star this massive will most likely end as a supernova, leaving a neutron star or a black hole behind.")
    return L(dil, f"Kütlesi yaklaşık {n(m, dil)} Güneş kütlesi. ", f"Its mass is about {n(m, dil)} solar masses. ") + son + L(dil, " Sınır kabaca 8 Güneş kütlesidir.", " The dividing line is roughly 8 solar masses.")


def c_dikine_hiz(k, dil, r):
    v = k["rv"]
    yon = L(dil, "bize yaklaşıyor" if v < 0 else "bizden uzaklaşıyor", "approaching us" if v < 0 else "moving away from us")
    t = L(dil, f"Gaia RVS'nin ölçtüğü dikine hız {n(v, dil, 1)} km/s: yıldız saniyede {n(abs(v), dil, 1)} km hızla {yon}.",
          f"The radial velocity measured by Gaia RVS is {n(v, dil, 1)} km/s: the star is {yon} at {n(abs(v), dil, 1)} km per second.")
    if abs(v) > 100:
        t += L(dil, " Bu, Güneş komşuluğu için yüksek bir hız; galaksinin halo bölgesinden geçen yaşlı bir yıldız olabilir.", " That is fast for the solar neighbourhood; it may be an old star passing through from the galactic halo.")
    t += " " + L(dil, "Hız, tayf çizgilerinin Doppler kaymasından ölçülür: yaklaşan yıldızın çizgileri maviye, uzaklaşanınki kırmızıya kayar.", "It is measured from the Doppler shift of spectral lines: an approaching star's lines shift blue, a receding one's red.")
    if v < 0 and r.random() < 0.5:
        t += L(dil, " Yaklaşması çarpışma anlamına gelmez; yıldızlar arası boşluk çok büyüktür ve yıldız aynı zamanda yana doğru da hareket eder.", " Approaching doesn't mean a collision; space between stars is vast and the star is also moving sideways.")
    return t


def ozh(k):
    return math.hypot(k["pmra"], k["pmdec"])


def c_ozhareket(k, dil, r):
    mu = ozh(k)
    t = L(dil, f"Gaia'nın ölçtüğü öz hareket yılda yaklaşık {n(mu, dil, 1)} miliyay saniyesi (sağ açıklıkta {n(k['pmra'], dil, 1)}, dik açıklıkta {n(k['pmdec'], dil, 1)} mas/yıl).",
          f"Gaia measured a proper motion of about {n(mu, dil, 1)} milliarcseconds per year ({n(k['pmra'], dil, 1)} in RA, {n(k['pmdec'], dil, 1)} in Dec, mas/yr).")
    if mu > 0:
        yil = 1.8e6 / mu  # Ay çapı ≈ 1800 arcsec
        t += L(dil, f" Bu hızla gökte bir Ay çapı kadar yer değiştirmesi yaklaşık {kaba(yil, dil)} yıl sürer (≈).", f" At that rate it would take about {kaba(yil, dil)} years to move one Moon-width across the sky (≈).")
    return t + " " + L(dil, "Yani gözle fark edilmez; takımyıldızların şekli insan ömrü boyunca değişmez.", "So it can't be noticed by eye; constellation shapes don't change over a human lifetime.")


def c_teget(k, dil, r):
    mu = ozh(k)
    pc = kart_alan(k, "d.dist_pc")
    vt = 4.74 * mu / 1000 * pc
    t = L(dil, f"Öz hareketi yılda {n(mu, dil, 1)} mas, uzaklığı {n(pc, dil, 0)} parsek. Teğet hız ≈ 4,74 × öz hareket (″/yıl) × uzaklık (pc) = yaklaşık {n(vt, dil, 0)} km/s (hesap).",
          f"Its proper motion is {n(mu, dil, 1)} mas/yr and its distance {n(pc, dil, 0)} parsecs. Tangential velocity ≈ 4.74 × proper motion (″/yr) × distance (pc) = about {n(vt, dil, 0)} km/s (calculated).")
    t += " " + L(dil, "Güneş komşuluğundaki yıldızlar bize göre tipik olarak birkaç on km/s ile hareket eder; " + ("bu yıldız belirgin şekilde hızlı, halo yıldızı olabilir." if vt > 150 else "bu yıldız o aralıkta." if vt > 5 else "bu yıldız bize göre neredeyse yan yana gidiyor."),
                    "Nearby stars typically move at a few tens of km/s relative to us; " + ("this one is clearly fast and may be a halo star." if vt > 150 else "this one is in that range." if vt > 5 else "this one is barely moving relative to us."))
    if k.get("rv") is not None:
        v3 = math.hypot(vt, k["rv"])
        t += L(dil, f" Dikine hız ({n(k['rv'], dil, 1)} km/s) ile birleştirince uzaydaki toplam hız yaklaşık {n(v3, dil, 0)} km/s.", f" Combined with the radial velocity ({n(k['rv'], dil, 1)} km/s), its total space velocity is about {n(v3, dil, 0)} km/s.")
    return t


def c_cift(k, dil, r):
    ru = k["ruwe"]
    nss = k.get("nss")
    if nss:
        t = L(dil, "Evet, Gaia bu yıldızı çoklu sistem kataloğunda (non_single_star) işaretlemiş: bir eşi olduğuna dair doğrudan bir çözüm var.", "Yes, Gaia flagged this star in its multiple-star catalogue (non_single_star): there is a direct solution pointing to a companion.")
    elif ru > 1.4:
        t = L(dil, f"Olabilir: RUWE değeri {n(ru, dil)}. 1,4'ün üstü, Gaia'nın tek yıldız varsayan konum çözümünün iyi oturmadığını gösterir; en sık nedeni görünmeyen bir eşin yıldızı sallamasıdır.",
              f"Possibly: its RUWE is {n(ru, dil)}. Above 1.4 means Gaia's single-star position fit is poor, and the most common reason is an unseen companion tugging the star.")
    else:
        t = L(dil, f"Gaia'nın verisinde bir eşe işaret yok: RUWE {n(ru, dil)}, yani tek yıldız çözümü iyi oturuyor (sınır 1,4).",
              f"Gaia's data shows no sign of a companion: RUWE is {n(ru, dil)}, so the single-star fit is good (the threshold is 1.4).")
        t += " " + L(dil, "Bu, eşi olmadığını kanıtlamaz; çok sönük ya da çok uzak bir eş bu ölçümde iz bırakmayabilir.", "That doesn't prove it is alone; a very faint or wide companion might leave no trace in this measurement.")
    return t + " " + L(dil, "Samanyolu'ndaki Güneş benzeri yıldızların yaklaşık yarısı çift ya da çoklu sistemlerde yaşar.", "About half of Sun-like stars in the Milky Way live in binary or multiple systems.")


def c_degisen(k, dil, r):
    return L(dil, "Evet, Gaia bu yıldızın parlaklığında değişim saptamış ve onu değişen yıldız olarak işaretlemiş.", "Yes, Gaia detected changes in this star's brightness and flagged it as variable.") + " " + r.choice([
        L(dil, "Kart değişimin türünü söylemiyor; atım yapan bir yıldız, örten bir çift ya da lekeli, dönen bir yıldız olabilir.", "The card doesn't say what kind; it could be a pulsating star, an eclipsing binary or a spotted, rotating star."),
        L(dil, "Değişimin nedenini anlamak için ışık eğrisine, yani parlaklığın zamanla nasıl değiştiğine bakmak gerekir; kartta bu yok.", "Working out the cause needs the light curve, how brightness changes over time, and that isn't on the card."),
    ])


def c_metal(k, dil, r):
    mh = k["mh"]
    yorum = L(dil, "Güneş'ten belirgin metal fakiri; muhtemelen eski bir yıldız nesline ait." if mh < -0.5 else "Güneş'ten biraz metal fakiri." if mh < -0.1 else "Güneş'ten metalce zengin." if mh > 0.1 else "Güneş'e çok yakın bir kimya.",
               "clearly metal-poor compared with the Sun, probably from an older generation of stars." if mh < -0.5 else "slightly metal-poor compared with the Sun." if mh < -0.1 else "metal-rich compared with the Sun." if mh > 0.1 else "a chemistry very close to the Sun's.")
    kat = 10 ** mh
    return L(dil, f"Gaia RVS tayfından ölçülen metal bolluğu [M/H] = {n(mh, dil, 2)}: {yorum} Bu ölçek logaritmik; ağır element oranı Güneş'inkinin yaklaşık {n(kat, dil)} katı (≈).",
             f"The metallicity measured from Gaia's RVS spectrum is [M/H] = {n(mh, dil, 2)}: {yorum} The scale is logarithmic; the heavy-element share is about {n(kat, dil)} times the Sun's (≈).") + " " + L(dil,
             "Astronomide helyumdan ağır her elemente metal denir.", "In astronomy, every element heavier than helium counts as a metal.")


def c_konum(k, dil, r):
    ra, dec = k["ra"], k["dec"]
    h = ra / 15
    hh, mm = int(h), int(round((h - int(h)) * 60))
    if mm == 60:
        hh, mm = hh + 1, 0
    yari = L(dil, "kuzeyinde" if dec >= 0 else "güneyinde", "north" if dec >= 0 else "south")
    t = L(dil, f"Sağ açıklık {n(ra, dil, 3)}° (yaklaşık {hh} sa {mm} dk), dik açıklık {n(dec, dil, 3)}°: gök ekvatorunun {yari}.",
          f"Right ascension {n(ra, dil, 3)}° (about {hh}h {mm}m), declination {n(dec, dil, 3)}°: {yari} of the celestial equator.")
    if dec < -50:
        t += L(dil, " Bu kadar güneyde olduğu için Türkiye ve Avrupa'dan görülmez ya da ufkun hemen üstünde kalır.", " This far south it can't be seen from Turkey or Europe, or it hugs the horizon.")
    elif dec > 50:
        t += L(dil, " Kuzey yarımküreden kolay gözlenir; güney yarımkürenin büyük bölümünden görülmez.", " It is easy from the northern hemisphere but out of sight for most of the southern hemisphere.")
    if k.get("con"):
        t += L(dil, f" {CON_TR.get(k['con'], k['con'])} takımyıldızının içinde kalıyor.", f" It lies within {CON_EN.get(k['con'], k['con'])}.")
    return t


def c_takimyildiz(k, dil, r):
    c = k["con"]
    return L(dil, f"{CON_TR.get(c, c)} ({c}) takımyıldızında.", f"It is in {CON_EN.get(c, c)} ({c}).") + " " + r.choice([
        L(dil, "Takımyıldız, gökyüzünün IAU tarafından sınırları çizilmiş 88 bölgesinden biri; içindeki yıldızlar birbirine yakın olmak zorunda değil, sadece aynı yönde görünürler.", "A constellation is one of 88 regions of the sky with boundaries set by the IAU; its stars needn't be near each other, they just lie in the same direction."),
        L(dil, "Bu yıldız o takımyıldızın tanıdık şeklini oluşturan parlak yıldızlardan biri değil; sadece o bölgenin sınırları içinde.", "This star isn't one of the bright ones that make the constellation's familiar shape; it just falls within that region's boundaries."),
    ])


def c_kimlik(k, dil, r):
    return L(dil, f"Bu yıldızın özel bir adı yok; Gaia DR3 kataloğundaki kimliği {k['gaia']}.", f"This star has no proper name; its Gaia DR3 catalogue ID is {k['gaia']}.") + " " + r.choice([
        L(dil, "Gaia 1,8 milyar kaynak ölçtü; özel adı olan yıldızlar birkaç yüz tane, geri kalanlar numarayla anılır.", "Gaia measured 1.8 billion sources; only a few hundred stars have proper names, the rest go by numbers."),
        L(dil, "Numara uzun, çünkü içinde yıldızın gökteki konumu da kodlanmış (HEALPix bölgesi).", "The number is long because it encodes the star's position on the sky (its HEALPix region)."),
        L(dil, f"Bu numarayla SIMBAD ya da ESA'nın Gaia arşivinde 'Gaia DR3 {k['gaia']}' diye arayabilirsin.", f"You can look it up in SIMBAD or ESA's Gaia archive as 'Gaia DR3 {k['gaia']}'."),
    ])


def c_kaynak(k, dil, r):
    kaynaklar = [L(dil, "konum, parlaklık, renk ve paralaks Gaia'nın doğrudan ölçümleri", "position, brightness, colour and parallax are Gaia's direct measurements")]
    if k.get("teff") or k.get("logg"):
        kaynaklar.append(L(dil, "sıcaklık ve yüzey çekimi Gaia'nın düşük çözünürlüklü tayfından (GSP-Phot)", "temperature and surface gravity come from Gaia's low-resolution spectra (GSP-Phot)"))
    if k.get("mass") or k.get("age") or k.get("rad") or k.get("lumf"):
        kaynaklar.append(L(dil, "yarıçap, ışınım, kütle ve yaş Gaia'nın FLAME evrim modelinden", "radius, luminosity, mass and age come from Gaia's FLAME evolution model"))
    if k.get("rv") is not None or k.get("mh") is not None:
        kaynaklar.append(L(dil, "dikine hız ve metal bolluğu Gaia'nın RVS tayfölçerinden", "radial velocity and metallicity come from Gaia's RVS spectrometer"))
    return L(dil, "Bu kartın tamamı ESA'nın Gaia uydusunun 3. veri sürümünden (Gaia DR3, 2022): ", "Everything on this card comes from ESA's Gaia satellite, Data Release 3 (2022): ") + "; ".join(kaynaklar) + ". " + L(dil,
        f"Kendin doğrulamak istersen ESA Gaia arşivinde {k['gaia']} numarasını arayabilirsin.", f"To check it yourself, search for {k['gaia']} in ESA's Gaia archive.")


def c_tahmin_mi(k, dil, r):
    olc = [a for x, a in (("g", L(dil, "parlaklık", "brightness")), ("bprp", L(dil, "renk", "colour")), ("plx", L(dil, "paralaks", "parallax")), ("rv", L(dil, "dikine hız", "radial velocity")), ("pmra", L(dil, "öz hareket", "proper motion"))) if k.get(x) is not None]
    mod = [a for x, a in (("teff", L(dil, "sıcaklık", "temperature")), ("logg", L(dil, "yüzey çekimi", "surface gravity")), ("rad", L(dil, "yarıçap", "radius")), ("lumf", L(dil, "ışınım", "luminosity")), ("mass", L(dil, "kütle", "mass")), ("age", L(dil, "yaş", "age"))) if k.get(x) is not None]
    t = L(dil, f"Doğrudan ölçülenler: {', '.join(olc)}.", f"Measured directly: {', '.join(olc)}.")
    if mod:
        t += L(dil, f" Modelden gelenler: {', '.join(mod)}; bunlar Gaia'nın tayf ve parlaklık verisini fizik modellerine (GSP-Phot, FLAME) oturtarak bulunur ve daha belirsizdir.",
               f" Model-based: {', '.join(mod)}; these come from fitting Gaia's spectra and brightness to physical models (GSP-Phot, FLAME) and are less certain.")
    if kart_alan(k, "d.dist_ly"):
        t += L(dil, " Uzaklık ise paralakstan hesaplanır.", " The distance is calculated from the parallax.")
    return t


def c_gunes_kiyas(k, dil, r):
    t, rad = k["teff"], k["rad"]
    s = L(dil, f"Sıcaklık: {n(t, dil, 0)} K, Güneş 5.772 K. Yarıçap: Güneş'in {n(rad, dil)} katı.", f"Temperature: {n(t, dil, 0)} K vs the Sun's 5,772 K. Radius: {n(rad, dil)} times the Sun's.")
    if k.get("lumf"):
        s += L(dil, f" Işınım: Güneş'in {n(k['lumf'], dil)} katı.", f" Luminosity: {n(k['lumf'], dil)} times the Sun's.")
    if k.get("mass"):
        s += L(dil, f" Kütle: {n(k['mass'], dil)} Güneş.", f" Mass: {n(k['mass'], dil)} Suns.")
    ozet = L(dil, "Kısacası Güneş'ten " + ("büyük ve " if rad > 1.15 else "küçük ve " if rad < 0.85 else "benzer boyda ve ") + ("sıcak." if t > 5972 else "serin." if t < 5572 else "benzer sıcaklıkta."),
             "In short, " + ("bigger and " if rad > 1.15 else "smaller and " if rad < 0.85 else "about the same size and ") + ("hotter than the Sun." if t > 5972 else "cooler than the Sun." if t < 5572 else "about as hot as the Sun."))
    return s + " " + ozet


CEVAP = {
    "anlat": c_anlat, "uzaklik": c_uzaklik, "isik_yolu": c_isik_yolu, "yolculuk": c_yolculuk, "km_uzaklik": c_km_uzaklik,
    "paralaks": c_paralaks, "olcum_guven": c_olcum_guven, "parlaklik": c_parlaklik, "gorunurluk": c_gorunurluk,
    "mutlak_parlaklik": c_mutlak, "sicaklik": c_sicaklik, "renk": c_renk, "tepe_dalga": c_tepe, "tayf": c_tayf,
    "evre": c_evre, "dev_mi": c_dev_mi, "gunes_benzeri": c_gunes_benzeri, "yuzey_cekimi": c_yuzey_cekimi,
    "yaricap": c_yaricap, "hacim": c_hacim, "kutle": c_kutle, "yogunluk": c_yogunluk, "isinim": c_isinim,
    "yasanabilir": c_yasanabilir, "yas": c_yas, "omur": c_omur, "kader": c_kader, "dikine_hiz": c_dikine_hiz,
    "ozhareket": c_ozhareket, "teget_hiz": c_teget, "cift": c_cift, "degisen": c_degisen, "metal": c_metal,
    "konum": c_konum, "takimyildiz": c_takimyildiz, "kimlik": c_kimlik, "kaynak": c_kaynak, "tahmin_mi": c_tahmin_mi,
    "gunes_kiyas": c_gunes_kiyas,
}

# ---------------------------------------------------------------- eksik alan
# Alan yoksa: ne eksik, neden olmayabilir, genel olarak nasıl ölçülür. Sayı yok.
EKSIK = {
    "d.dist_ly": ("Bu kartta güvenilir bir uzaklık yok: ya paralaks hiç ölçülmemiş ya da hata payı değerin %20'sinden büyük, o yüzden uzaklık yazılmamış. Uzaklık normalde paralakstan, yıldızın yıl içindeki küçük konum kaymasından bulunur.",
                  "This card has no reliable distance: either the parallax wasn't measured or its error is over 20% of the value, so no distance was written. Distance normally comes from parallax, the star's small yearly shift on the sky."),
    "plx": ("Kartta paralaks ölçümü yok; Gaia bazı kaynaklar için yalnızca konum ve parlaklık verir (iki parametreli çözüm).", "There's no parallax on the card; for some sources Gaia gives only position and brightness (a two-parameter solution)."),
    "g": ("Kartta parlaklık değeri yok.", "The card has no brightness value."),
    "teff": ("Kartta bu yıldızın sıcaklığı yok. Gaia sıcaklığı düşük çözünürlüklü tayftan (GSP-Phot) çıkarır; tayfı yeterince iyi olmayan yıldızlarda bu değer verilmez.",
             "The card has no temperature for this star. Gaia derives temperature from its low-resolution spectra (GSP-Phot), and leaves it out when the spectrum isn't good enough."),
    "d.cls": ("Kartta tayf türü yok, sıcaklık da olmadığı için türünü çıkaramıyorum. Tayf türü yüzey sıcaklığına göre O, B, A, F, G, K, M diye verilir.",
              "The card has no spectral type, and with no temperature either I can't work it out. Spectral type follows surface temperature: O, B, A, F, G, K, M."),
    "d.lum_class": ("Kartta yüzey çekimi (log g) yok, o yüzden yıldızın cüce mi dev mi olduğunu söyleyemem. Bu ayrım normalde yüzey çekiminden ya da gerçek parlaklıktan yapılır.",
                    "The card has no surface gravity (log g), so I can't tell whether it's a dwarf or a giant. That split is normally made from surface gravity or true luminosity."),
    "logg": ("Kartta yüzey çekimi (log g) yok.", "The card has no surface gravity (log g)."),
    "rad": ("Kartta yarıçap yok. Gaia yarıçapı FLAME modeliyle, ışınım ve sıcaklıktan hesaplar; bu yıldız için o hesap yapılmamış.", "The card has no radius. Gaia computes radius with its FLAME model from luminosity and temperature, and that wasn't done for this star."),
    "mass": ("Kartta kütle yok. Kütle doğrudan ölçülemez; Gaia'nın FLAME modeli yalnızca belli yıldız türleri için kütle verir.", "The card has no mass. Mass can't be measured directly, and Gaia's FLAME model only gives it for certain kinds of star."),
    "lumf": ("Kartta ışınım gücü yok. Bunun için iyi bir uzaklık ve parlaklık gerekir; Gaia'nın FLAME modeli bu yıldız için hesaplamamış.", "The card has no luminosity. It needs a good distance and brightness, and Gaia's FLAME model didn't compute it for this star."),
    "age": ("Kartta yaş yok. Yıldız yaşı yalnızca modelden tahmin edilir ve Gaia bunu ancak evrim izlerinin iyi ayrıştığı yıldızlar için verir; çok belirsiz yaşlar temizlikte atıldı.",
            "The card has no age. Stellar ages are only model estimates, and Gaia gives them only where evolution tracks separate well; very uncertain ages were dropped in cleaning."),
    "rv": ("Kartta dikine hız yok. Gaia bunu yalnızca yeterince parlak yıldızlar için (genelde G < 15) RVS tayfölçeriyle ölçebildi.", "The card has no radial velocity. Gaia measured it only for bright enough stars (usually G < 15) with its RVS spectrometer."),
    "pmra": ("Kartta öz hareket yok.", "The card has no proper motion."),
    "ruwe": ("Kartta RUWE ya da çoklu sistem bilgisi yok, o yüzden eşi olup olmadığına dair bir şey söyleyemem.", "The card has no RUWE or multiplicity info, so I can't say anything about a companion."),
    "var": ("Kartta değişkenlik işareti yok. Bu, yıldızın kesin olarak sabit olduğu anlamına gelmez; Gaia yalnızca belirgin değişimleri işaretledi.", "There's no variability flag on the card. That doesn't prove the star is steady; Gaia only flagged clear variations."),
    "mh": ("Kartta metal bolluğu yok. Gaia bunu yalnızca RVS tayfı yeterince iyi olan parlak yıldızlarda güvenilir ölçebildi; fotometrik tahmin güvenilmez olduğu için karta konmadı.",
           "The card has no metallicity. Gaia measured it reliably only for bright stars with good RVS spectra; the photometric estimate was left off because it isn't reliable."),
    "con": ("Kartta takımyıldız yazmıyor; ama koordinatlarından bulunabilir.", "The card doesn't give a constellation, though it can be found from the coordinates."),
    "ra": ("Kartta koordinat yok.", "The card has no coordinates."),
    "d.dist_pc": ("Bunun için uzaklık gerekiyor, kartta güvenilir bir uzaklık yok.", "That needs a distance, and the card has no reliable one."),
    "__yok__": ("Kart gezegenler hakkında bir şey söylemiyor; burada yalnızca Gaia'nın yıldız ölçümleri var. Gezegenler çoğunlukla yıldızın önünden geçerken ışığını azaltmalarından (geçiş) ya da yıldızı çekip sallamalarından (dikine hız) bulunur; bilinen bir gezegeni olup olmadığını ötegezegen kataloglarında aramak gerekir.",
                "The card says nothing about planets; it only holds Gaia's measurements of the star. Planets are mostly found when they dim the star by passing in front (transits) or tug it back and forth (radial velocity); you'd need to check an exoplanet catalogue for any known planets."),
}


ESDEGER = {"eplx": "plx", "pmdec": "pmra", "dec": "ra"}


def eksik_alan(konu, k):
    if konu == "omur" and kart_alan(k, "d.lum_class") not in (None, "V"):
        return "__omur_dev__"
    for a in GEREK[konu]:
        if kart_alan(k, a) is None:
            return ESDEGER.get(a, a)
    return None


def eksik_cevap(konu, k, dil, r):
    a = eksik_alan(konu, k)
    if a == "__omur_dev__":
        return L(dil, "Bu yıldız anakolu çoktan terk etmiş, yani hidrojen yakma evresi bitmiş; basit ömür formülü ona uymaz. Kalan ömrü artık helyum yakma gibi daha kısa evrelere bağlı ve kart bunun süresini vermiyor.",
                 "This star has already left the main sequence, so its hydrogen-burning phase is over and the simple lifetime formula doesn't apply. What's left depends on shorter phases such as helium burning, and the card gives no timescale for that.")
    if a == "d.cls" and k.get("bprp") is not None:
        return L(dil, f"Kartta tayf türü ya da sıcaklık yok. Yalnızca Gaia rengi var (BP−RP = {n(k['bprp'], dil)}); renk yıldızlar arası tozdan da etkilendiği için türü bundan güvenle çıkaramam.",
                 f"The card has no spectral type or temperature. There's only Gaia's colour (BP−RP = {n(k['bprp'], dil)}), and since dust also reddens stars I can't infer the type from it safely.")
    tr, en = EKSIK.get(a, ("Kartta bu soruyu cevaplayacak bilgi yok.", "The card doesn't have what's needed to answer this."))
    return L(dil, tr, en)
