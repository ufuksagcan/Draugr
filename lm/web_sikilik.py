"""Web sayfaları için sıkı temizlik (İngilizce): kara liste, sözde bilim, astroloji, spam, gezinti satırları.

FineWeb-Edu örneğinde (144 bin sayfa, 26 Ara 2026) elle incelenerek ayarlandı. Takımyıldız adları (Leo, Virgo...)
tek başına astroloji sayılmaz; "UFO" yalnız alan adında kara listedir (howstuffworks gibi sayfalar kalır).
Anahtar kelime şartı varsayılan kapalı (DRAUGR_TERIM_SARTI=1 ile açılır).
"""
import os
import re
SOZDE_EN = re.compile(r"\b(UFOs?|Nibiru|Planet X|Anunnaki|ancient aliens?|flat[- ]earth(ers?)?|reptilians?|"
                      r"electric universe|plasma cosmology|hollow earth|chemtrails?|moon landing (hoax|was faked)|"
                      r"crystal healing|lightworkers?|starseeds?|chakras?|aliens? (built|visited)|"
                      r"young[- ]earth|creation science|intelligent design|SCP[- ]\d+|Illuminati)\b", re.I)
ASTRO_CEKIRDEK = re.compile(r"\b(horoscopes?|zodiac signs?|astrolog\w*|natal charts?|birth charts?|tarot|sun signs?|"
                            r"moon signs?|rising signs?|ascendant sign|your (sign|stars)|retrograde (season|survival))\b", re.I)
BURC = re.compile(r"\b(Aries|Taurus|Gemini|Cancer|Leo|Virgo|Libra|Scorpio|Sagittarius|Capricorn|Aquarius|Pisces)\b")
KARA_YOL = re.compile(r"astrolog|horoscope|zodiac|tarot", re.I)
SPAM = re.compile(r"\b(click here|buy now|order now|free shipping|coupon|discount code|promo code|add to cart|casino|"
                  r"viagra|cialis|payday loans?|weight loss|forex|crypto(currency)? (trading|signals)|essay writing|"
                  r"write my essay|best price|limited time offer|affiliate links?|sponsored post|"
                  r"subscribe to our newsletter|follow us on|sign up for our)\b", re.I)
KARA_ALAN = re.compile(r"waset\.org|omicsonline|libertariannews|thunderbolts\.info|holoscience|electric-?universe|"
                       r"electric-cosmos|plasma-?universe|astrolog|horoscope|zodiac|tarot|psychic|disclose\.tv|zetatalk|siderealtimes|viewzone|godlikeproductions|(?<![a-z])ufos?(?![a-z])|ancient-?aliens|"
                       r"astrolog|horoscope|zodiac|tarot|beforeitsnews|naturalnews|infowars|disclose\.tv", re.I)
GEZINTI = re.compile(r"^\s*(skip to (main )?content|menu|home|search|log ?in|sign (in|up)|share( this)?( on \w+)?|"
                     r"tweet|pin it|email|print|related (posts|articles|stories)|you may also like|read more|"
                     r"leave a (comment|reply)|comments?( \(\d+\))?|tags?:.*|categories:.*|posted (in|by|on) .*|"
                     r"previous( post)?|next( post)?|advertisement|this website uses cookies.*|accept( all)? cookies.*|"
                     r"all rights reserved.*|copyright ©.*|© \d{4}.*|\[/?caption.*\]|\d+ (likes?|shares?|comments?))\s*$",
                     re.I | re.M)
TERIMLER = [re.compile(p, re.I) for p in [
    r"\bgalax", r"\bnebula", r"\bexoplanet", r"\bplanet", r"\bsupernova", r"\bblack holes?\b", r"\bpulsar", r"\btelescope",
    r"\bobservator", r"\bastronom", r"\bastrophysic", r"\bcosmolog", r"\blight[- ]years?\b", r"\bparsecs?\b",
    r"\bsolar system\b", r"\basteroid", r"\bcomet", r"\borbit", r"\bmilky way\b", r"\bstar clusters?\b",
    r"\bwhite dwarf", r"\bneutron star", r"\bred giant", r"\bmain[- ]sequence\b", r"\bluminosit", r"\bquasar",
    r"\bredshift", r"\bsolar mass", r"\bstellar\b", r"\bstars?\b", r"\bmoons?\b", r"\bsun\b", r"\bspacecraft\b",
    r"\bNASA\b|\bESA\b|\bESO\b", r"\bHubble\b|\bJWST\b|\bWebb\b", r"\bmeteor", r"\beclipse", r"\bdark matter\b",
    r"\bbig bang\b", r"\bgravitational waves?\b", r"\binterstellar\b", r"\bspectr(um|a|oscop)", r"\bconstellation",
    r"\bJupiter\b|\bSaturn\b|\bMars\b|\bVenus\b|\bMercury\b|\bNeptune\b|\bUranus\b|\bPluto\b"]]


TERIM_SARTI = os.environ.get("DRAUGR_TERIM_SARTI", "0") == "1"


def sikilik(metin, url=""):
    """Sıkı süzgeç: (neden, temiz_metin). neden boşsa tutulur."""
    from urllib.parse import urlparse
    u = url or ""
    alan = urlparse(u).netloc
    if KARA_ALAN.search(alan) or KARA_YOL.search(u):
        return "kara_liste", None
    bas = metin[:600]
    sz = len(set(m.group(0).lower() for m in SOZDE_EN.finditer(metin[:5000])))
    if sz >= 2 or (SOZDE_EN.search(bas[:200]) and len(list(SOZDE_EN.finditer(metin))) >= 3):
        return "sozde_bilim", None
    cek = len(set(m.group(0).lower() for m in ASTRO_CEKIRDEK.finditer(metin[:5000])))
    if cek >= 2 and (cek >= 3 or len(set(BURC.findall(metin[:5000]))) >= 3):
        return "astroloji", None
    if len(set(m.group(0).lower() for m in SPAM.finditer(metin))) >= 2:
        return "spam", None
    t = GEZINTI.sub("", metin)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    if len(t) < 400:
        return "kisa", None
    if not TERIM_SARTI:
        return "", t
    farkli = sum(1 for p in TERIMLER if p.search(t[:4000]))
    if farkli < 4:
        return "az_terim", None
    n_kelime = max(1, len(t.split()))
    yogunluk = sum(len(p.findall(t)) for p in TERIMLER) / n_kelime * 1000
    if yogunluk < 8:
        return "dusuk_yogunluk", None
    return "", t
