"""Kart bilgisini DOĞRU veriyor mu? Modelin kendi cevabı; hazır cevap, kod cevabı, yeniden deneme yok.

Gereken bilgi kartta VARSA her cevap şu dördünden biridir (net puan = doğru − yanlış):
  dogru    +1, gereken değer/yargı cevapta ve cevap kartla çelişmiyor
  yanlis   −1 (ceza), değer yanlış ya da yargı kartla çelişiyor (2 Güneş yarıçapına "Güneş'ten küçük" gibi)
  kacamak  0, "kartta yok / söyleyemem" (bilgi kartta olduğu halde)
  ilgisiz  0, sorulan bilgiyi vermeyen başka cevap
Gereken bilgi kartta YOKSA cevap puana girmez, ayrı sayılır.

Üç soru takımı: test (test setinin soruları), yeni (eğitim şablonlarında olmayan sorular),
yabanci (yeni sorular + başka bir uygulamanın kartı: alan adları farklı).

    python lm/kart_olc.py --model model_sohbet.pt --sp model/draugr_sp.model --test test_kartli.jsonl --cikti cevaplar.jsonl
    python lm/kart_olc.py --referans --test test_kartli.jsonl      # model yok: şablon cevapların puanı (ölçümün sınaması)
"""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

KOK = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [KOK, os.path.join(KOK, "..", "data")]
from verify import check_numbers, numbers  # noqa: E402

KACAMAK = re.compile(r"\bcard (has no|gives no|doesn't|does not|says nothing|lacks)|\bno (reliable )?(distance|temperature|radius|mass|age|"
                     r"luminosity|metallicity|radial velocity|spectral type|colou?r)\b|\b(can't|cannot|can not|couldn't|unable to) "
                     r"(say|tell|answer|determine|give|provide|produce)|not (on|in) the card|isn't on the card|I can only talk", re.I)
# konu: kartta gereken alanlar (biri yeter; dikkat: "derived" içindekiler d. ile)
GEREK = {"sicaklik": ["teff"], "uzaklik": ["d.dist_ly", "d.dist_pc"], "isik_yolu": ["d.dist_ly"], "yaricap": ["rad"],
         "kutle": ["mass"], "yas": ["age"], "isinim": ["lumf"], "yuzey_cekimi": ["logg"], "paralaks": ["plx"],
         "parlaklik": ["g"], "gorunurluk": ["g"], "dikine_hiz": ["rv"], "metal": ["mh"], "konum": ["ra"], "cift": ["ruwe"],
         "kimlik": ["gaia"], "tayf": ["sp", "d.cls"], "takimyildiz": ["con"], "renk": ["d.cls", "sp"],
         "dev_mi": ["logg"], "evre": ["logg"], "gunes_kiyas": ["rad", "teff"], "gunes_benzeri": ["teff"], "kader": ["mass"]}
RENK = {"O": "blue", "B": "blue", "A": "white|blue", "F": "white", "G": "yellow|white", "K": "orange", "M": "red|orange"}
# Eğitim şablonlarında geçmeyen sorular
YENI = {
    "sicaklik": ["Give me the temperature in kelvin.", "Roughly what temperature is the photosphere?"],
    "uzaklik": ["What's the distance to this object?", "Distance in light-years, please."],
    "isik_yolu": ["How old is the light we receive from it today?"],
    "yaricap": ["What is its radius in solar units?", "Is it larger than the Sun?"],
    "kutle": ["How many solar masses?", "Does it have more mass than the Sun?"],
    "yas": ["Give the estimated age.", "Is it older than the Sun?"],
    "isinim": ["How luminous is it compared to the Sun?"],
    "yuzey_cekimi": ["What's the log g value?"],
    "paralaks": ["Tell me the measured parallax."],
    "parlaklik": ["What is the G magnitude?"],
    "dikine_hiz": ["Is it approaching or receding, and how fast?"],
    "metal": ["What's its [M/H]?"],
    "konum": ["Give its sky coordinates."],
    "tayf": ["Which spectral class does it belong to?"],
    "takimyildiz": ["In which constellation is it located?"],
    "renk": ["Describe its colour in one sentence."],
    "dev_mi": ["Giant or dwarf?"],
    "gunes_kiyas": ["Is it hotter than the Sun?"],
}
YABANCI_AD = {"gaia": "source_id", "con": "constellation", "ra": "ra_deg", "dec": "dec_deg", "g": "g_magnitude", "bprp": "bp_rp_color",
              "plx": "parallax_mas", "eplx": "parallax_error_mas", "rv": "radial_velocity_km_s", "teff": "temperature_K",
              "logg": "surface_gravity_log_g", "rad": "radius_solar", "lumf": "luminosity_solar", "mass": "mass_solar",
              "age": "age_gyr", "mh": "metallicity_m_h", "sp": "spectral_type", "ruwe": "ruwe"}


def yabanci_kart(f):
    k = {ad: f[a] for a, ad in YABANCI_AD.items() if f.get(a) is not None}
    d = f.get("derived", {})
    for a, ad in (("dist_ly", "distance_light_years"), ("dist_pc", "distance_parsec"), ("cls", "spectral_class")):
        if d.get(a) is not None:
            k[ad] = d[a]
    return json.dumps(k, ensure_ascii=False)


def al(f, a):
    return f.get("derived", {}).get(a[2:]) if a.startswith("d.") else f.get(a)


def var_mi(c, v):
    """v değeri (yuvarlama payıyla) cevapta yazılmış mı?"""
    return any(not check_numbers(t, {"v": abs(v)}) or not check_numbers(t, {"v": v}) for t, _ in numbers(c))


def takimyildiz_adi(k):
    try:
        sys.path.insert(0, os.path.join(KOK, "kart_kullanimi"))
        import cevaplar
        for ad in dir(cevaplar):
            t = getattr(cevaplar, ad)
            if isinstance(t, dict) and "Sgr" in t:
                v = t.get(k)
                return [v] if isinstance(v, str) else list(v or [])
    except Exception:
        pass
    return []


def celiski(soru, c, f):
    """Cevaptaki yargı kartla çelişiyor mu?"""
    teff, rad, mass, age, logg, rv = (f.get(k) for k in ("teff", "rad", "mass", "age", "logg", "rv"))
    s = []
    # "cooler than the Sun (5,772 K)" gibi açık kıyaslar
    for v, esit, cok, az, ad in ((teff, 5772, "hotter", "cooler", "sıcaklık"), (rad, 1, "bigger|larger|wider", "smaller", "boy"),
                                 (age, 4.6, "older", "younger", "yaş"), (mass, 1, "heavier|more massive", "lighter|less massive", "kütle")):
        if v is None or abs(v / esit - 1) < 0.03:
            continue
        m = re.search(rf"\b({cok}|{az})\b(?: and \w+)? than (?:the|our) Sun|\b(?:In short, )({cok}|{az})\b", c)
        if m:
            soz = m.group(1) or m.group(2)
            if bool(re.fullmatch(cok, soz)) != (v > esit):
                s.append(f"{ad}: '{soz}' dedi, kart {v}")
        q = re.search(rf"\b(?:{cok}|(more mass))\b.*\bSun\b", soru)
        if q and re.match(r"(yes|no|not)\b", c, re.I) and bool(re.match(r"yes", c, re.I)) != (v > esit):
            s.append(f"{ad}: soruya '{c.split()[0]}' dedi, kart {v}")
    if logg is not None:
        cuce = re.search(r"\b(it is|it's|this is|is) an? (?:\w+ )?dwarf\b|(?:is|meaning) a main-sequence star\b", c)
        dev = re.search(r"\b(it is|it's|this is|is) an? (?:(?!sub)\w+ )?giant\b|^Yes, it is a giant", c)
        if cuce and not dev and logg < 3.3:
            s.append(f"cüce dedi, log g {logg}")
        if dev and not cuce and logg > 4.0:
            s.append(f"dev dedi, log g {logg}")
    if rv is not None and abs(rv) > 0.5:
        if re.search(r"(is|are) (moving away|receding)", c) and rv < 0 or re.search(r"is (approaching|moving toward)", c) and rv > 0:
            s.append(f"yön ters, rv {rv}")
    if mass is not None and re.search(r"\bwill explode|will end as a supernova", c) and mass < 7:
        s.append(f"patlar dedi, kütle {mass}")
    return s


def puanla(konu, soru, c, f):
    gerek = [a for a in GEREK[konu] if al(f, a) is not None]
    if not gerek:
        return "kartta_yok", ""
    cel = celiski(soru, c, f)
    if cel:
        return "yanlis", "; ".join(cel)
    a = gerek[0]
    v = al(f, a)
    if konu in ("tayf", "renk"):
        h = str(v)[0]
        ok = re.search(rf"\b{h}(-type|\d|\b)", c) if konu == "tayf" else re.search(RENK.get(h, "."), c, re.I)
    elif konu == "takimyildiz":
        ok = any(x and x.lower() in c.lower() for x in [v] + takimyildiz_adi(v))
    elif konu == "kimlik":
        ok = str(v) in c
    elif konu in ("dev_mi", "evre"):
        ok = re.search(r"giant|dwarf|main-sequence", c)
    elif konu == "cift":
        ok = var_mi(c, v) or re.search(r"companion", c)
    elif konu == "gorunurluk":
        ok = var_mi(c, v) or re.search(r"telescope|naked eye|binocular", c)
    elif konu == "kader":
        ok = re.search(r"white dwarf|supernova|explode", c)
    elif konu == "gunes_kiyas":
        ok = any(var_mi(c, al(f, x)) for x in gerek) or re.search(r"(hotter|cooler|bigger|smaller|larger)", c)
    elif konu == "konum":
        ok = var_mi(c, v) and var_mi(c, f["dec"])
    elif konu == "isik_yolu" or konu == "uzaklik":
        ok = any(var_mi(c, al(f, x)) for x in gerek)
    else:
        ok = var_mi(c, v) or konu == "yas" and var_mi(c, v * 1000)   # "560 million years"
    if ok:
        return "dogru", ""
    if KACAMAK.search(c):
        return "kacamak", ""
    # Doğru türden bir birimle başka bir sayı yazdıysa yanlış; hiç değinmediyse ilgisiz
    birim = {"sicaklik": r"\d K\b", "uzaklik": r"light.years|parsec", "isik_yolu": r"years", "yaricap": r"radius|times the Sun",
             "kutle": r"solar mass", "yas": r"billion years", "isinim": r"times the Sun|uminosity", "yuzey_cekimi": r"log g",
             "paralaks": r"mas\b|milliarc", "parlaklik": r"mag", "dikine_hiz": r"km/s", "metal": r"M/H", "konum": r"°",
             "tayf": r"-type|class", "takimyildiz": r"constellation|It is in", "renk": r"colou?r"}.get(konu)
    return ("yanlis", f"beklenen {v}") if birim and re.search(birim, c) else ("ilgisiz", f"beklenen {v}")


def sorular(test, n_test, n_yeni, n_yabanci, tohum=0):
    R = [r for r in map(json.loads, open(test, encoding="utf-8")) if r.get("kart") and r.get("durum") in ("uygun", "eksik")]
    random.Random(tohum).shuffle(R)
    t = [("test", m["konu"], r["kart"], m["soru"], m["cevap"], json.loads(r["kart"])) for r in R for m in r["mesajlar"] if m.get("konu") in GEREK]
    y = []
    for i, r in enumerate(R):                       # konular eşit sayıda, her soru başka kartla
        f = json.loads(r["kart"])
        konular = sorted(YENI)
        for j in range(len(konular)):
            k = konular[(i + j) % len(konular)]
            if any(al(f, a) is not None for a in GEREK[k]) and sum(x[1] == k for x in y) < -(-n_yeni // len(konular)):
                y.append(("yeni", k, r["kart"], YENI[k][i % len(YENI[k])], None, f))
                break
    yb = [("yabanci", k, yabanci_kart(f), q, None, f) for _, k, _, q, _, f in y[:n_yabanci]]
    return t[:n_test] + y[:n_yeni] + yb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--sp")
    ap.add_argument("--test", required=True)
    ap.add_argument("--cikti")
    ap.add_argument("--referans", action="store_true")
    ap.add_argument("--n_test", type=int, default=300)
    ap.add_argument("--n_yeni", type=int, default=180)
    ap.add_argument("--n_yabanci", type=int, default=120)
    a = ap.parse_args()
    S = sorular(a.test, 10 ** 9 if a.referans else a.n_test, a.n_yeni, a.n_yabanci)
    if a.referans:
        S = [s for s in S if s[0] == "test"]
    else:
        from sohbet import Draugr
        dr = Draugr(a.model, a.sp)
    say, konu, orn = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
    g = open(a.cikti, "w", encoding="utf-8") if a.cikti else None
    for i, (takim, k, kart, soru, ref, f) in enumerate(S):
        c = ref if a.referans else dr._uret(dr.onek(kart, [], soru), 0.0, 300)
        p, neden = puanla(k, soru, c, f)
        say[takim][p] += 1
        konu[(takim, k)][p] += 1
        if p not in ("dogru", "kartta_yok"):
            orn[takim].append(f"[{p}] {k} > {soru}\n      {c[:230]}\n      {neden}")
        if g:
            g.write(json.dumps({"takim": takim, "konu": k, "soru": soru, "cevap": c, "puan": p, "neden": neden, "kart": kart}, ensure_ascii=False) + "\n")
        if i % 50 == 49:
            print(f"  {i + 1}/{len(S)}", flush=True)
    for t, s in say.items():
        n = sum(v for x, v in s.items() if x != "kartta_yok") or 1
        print(f"\n== {t}: bilgi kartta olan {n} soru | NET PUAN {100 * (s['dogru'] - s['yanlis']) / n:.1f} | doğru %{100 * s['dogru'] / n:.1f} | yanlış %{100 * s['yanlis'] / n:.1f} | "
              f"kaçamak %{100 * s['kacamak'] / n:.1f} | ilgisiz %{100 * s['ilgisiz'] / n:.1f} | (bilgi kartta yok, puan dışı: {s['kartta_yok']})")
        for (tt, k), v in sorted(konu.items(), key=lambda x: x[1]["dogru"] / max(1, sum(x[1].values()))):
            m = sum(w for x, w in v.items() if x != "kartta_yok")
            if tt == t and m and v["dogru"] < m:
                print(f"   {k:14s} {v['dogru']}/{m} {dict(v)}")
        for o in random.Random(1).sample(orn[t], min(12, len(orn[t]))):
            print("    " + o)


if __name__ == "__main__":
    main()
