"""Gaia DR3'ten rastgele yıldız çeker ve her biri için bir yıldız kartı yazar.

Rastgelelik Gaia'nın kendi `random_index` sütunundan gelir: bu sütun 1,8 milyar kaynağın rastgele bir
sıralamasıdır, yani rastgele seçilmiş bir aralıktaki kaynaklar gökyüzünün tamamından rastgele bir örneklemdir.
ESA arşivi anonim sorguyu 60 saniyede kestiği için her sorgu küçük bir aralığa bakar (genel katmanda ~370 yıldız).

Kartta yalnızca ölçülmüş ya da Gaia'nın kendi modellerinin (GSP-Phot, FLAME, GSP-Spec) verdiği değerler var.
Eski temizlikte sorunlu çıkan alanlar burada da atılır: fotometrik [M/H] hiç alınmaz, FLAME yaşı ≥ 13 milyar yıl
ise atılır, ESP-HS tayf türü sıcaklıkla çelişiyorsa atılır, paralaks hatası %20'den büyükse uzaklık yazılmaz.

    python lm/kart_kullanimi/gaia_cek.py --sayi 6000 --cikti out/kartlar_gaia.jsonl
    python lm/kart_kullanimi/gaia_cek.py --yerel temiz/cards.jsonl --sayi 6000 --cikti out/kartlar.jsonl   # ağ yoksa
"""
import argparse
import csv
import io
import json
import math
import random
import sys
import time
import urllib.parse
import urllib.request

TAP = [
    "https://gea.esac.esa.int/tap-server/tap/sync",
    "https://gaia.ari.uni-heidelberg.de/tap/sync",
]
N_RANDOM = 1_811_709_770  # gaia_source satır sayısı (random_index 0 .. N-1)

SORGU = """
SELECT g.source_id, g.ra, g.dec, g.phot_g_mean_mag, g.bp_rp, g.parallax, g.parallax_error,
       g.pmra, g.pmdec, g.radial_velocity, g.ruwe, g.phot_variable_flag, g.non_single_star,
       a.teff_gspphot, a.logg_gspphot, a.radius_flame, a.lum_flame, a.mass_flame, a.age_flame,
       a.spectraltype_esphs, a.mh_gspspec, a.flags_gspspec
FROM gaiadr3.gaia_source AS g
LEFT OUTER JOIN gaiadr3.astrophysical_parameters AS a ON a.source_id = g.source_id
WHERE g.random_index BETWEEN {a} AND {b} AND g.phot_g_mean_mag < {gmax} {ek}
"""

# Katmanlar: rastgele genel örneklem çoğunluk; nadir yıldız türleri az olduğu için ayrı, daha geniş aralıkla.
KATMANLAR = [
    # ad, pay, aralık genişliği, G sınırı, ek koşul
    ("genel", 0.62, 4000, 17.0, ""),
    ("parlak", 0.10, 400000, 9.0, ""),
    ("yakin", 0.08, 600000, 17.0, "AND g.parallax > 20"),
    ("dev", 0.10, 60000, 15.0, "AND a.logg_gspphot < 3.0"),
    ("sicak", 0.05, 60000, 15.0, "AND a.teff_gspphot > 9000"),
    ("hizli", 0.05, 150000, 15.0, "AND ABS(g.radial_velocity) > 100"),
]


def tap_sorgu(adql, zaman=90):
    son_hata = None
    for url in TAP:
        veri = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}).encode()
        for deneme in range(2):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, data=veri), timeout=zaman) as r:
                    metin = r.read().decode("utf-8")
                return list(csv.DictReader(io.StringIO(metin)))
            except Exception as e:  # ağ hatası, zaman aşımı: biraz bekle, tekrar dene, sonra yedeğe geç
                son_hata = e
                time.sleep(2 + 3 * deneme)
    raise RuntimeError(f"Gaia TAP sorgusu başarısız: {son_hata}")


def sayi(x):
    if x is None or x == "":
        return None
    try:
        v = float(x)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def yuvarla(x, basamak=4):
    """4 anlamlı basamak (eski kartlarla aynı)."""
    if x is None or x == 0:
        return x
    r = round(x, basamak - 1 - int(math.floor(math.log10(abs(x)))))
    return int(r) if r == int(r) and abs(r) >= 1000 else r


def sinif_sicakliktan(t):
    if t is None:
        return None
    for s, alt in (("O", 30000), ("B", 10000), ("A", 7500), ("F", 6000), ("G", 5200), ("K", 3700)):
        if t >= alt:
            return s
    return "M"


def isinim_sinifi(logg, lumf):
    if logg is None:
        return None
    if logg >= 4.0:
        return "V"
    if logg >= 3.5:
        return "IV"
    if logg < 1.0 and lumf and lumf > 5000:
        return "I"
    return "III"


_CON = None


def takimyildiz(ra, dec):
    """astropy kuruluysa IAU sınırlarına göre takımyıldız kısaltması; değilse None (alan yazılmaz)."""
    global _CON
    if _CON is False:
        return None
    try:
        if _CON is None:
            from astropy.coordinates import SkyCoord, get_constellation
            _CON = (SkyCoord, get_constellation)
        SkyCoord, get_constellation = _CON
        return str(get_constellation(SkyCoord(ra, dec, unit="deg"), short_name=True))
    except Exception:
        _CON = False
        print("uyarı: astropy yok, takımyıldız yazılmayacak (pip install astropy)", file=sys.stderr)
        return None


def kart_yap(r, katman):
    """Gaia satırı → kart (modelin göreceği alan adları eski kartlarla aynı)."""
    k = {"gaia": r["source_id"]}
    ra, dec = sayi(r["ra"]), sayi(r["dec"])
    con = takimyildiz(ra, dec) if ra is not None else None
    if con:
        k["con"] = con
    k["ra"], k["dec"] = round(ra, 4), round(dec, 4)
    g, bprp = sayi(r["phot_g_mean_mag"]), sayi(r["bp_rp"])
    if g is not None:
        k["g"] = round(g, 2)
    if bprp is not None:
        k["bprp"] = round(bprp, 3)
    plx, eplx = sayi(r["parallax"]), sayi(r["parallax_error"])
    if plx is not None and eplx is not None:
        k["plx"], k["eplx"] = yuvarla(plx), yuvarla(eplx)
    pmra, pmdec = sayi(r["pmra"]), sayi(r["pmdec"])
    if pmra is not None and pmdec is not None:
        k["pmra"], k["pmdec"] = yuvarla(pmra), yuvarla(pmdec)
    rv = sayi(r["radial_velocity"])
    if rv is not None:
        k["rv"] = round(rv, 1)
    ruwe = sayi(r["ruwe"])
    if ruwe is not None:
        k["ruwe"] = round(ruwe, 2)
    teff, logg = sayi(r["teff_gspphot"]), sayi(r["logg_gspphot"])
    if teff is not None:
        k["teff"] = int(round(teff))
    if logg is not None:
        k["logg"] = round(logg, 2)
    for alan, sutun in (("rad", "radius_flame"), ("lumf", "lum_flame"), ("mass", "mass_flame")):
        v = sayi(r[sutun])
        if v is not None:
            k[alan] = yuvarla(v)
    yas = sayi(r["age_flame"])
    if yas is not None and yas < 13.0:
        k["age"] = round(yas, 2)
    sp = (r.get("spectraltype_esphs") or "").strip()
    sp_t = sinif_sicakliktan(teff)
    if sp and sp != "unknown" and (sp_t is None or sp[0] == sp_t):
        k["sp"] = sp
    mh, bayrak = sayi(r["mh_gspspec"]), (r.get("flags_gspspec") or "")
    if mh is not None and bayrak[:13].strip("0") == "":
        k["mh"] = round(mh, 2)  # GSP-Spec (RVS tayfı), yalnızca bayraksız
    if (r.get("phot_variable_flag") or "") == "VARIABLE":
        k["var"] = 1
    nss = sayi(r["non_single_star"])
    if nss:
        k["nss"] = int(nss)

    d = {}
    if plx and eplx and plx > 0 and eplx / plx < 0.2:
        d["dist_pc"] = int(round(1000.0 / plx))
        d["dist_ly"] = int(round(3261.56 / plx)) if 3261.56 / plx >= 100 else round(3261.56 / plx, 1)
        if eplx / plx > 0.1:
            d["dist_err_pct"] = int(round(100 * eplx / plx))
    cls = sp_t or (k.get("sp") or "")[:1] or None
    if cls:
        d["cls"] = cls
    lc = isinim_sinifi(logg, k.get("lumf"))
    if lc:
        d["lum_class"] = lc
    if d:
        k["derived"] = d
    return {"id": f"gaia:{r['source_id']}", "katman": katman, "kaynak": "gaia_dr3", "kart": k}


def gaia_cek(hedef, tohum, katmanlar=None):
    """katmanlar verilirse yalnızca onlar çekilir; hedef yine toplam sayıdır (paralel çalıştırmak için)."""
    rnd = random.Random(tohum)
    kartlar, gorulen = [], set()
    for ad, pay, genislik, gmax, ek in KATMANLAR:
        if katmanlar and ad not in katmanlar:
            continue
        istenen = int(round(hedef * pay))
        alinan, bos = 0, 0
        while alinan < istenen and bos < 30:
            a = rnd.randrange(0, N_RANDOM - genislik)
            try:
                satirlar = tap_sorgu(SORGU.format(a=a, b=a + genislik, gmax=gmax, ek=ek))
            except RuntimeError as e:  # sunucu kesti: aralığı daralt, devam et
                print(f"\n{ad}: {e}; aralık {genislik} → {genislik // 2}", file=sys.stderr)
                genislik, bos = max(1000, genislik // 2), bos + 1
                continue
            rnd.shuffle(satirlar)
            yeni = 0
            for r in satirlar[:400]:  # random_index rastgele bir sıra: bir aralığın tamamı da rastgele örneklem
                if r["source_id"] in gorulen or alinan >= istenen:
                    continue
                gorulen.add(r["source_id"])
                kartlar.append(kart_yap(r, ad))
                alinan += 1
                yeni += 1
            bos = bos + 1 if yeni == 0 else 0
            print(f"\r{ad}: {alinan}/{istenen}", end="", file=sys.stderr)
        print(file=sys.stderr)
    return kartlar


ESKI_ALANLAR = ("con", "gaia", "g", "bprp", "plx", "eplx", "pmra", "pmdec", "rv", "ruwe", "teff", "logg",
                "rad", "lumf", "mass", "age", "sp")


def yerel_kartlar(yol, hedef, tohum):
    """Ağ yoksa: daha önce çekilmiş temiz kartlardan (lichspec_draugr_dataset/temiz/cards.jsonl) rastgele seçer."""
    satirlar = [json.loads(s) for s in open(yol, encoding="utf-8")]
    random.Random(tohum).shuffle(satirlar)
    cikti = []
    for s in satirlar[:hedef]:
        c, e = s["card"], s.get("extra") or {}
        if c.get("_origin") != "gaia":
            continue
        r = {"source_id": c["gaia"], "ra": c.get("ra"), "dec": c.get("dec"), "phot_g_mean_mag": c.get("g"),
             "bp_rp": c.get("bprp"), "parallax": c.get("plx"), "parallax_error": c.get("eplx"),
             "pmra": c.get("pmra"), "pmdec": c.get("pmdec"), "radial_velocity": c.get("rv"), "ruwe": c.get("ruwe"),
             "phot_variable_flag": "VARIABLE" if e.get("vari_class") else "", "non_single_star": e.get("non_single_star"),
             "teff_gspphot": c.get("teff"), "logg_gspphot": c.get("logg"), "radius_flame": c.get("rad"),
             "lum_flame": c.get("lumf"), "mass_flame": c.get("mass"), "age_flame": c.get("age"),
             "spectraltype_esphs": c.get("sp"), "mh_gspspec": c.get("mh_s"), "flags_gspspec": ""}
        r = {k: ("" if v is None else v) for k, v in r.items()}
        cikti.append(kart_yap(r, s.get("stratum", "yerel")))
    return cikti


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sayi", type=int, default=6000)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--tohum", type=int, default=2026)
    ap.add_argument("--yerel", help="Gaia yerine bu cards.jsonl dosyasından seç")
    ap.add_argument("--katman", nargs="*", help="yalnızca bu katmanlar (genel parlak yakin dev sicak hizli); "
                    "her katmanı ayrı süreçte çalıştırıp çıktıları birleştirmek çok daha hızlı")
    ap.add_argument("--pay", type=float, default=1.0, help="katmanın hedefinin bu kadarını çek (bir katmanı birkaç sürece bölmek için)")
    a = ap.parse_args()
    kartlar = yerel_kartlar(a.yerel, a.sayi, a.tohum) if a.yerel else gaia_cek(int(a.sayi * a.pay), a.tohum, a.katman)
    with open(a.cikti, "w", encoding="utf-8") as f:
        for k in kartlar:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
    print(f"{len(kartlar)} kart → {a.cikti}", file=sys.stderr)


if __name__ == "__main__":
    main()
