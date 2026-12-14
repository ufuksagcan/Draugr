"""Kart zenginleştirme: kartta doğrudan yazmayan ama karttan ya da açık bir katalogdan kesin olarak çıkan bilgiler.

Draugr kartta olmayanı uydurmaz; ama "kart söylemiyor" demeden önce şunlar kartın kendisine eklenir, böylece
model cevabı yine karttan okur (site de kartı aynı alanlarla yazmalı, bkz. lm/README.md):

  con          takımyıldız. Adlı yıldızlarda LichSpec'in bright_stars.json'undan, Gaia yıldızlarında kaynak kimliğinin
               içindeki HEALPix konumundan (Gaia DR3 source_id // 2^35, düzey 12, ~0,01°) ve IAU sınırlarından.
  m_logg       kütle (Güneş = 1), yüzey çekimi ve yarıçaptan: M = 10^(log g − 4,438) · R². Kartta model kütlesi
               yoksa ve sonuç 0,08–150 arasındaysa.
  r_lt         yarıçap (Güneş = 1), ışınım gücü ve sıcaklıktan: R = √L · (5.772 / T)². Kartta yarıçap yoksa.
  dunya_sigar  içine kaç Dünya sığar: (109 · R)³.
  dist_fot_ly  paralaks yoksa ışınım gücü (L_fot) ve G parlaklığından kaba uzaklık, ışık yılı (toz ihmal).
  yolculuk_yil Voyager 1 hızıyla (saniyede 17 km) oraya varış süresi, yıl.
  son          yıldızın sonu: "kc" kırmızı cüce (≲0,5 M☉, trilyonlarca yıl sonra beyaz cüce), "bc" beyaz cüce,
               "ny" süpernova ve nötron yıldızı, "kd" süpernova ya da çöküş ve kara delik. Kütleden; kütle yoksa
               tayf türü ve ışınım sınıfından. Sınırlar yaklaşık (8 ve 25 Güneş kütlesi).
  gezegen      Açık Ötegezegen Kataloğu'nda (MIT lisansı) bu yıldızın onaylı gezegenleri: {"n", "ad", "yil", "yontem"};
               eşleşme yoksa 0 ("katalogda bilinen gezegeni yok").
"""
import gzip
import json
import math
import os

KOK = os.path.dirname(os.path.abspath(__file__))
VOYAGER_KM_S = 17
YIL_S = 3.156e7
ISIK_YILI_KM = 9.4607e12


def _anlamli(x, n=2):
    if not x:
        return x
    r = round(x, n - 1 - int(math.floor(math.log10(abs(x)))))
    return int(r) if r == int(r) else r


def gaia_konum(kimlikler):
    """Gaia DR3 kaynak kimliklerinden (ra, dec) derece; düzey 12 HEALPix piksel merkezi."""
    from astropy_healpix import HEALPix
    import astropy.units as u
    import numpy as np
    hp = HEALPix(nside=2 ** 12, order="nested")
    pix = np.array([int(k) // 2 ** 35 for k in kimlikler])
    lon, lat = hp.healpix_to_lonlat(pix)
    return lon.to(u.deg).value, lat.to(u.deg).value


def takimyildizlar(ra, dec):
    from astropy.coordinates import SkyCoord, get_constellation
    import astropy.units as u
    return list(get_constellation(SkyCoord(ra=ra * u.deg, dec=dec * u.deg), short_name=True))


def parlak_con(bright_json):
    B = json.load(open(bright_json))
    cols = B["meta"]["cols"]
    i_hip, i_con = cols.index("hip"), cols.index("con")
    return {r[i_hip]: r[i_con] for r in B["stars"] if r[i_hip] and r[i_con]}


def gezegen_dizini(yol=os.path.join(KOK, "veri", "gezegen", "oec_ev_sahipleri.json.gz")):
    return json.load(gzip.open(yol, "rt", encoding="utf-8"))


def takimyildiz_ekle(kartlar, hip_con):
    """Takımyıldızı olmayan yıldız kartlarına con ekler (yerinde). Eklenen sayısını döndürür."""
    gaia = []
    n = 0
    for k in kartlar:
        f = k["facts"]
        if f.get("con"):
            continue
        if f.get("hip") in hip_con:
            f["con"] = hip_con[f["hip"]]
            n += 1
        elif f.get("gaia"):
            gaia.append(k)
    if gaia:
        ra, dec = gaia_konum([k["facts"]["gaia"] for k in gaia])
        for k, c in zip(gaia, takimyildizlar(ra, dec)):
            k["facts"]["con"] = str(c)
            n += 1
    return n


def son_kodu(m, sp, cls, lum):
    if m:
        return "kc" if m < 0.5 else "bc" if m < 8 else "ny" if m < 25 else "kd"
    sp = (sp or "").strip()
    if sp.startswith("O") or sp.startswith(("B0", "B1", "B2")) or (lum or "").startswith(("I", "0")) and lum not in ("II", "III", "IV"):
        return "ny"
    if cls == "M" and lum == "V":
        return "kc"
    if cls in ("A", "F", "G", "K", "M", "B"):
        return "bc"
    return None


def ek_alanlar(f, gezegenler=None):
    """Yıldız kartının derived alanına zenginleştirme alanlarını ekler (yerinde)."""
    d = f.setdefault("derived", {})
    pg = f.get("pg") or {}
    logg = f.get("logg_s") or f.get("logg") or pg.get("logg")
    if not f.get("mass") and f.get("rad") and logg:
        m = 10 ** (logg - 4.438) * f["rad"] ** 2
        if 0.08 <= m <= 150:
            d["m_logg"] = _anlamli(m)
    t = d.get("teff")
    if not f.get("rad") and t:
        L = f.get("lumf") or (d.get("lum_v_sun") if 4500 < t < 7500 else None)
        if L:
            d["r_lt"] = _anlamli(math.sqrt(L) * (5772 / t) ** 2)
    R = f.get("rad") or d.get("r_lt")
    if R:
        d["dunya_sigar"] = _anlamli(1.295e6 * R ** 3)   # (R / R_Dünya)³, R_Güneş = 109 R_Dünya
    # Paralaks yoksa ya da işe yaramıyorsa: ışınım gücü ve görünen parlaklıktan kaba uzaklık (toz ihmal; gerçek uzaklık
    # genellikle bundan biraz az, çünkü toz yıldızı olduğundan sönük gösterir). G bandı ≈ bolometrik kabulüyle.
    if not d.get("dist_ly") and f.get("g") is not None:
        L = f.get("lumf")
        if not L and f.get("rad") and t:
            L = f["rad"] ** 2 * (t / 5772) ** 4
        if L and L > 0:
            Mbol = 4.74 - 2.5 * math.log10(L)
            d["dist_fot_ly"] = _anlamli(10 ** ((f["g"] - Mbol + 5) / 5) * 3.2616)
            d["L_fot"] = _anlamli(L, 3)
    if d.get("dist_ly"):
        d["yolculuk_yil"] = _anlamli(d["dist_ly"] * ISIK_YILI_KM / (VOYAGER_KM_S * YIL_S))
    s = son_kodu(f.get("mass") or d.get("m_logg"), f.get("sp"), d.get("cls"), d.get("lum_class"))
    if s:
        d["son"] = s
    if gezegenler is not None:
        g = None
        for a in (f"hip:{f['hip']}" if f.get("hip") else None, f"gaia:{f['gaia']}" if f.get("gaia") else None,
                  "ad:" + f["name"].lower() if f.get("name") else None, "ad:" + f["desig"].lower() if f.get("desig") else None):
            if a and a in gezegenler:
                g = gezegenler[a]
                break
        d["gezegen"] = g or 0
    return f


if __name__ == "__main__":
    # python lm/zengin.py <kartlar giriş.jsonl.gz> <LichSpec>/web/data/bright_stars.json <çıkış.jsonl> : takımyıldız ekler
    import sys
    gir, bright, cik = sys.argv[1:4]
    kartlar = [json.loads(l) for l in gzip.open(gir, "rt", encoding="utf-8")]
    n = takimyildiz_ekle(kartlar, parlak_con(bright))
    with open(cik, "w", encoding="utf-8") as fh:
        for k in kartlar:
            fh.write(json.dumps({"id": k["id"], "stratum": k.get("stratum"), "facts": k["facts"], **({"extra": k["extra"]} if "extra" in k else {})}, ensure_ascii=False) + "\n")
    print(f"{len(kartlar)} kart, {n} karta takımyıldız eklendi", file=sys.stderr)
