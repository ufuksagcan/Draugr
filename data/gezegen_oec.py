"""Açık Ötegezegen Kataloğu'ndan (OEC, MIT lisansı) gezegenli yıldız dizini.

    python data/gezegen_oec.py <oec_gzip>/systems.xml.gz lm/veri/gezegen/oec_ev_sahipleri.json.gz

Çıktı: {"anahtar": {"n": gezegen sayısı, "ad": [ilk üç gezegen], "yil": ilk keşif yılı, "yontem": ilk keşif yöntemi}}
Anahtarlar: "hip:60202", "gaia:<DR2/DR3 kimliği>", "ad:11 com". Yalnızca onaylı gezegenler ("Confirmed planets").
"""
import gzip, json, re, sys, xml.etree.ElementTree as ET

kaynak, cikti = sys.argv[1:3]
kok = ET.parse(gzip.open(kaynak)).getroot()
dizin = {}
for yildiz in kok.iter("star"):
    gez = [p for p in yildiz.findall("planet") if (p.findtext("list") or "") == "Confirmed planets"]
    if not gez:
        continue
    yillar = [(int(p.findtext("discoveryyear")), p.findtext("discoverymethod") or "") for p in gez
              if (p.findtext("discoveryyear") or "").strip().isdigit()]
    yillar.sort()
    kayit = {"n": len(gez), "ad": [p.findtext("name") for p in gez[:3]]}
    if yillar:
        kayit["yil"], kayit["yontem"] = yillar[0]
    for ad in (x.text or "" for x in yildiz.findall("name")):
        m = re.fullmatch(r"HIP (\d+)", ad)
        if m:
            dizin[f"hip:{m.group(1)}"] = kayit
        m = re.fullmatch(r"Gaia (?:DR2|DR3|EDR3) (\d+)", ad)
        if m:
            dizin[f"gaia:{m.group(1)}"] = kayit
        dizin.setdefault("ad:" + ad.lower(), kayit)
with gzip.open(cikti, "wt", encoding="utf-8") as fh:
    json.dump(dizin, fh, ensure_ascii=False, separators=(",", ":"))
print(len(dizin), "anahtar,", sum(1 for k in dizin if k.startswith("hip:")), "HIP,", sum(1 for k in dizin if k.startswith("gaia:")), "Gaia")
