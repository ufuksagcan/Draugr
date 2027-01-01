"""Uydurma sayı denetimi: bir anlatımdaki her sayı girdide (facts ya da şablon anlatım) var mı?

Draugr'un kuralı: ölçülmemiş hiçbir değer yazılmaz. Dil modelinin yazdığı metindeki sayılar,
Türkçe (1.234,5) ve İngilizce (1,234.5) biçimleri çözülerek girdideki sayılarla karşılaştırılır.
Girdide olmayan (yuvarlama payını aşan) her sayı listelenir; liste boşsa metin geçer.
"""
import json
import re

NUM = re.compile(r"[-−]?\d{1,3}(?:[.,]\d{3})+(?![\d])(?:[.,]\d+)?|[-−]?\d+(?:[.,]\d+)?")


OLCEKLER = {"bin": 1e3, "thousand": 1e3, "milyon": 1e6, "million": 1e6, "milyar": 1e9, "billion": 1e9,
            "trilyon": 1e12, "trillion": 1e12}
OLCEK = re.compile(r"\s+(bin|thousand|milyon|million|milyar|billion|trilyon|trillion)\b", re.I)


def _parse(tok):
    t = tok.replace("−", "-")
    if re.fullmatch(r"-?0[.,]\d+", t):                           # 0,015 / 0.015: baştaki 0 binlik olamaz
        return [float(t.replace(",", "."))]
    # 10.014 / 113.607: TR binlik ya da EN ondalık (3 ondalıklı koordinat). Bu kural TR binlik kuralından
    # ÖNCE gelmeli: eskiden sonra geliyordu, hiç çalışmıyordu ve "113.607°" yalnız 113607 okunuyordu.
    if re.fullmatch(r"-?\d{1,3}\.\d{3}", t):
        return [float(t), float(t.replace(".", ""))]
    if re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+(?:,\d+)?", t):      # 1.234,5 (TR)
        return [float(t.replace(".", "").replace(",", "."))]
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", t):      # 1,234.5 (EN)
        return [float(t.replace(",", ""))]
    if "," in t:                                               # 0,45 (TR) ya da 1,234 (EN binlik)
        return [float(t.replace(",", ".")), float(t.replace(",", ""))]
    return [float(t)]


UST = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
BILIMSEL = re.compile(r"([-−]?\d+(?:[.,]\d+)?)\s*[×x]\s*10([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)")


def numbers(text, konum=False):
    """[(yazılış, olası değerler)]; konum=True ise yazılışın başladığı yer de döner."""
    out = []
    dolu = []
    for m in BILIMSEL.finditer(text):                           # "8,8 × 10⁻⁴"
        v = float(m.group(1).replace("−", "-").replace(",", ".")) * 10 ** int(m.group(2).translate(UST))
        out.append((m.group(), [v], m.start()) if konum else (m.group(), [v]))
        dolu.append(m.span())
    for m in NUM.finditer(text):
        if any(a <= m.start() < b for a, b in dolu):
            continue
        try:
            vals = _parse(m.group())
            # "%46" / "46%" yalnızca oran olarak (0,46) okunur: "~%5" çıplak 5 gibi sayılmaz
            # (yoksa mutlak kadir -5,1 ile eşleşip geçerdi). Girdideki *_pct alanları da orana çevrilir.
            if "%" in text[max(0, m.start() - 2):m.start()] + text[m.end():m.end() + 2]:
                vals = [x / 100 for x in vals]
            # "2,51 milyon", "162 bin", "1.2 billion": ölçek sözcüğüyle çarpılmış değer de aday. Yalın değer de
            # kalır: yıldız kartında yaş milyar yıl biriminde ("0,3 milyar yıl" ↔ age = 0,3).
            o = OLCEK.match(text, m.end())
            if o:
                vals = vals + [x * OLCEKLER[o.group(1).lower()] for x in vals]
            out.append((m.group(), vals, m.start()) if konum else (m.group(), vals))
        except ValueError:
            pass
    return out


def _walk(x):
    if isinstance(x, dict):
        for k, v in x.items():
            if str(k).endswith("_pct") and isinstance(v, (int, float)) and not isinstance(v, bool):
                yield float(v) / 100
            yield from _walk(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _walk(v)
    elif isinstance(x, bool):
        return
    elif isinstance(x, (int, float)):
        yield float(x)
    elif isinstance(x, str):
        for _, vals in numbers(x):
            yield from vals


def check_numbers(text, facts, template=""):
    """Metinde olup girdide olmayan sayıları döndürür (boş liste = geçti)."""
    if isinstance(facts, str):
        facts = json.loads(facts)
    known = set(_walk(facts)) | set(_walk(template))
    # Eksi işaretli değerler ("yaklaşıyor: saniyede 12,3 km" için rv = -12,3) işaretsiz yazılabilir; ancak
    # ondalıksız küçük bir sayı ("5 kat") mutlak kadir -5,1 gibi bir değerle işaretsiz eşleşmez.
    isaretsiz = {abs(v) for v in known if v < 0}
    bad = []
    for tok, cands, bas in numbers(text, konum=True):
        ok = False
        # Ad parçası olan küçük sayılar ("Gaia DR3", "M2") serbest. Tek başına duran küçük sayılar
        # ("~%5", "3 kat", "0.00") ise ölçüm gibi okunur, girdide olmalıdır.
        ad_parcasi = bas > 0 and text[bas - 1].isalpha()
        yuzde = "%" in text[max(0, bas - 2):bas] + text[bas + len(tok):bas + len(tok) + 2]
        b = BILIMSEL.fullmatch(tok)
        if b:                                                  # bilimsel yazım: payı mantisin son basamağından
            md = re.search(r"[.,](\d+)$", b.group(1))
            tol = abs(cands[0]) * 0.5 * 10 ** -(len(md.group(1)) if md else 0) / abs(float(b.group(1).replace("−", "-").replace(",", ".")))
            if not any(abs(cands[0] - k) <= max(tol, abs(k) * 0.006) * 1.001 for k in known | isaretsiz):
                bad.append(tok)
            continue
        for v in cands:
            if ad_parcasi and v < 10 and v == int(v):
                ok = True
            # yazılan basamak sayısına göre yuvarlama payı: "22" → ±0,5, "0,45" → ±0,005
            # (eskiden yalnızca 1-2 ondalık sayılıyordu: "0,0950" payı ±0,5 alıp 0,08 ile eşleşiyordu)
            m = re.search(r"[.,](\d+)$", tok)
            binlik = re.search(r"\d[.,]\d{3}$", tok) and not re.fullmatch(r"[-−]?0[.,]\d+", tok)
            dec = len(m.group(1)) if m and not binlik else 0
            aday = known if (dec == 0 and abs(v) < 10) else known | isaretsiz
            for k in aday:
                tol = max(0.5 * 10 ** -dec / (100 if yuzde else 1), abs(k) * 0.006) * 1.001
                if abs(v - k) <= tol or (v < 1 and abs(v - k) <= 0.005 * 1.001):
                    ok = True
                    break
            if ok:
                break
        if not ok:
            bad.append(tok)
    return bad


if __name__ == "__main__":
    f = {"plx": 7.63, "derived": {"dist_ly": 427.5, "teff": 3600}}
    assert check_numbers("Yaklaşık 427 ışık yılı uzakta, sıcaklığı 3.600 K.", f) == []
    assert check_numbers("About 427.5 light years away; 3,600 K.", f) == []
    assert check_numbers("Kütlesi 12,3 Güneş kütlesi.", f) == ["12,3"]
    assert check_numbers("[M/H] = 0.00", f) == ["0.00"]
    assert check_numbers("Gaia DR3 fotometri", f) == []
    assert check_numbers("Güneş'in yalnızca ~%5'i kadar ışık", f) == ["5"]
    assert check_numbers("3 kat büyük", f) == ["3"]
    b = {"derived": {"absmag": -5.137, "lum_v_sun": 9704, "dist_err_pct": 21.5}}
    assert check_numbers("It gives off only ~5% of the Sun's visible light.", b) == ["5"]
    assert check_numbers("about 970 times the Sun's visible light", b) == ["970"]
    assert check_numbers("(ölçüm belirsizliği yüksek, ±%21); 9.704 katı, ≈ -5,14", b) == []
    assert check_numbers("about 5 times the Sun's light", b) == ["5"]
    assert check_numbers("Bize yaklaşıyor: saniyede 12,3 km", {"rv": -12.3}) == []
    assert check_numbers("Right ascension 113.607°, declination 14.267°", {"ra": 113.6074, "dec": 14.2674}) == []
    g = {"derived": {"ly": 2510000, "mass_lhi": 457000000}}
    assert check_numbers("Kartta 0,0950 ışık yılı kadar uzakta.", {"age": 0.0836}) == ["0,0950"]
    assert check_numbers("[Fe/H] = 0,095", {"feh": 0.0952}) == []
    assert check_numbers("Uzaklığı 2,51 milyon ışık yılı; 457 milyon Güneş kütlesi.", g) == []
    assert check_numbers("It is 2.51 million light years away.", g) == []
    assert check_numbers("2,52 bin ışık yılı", g) == ["2,52"]
    assert check_numbers("yaklaşık 0,3 milyar yıl", {"age": 0.3}) == []
    assert check_numbers("kırmızıya kayma z ≈ 0,015; z ≈ 0.015", {"z": 0.015}) == []
    assert check_numbers("Güneş'in toplam ışığının ~8,8 × 10⁻⁴ katı", {"edot_sun": 0.000881}) == []
    assert check_numbers("~8.8 × 10⁻⁴ times", {"edot_sun": 0.0088}) == ["8.8 × 10⁻⁴"]
    print("verify.py: tamam")
