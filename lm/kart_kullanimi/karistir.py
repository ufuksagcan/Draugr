"""Kart kullanımı örneklerini kartsız sohbet verisine karıştırır ve train / val / test olarak böler.

Kartsız veri iki yoldan verilebilir:
  --temel dosya.jsonl[.gz] ...  Her satırda ya `mesajlar` ([{soru, cevap}]) ya `soru`+`cevap` ya da `soru`+`qwen_cevap`.
  --qwen klasör                 draugr/qwen_buyuk: iki hakemin de doğru dediği, bayraksız Qwen cevapları.
Kart örneği sayısı, kartsız verinin üstüne `--oran` kadar olacak şekilde seçilir (varsayılan %15).
  --sohbet klasör               Eski kartlı sohbet verisi (draugr/sohbet_v2: train/val/test.jsonl.gz). Türkçeyi korumak
                                için `--sohbet-sayi` kadar sohbet, kendi bölmesinden alınır (varsayılan yalnızca Türkçe).
                                Kartı satır satır anlatan "anlat" turları atılır (kopyalama alışkanlığı bunlardan geliyordu).
Kart örnekleri yıldıza göre bölünür (aynı yıldız iki bölmede olmaz); genel örnekler kimliğe göre.
uret.py'nin "genel soru + alakasız kart" örneklerinde kullandığı sorular kartsız veriden çıkarılır (tekrar olmasın).

    python lm/kart_kullanimi/karistir.py --kart out/kart_sohbet.jsonl --qwen draugr/qwen_buyuk --oran 0.15 --cikti out/karisik
"""
import argparse
import gzip
import hashlib
import json
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uret import genel_qa, SORU, CEVAP_I, SON  # noqa: E402


def ac(yol):
    return gzip.open(yol, "rt", encoding="utf-8") if yol.endswith(".gz") else open(yol, encoding="utf-8")


def bolme(anahtar, val=0.05, test=0.05):
    h = int(hashlib.md5(anahtar.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test else "val" if h < test + val else "train"


def dil_tahmin(metin):
    return "tr" if any(c in metin for c in "çğıöşüÇĞİÖŞÜ") else "en"


def temel_satir(d, i):
    if "mesajlar" in d:
        mesaj = [{"soru": m["soru"], "cevap": m["cevap"]} for m in d["mesajlar"]]
    else:
        mesaj = [{"soru": d["soru"], "cevap": (d.get("cevap") or d.get("qwen_cevap") or "").strip()}]
    mesaj = [m for m in mesaj if m["soru"] and m["cevap"]]
    if not mesaj:
        return None
    return {"id": str(d.get("id", f"t{i:07d}")), "dil": d.get("dil") or dil_tahmin(mesaj[0]["soru"] + mesaj[0]["cevap"]),
            "tur": d.get("tur", "genel"), "durum": "kartsiz_genel", "kart": None, "mesajlar": mesaj,
            "metin": "\n".join(f"{SORU}{m['soru']}\n{CEVAP_I}{m['cevap']}{SON}" for m in mesaj)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kart", required=True, help="uret.py çıktısı")
    ap.add_argument("--temel", nargs="*", default=[], help="kartsız sohbet dosyaları")
    ap.add_argument("--qwen", help="draugr/qwen_buyuk klasörü (temiz Qwen soru-cevapları kartsız veri olarak)")
    ap.add_argument("--sohbet", help="draugr/sohbet_v2 klasörü (eski kartlı sohbetler)")
    ap.add_argument("--sohbet-sayi", type=int, default=0, help="eski sohbetlerden kaç tane (toplam, üç bölmeye %%90/5/5)")
    ap.add_argument("--sohbet-dil", default="tr", choices=("tr", "en", "ikisi"))
    ap.add_argument("--sohbet-atla", nargs="*", default=["anlat"], help="atılacak tur konuları")
    ap.add_argument("--oran", type=float, default=0.15, help="kart örneklerinin toplamdaki payı (0,10-0,20 önerilir)")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--tohum", type=int, default=11)
    a = ap.parse_args()
    r = random.Random(a.tohum)

    kart = [json.loads(s) for s in ac(a.kart)]
    temel = []
    if a.qwen:
        temel += [temel_satir(q, i) for i, q in enumerate(genel_qa(a.qwen))]
    for yol in a.temel:
        temel += [temel_satir(json.loads(s), i) for i, s in enumerate(ac(yol))]
    temel = [t for t in temel if t]
    if not temel:
        sys.exit("kartsız veri yok: --temel ya da --qwen verin")

    hedef = round(a.oran / (1 - a.oran) * len(temel))
    r.shuffle(kart)
    if hedef > len(kart):
        print(f"uyarı: {hedef} kart örneği gerekiyordu, {len(kart)} var; hepsi kullanıldı "
              f"(oran %{100 * len(kart) / (len(kart) + len(temel)):.1f}). uret.py --sayi {hedef} ile daha çok üretin.", file=sys.stderr)
        hedef = len(kart)
    kart = kart[:hedef]
    kullanilan = {o["kaynak_id"] for o in kart if o.get("kaynak_id")}
    temel = [t for t in temel if t["id"] not in kullanilan]

    bolmeler = {"train": [], "val": [], "test": []}
    for o in kart:
        anahtar = json.loads(o["kart"])["gaia"] if o["kart"] else o["id"]
        bolmeler[bolme("kart:" + anahtar)].append(o)
    for o in temel:
        bolmeler[bolme("temel:" + o["id"])].append(o)

    if a.sohbet and a.sohbet_sayi:
        for ad, pay in (("train", 0.90), ("val", 0.05), ("test", 0.05)):
            aday = []
            for satir in ac(os.path.join(a.sohbet, f"{ad}.jsonl.gz")):
                d = json.loads(satir)
                if a.sohbet_dil != "ikisi" and d["dil"] != a.sohbet_dil:
                    continue
                mesaj = [m for m in d["mesajlar"] if m.get("konu") not in a.sohbet_atla]
                if not mesaj:
                    continue
                aday.append({"id": "eski:" + d["id"] + ":" + d["dil"], "dil": d["dil"], "tur": "eski_" + d["tur"],
                             "durum": "eski_kartli", "kart": d["kart"], "mesajlar": mesaj,
                             "metin": f"<|kart|>{d['kart']}\n" + "\n".join(f"{SORU}{m['soru']}\n{CEVAP_I}{m['cevap']}{SON}" for m in mesaj)})
            r.shuffle(aday)
            bolmeler[ad] += aday[:round(a.sohbet_sayi * pay)]

    os.makedirs(a.cikti, exist_ok=True)
    ozet = {"oran_hedef": a.oran, "kart_ornek": len(kart), "kartsiz_ornek": len(temel)}
    for ad, liste in bolmeler.items():
        r.shuffle(liste)
        with gzip.open(os.path.join(a.cikti, f"{ad}.jsonl.gz"), "wt", encoding="utf-8") as f:
            for o in liste:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
        n_kart = sum(o["tur"] == "kart_kullan" for o in liste)
        n_kartli = sum(bool(o["kart"]) for o in liste)
        ozet[ad] = {"toplam": len(liste), "kart": n_kart, "kart_pay": round(n_kart / max(1, len(liste)), 3),
                    "kartli_pay": round(n_kartli / max(1, len(liste)), 3),
                    "tr_pay": round(sum(o["dil"] == "tr" for o in liste) / max(1, len(liste)), 3),
                    "durum": dict(Counter(o["durum"] for o in liste)), "dil": dict(Counter(o["dil"] for o in liste))}
    json.dump(ozet, open(os.path.join(a.cikti, "ozet.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(ozet, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
