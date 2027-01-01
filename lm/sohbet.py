"""Eğitilmiş Draugr ile konuşma ve doğruluk ölçümü.

Her cevap data/verify.py'den ve lm/denetim.py'den geçirilir: cevapta kartta olmayan bir sayı, kartta
olmayan bir konu, soruyla aynı dilde olmayan bir cümle ya da kapanmamış bir parantez varsa cevap atılır ve
yeniden üretilir; birkaç denemede de geçmezse model "doğrulanmış bir cevap üretemedim" der. Yani kullanıcıya
uydurma sayı hiç gösterilmez.

    python lm/sohbet.py --model model_sohbet.pt --sp draugr_sp.model --olc out/sohbet/test.jsonl --n 500
    python lm/sohbet.py --model model_sohbet.pt --sp draugr_sp.model --kart '{"teff":5772,...}' --soru "Ne kadar sıcak?"
"""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

import torch

KOK = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KOK)
sys.path.insert(0, os.path.join(KOK, "..", "data"))
from model import GPT, Ayar  # noqa: E402
from ortak import CEVAP, HESAP_KONULARI, KART, SABIT, SON, SORU  # noqa: E402
from verify import check_numbers, numbers  # noqa: E402
from denetim import dil, konu_disi, ozet_duzelt, sorunlar  # noqa: E402
import soru_eslestir as SE  # noqa: E402


class Draugr:
    def __init__(self, model_yolu, sp_yolu, cihaz=None):
        import sentencepiece as spm
        self.cihaz = cihaz or ("cuda" if torch.cuda.is_available() else "cpu")
        d = torch.load(model_yolu, map_location=self.cihaz, weights_only=False)
        self.model = GPT(Ayar(**d["ayar"])).to(self.cihaz).eval()
        self.model.load_state_dict(d["model"])
        self.sp = spm.SentencePieceProcessor(model_file=sp_yolu)
        self.son = self.sp.piece_to_id(SON)

    def _uret(self, onceki, sicaklik, n=900):
        ids = torch.tensor([onceki], device=self.cihaz)
        with torch.autocast(self.cihaz, dtype=torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16) if self.cihaz == "cuda" else torch.no_grad():
            out = self.model.uret(ids, n, sicaklik=sicaklik, dur=self.son)
        yeni = out[0, len(onceki):].tolist()
        self.bitti = self.son in yeni   # <|son|> gelmeden kesilen cevap yarımdır
        if self.bitti:
            yeni = yeni[: yeni.index(self.son)]
        return self.sp.decode(yeni).strip()

    def onek(self, kart, gecmis, soru):
        ids = self.sp.encode(f"{KART}{kart}\n")
        for q, c in gecmis:
            ids += self.sp.encode(f"{SORU}{q}\n{CEVAP}") + self.sp.encode(f"{c}{SON}") + self.sp.encode("\n")
        return ids + self.sp.encode(f"{SORU}{soru}\n{CEVAP}")

    @staticmethod
    def nedenler(c, soru, facts, esitte="tr"):
        """Cevabın denetimden geçmeme nedenleri (boş = geçti)."""
        b = check_numbers(c, facts, SABIT)
        return ([f"kartta olmayan sayı: {', '.join(b)}"] if b else []) + sorunlar(c, soru, facts, esitte)

    def cevapla(self, kart, soru, gecmis=(), deneme=4, sicaklik=0.0, esitte="tr", anlatim=None, eslestir=True):
        """kart: modelin gördüğü kart (JSON dizesi); anlatim: kartın doğrulanmış şablon anlatımı (varsa, yedek cevap
        için). Döner: (cevap, doğrulandı_mı, deneme_sayısı)."""
        facts = json.loads(kart)
        d = dil(soru, esitte)
        ad = SE.niyet(soru) if eslestir else None
        hazir = None if ad else konu_disi(soru, gecmis=bool(gecmis), esitte=esitte)
        if hazir:  # selam ya da yıldızla ilgisiz soru: model çalıştırılmaz
            return hazir, True, 0
        # Niyeti açık soru: cevabı kod verir, kartın doğrulanmış anlatımındaki ilgili cümle (model çalışmaz)
        dogrudan = (SE.kod_cevap(ad, kart, d, soru) if ad else None) or SE.ilgili_cumleler(ad, anlatim, kart)
        if dogrudan and not check_numbers(dogrudan, facts, SABIT):
            return dogrudan, True, 0
        # Anlatım yoksa modelin eğitimde gördüğü kalıpla sorulur ("ışık hızında kaç yılda varırım" → ışığın yaşı)
        model_sorusu = SE.kalip(ad, d) if ad else soru
        onek = self.onek(kart, gecmis, model_sorusu)
        for i in range(deneme):
            c = ozet_duzelt(self._uret(onek, sicaklik if i == 0 else max(sicaklik, 0.7)), facts)
            if (self.bitti and not self.nedenler(c, soru, facts, esitte)
                    and SE.konuya_uygun(ad, c) and not SE.dokum_mu(c, soru)):
                return c, True, i + 1
        yedek = SE.ilgili_cumleler(ad, anlatim)
        if yedek and not check_numbers(yedek, facts, SABIT):
            return yedek, True, deneme
        return ("Bu soruya kartla doğrulanmış bir cevap üretemedim." if d == "tr" else
                "I couldn't produce an answer that the card supports."), False, deneme


def sayilar(t):
    return set(re.findall(r"\d+(?:[.,]\d+)*", t))


def olc(dr, yol, n, tohum=0, hatalar=None):
    satirlar = open(yol, encoding="utf-8").read().splitlines()
    random.Random(tohum).shuffle(satirlar)
    sonuc = {"soru": 0, "ilk_denemede_dogrulandi": 0, "dogrulandi": 0, "birebir": 0, "sayilar_tam": 0}
    konu_say, konu_hata, neden_say = Counter(), Counter(), Counter()
    fh = open(hatalar, "w", encoding="utf-8") if hatalar else None
    for line in satirlar[:n]:
        r = json.loads(line)
        gecmis = []
        for m in r["mesajlar"]:
            c, ok, k = dr.cevapla(r["kart"], m["soru"], gecmis, esitte=r.get("dil", "tr"))
            konu = f'{r.get("tur", "?")}:{m.get("konu", "?")}'
            konu_say[konu] += 1
            if not (ok and k <= 1):
                konu_hata[konu] += 1
                # ilk deneme (sıcaklık 0, aynı çıktı) ve denetimden geçmeme nedenleri
                ilk = dr._uret(dr.onek(r["kart"], gecmis, m["soru"]), 0.0)
                ned = dr.nedenler(ilk, m["soru"], json.loads(r["kart"]), r.get("dil", "tr"))
                for x in ned:
                    neden_say[x.split(":")[0]] += 1
                if fh:
                    fh.write(json.dumps({"id": r.get("id"), "konu": konu, "soru": m["soru"], "beklenen": m["cevap"],
                                         "ilk": ilk, "nedenler": ned, "son": c, "gecti": ok, "kart": r["kart"]},
                                        ensure_ascii=False) + "\n")
            sonuc["soru"] += 1
            sonuc["dogrulandi"] += ok
            sonuc["ilk_denemede_dogrulandi"] += ok and k == 1
            sonuc["birebir"] += c.strip() == m["cevap"].strip()
            sonuc["sayilar_tam"] += sayilar(m["cevap"]) <= sayilar(c)
            gecmis.append((m["soru"], m["cevap"]))
    s = sonuc["soru"]
    print(f"{s} soru üzerinde:")
    print(f"  uydurmasız cevap: sayı ve konu karta uygun, dil doğru (ilk denemede): %{100 * sonuc['ilk_denemede_dogrulandi'] / s:.1f}")
    print(f"  uydurmasız cevap (yeniden denemeyle): %{100 * sonuc['dogrulandi'] / s:.1f}")
    print(f"  doğru sayıların hepsini veren cevap: %{100 * sonuc['sayilar_tam'] / s:.1f}")
    print(f"  şablon cevapla birebir aynı: %{100 * sonuc['birebir'] / s:.1f}")
    print("İlk denemede geçmeyenlerin nedenleri:", dict(neden_say.most_common()))
    print("En çok düşen konular (düşen / toplam):")
    for konu, h in konu_hata.most_common(25):
        print(f"  {konu}: {h} / {konu_say[konu]}")
    if fh:
        fh.close()
    return sonuc


def _kart_sayilari(metin, facts):
    """metindeki, kartın bir değerine denk gelen sayılar: [(yazılış, olası değerler)]"""
    return [(tok, v) for tok, v in numbers(metin) if not check_numbers(tok, facts)]


def olc_ham(dr, yol, n, tohum=0):
    """Modelin KENDİ cevabı: kodla üretilen cevap yok (soru_eslestir kapalı), yeniden deneme yok, açgözlü ilk
    deneme; geçmişte şablon cevaplar. Site (LichSpec web/js/draugr_lm.js) bir cevabı şu denetimlerle kabul eder:
    <|son|> ile bitti, her sayısı kartta ya da SABIT'te, denetim.sorunlar boş. olc() ise kod cevaplarını ve yeniden
    denemeleri de sayar (eski "%81" oradan), modelin kendi başarısını göstermez.
    Kartı okuma: şablon cevaptaki kart sayılarının (ör. uzaklık, sıcaklık) modelin cevabında geçme oranı."""
    satirlar = open(yol, encoding="utf-8").read().splitlines()
    random.Random(tohum).shuffle(satirlar)
    top, durum, konu = Counter(), defaultdict(Counter), defaultdict(Counter)
    ornekler = []
    for line in satirlar[:n]:
        r = json.loads(line)
        if not r.get("kart"):
            continue
        facts = json.loads(r["kart"])
        gecmis = []
        for m in r["mesajlar"]:
            c = dr._uret(dr.onek(r["kart"], gecmis, m["soru"]), 0.0)
            gecmis.append((m["soru"], m["cevap"]))
            k = "hesap" if m.get("konu") in HESAP_KONULARI else "ana"
            s = Counter(soru=1, bitti=dr.bitti)
            s["sayi_dogru"] = not check_numbers(c, facts, SABIT)
            s["uydurma"] = not s["sayi_dogru"]
            s["kabul"] = dr.bitti and s["sayi_dogru"] and not sorunlar(c, m["soru"], facts)
            ref = _kart_sayilari(m["cevap"], facts)
            if ref:
                s["ref_kart_sayisi"] += len(ref)
                s["ref_kart_sayisi_bulundu"] += sum(
                    any(not check_numbers(t, {"v": v}) for t, _ in numbers(c)) for _, v in ref)
            s["birebir"] = c.strip() == m["cevap"].strip()
            for hedef in (top, durum[f"{k}:{r.get('durum')}"], konu[m.get("konu", "?")]):
                hedef.update(s)
            if len(ornekler) < 12 and s["uydurma"]:
                ornekler.append((m["soru"], c, check_numbers(c, facts, SABIT)))

    def yaz(ad, s):
        n = s["soru"] or 1
        okuma = f"%{100 * s['ref_kart_sayisi_bulundu'] / s['ref_kart_sayisi']:.0f}" if s["ref_kart_sayisi"] else "-"
        print(f"  {ad:28s} {s['soru']:5d} soru | sitede ilk denemede kabul %{100 * s['kabul'] / n:5.1f} | uydurma sayı "
              f"%{100 * s['uydurma'] / n:5.1f} | bitti %{100 * s['bitti'] / n:5.1f} | kart sayısını okuma {okuma} | "
              f"birebir %{100 * s['birebir'] / n:.1f}")

    print(f"MODELİN KENDİ CEVABI (kod cevabı yok, yeniden deneme yok), {yol}:")
    yaz("hepsi", top)
    for ad in sorted(durum):
        yaz(ad, durum[ad])
    print("  konu başına (en kötü 12, kabul oranına göre):")
    for ad, s in sorted(konu.items(), key=lambda x: x[1]["kabul"] / max(1, x[1]["soru"]))[:12]:
        yaz("  " + ad, s)
    print("  uydurma sayılı örnekler:")
    for q, c, kotu in ornekler:
        print(f"    > {q}\n      {c[:300]}\n      doğrulanmayan: {kotu}")
    return {"hepsi": dict(top), "durum": {k: dict(v) for k, v in durum.items()}}


def olc_serbest(dr, yol, n_kart=10, eslestir=True, tohum=0):
    """Eğitimde geçmeyen sorularla "soruyu yanıtladı mı" ölçümü (lm/olcum/serbest_sorular.json).
    Bir cevap ancak doğrulanmışsa, beklenen konudan söz ediyorsa ve kartı dökmüyorsa "yanıtladı" sayılır."""
    sorular = json.load(open(os.path.join(KOK, "olcum", "serbest_sorular.json"), encoding="utf-8"))["sorular"]
    kartlar = {}
    for line in open(yol, encoding="utf-8"):
        r = json.loads(line)
        if r["id"].startswith(("phobetor", "dso", "cmp")):
            continue
        k = kartlar.setdefault(r["id"], {"kart": r["kart"]})
        if r["tip"] == "anlat":
            k[r["dil"]] = r["mesajlar"][0]["cevap"]
    secim = [k for k in kartlar.values() if "tr" in k and "en" in k]
    random.Random(tohum).shuffle(secim)
    toplam = yanit = 0
    odak = 0.0
    for k in secim[:n_kart]:
        for soru, beklenen in sorular:
            anl = k[dil(soru)]
            c, ok, _ = dr.cevapla(k["kart"], soru, anlatim=anl, eslestir=eslestir)
            toplam += 1
            yanit += ok and SE.konuya_uygun(beklenen, c) and not SE.dokum_mu(c, soru)
            odak += SE.odak_puani(beklenen, c, k["kart"], ok, soru)
    print(f"{toplam} serbest soru üzerinde (eşleştirme {'açık' if eslestir else 'kapalı'}): "
          f"soruyu yanıtlayan doğrulanmış cevap %{100 * yanit / toplam:.1f}, "
          f"odak puanı (her fazladan kart bilgisi -0,25) %{100 * odak / toplam:.1f}")
    return yanit / toplam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sp", required=True)
    ap.add_argument("--olc", help="sohbet test.jsonl: doğruluk ölçümü (kod cevapları ve yeniden denemeler dahil)")
    ap.add_argument("--olc_ham", help="sohbet test.jsonl: modelin kendi ilk cevabı (kod cevabı yok, yeniden deneme yok)")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--hatalar", help="ölçümde ilk denemede geçmeyen cevaplar buraya (jsonl)")
    ap.add_argument("--olc_serbest", help="sohbet test.jsonl: eğitimde geçmeyen sorularla 'soruyu yanıtladı mı' ölçümü")
    ap.add_argument("--n_kart", type=int, default=10)
    ap.add_argument("--eslestirme_yok", action="store_true", help="soru eşleştirmeyi kapat (karşılaştırma için)")
    ap.add_argument("--kart")
    ap.add_argument("--soru")
    a = ap.parse_args()
    dr = Draugr(a.model, a.sp)
    if a.olc_serbest:
        olc_serbest(dr, a.olc_serbest, a.n_kart, not a.eslestirme_yok)
    elif a.olc_ham:
        olc_ham(dr, a.olc_ham, a.n)
    elif a.olc:
        olc(dr, a.olc, a.n, hatalar=a.hatalar)
    elif a.kart:
        if a.soru:
            print(dr.cevapla(a.kart, a.soru)[0])
            return
        gecmis = []
        while True:
            try:
                q = input("> ").strip()
            except EOFError:
                break
            if not q:
                break
            c, _, _ = dr.cevapla(a.kart, q, gecmis)
            print(c)
            gecmis.append((q, c))


if __name__ == "__main__":
    main()
