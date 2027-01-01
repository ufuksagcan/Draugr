"""Draugr'ı sıfırdan eğitir. İki aşama:

  on      ön eğitim: düz metin (her parçadan öğrenir)
  sohbet  sohbet eğitimi: kart sohbetleri (yalnızca cevaplardan öğrenir) + biraz genel metin

Kaynak karışımı (--karisim):
  ortak  ortak.py'deki ON_EGITIM_KARISIM / SOHBET_KARISIM ağırlıkları, her satır rastgele bir yerden (eski yol)
  dogal  veri klasöründeki bütün kaynaklar, boyları oranında. Pencereler karıştırılmış sırayla ve yerine
         koymadan okunur: bir turda (--epok 1) her pencere tam bir kez görülür. Astronomi ön eğitimi bununla
         yapılır (lm/colab/draugr_astro_on_egitim_a100.ipynb).

Kayıt: her --kayit_dk dakikada bir (varsayılan 30) <cikti>/son.pt; bir önceki kayıt son_onceki.pt olarak durur.
--yerel verilirse kayıt önce yerel diske yazılır, Drive'a arka planda kopyalanır (eğitim beklemez). Aynı komut
yeniden çalıştırılınca kaldığı adımdan devam eder; oturum koparsa en çok yarım saatlik iş kaybolur. --sure_dk
dolunca kaydedip kendiliğinden durur. Ctrl+C (Colab'da Durdur) da kaydedip çıkar.

Korumalar: gradyan normu sonsuz/NaN olan adım ağırlıklara dokunmadan atlanır; arka arkaya çok adım bozuksa
kaydetmeden durur (çıkış kodu 4, son iyi kayıt korunur). GPU belleği yetmezse çıkış kodu 3 (defter batch'i
yarıya indirip yeniden dener; adım başı parça aynı kalır). torch.compile hata verirse derlemesiz sürer.

    python lm/egit.py --veri /content/veri --cikti /content/drive/MyDrive/Draugr/kucuk_on --boy kucuk \
        --asama on --toplam_token 1.5e9
    python lm/egit.py --veri /content/astro_veri --cikti /content/drive/MyDrive/Draugr/astro_orta2k \
        --boy orta2k --asama on --karisim dogal --epok 1 --yerel /content/kayit
"""
import argparse
import json
import math
import os
import shutil
import sys
import threading
import time
from contextlib import nullcontext

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT, Ayar  # noqa: E402
from ortak import BOYLAR, ON_EGITIM_KARISIM, ON_LR, SOHBET_DOGRULAMA_EK, SOHBET_KARISIM  # noqa: E402

CIKIS_BELLEK = 3   # GPU belleği yetmedi: daha küçük --batch ile yeniden çalıştır
CIKIS_BOZUK = 4    # kayıp/gradyan bozuldu: kaydedilmedi, son iyi kayıt duruyor
CIKIS_VERI = 5     # kayıt başka bir veriyle başlamış


class Veri:
    def __init__(self, klasor, karisim, bolum, blok, maskeli_sohbet, rng, toplam_token=0, en_cok_tekrar=4.0):
        self.blok, self.rng, self.maskeli = blok, rng, maskeli_sohbet
        self.k = {}
        for ad, w in karisim.items():
            yol = os.path.join(klasor, f"{ad}_{bolum}.bin")
            if w <= 0 or not os.path.exists(yol) or os.path.getsize(yol) < 2 * (blok + 2):
                continue
            d = {"tok": np.memmap(yol, dtype=np.uint16, mode="r"), "w": w}
            if ad.startswith("sohbet") and maskeli_sohbet:   # sohbet ve kategori başına doğrulama (sohbet_kart…)
                d["mask"] = np.memmap(os.path.join(klasor, f"{ad}_{bolum}.mask"), dtype=np.uint8, mode="r")
                idx = np.fromfile(os.path.join(klasor, f"{ad}_{bolum}.idx"), dtype=np.int64)
                d["idx"] = idx[idx < len(d["tok"]) - blok - 1]
                if not len(d["idx"]):
                    continue
            self.k[ad] = d
        if not self.k:
            raise SystemExit(f"{klasor} içinde {bolum} verisi bulunamadı (önce paketle.py)")
        # Küçük bir kaynak (ör. Türkçe astronomi) eğitim boyunca en çok `en_cok_tekrar` kez görülsün:
        # ağırlığı fazla gelirse kısılır, payı diğerlerine dağılır (aşırı ezberi önler).
        for _ in range(10):
            if not toplam_token:
                break
            top = sum(d["w"] for d in self.k.values())
            asan = {a: d for a, d in self.k.items()
                    if d["w"] / top * toplam_token / len(d["tok"]) > en_cok_tekrar * 1.001}
            if not asan:
                break
            for d in asan.values():
                d["w"] = en_cok_tekrar * len(d["tok"]) / toplam_token * top
        top = sum(d["w"] for d in self.k.values())
        self.adlar = list(self.k)
        self.p = np.array([self.k[a]["w"] / top for a in self.adlar])

    def satir(self, ad):
        d = self.k[ad]
        if "idx" in d:
            s = int(d["idx"][self.rng.integers(len(d["idx"]))])
        else:
            s = int(self.rng.integers(0, len(d["tok"]) - self.blok - 1))
        x = torch.from_numpy(d["tok"][s:s + self.blok + 1].astype(np.int64))
        m = torch.from_numpy(d["mask"][s + 1:s + self.blok + 1].astype(np.bool_)) if "idx" in d \
            else torch.ones(self.blok, dtype=torch.bool)
        return x[:-1], x[1:], m

    def yigin(self, n, cihaz, ad=None):
        adlar = [ad] * n if ad else self.rng.choice(self.adlar, size=n, p=self.p)
        xs, ys, ms = zip(*(self.satir(a) for a in adlar))
        x, y, m = torch.stack(xs), torch.stack(ys), torch.stack(ms)
        if cihaz == "cuda":
            return x.pin_memory().to(cihaz, non_blocking=True), y.pin_memory().to(cihaz, non_blocking=True), \
                m.pin_memory().to(cihaz, non_blocking=True)
        return x, y, m


class SiraliVeri:
    """Bütün kaynakların (blok+1) parçalık pencereleri, karıştırılmış sırayla ve yerine koymadan.

    Bir turda her pencere tam bir kez görülür. (Rastgele yerden satır seçmek, verinin boyu kadar parça
    işlendiğinde verinin ~%37'sini hiç göstermez, bir kısmını iki üç kez gösterir.) Sonraki turlarda pencere
    sınırları rastgele kayar, sıra yeniden karışır. Sıra tohumdan ve tur numarasından türer; kayıtta yalnızca
    (tur, konum) tutulur, devam edince aynı sıradan sürer."""

    def __init__(self, klasor, adlar, blok, tohum):
        self.blok, self.tohum = blok, tohum
        self.adlar, self.tok = [], []
        for ad in adlar:
            yol = os.path.join(klasor, f"{ad}_train.bin")
            if not os.path.exists(yol) or os.path.getsize(yol) // 2 < 2 * (blok + 1):
                print(f"  (atlandı: {ad}, bir pencereye yetecek kadar parça yok)")
                continue
            self.adlar.append(ad)
            self.tok.append(np.memmap(yol, dtype=np.uint16, mode="r"))
        if not self.adlar:
            raise SystemExit(f"{klasor} içinde eğitim verisi bulunamadı (önce paketle.py)")
        if len(self.adlar) > 255:
            raise SystemExit("en çok 255 kaynak")
        self.uzunluk = {ad: len(t) for ad, t in zip(self.adlar, self.tok)}
        self.epok, self.konum = 0, 0
        self._sira_kur()
        self.tur_pencere = len(self.kid)   # ilk turdaki pencere sayısı = "1 tur"

    def _sira_kur(self):
        rng = np.random.default_rng([self.tohum, self.epok])
        kid, bas = [], []
        for i, t in enumerate(self.tok):
            kayma = 0 if self.epok == 0 else int(rng.integers(self.blok))
            n = (len(t) - 1 - kayma) // self.blok
            kid.append(np.full(n, i, dtype=np.uint8))
            bas.append(kayma + np.arange(n, dtype=np.int64) * self.blok)
        kid, bas = np.concatenate(kid), np.concatenate(bas)
        p = rng.permutation(len(kid))
        self.kid, self.bas = kid[p], bas[p]

    def durum(self):
        return {"epok": self.epok, "konum": self.konum}

    def yukle(self, d):
        if d["epok"] != self.epok:
            self.epok = d["epok"]
            self._sira_kur()
        self.konum = d["konum"]

    def yigin(self, n, cihaz):
        t = np.empty((n, self.blok + 1), dtype=np.int64)
        for j in range(n):
            if self.konum >= len(self.kid):
                self.epok, self.konum = self.epok + 1, 0
                self._sira_kur()
            s = self.bas[self.konum]
            t[j] = self.tok[self.kid[self.konum]][s:s + self.blok + 1]
            self.konum += 1
        t = torch.from_numpy(t)
        if cihaz == "cuda":
            t = t.pin_memory().to(cihaz, non_blocking=True)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous(), None


class SabitDogrulama:
    """Her kaynağın doğrulama bölümünden sabit, eşit aralıklı pencereler: her ölçüm aynı metinde yapılır, eğri
    gürültüsüz olur. "genel" kaynakların eğitimdeki payıyla ağırlıklı ortalama."""

    def __init__(self, klasor, adlar, blok, n_pencere, agirlik):
        self.parca = {}
        for ad in adlar:
            yol = os.path.join(klasor, f"{ad}_val.bin")
            if not os.path.exists(yol) or os.path.getsize(yol) // 2 < blok + 1:   # boş dosya memmap'lenemez
                continue
            tok = np.memmap(yol, dtype=np.uint16, mode="r")
            k = min(n_pencere, (len(tok) - 1) // blok)
            if k < 1:
                continue
            bas = np.linspace(0, len(tok) - blok - 1, k).astype(np.int64)
            self.parca[ad] = torch.from_numpy(np.stack([tok[s:s + blok + 1] for s in bas]).astype(np.int64))
        top = sum(agirlik[a] for a in self.parca) or 1
        self.agirlik = {a: agirlik[a] / top for a in self.parca}

    @torch.no_grad()
    def olc(self, model, oto, cihaz, batch):
        out = {}
        for ad, t in self.parca.items():
            top, n = 0.0, 0
            for j in range(0, len(t), batch):
                p = t[j:j + batch].to(cihaz)
                with oto:
                    _, k = model(p[:, :-1].contiguous(), p[:, 1:].contiguous())
                top += k.item() * len(p)
                n += len(p)
            out[ad] = round(top / n, 4)
        genel = round(sum(self.agirlik[a] * out[a] for a in out), 4) if out else float("nan")
        return out, genel


class Kayitci:
    """son.pt'yi güvenle yazar: geçici dosya + ad değiştirme, bir öncekini son_onceki.pt olarak saklar.
    yerel verilirse önce yerel diske yazar (saniyeler), <cikti>'ya (Drive) kopyalamayı arka planda yapar."""

    def __init__(self, cikti, yerel=""):
        self.cikti, self.yerel, self.is_ = cikti, yerel, None
        if yerel:
            os.makedirs(yerel, exist_ok=True)

    def _yerlestir(self, kaynak, ad):
        hedef = os.path.join(self.cikti, ad)
        gecici = hedef + ".tmp"
        if kaynak != gecici:
            shutil.copyfile(kaynak, gecici)
        if ad == "son.pt" and os.path.exists(hedef):
            os.replace(hedef, os.path.join(self.cikti, "son_onceki.pt"))
        os.replace(gecici, hedef)

    def _kopyala(self, yerel, ad):
        try:
            t0 = time.time()
            self._yerlestir(yerel, ad)
            print(f"  ✓ {ad} Drive'a kopyalandı ({time.time() - t0:.0f} sn)", flush=True)
        except Exception as e:  # Drive dolu ya da koptu: yerel kayıt durur, eğitim sürer
            print(f"  ! {ad} {self.cikti} klasörüne kopyalanamadı ({e}); yerel kayıt duruyor: {yerel}", flush=True)

    def kaydet(self, durum, ad="son.pt", bekle=False):
        self.bekle()
        if not self.yerel:
            gecici = os.path.join(self.cikti, ad + ".tmp")
            torch.save(durum, gecici)
            self._yerlestir(gecici, ad)
            return
        yerel = os.path.join(self.yerel, ad)
        torch.save(durum, yerel + ".tmp")
        os.replace(yerel + ".tmp", yerel)
        self.is_ = threading.Thread(target=self._kopyala, args=(yerel, ad), daemon=True)
        self.is_.start()
        if bekle:
            self.bekle()

    def bekle(self):
        if self.is_ is not None:
            self.is_.join()
            self.is_ = None


def kayit_yukle(cikti, cihaz):
    """son.pt'yi açar; yoksa ya da bozuksa son_onceki.pt'yi dener."""
    for ad in ("son.pt", "son_onceki.pt"):
        yol = os.path.join(cikti, ad)
        if not os.path.exists(yol):
            continue
        try:
            return torch.load(yol, map_location=cihaz, weights_only=False), yol
        except Exception as e:
            print(f"  ! {yol} açılamadı ({e}); bir önceki kayıt deneniyor")
    return None, None


def bellek_hatasi(e):
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def ogrenme_orani(adim, toplam, a):
    isinma = max(1, int(toplam * a.isinma))
    if adim < isinma:
        return a.lr * (adim + 1) / isinma
    t = min(1.0, (adim - isinma) / max(1, toplam - isinma))
    return a.lr * (a.min_lr_orani + (1 - a.min_lr_orani) * 0.5 * (1 + math.cos(math.pi * t)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--boy", default="kucuk", choices=list(BOYLAR))
    ap.add_argument("--asama", default="on", choices=["on", "sohbet"])
    ap.add_argument("--baslangic", default="", help="sohbet aşaması: ön eğitimin model_on.pt dosyası")
    ap.add_argument("--karisim", default="ortak", choices=["ortak", "dogal"])
    ap.add_argument("--haric", default="", help="dogal karışımda alınmayacak kaynaklar, virgülle (ör. web_en)")
    ap.add_argument("--epok", type=float, default=0, help="dogal karışım: verinin kaç tur görüleceği (--toplam_token yerine)")
    ap.add_argument("--toplam_token", type=float, default=1.5e9)
    ap.add_argument("--batch", type=int, default=32, help="GPU'ya bir seferde giren satır")
    ap.add_argument("--yigin_token", type=float, default=2 ** 19, help="bir adımdaki toplam parça (birikimle)")
    ap.add_argument("--lr", type=float, default=0)
    ap.add_argument("--min_lr_orani", type=float, default=0.1)
    ap.add_argument("--isinma", type=float, default=0.02)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--kayit_dk", type=float, default=30)
    ap.add_argument("--yerel", default="", help="kaydı önce bu yerel klasöre yaz, --cikti'ya arka planda kopyala")
    ap.add_argument("--sure_dk", type=float, default=0, help="bu kadar dakika sonra kaydet ve dur (0 = sınırsız)")
    ap.add_argument("--degerlendir_her", type=int, default=250)
    ap.add_argument("--dogrulama_pencere", type=int, default=16, help="dogal: kaynak başına sabit doğrulama penceresi")
    ap.add_argument("--derle", type=int, default=1, help="torch.compile (1/0)")
    ap.add_argument("--birim_saat", type=float, default=5.4, help="kestirim için GPU'nun saatlik Colab birimi (0 = yazma)")
    ap.add_argument("--olcum", type=int, default=0, help="yalnızca hız ölçümü: bu kadar adım koş, kestirimi yaz, çık")
    ap.add_argument("--en_cok_tekrar", type=float, default=4.0, help="ortak karışım: bir kaynağın en çok kaç kez görüleceği")
    ap.add_argument("--blok", type=int, default=0, help="bağlam uzunluğu (0 = boyun varsayılanı); RoPE kaydedilmez, ön eğitim 1024 ile yapılmış olsa da sohbet aşaması daha uzun bağlamla sürdürülebilir")
    ap.add_argument("--bozuk_sinir", type=int, default=20, help="arka arkaya bu kadar bozuk adımda dur")
    ap.add_argument("--tohum", type=int, default=1337)
    a = ap.parse_args()

    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    if a.lr == 0:
        a.lr = ON_LR.get(a.boy, 1.2e-3) if a.asama == "on" else 3e-4
    dogal = a.karisim == "dogal"
    if dogal and a.asama != "on":
        raise SystemExit("--karisim dogal yalnızca ön eğitim (--asama on) için")
    os.makedirs(a.cikti, exist_ok=True)
    meta = json.load(open(os.path.join(a.veri, "meta.json")))
    ayar = Ayar(sozluk=meta["_sozluk"], **{**BOYLAR[a.boy], **({"blok": a.blok} if a.blok else {})})
    torch.manual_seed(a.tohum)
    rng = np.random.default_rng(a.tohum)

    if dogal:
        haric = {x.strip() for x in a.haric.split(",") if x.strip()}
        adlar = sorted(k for k, v in meta.items()
                       if not k.startswith("_") and isinstance(v, dict) and v.get("train") and k not in haric)
        egitim = SiraliVeri(a.veri, adlar, ayar.blok, a.tohum)
        top = sum(egitim.uzunluk.values())
        agirlik = {ad: egitim.uzunluk[ad] / top for ad in egitim.adlar}
        dogrulama = SabitDogrulama(a.veri, egitim.adlar, ayar.blok, a.dogrulama_pencere, agirlik)
        if a.epok > 0:
            a.toplam_token = a.epok * egitim.tur_pencere * ayar.blok
        veri_imza = {"kaynak": dict(egitim.uzunluk), "sp_md5": meta.get("_sp_md5")}
        print(f"veri: {len(egitim.adlar)} kaynak, {top / 1e9:.3f} milyar eğitim parçası "
              f"(1 tur = {egitim.tur_pencere:,} pencere){' | hariç: ' + ', '.join(sorted(haric)) if haric else ''}")
        print("kaynak payları:", {ad: round(p, 3) for ad, p in sorted(agirlik.items(), key=lambda x: -x[1])})
    else:
        karisim = ON_EGITIM_KARISIM if a.asama == "on" else SOHBET_KARISIM
        egitim = Veri(a.veri, karisim, "train", ayar.blok, a.asama == "sohbet", rng, a.toplam_token, a.en_cok_tekrar)
        # doğrulama: eğitim kaynakları + sohbette kategori başına kayıp (kart / astronomi / genel; paketle --sohbet_ek)
        dk = {**karisim, **({ad: 1.0 for ad in SOHBET_DOGRULAMA_EK} if a.asama == "sohbet" else {})}
        dogrulama = Veri(a.veri, dk, "val", ayar.blok, a.asama == "sohbet", np.random.default_rng(0))
        # devam ederken veri değişmişse (Kaggle çekirdeğinin yeni sürümü, başka temizlik ayarı) dur: çıkış kodu 5
        veri_imza = {"kaynak": {ad: int(len(d["tok"])) for ad, d in egitim.k.items()}, "sp_md5": meta.get("_sp_md5")}
        print("kaynak payları:", {k: round(float(p), 3) for k, p in zip(egitim.adlar, egitim.p)})

    birikim = max(1, round(a.yigin_token / (a.batch * ayar.blok)))
    adim_token = birikim * a.batch * ayar.blok
    toplam_adim = max(1, int(a.toplam_token // adim_token))

    model = GPT(ayar).to(cihaz)
    print(f"model {a.boy}: {model.parametre_sayisi() / 1e6:.1f} M parametre | adım başı {adim_token:,} parça "
          f"({a.batch}×{ayar.blok}×{birikim}) | {toplam_adim:,} adım = {toplam_adim * adim_token / 1e9:.2f} milyar parça"
          f" | en yüksek öğrenme oranı {a.lr:.1e}")
    bf16 = cihaz == "cuda" and torch.cuda.get_device_capability()[0] >= 8  # T4 bf16yi yalnızca öykünür, yavaş
    tur = torch.bfloat16 if bf16 else torch.float16
    oto = torch.autocast(cihaz, dtype=tur) if cihaz == "cuda" else nullcontext()
    olcek = torch.amp.GradScaler(enabled=(cihaz == "cuda" and not bf16))
    if cihaz == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    opt = model.optimizer(a.lr, a.wd, cihaz=cihaz)

    kayitci = Kayitci(a.cikti, a.yerel)
    adim, gorulen_token, en_iyi, atlanan = 0, 0, float("inf"), 0
    d, yol = kayit_yukle(a.cikti, cihaz)
    if d is not None:
        if d["asama"] != a.asama or d["boy"] != a.boy:
            raise SystemExit(f"{yol} başka bir eğitime ait ({d['boy']}/{d['asama']}); başka --cikti seç")
        if d.get("adim_token", adim_token) != adim_token:
            raise SystemExit(f"{yol} adım başı {d['adim_token']:,} parçayla başlamış, şimdi {adim_token:,}: "
                             f"--yigin_token ve --batch'i ilk çalıştırmadaki gibi ver")
        if d.get("veri_imza") and d["veri_imza"] != veri_imza:
            print(f"{yol} başka bir veriyle (ya da sözlükle) başlamış.\n  kayıttaki: {d['veri_imza']}\n  şimdiki:  {veri_imza}")
            print("Aynı Kaggle sürümünü ve aynı ayarları (--haric; sohbette temizlik ayarları) kullan ya da yeni bir "
                  "--cikti ile baştan başla.")
            sys.exit(CIKIS_VERI)
        model.load_state_dict(d["model"])
        opt.load_state_dict(d["opt"])
        olcek.load_state_dict(d["olcek"])
        adim, gorulen_token, en_iyi, atlanan = d["adim"], d["token"], d.get("en_iyi", en_iyi), d.get("atlanan", 0)
        rng.bit_generator.state = d["rng"]
        torch.set_rng_state(d["torch_rng"].cpu())  # map_location GPU’ya taşısa da CPU tensörü olmalı
        if dogal and d.get("sira"):
            egitim.yukle(d["sira"])
        print(f"KALDIĞI YERDEN DEVAM ({os.path.basename(yol)}): adım {adim:,} / {toplam_adim:,} "
              f"({gorulen_token / 1e9:.2f} milyar parça)")
        if d.get("bitti"):
            print("Bu eğitim zaten bitmiş.")
            return
    elif a.baslangic:
        d = torch.load(a.baslangic, map_location=cihaz, weights_only=False)
        model.load_state_dict(d["model"])
        print(f"ağırlıklar {a.baslangic} dosyasından alındı")
    d = None

    calis = torch.compile(model) if (a.derle and cihaz == "cuda") else model
    derli = calis is not model

    def durum(bitti=False):
        return {"model": model.state_dict(), "opt": opt.state_dict(), "olcek": olcek.state_dict(), "adim": adim,
                "token": gorulen_token, "en_iyi": en_iyi, "atlanan": atlanan, "rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(), "asama": a.asama, "boy": a.boy, "ayar": ayar.__dict__,
                "args": vars(a), "bitti": bitti, "adim_token": adim_token, "veri_imza": veri_imza,
                "sira": egitim.durum() if dogal else None}

    @torch.no_grad()
    def degerlendir(n=20, ag=None):
        ag = ag or calis
        model.eval()
        if dogal:
            out, genel = dogrulama.olc(model, oto, cihaz, a.batch)
            model.train()
            return out, genel
        # Her ölçüm aynı pencerelerde (eskiden her seferinde başka rastgele pencereler: eğri gürültülüydü)
        dogrulama.rng = np.random.default_rng(0)
        out = {}
        for ad in dogrulama.adlar:
            ks = []
            for _ in range(max(1, n // 2)):
                x, y, m = dogrulama.yigin(min(a.batch, 16), cihaz, ad)
                with oto:
                    _, k = ag(x, y, m)
                ks.append(k.item())
            out[ad] = round(float(np.mean(ks)), 4)
        model.train()
        # "genel": yalnız eğitimdeki kaynakların ortalaması (kategori başına kayıplar sohbetin içinde zaten var)
        ana = [out[x] for x in dogrulama.adlar if x in egitim.k] or list(out.values())
        return out, round(float(np.mean(ana)), 4)

    def bir_adim():
        kayip_top = torch.zeros((), device=cihaz)
        for _ in range(birikim):
            x, y, m = egitim.yigin(a.batch, cihaz)
            with oto:
                _, kayip = calis(x, y, m)
                kayip = kayip / birikim
            olcek.scale(kayip).backward()
            kayip_top += kayip.detach()
        olcek.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if olcek.is_enabled():           # fp16: bozuk adımı GradScaler atlar
            olcek.step(opt)
            olcek.update()
            saglam = True
        else:                            # bf16/CPU: bozuk gradyanı ağırlıklara hiç uygulama
            saglam = bool(torch.isfinite(gn))
            if saglam:
                opt.step()
        opt.zero_grad(set_to_none=True)
        return kayip_top, gn, saglam

    gunluk = open(os.path.join(a.cikti, "gunluk.jsonl"), "a")
    t_basla = t_kayit = time.time()
    olcum_t0, olcum_adim0, ilk_adim = None, adim, adim
    ust_uste_bozuk = 0
    if adim == 0 and a.baslangic and not a.olcum:
        # Başlangıç ölçümü: ön eğitim ağırlıklarının kaybı. astro_on'un buradan ne kadar yükseldiği = unutma.
        dk0, ort0 = degerlendir(ag=model)
        print(f"  başlangıç doğrulama kaybı (adım 0): genel {ort0:.4f} | {dk0}", flush=True)
        gunluk.write(json.dumps({"adim": 0, "dogrulama": dk0, "genel": ort0}) + "\n")
        gunluk.flush()
    model.train()
    try:
        while adim < toplam_adim:
            lr = ogrenme_orani(adim, toplam_adim, a)
            for g in opt.param_groups:
                g["lr"] = lr
            sira_once = egitim.durum() if dogal else None
            try:
                kayip_top, gn, saglam = bir_adim()
            except Exception as e:
                opt.zero_grad(set_to_none=True)
                if bellek_hatasi(e):
                    print(f"\nGPU BELLEĞİ YETMEDİ (--batch {a.batch}). Daha küçük --batch ile yeniden çalıştır "
                          f"(adım başı parça aynı kalır). Hata: {str(e)[:200]}", flush=True)
                    kayitci.bekle()
                    sys.exit(CIKIS_BELLEK)
                if derli and adim == ilk_adim:
                    print(f"\n! torch.compile çalışmadı, derlemesiz sürüyorum (daha yavaş). Hata: {repr(e)[:300]}", flush=True)
                    calis, derli = model, False
                    if dogal:
                        egitim.yukle(sira_once)
                    continue
                raise
            adim += 1
            gorulen_token += adim_token
            if adim == ilk_adim + 1:   # bu batch belleğe sığdı: defter bir dahaki oturumda doğrudan bununla başlar
                with open(os.path.join(a.cikti, "batch.json"), "w") as f:
                    json.dump({"batch": a.batch, "gpu": torch.cuda.get_device_name() if cihaz == "cuda" else "CPU"}, f)
            if saglam:
                ust_uste_bozuk = 0
            else:
                atlanan += 1
                ust_uste_bozuk += 1
                print(f"  ! adım {adim:,}: gradyan bozuk (NaN/sonsuz), adım atlandı ({ust_uste_bozuk} arka arkaya)", flush=True)
                if ust_uste_bozuk >= a.bozuk_sinir:
                    print(f"\nEĞİTİM BOZULDU: {ust_uste_bozuk} adım arka arkaya bozuk. Kaydedilmeden durdu; son iyi kayıt "
                          f"{a.cikti}/son.pt. --lr'yi düşürüp (ör. {a.lr * 0.6:.1e}) aynı komutla devam et.", flush=True)
                    kayitci.bekle()
                    sys.exit(CIKIS_BOZUK)

            if olcum_t0 is None and adim - ilk_adim == 5:          # derleme ısınması bitti, hız ölçümü buradan başlar
                if cihaz == "cuda":
                    torch.cuda.synchronize()
                olcum_t0, olcum_adim0 = time.time(), adim
            if adim % 10 == 0 or adim == toplam_adim:
                k = kayip_top.item()
                hiz = (adim - olcum_adim0) * adim_token / (time.time() - olcum_t0) if olcum_t0 and adim > olcum_adim0 else 0
                kalan_sa = (toplam_adim - adim) * adim_token / hiz / 3600 if hiz else float("nan")
                birim = f" ≈ {kalan_sa * a.birim_saat:.0f} birim" if a.birim_saat > 0 else ""
                print(f"adım {adim:,}/{toplam_adim:,} kayıp {k:.3f} gn {float(gn):.2f} lr {lr:.2e} | {hiz:,.0f} parça/sn | "
                      f"kalan ≈ {kalan_sa:.1f} sa{birim}", flush=True)
                gunluk.write(json.dumps({"adim": adim, "kayip": round(k, 4) if math.isfinite(k) else None,
                                         "gn": round(float(gn), 3) if math.isfinite(float(gn)) else None, "lr": lr,
                                         "hiz": round(hiz), "token": gorulen_token, "zaman": time.time()}) + "\n")
                gunluk.flush()
                if a.olcum and adim - olcum_adim0 >= a.olcum:
                    gpu = torch.cuda.get_device_name() if cihaz == "cuda" else "CPU"
                    print(f"\nÖLÇÜM ({gpu}, {a.boy}): {hiz:,.0f} parça/sn → {a.toplam_token / 1e9:.2f} milyar parça "
                          f"{a.toplam_token / hiz / 3600:.1f} saat sürer.")
                    return

            if adim % a.degerlendir_her == 0 or (adim == toplam_adim and not a.olcum):
                dk, ort = degerlendir()
                print(f"  doğrulama kaybı: genel {ort:.4f} | {dk}", flush=True)
                gunluk.write(json.dumps({"adim": adim, "dogrulama": dk, "genel": ort}) + "\n")
                gunluk.flush()
                if ort < en_iyi:
                    en_iyi = ort

            simdi = time.time()
            if simdi - t_kayit >= a.kayit_dk * 60 and ust_uste_bozuk == 0:
                kayitci.kaydet(durum())
                t_kayit = simdi
                print(f"  ✓ kaydedildi (adım {adim:,})", flush=True)
            if a.sure_dk and simdi - t_basla >= a.sure_dk * 60:
                kayitci.kaydet(durum(), bekle=True)
                print(f"Süre doldu, kaydedildi. Devam etmek için aynı komutu yeniden çalıştır (adım {adim:,}).")
                return
    except KeyboardInterrupt:
        print(f"\nDurduruldu: adım {adim:,} kaydediliyor (bitmesini bekle)…", flush=True)
        kayitci.kaydet(durum(), bekle=True)
        print("Kaydedildi. Devam etmek için aynı komutu yeniden çalıştır.", flush=True)
        return

    kayitci.kaydet(durum(bitti=True), bekle=True)
    kayitci.kaydet({"model": model.state_dict(), "ayar": ayar.__dict__, "boy": a.boy, "asama": a.asama,
                    "veri_imza": veri_imza, "token": gorulen_token}, ad=f"model_{a.asama}.pt", bekle=True)
    sure = (time.time() - t_basla) / 3600
    print(f"Eğitim bitti ({sure:.1f} sa bu oturumda, atlanan adım {atlanan}): {os.path.join(a.cikti, f'model_{a.asama}.pt')}")


if __name__ == "__main__":
    main()
