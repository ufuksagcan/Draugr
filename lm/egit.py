"""Draugr'ı sıfırdan eğitir. İki aşama:

  on      ön eğitim: genel Türkçe + astronomi metni + kart sohbetleri (her parçadan öğrenir)
  sohbet  sohbet eğitimi: kart sohbetleri (yalnızca cevaplardan öğrenir) + biraz genel metin

Her --kayit_dk dakikada bir (varsayılan 30) <cikti>/son.pt'ye kaydeder. Aynı komut yeniden çalıştırılınca
kaldığı adımdan devam eder; oturum koparsa en çok yarım saatlik iş kaybolur. --sure_dk dolunca kaydedip
kendiliğinden durur (Colab/Kaggle oturum sınırından önce).

    python lm/egit.py --veri /content/veri --cikti /content/drive/MyDrive/Draugr/kucuk_on --boy kucuk \
        --asama on --toplam_token 1.5e9
"""
import argparse
import json
import math
import os
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT, Ayar  # noqa: E402
from ortak import BOYLAR, ON_EGITIM_KARISIM, SOHBET_KARISIM  # noqa: E402


class Veri:
    def __init__(self, klasor, karisim, bolum, blok, maskeli_sohbet, rng, toplam_token=0, en_cok_tekrar=4.0):
        self.blok, self.rng, self.maskeli = blok, rng, maskeli_sohbet
        self.k = {}
        for ad, w in karisim.items():
            yol = os.path.join(klasor, f"{ad}_{bolum}.bin")
            if w <= 0 or not os.path.exists(yol) or os.path.getsize(yol) < 2 * (blok + 2):
                continue
            d = {"tok": np.memmap(yol, dtype=np.uint16, mode="r"), "w": w}
            if ad == "sohbet" and maskeli_sohbet:
                d["mask"] = np.memmap(os.path.join(klasor, f"sohbet_{bolum}.mask"), dtype=np.uint8, mode="r")
                idx = np.fromfile(os.path.join(klasor, f"sohbet_{bolum}.idx"), dtype=np.int64)
                d["idx"] = idx[idx < len(d["tok"]) - blok - 1]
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


def ogrenme_orani(adim, toplam, a):
    isinma = max(1, int(toplam * a.isinma))
    if adim < isinma:
        return a.lr * (adim + 1) / isinma
    t = min(1.0, (adim - isinma) / max(1, toplam - isinma))
    return a.lr * (a.min_lr_orani + (1 - a.min_lr_orani) * 0.5 * (1 + math.cos(math.pi * t)))


def kaydet(yol, durum):
    tmp = yol + ".tmp"
    torch.save(durum, tmp)
    os.replace(tmp, yol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--boy", default="kucuk", choices=list(BOYLAR))
    ap.add_argument("--asama", default="on", choices=["on", "sohbet"])
    ap.add_argument("--baslangic", default="", help="sohbet aşaması: ön eğitimin model_on.pt dosyası")
    ap.add_argument("--toplam_token", type=float, default=1.5e9)
    ap.add_argument("--batch", type=int, default=32, help="GPU'ya bir seferde giren satır")
    ap.add_argument("--yigin_token", type=float, default=2 ** 19, help="bir adımdaki toplam parça (birikimle)")
    ap.add_argument("--lr", type=float, default=0)
    ap.add_argument("--min_lr_orani", type=float, default=0.1)
    ap.add_argument("--isinma", type=float, default=0.02)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--kayit_dk", type=float, default=30)
    ap.add_argument("--sure_dk", type=float, default=0, help="bu kadar dakika sonra kaydet ve dur (0 = sınırsız)")
    ap.add_argument("--degerlendir_her", type=int, default=250)
    ap.add_argument("--derle", type=int, default=1, help="torch.compile (1/0)")
    ap.add_argument("--birim_saat", type=float, default=5.4, help="kestirim için GPU'nun saatlik Colab birimi")
    ap.add_argument("--olcum", type=int, default=0, help="yalnızca hız ölçümü: bu kadar adım koş, kestirimi yaz, çık")
    ap.add_argument("--en_cok_tekrar", type=float, default=4.0, help="bir kaynağın en çok kaç kez görüleceği")
    ap.add_argument("--blok", type=int, default=0, help="bağlam uzunluğu (0 = boyun varsayılanı); RoPE kaydedilmez, ön eğitim 1024 ile yapılmış olsa da sohbet aşaması daha uzun bağlamla sürdürülebilir")
    ap.add_argument("--tohum", type=int, default=1337)
    a = ap.parse_args()

    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    if a.lr == 0:
        a.lr = {"on": 3e-3 if a.boy == "mini" else (2e-3 if a.boy == "kucuk" else 1.2e-3), "sohbet": 3e-4}[a.asama]
    os.makedirs(a.cikti, exist_ok=True)
    meta = json.load(open(os.path.join(a.veri, "meta.json")))
    ayar = Ayar(sozluk=meta["_sozluk"], **{**BOYLAR[a.boy], **({"blok": a.blok} if a.blok else {})})
    karisim = ON_EGITIM_KARISIM if a.asama == "on" else SOHBET_KARISIM
    torch.manual_seed(a.tohum)
    rng = np.random.default_rng(a.tohum)
    egitim = Veri(a.veri, karisim, "train", ayar.blok, a.asama == "sohbet", rng, a.toplam_token, a.en_cok_tekrar)
    dogrulama = Veri(a.veri, karisim, "val", ayar.blok, a.asama == "sohbet", np.random.default_rng(0))
    print("kaynak payları:", {k: round(float(p), 3) for k, p in zip(egitim.adlar, egitim.p)})

    birikim = max(1, round(a.yigin_token / (a.batch * ayar.blok)))
    adim_token = birikim * a.batch * ayar.blok
    toplam_adim = max(1, int(a.toplam_token // adim_token))

    model = GPT(ayar).to(cihaz)
    print(f"model {a.boy}: {model.parametre_sayisi() / 1e6:.1f} M parametre | adım başı {adim_token:,} parça "
          f"({a.batch}×{ayar.blok}×{birikim}) | {toplam_adim:,} adım = {toplam_adim * adim_token / 1e9:.2f} milyar parça")
    bf16 = cihaz == "cuda" and torch.cuda.get_device_capability()[0] >= 8  # T4 bf16yi yalnızca öykünür, yavaş
    tur = torch.bfloat16 if bf16 else torch.float16
    oto = torch.autocast(cihaz, dtype=tur) if cihaz == "cuda" else nullcontext()
    olcek = torch.amp.GradScaler(enabled=(cihaz == "cuda" and not bf16))
    if cihaz == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    opt = model.optimizer(a.lr, a.wd, cihaz=cihaz)

    son_yol = os.path.join(a.cikti, "son.pt")
    adim, gorulen_token, en_iyi = 0, 0, float("inf")
    if os.path.exists(son_yol):
        d = torch.load(son_yol, map_location=cihaz, weights_only=False)
        if d["asama"] != a.asama or d["boy"] != a.boy:
            raise SystemExit(f"{son_yol} başka bir eğitime ait ({d['boy']}/{d['asama']}); başka --cikti seç")
        model.load_state_dict(d["model"])
        opt.load_state_dict(d["opt"])
        olcek.load_state_dict(d["olcek"])
        adim, gorulen_token, en_iyi = d["adim"], d["token"], d.get("en_iyi", en_iyi)
        rng.bit_generator.state = d["rng"]
        torch.set_rng_state(d["torch_rng"].cpu())  # map_location GPU’ya taşısa da CPU tensörü olmalı
        print(f"KALDIĞI YERDEN DEVAM: adım {adim:,} / {toplam_adim:,} ({gorulen_token / 1e9:.2f} milyar parça)")
        if d.get("bitti"):
            print("Bu eğitim zaten bitmiş.")
            return
    elif a.baslangic:
        d = torch.load(a.baslangic, map_location=cihaz, weights_only=False)
        model.load_state_dict(d["model"])
        print(f"ağırlıklar {a.baslangic} dosyasından alındı")

    calis = torch.compile(model) if (a.derle and cihaz == "cuda") else model

    def durum(bitti=False):
        return {"model": model.state_dict(), "opt": opt.state_dict(), "olcek": olcek.state_dict(), "adim": adim,
                "token": gorulen_token, "en_iyi": en_iyi, "rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(), "asama": a.asama, "boy": a.boy, "ayar": ayar.__dict__,
                "args": vars(a), "bitti": bitti}

    @torch.no_grad()
    def degerlendir(n=20):
        model.eval()
        out = {}
        for ad in dogrulama.adlar:
            ks = []
            for _ in range(max(1, n // 2)):
                x, y, m = dogrulama.yigin(min(a.batch, 16), cihaz, ad)
                with oto:
                    _, k = calis(x, y, m)
                ks.append(k.item())
            out[ad] = round(float(np.mean(ks)), 4)
        model.train()
        return out

    gunluk = open(os.path.join(a.cikti, "gunluk.jsonl"), "a")
    t_basla = t_kayit = time.time()
    olcum_t0, olcum_adim0, ilk_adim = None, adim, adim
    model.train()
    while adim < toplam_adim:
        lr = ogrenme_orani(adim, toplam_adim, a)
        for g in opt.param_groups:
            g["lr"] = lr
        kayip_top = torch.zeros((), device=cihaz)
        for _ in range(birikim):
            x, y, m = egitim.yigin(a.batch, cihaz)
            with oto:
                _, kayip = calis(x, y, m)
                kayip = kayip / birikim
            olcek.scale(kayip).backward()
            kayip_top += kayip.detach()
        olcek.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        olcek.step(opt)
        olcek.update()
        opt.zero_grad(set_to_none=True)
        adim += 1
        gorulen_token += adim_token

        if olcum_t0 is None and adim - ilk_adim == 5:          # derleme ısınması bitti, hız ölçümü buradan başlar
            if cihaz == "cuda":
                torch.cuda.synchronize()
            olcum_t0, olcum_adim0 = time.time(), adim
        if adim % 10 == 0 or adim == toplam_adim:
            kayip_top = kayip_top.item()
            hiz = (adim - olcum_adim0) * adim_token / (time.time() - olcum_t0) if olcum_t0 and adim > olcum_adim0 else 0
            kalan_sa = (toplam_adim - adim) * adim_token / hiz / 3600 if hiz else float("nan")
            print(f"adım {adim:,}/{toplam_adim:,} kayıp {kayip_top:.3f} lr {lr:.2e} | {hiz:,.0f} parça/sn | "
                  f"kalan ≈ {kalan_sa:.1f} sa ≈ {kalan_sa * a.birim_saat:.0f} birim", flush=True)
            gunluk.write(json.dumps({"adim": adim, "kayip": round(kayip_top, 4), "lr": lr, "hiz": round(hiz),
                                     "token": gorulen_token, "zaman": time.time()}) + "\n")
            gunluk.flush()
            if a.olcum and adim - olcum_adim0 >= a.olcum:
                gpu = torch.cuda.get_device_name() if cihaz == "cuda" else "CPU"
                print(f"\nÖLÇÜM ({gpu}, {a.boy}): {hiz:,.0f} parça/sn → {a.toplam_token / 1e9:.2f} milyar parça "
                      f"{a.toplam_token / hiz / 3600:.1f} saat sürer.")
                return

        if adim % a.degerlendir_her == 0 or (adim == toplam_adim and not a.olcum):
            dk = degerlendir()
            ort = float(np.mean(list(dk.values())))
            print(f"  doğrulama kaybı: {dk}", flush=True)
            gunluk.write(json.dumps({"adim": adim, "dogrulama": dk}) + "\n")
            if ort < en_iyi:
                en_iyi = ort

        simdi = time.time()
        if simdi - t_kayit >= a.kayit_dk * 60:
            kaydet(son_yol, durum())
            t_kayit = simdi
            print(f"  ✓ kaydedildi ({son_yol})", flush=True)
        if a.sure_dk and simdi - t_basla >= a.sure_dk * 60:
            kaydet(son_yol, durum())
            print(f"Süre doldu, kaydedildi. Devam etmek için aynı komutu yeniden çalıştır (adım {adim:,}).")
            return

    kaydet(son_yol, durum(bitti=True))
    kaydet(os.path.join(a.cikti, f"model_{a.asama}.pt"), {"model": model.state_dict(), "ayar": ayar.__dict__,
                                                          "boy": a.boy, "asama": a.asama})
    print(f"Eğitim bitti: {os.path.join(a.cikti, f'model_{a.asama}.pt')}")


if __name__ == "__main__":
    main()
