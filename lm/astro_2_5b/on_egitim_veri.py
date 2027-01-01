"""Astronomi ön eğitim verisini Kaggle'dan indirir ve Draugr sözlüğüyle paketler (Colab'da, eğitim oturumunda).

Kaynak: Kaggle çekirdeği ufuksacan/draugr-astro-son2'nin çıktısı, astro/final/<kaynak>.jsonl.gz (3,19 milyar
İngilizce parça; web_en hariç 1,93 milyar açık lisanslı). Sürüm sabit verilir (…/versions/8): her oturum aynı
veriyi indirir, kaldığı yerden süren eğitim aynı pencereleri görür. Veri doğrudan Kaggle'dan Colab'a iner.

    python lm/astro_2_5b/on_egitim_veri.py --surum ufuksacan/draugr-astro-son2/versions/8 \
        --ham /content/astro_ham --cikti /content/astro_veri --sp model/draugr_sp.model [--haric web_en]

Çıktı: paketle.py biçimi (<kaynak>_train.bin / _val.bin, uint16; meta.json). Her kaynağın parça sayısı
çekirdeğin raporuyla karşılaştırılır (aynı sözlükle birebir tutmalı). Aynı ayarla yeniden çalıştırılırsa bir şey
yapmadan çıkar. Colab'da KAGGLE_API_TOKEN ortam değişkeni gerekir (defter gizli anahtardan koyar).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # lm/


def md5(yol):
    h = hashlib.md5()
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    return h.hexdigest()


def indir(surum, yol, hedef, deneme=6):
    """Çekirdek çıktısından tek dosya; Kaggle'ın 429/5xx cevaplarında bekleyip yeniden dener."""
    import kagglehub
    for i in range(deneme):
        try:
            return kagglehub.notebook_output_download(surum, path=yol, output_dir=hedef)
        except Exception as e:  # noqa: BLE001  (kagglehub çeşitli hata türleri atıyor)
            bekle = min(300, 30 * 2 ** i)
            if i == deneme - 1:
                raise
            print(f"  ! {yol} indirilemedi ({str(e)[:160]}); {bekle} sn sonra yeniden", flush=True)
            time.sleep(bekle)


def hazir_mi(cikti, beklenen):
    yol = os.path.join(cikti, "meta.json")
    if not os.path.exists(yol):
        return False
    meta = json.load(open(yol))
    if any(meta.get(k) != v for k, v in beklenen.items()):
        return False
    for ad in meta.get("_kaynaklar", []):
        for bolum in ("train", "val"):
            f = os.path.join(cikti, f"{ad}_{bolum}.bin")
            if not os.path.exists(f) or os.path.getsize(f) != 2 * meta[ad][bolum]:
                return False
    return bool(meta.get("_kaynaklar"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surum", default="ufuksacan/draugr-astro-son2/versions/8", help="Kaggle çekirdeği (sürümüyle)")
    ap.add_argument("--klasor", default="astro/final", help="çekirdek çıktısında .jsonl.gz dosyalarının klasörü")
    ap.add_argument("--rapor", default="astro/rapor_son2.json", help="kaynak ve parça sayılarını veren rapor")
    ap.add_argument("--ham", required=True, help="indirilen .jsonl.gz dosyaları buraya")
    ap.add_argument("--cikti", required=True, help="paketlenmiş veri buraya")
    ap.add_argument("--sp", default=os.path.join(KOK, "..", "model", "draugr_sp.model"))
    ap.add_argument("--haric", default="", help="alınmayacak kaynaklar, virgülle (ör. web_en)")
    ap.add_argument("--yalniz", default="", help="yalnızca bu kaynaklar, virgülle (deneme için)")
    ap.add_argument("--isci", type=int, default=os.cpu_count())
    a = ap.parse_args()

    haric = sorted(x.strip() for x in a.haric.split(",") if x.strip())
    yalniz = sorted(x.strip() for x in a.yalniz.split(",") if x.strip())
    beklenen = {"_surum": a.surum, "_sp_md5": md5(a.sp), "_haric": haric, "_yalniz": yalniz}
    if hazir_mi(a.cikti, beklenen):
        meta = json.load(open(os.path.join(a.cikti, "meta.json")))
        top = sum(meta[ad]["train"] for ad in meta["_kaynaklar"])
        print(f"Veri hazır ({a.cikti}): {len(meta['_kaynaklar'])} kaynak, {top / 1e9:.3f} milyar eğitim parçası. Atlandı.")
        return

    t0 = time.time()
    os.makedirs(a.ham, exist_ok=True)
    rapor = json.load(open(indir(a.surum, a.rapor, a.ham)))
    kaynak = rapor["kaynak"]
    adlar = [k for k in sorted(kaynak) if k not in haric and (not yalniz or k in yalniz)]
    if not adlar:
        raise SystemExit("hiç kaynak seçilmedi")
    print(f"{a.surum}: {len(adlar)} kaynak, raporda {sum(kaynak[k]['token'] for k in adlar) / 1e9:.3f} milyar parça"
          f"{' (hariç: ' + ', '.join(haric) + ')' if haric else ''}", flush=True)

    # 1. İndir (kagglehub tamamlanan dosyayı yeniden indirmez)
    gz = {}
    for k in adlar:
        gz[k] = indir(a.surum, f"{a.klasor}/{k}.jsonl.gz", a.ham)
        print(f"  ↓ {k}: {os.path.getsize(gz[k]) / 1e6:,.0f} MB", flush=True)
    print(f"İndirme bitti ({time.time() - t0:.0f} sn). Paketleniyor ({a.isci} çekirdek)…", flush=True)

    # 2. Paketle: yalnızca seçilen kaynaklar, temiz bir klasöre (paketle.py klasördeki eski meta.json'a ekler)
    t1 = time.time()
    secili = os.path.join(a.ham, "_secili")
    shutil.rmtree(secili, ignore_errors=True)
    shutil.rmtree(a.cikti, ignore_errors=True)
    os.makedirs(secili)
    for k in adlar:
        os.symlink(os.path.abspath(gz[k]), os.path.join(secili, f"{k}.jsonl.gz"))
    subprocess.run([sys.executable, os.path.join(KOK, "paketle.py"), "--ham", secili, "--sp", a.sp,
                    "--cikti", a.cikti, "--isci", str(a.isci)], check=True)

    # 3. Rapora karşı denetim: paket = rapordaki parça + belge başına bir <eos>
    meta = json.load(open(os.path.join(a.cikti, "meta.json")))
    sorunlu = []
    for k in adlar:
        n = meta[k]["train"] + meta[k]["val"]
        beklenen_n = kaynak[k]["token"] + kaynak[k]["belge"]
        if n != beklenen_n:
            sorunlu.append(f"{k}: paket {n:,}, rapor {beklenen_n:,}")
    if sorunlu:
        print("! Parça sayıları raporla tutmuyor (farklı sözlük ya da eksik indirme?):\n  " + "\n  ".join(sorunlu))
    else:
        print(f"✓ {len(adlar)} kaynağın parça sayısı raporla birebir aynı.")
    meta.update(beklenen)
    meta["_kaynaklar"] = adlar
    meta["_rapor"] = {k: kaynak[k] for k in adlar}
    json.dump(meta, open(os.path.join(a.cikti, "meta.json"), "w"), indent=1)
    top = sum(meta[k]["train"] for k in adlar)
    print(f"Veri hazır: {top / 1e9:.3f} milyar eğitim parçası, {sum(meta[k]['val'] for k in adlar) / 1e6:.1f} milyon "
          f"doğrulama | paketleme {time.time() - t1:.0f} sn, toplam {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
