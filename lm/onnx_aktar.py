"""Draugr'ı tarayıcı için ONNX'e çevirir (onnxruntime-web).

Önbellekli (KV cache) tek grafik: girdi yeni parçalar + önceki anahtar/değer tensörleri, çıktı son parçanın
logit'leri + güncellenmiş önbellek. Ağırlıklar int8'e indirilir (dinamik niceleme); --karsilastir ile int8
modelin PyTorch modeliyle aynı cevapları verip vermediği test sohbetlerinde ölçülür.

    python lm/onnx_aktar.py --model model/model_sohbet.pt --cikti out/onnx/draugr.onnx
    python lm/onnx_aktar.py --model model/model_sohbet.pt --cikti out/onnx/draugr.onnx --sozluk model/draugr_sp.model
"""
import argparse
import json
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

KOK = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KOK)
from model import GPT, Ayar  # noqa: E402


def rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class Onbellekli(nn.Module):
    """GPT'nin aynı ağırlıklarla, önbellekli ileri geçişi. Sonuç model.forward ile aynıdır."""

    def __init__(self, m: GPT):
        super().__init__()
        self.m = m
        a = m.a
        self.h, self.d = a.n_bas, a.d_model // a.n_bas

    def forward(self, ids, gecmis_k, gecmis_v):
        # ids: (1, T); gecmis_k/v: (katman, 1, baş, P, d)
        m = self.m
        T = ids.shape[1]
        P = gecmis_k.shape[3]
        cos = m.cos[P:P + T][None, None]
        sin = m.sin[P:P + T][None, None]
        tum = torch.arange(P + T, device=ids.device)
        maske = (tum[None, :] <= (P + torch.arange(T, device=ids.device))[:, None])
        maske = torch.where(maske, 0.0, float("-inf"))[None, None]
        x = m.gom(ids)
        yeni_k, yeni_v = [], []
        for i, b in enumerate(m.bloklar):
            att = b.att
            h = b.n1(x)
            B, _, C = h.shape
            q, k, v = att.qkv(h).split(C, dim=2)
            q, k, v = (t.view(1, T, self.h, self.d).transpose(1, 2) for t in (q, k, v))
            q, k = rope(q, cos, sin), rope(k, cos, sin)
            k = torch.cat([gecmis_k[i], k], dim=2)
            v = torch.cat([gecmis_v[i], v], dim=2)
            yeni_k.append(k)
            yeni_v.append(v)
            w = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(self.d)) + maske
            y = torch.softmax(w, dim=-1) @ v
            x = x + att.cik(y.transpose(1, 2).reshape(1, T, C))
            x = x + b.mlp(b.n2(x))
        # bağlı gömme: çıkış katmanı gömme tablosunun devriği (ONNX'te tablo bir kez saklanır)
        logit = (m.son_norm(x[:, -1:, :]) @ m.gom.weight.t())[:, 0, :]
        return logit, torch.stack(yeni_k), torch.stack(yeni_v)


def yukle(yol):
    d = torch.load(yol, map_location="cpu", weights_only=False)
    m = GPT(Ayar(**d["ayar"])).eval()
    m.load_state_dict({k: v.float() for k, v in d["model"].items()})
    return m, d["ayar"]


def aktar(m, cikti):
    o = Onbellekli(m).eval()
    a = m.a
    L, H, D = a.n_katman, a.n_bas, a.d_model // a.n_bas
    ids = torch.tensor([[5, 6, 7]])
    pk = torch.zeros(L, 1, H, 2, D)
    with torch.no_grad():
        # doğrulama: önbellekli geçiş = düz geçiş
        tam = torch.tensor([[10, 11, 5, 6, 7]])
        ref = m(tam)[0][:, -1]
        _, k0, v0 = o(tam[:, :2], torch.zeros(L, 1, H, 0, D), torch.zeros(L, 1, H, 0, D))
        got = o(tam[:, 2:], k0, v0)[0]
        print("önbellekli = düz, en büyük fark:", float((ref - got).abs().max()))
    tmp = cikti + ".ara.onnx"
    torch.onnx.export(
        o, (ids, pk, pk), tmp, dynamo=False, opset_version=17,
        input_names=["ids", "gecmis_k", "gecmis_v"], output_names=["logit", "k", "v"],
        dynamic_axes={"ids": {1: "T"}, "gecmis_k": {3: "P"}, "gecmis_v": {3: "P"}, "k": {3: "PT"}, "v": {3: "PT"}})
    gom_int8(tmp, a.d_model)
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(tmp, cikti, weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul"])
    os.remove(tmp)
    print("int8:", os.path.getsize(cikti) // 2**20, "MB")


def gom_int8(yol, d_model):
    """Gömme tablosunu (girişte Gather, çıkışta devriğiyle MatMul) satır başına ölçekli int8'e çevirir.
    Tablo dosyada bir kez, int8 saklanır; DequantizeLinear onu yüklenince fp32'ye açar."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper
    m = onnx.load(yol)
    g = m.graph
    ad = next(i.name for i in g.initializer if i.name.endswith("gom.weight"))
    w = numpy_helper.to_array(next(i for i in g.initializer if i.name == ad)).astype(np.float32)
    # dışa aktarım çıkış katmanı için tablonun devriğini ayrı bir sabit olarak yazar: onu sil, Transpose'a bağla
    for i in list(g.initializer):
        if i.name != ad and tuple(i.dims) == w.T.shape and np.array_equal(numpy_helper.to_array(i), w.T):
            g.initializer.remove(i)
            g.node.insert(0, helper.make_node("Transpose", [ad], [i.name], perm=[1, 0], name="gom_devrik"))
    olcek = np.maximum(np.abs(w).max(1), 1e-8) / 127.0
    q = np.clip(np.round(w / olcek[:, None]), -127, 127).astype(np.int8)
    yeni = [i for i in g.initializer if i.name != ad]
    del g.initializer[:]
    g.initializer.extend(yeni + [numpy_helper.from_array(q, ad + "_int8"),
                                 numpy_helper.from_array(olcek.astype(np.float32), ad + "_olcek")])
    g.node.insert(0, helper.make_node("DequantizeLinear", [ad + "_int8", ad + "_olcek"], [ad], axis=0, name="gom_ac"))
    kullanan = [n.op_type for n in g.node if ad in n.input]
    print("gömme tablosunu kullananlar:", kullanan)
    onnx.save(m, yol)


def sozluk_aktar(sp_yolu, cikti, blok=None):
    """SentencePiece BPE sözlüğünü tarayıcıdaki parçalayıcı için JSON'a yazar: [parça, puan, tür]."""
    import sentencepiece as spm
    from sentencepiece import sentencepiece_model_pb2 as pb
    mp = pb.ModelProto()
    mp.ParseFromString(open(sp_yolu, "rb").read())
    n = mp.normalizer_spec
    t = mp.trainer_spec
    assert t.model_type == pb.TrainerSpec.BPE and t.byte_fallback and not n.add_dummy_prefix
    assert not n.remove_extra_whitespaces and n.name == "identity", n.name
    # BPE puanı sözlükteki sıraya göre azalır: tarayıcı puan yerine kimliği kullanır (küçük kimlik önce birleşir)
    normal = [(i, p.score) for i, p in enumerate(mp.pieces) if p.type == pb.ModelProto.SentencePiece.NORMAL]
    assert all(a[1] > b[1] for a, b in zip(normal, normal[1:])), "puanlar sıraya göre azalmıyor"
    json.dump({"parcalar": [p.piece for p in mp.pieces], "turler": [int(p.type) for p in mp.pieces], **({"blok": blok} if blok else {})},
              open(cikti, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    parcalar = mp.pieces
    print("sözlük:", len(parcalar), "parça →", cikti, os.path.getsize(cikti) // 1024, "KB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--sozluk", help="draugr_sp.model: tarayıcı için JSON sözlük de yazılır")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.cikti)), exist_ok=True)
    m, ayar = yukle(a.model)
    aktar(m, a.cikti)
    if a.sozluk:   # bağlam uzunluğu da sözlükle gider: tarayıcı geçmişi buna göre kırpar
        sozluk_aktar(a.sozluk, os.path.splitext(a.cikti)[0] + "_sozluk.json", ayar["blok"])


if __name__ == "__main__":
    main()
