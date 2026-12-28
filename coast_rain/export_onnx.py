"""Export a 3-seed coast_net checkpoint (.pt) to a single weight-fp16 ONNX model.

Usage:
    python coast_rain/export_onnx.py coast_rain/coast_net_2026.pt coast_rain/coast_net_2026_fp16.onnx

Compresses large float32 weight tensors to float16 with Cast-to-float32 nodes so
the file shrinks from ~32 MB to ~16 MB while CPU inference runs at native fp32
speed in ONNX Runtime (~0.6 s per forecast).
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LAGS = [1, 2, 3, 4, 6, 9, 12]
LEADS = 6
G = 120
BOX = 32
R0, C0 = 58, 70
NF = 13
NS = 10


def _block(a, b, s=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU(),
        nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU(),
    )


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        w, u, v = (48, 96, 160, 224), 64, 80
        self.e = nn.ModuleList([
            _block(len(LAGS) * 2 + 2, w[0]),
            _block(w[0], w[1], 2),
            _block(w[1], w[2], 2),
            _block(w[2], w[3], 2),
        ])
        self.film = nn.Linear(NS, 2 * w[3])
        self.drop = nn.Dropout2d(0.15)
        self.d = nn.ModuleList([
            _block(w[3] + w[2], w[2]),
            _block(w[2] + w[1], w[1]),
            _block(w[1] + w[0], u),
        ])
        self.lead = nn.Embedding(LEADS, 16)
        self.head = nn.Sequential(
            _block(u + 16 + NF + NS + 1, v),
            nn.Dropout2d(0.1),
            nn.Conv2d(v, 2, 1),
        )
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, G), torch.linspace(-1, 1, G), indexing="ij")
        self.register_buffer("xy", torch.stack([xx, yy])[None])
        self.register_buffer("el", torch.zeros(1, 1, BOX, BOX))

    def forward(self, x, h, mf, sc):
        B = x.shape[0]
        x = x.float()
        x = torch.where(x > 0, (x / 2.0 - 32.0 - 5.0) / 25.0, torch.zeros_like(x)) * h[..., None, None]
        z = torch.cat([x, h[..., None, None].expand(-1, -1, G, G), self.xy.expand(B, -1, -1, -1)], 1)
        skips = []
        for enc in self.e:
            z = enc(z)
            skips.append(z)
        a, b = self.film(sc)[..., None, None].chunk(2, 1)
        z = self.drop(z * (1.0 + a) + b)
        for i, dec in enumerate(self.d):
            z = torch.cat([
                F.interpolate(z, size=skips[2 - i].shape[-2:], mode="bilinear", align_corners=False),
                skips[2 - i],
            ], 1)
            if i == 2:
                z = z[:, :, R0 - 2:R0 + BOX + 2, C0 - 2:C0 + BOX + 2]
            z = dec(z)
        z = z[:, :, 2:-2, 2:-2]
        L = self.lead.weight[None].expand(B, -1, -1).reshape(B * LEADS, 16, 1, 1).expand(-1, -1, BOX, BOX)
        n = F.interpolate(mf.reshape(B * LEADS, NF, 3, 3), size=(BOX, BOX), mode="bilinear", align_corners=False)
        c = sc[:, None].expand(-1, LEADS, -1).reshape(B * LEADS, NS, 1, 1).expand(-1, -1, BOX, BOX)
        z = z[:, None].expand(-1, LEADS, -1, -1, -1).reshape(B * LEADS, -1, BOX, BOX)
        return self.head(torch.cat([z, L, n, c, self.el.expand(B * LEADS, -1, -1, -1)], 1)).reshape(B, LEADS, 2, BOX, BOX)


class EnsembleProb(nn.Module):
    def __init__(self, state_dicts):
        super().__init__()
        self.nets = nn.ModuleList()
        for sd in state_dicts:
            net = Net()
            net.load_state_dict(sd)
            net.eval()
            self.nets.append(net)

    def forward(self, x, h, mf, sc):
        probs = [torch.sigmoid(net(x, h, mf, sc)) for net in self.nets]
        return torch.stack(probs, dim=0).mean(dim=0)


def export_model(src_pt, dst_onnx):
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, numpy_helper

    sds = torch.load(src_pt, map_location="cpu", weights_only=False)
    ens = EnsembleProb(sds).eval()

    rng = np.random.default_rng(42)
    x = torch.from_numpy(rng.choice([0, 78, 95, 115, 140], size=(1, 7, G, G)).astype(np.uint8))
    h = torch.ones((1, 7), dtype=torch.float32)
    mf = torch.from_numpy(rng.uniform(0, 1.5, size=(1, LEADS, NF, 3, 3)).astype(np.float32))
    sc = torch.from_numpy(rng.uniform(-1, 1, size=(1, NS)).astype(np.float32))

    with torch.no_grad():
        ref = ens(x, h, mf, sc).numpy()

    tmp_fp32 = dst_onnx + ".fp32.tmp"
    torch.onnx.export(
        ens,
        (x, h, mf, sc),
        tmp_fp32,
        input_names=["x", "h", "mf", "sc"],
        output_names=["prob"],
        opset_version=18,
        dynamo=False,
        do_constant_folding=True,
    )

    model = onnx.load(tmp_fp32)
    graph = model.graph
    new_inits, cast_nodes = [], []
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= 256:
                f16_name = init.name + "_f16"
                new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=f16_name))
                cast_nodes.append(
                    onnx.helper.make_node("Cast", inputs=[f16_name], outputs=[init.name], to=TensorProto.FLOAT)
                )
                continue
        new_inits.append(init)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    for node in reversed(cast_nodes):
        graph.node.insert(0, node)
    onnx.save(model, dst_onnx)
    os.remove(tmp_fp32)

    sess = ort.InferenceSession(dst_onnx, providers=["CPUExecutionProvider"])
    t0 = time.time()
    out = sess.run(None, {"x": x.numpy(), "h": h.numpy(), "mf": mf.numpy(), "sc": sc.numpy()})[0]
    diff = np.abs(ref - out)
    print(f"Exported {dst_onnx} ({os.path.getsize(dst_onnx) / 1e6:.2f} MB) | "
          f"max_diff={diff.max():.6f} mean_diff={diff.mean():.6f} latency={(time.time()-t0)*1000:.0f} ms")
    assert diff.max() < 2e-3, f"Parity check failed: max_diff={diff.max()}"


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    export_model(sys.argv[1], sys.argv[2])
