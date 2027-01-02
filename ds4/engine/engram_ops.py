"""The n-gram memory of layers 1 and 14 (S41): H += sigmoid(ssqrt(<H_i, w_i key_i> / (|H_i| |key_i|))) value, with (key_0..3, value) = wkv @ rows.
The rows (24 table rows of 256, 6144 numbers a token) come from the host: the two tables are 100 GB each. One token per step."""
import torch
import ttnn
from hc_ops import L1
from layer import tile
from native_ops import NativeGemv, XS, fp8_common_scale, pack_fp8, upload_pages

D = 5120


class Engram:
    def __init__(self, cfg, ck, L):
        self.cfg, dev = cfg, cfg.dev; p = f"layers.{L}.engram."
        w, sc, self.snr = fp8_common_scale(ck, p + "wkv.weight")
        self.w, self.op = upload_pages(dev, pack_fp8(w)), NativeGemv(dev, w.shape[1], D, n8=5, scale=sc, xs=XS)       # 4 keys and the value as 5 slots
        q = torch.zeros(32, D); q[:4] = ck.raw(p + "q_weight").float() * ck.raw(p + "k_weight").float()
        self.qk = tile(q, dev)
        e = torch.zeros(1, 4, 32, 32); e[0, range(4), range(4), 0] = 1.0                                        # row 0 of key i -> row i
        self.E = tile(e, dev)

    def __call__(self, H, rows):
        """H [32, 5120] (rows 0..3), rows [32, 6144] (row 0) times 2^-XS -> H'"""
        hi, F = self.cfg.ck_hifi, ttnn.float32; kv = self.op(rows, w8=self.w)
        mm = lambda a, b, dt=ttnn.bfloat16: ttnn.matmul(a, b, memory_config=L1, compute_kernel_config=hi, dtype=dt, core_grid=ttnn.CoreGrid(y=4, x=10))
        key = ttnn.reshape(ttnn.sum(mm(self.E, ttnn.slice(kv, (0, 0, 0, 0), (1, 4, 32, D))), dim=1), (32, D))
        s = lambda a, b, k: ttnn.sum(ttnn.multiply(a, b, dtype=F), dim=-1, keepdim=True, scalar=k, compute_kernel_config=hi)
        dot = s(ttnn.multiply(H, self.qk, dtype=F), key, D ** -0.5)
        r = ttnn.multiply(dot, ttnn.rsqrt(ttnn.multiply(ttnn.add(s(H, H, 1 / D), 1e-20), ttnn.add(s(key, key, 1 / D), 1e-20))))
        g = ttnn.sigmoid(ttnn.multiply(ttnn.sign(r), ttnn.sqrt(ttnn.clamp(ttnn.abs(r), min=1e-6))))
        return ttnn.add(H, ttnn.multiply(ttnn.slice(kv, (0, 4, 0, 0), (1, 5, 1, D)), ttnn.pad(ttnn.slice(g, (0, 0), (4, 1)), [(0, 28), (0, 0)], 0.0)), memory_config=L1)
