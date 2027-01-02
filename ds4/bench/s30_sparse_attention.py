"""S30: the attention of the compressed layers: window (128 rows) + 512 picked rows of the compressed KV cache + sink, against fp64."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save, tt
from weights import Checkpoint
from native_ops import WindowAttention
ck = Checkpoint(); dev = open_dev(); res = {}; H, DH, WIN, RD, NC = 64, 512, 128, 64, 16384; L1 = ttnn.L1_MEMORY_CONFIG
sink = ck.get("layers.2.attn.attn_sink").float()
inv = 1.0 / (160000.0 ** (torch.arange(0, RD, 2).double() / RD)); fr = torch.polar(torch.ones(40000, RD // 2).double(), torch.outer(torch.arange(40000).double(), inv))
def rot(x, f):
    y = x.clone(); z = torch.view_as_complex(x[..., -RD:].contiguous().view(*x.shape[:-1], -1, 2)); y[..., -RD:] = torch.view_as_real(z * f).flatten(-2); return y
rel = lambda a, b: ((a - b).norm() / b.norm()).item()
rm = lambda x, d, mem: ttnn.from_torch(x, dtype=d, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mem)
torch.manual_seed(0); far = rot(torch.randn(NC, DH).double(), fr[torch.arange(NC) * 2]).bfloat16().double(); cache = rm(far.bfloat16(), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
for T, NF in ((1, 0), (1, 4), (2, 4), (4, 4)):
    op = WindowAttention(dev, fr.to(torch.complex64), sink, DH ** -0.5, tokens=T, far=NF); worst = 0.0
    for p0, have in ((33000, 512), (200, 100), (1000, 500)):
        n = T + 200; base = p0 - 200; kv = torch.randn(n, DH).bfloat16().double(); rk = torch.stack([rot(kv[i], fr[base + i]) for i in range(n)])       # rows of positions base ..
        ring = torch.zeros(WIN, DH)
        for q in range(p0 - WIN, p0): ring[q % WIN] = rk[q - base].float()
        idx = torch.full((T, max(NF, 1) * 128), -1, dtype=torch.int64)
        for t in range(T if NF else 0): idx[t, :have] = torch.randperm(min(NC, p0 // 2))[:have].sort().values if have < p0 // 2 else torch.arange(have)
        q = torch.randn(T * H, DH) + 0.7 * kv[torch.randint(130, 199, (T * H,))] + (1.2 * far[idx[0, torch.randint(0, have, (T * H,))]] if NF else 0); q = q.bfloat16().double()
        Kt = op.new_ring(ring, p0); ki = torch.zeros(32, DH); ki[:T] = kv[200:].float()
        Q, KV, P = tt(q.float(), dev, mem=L1), tt(ki, dev, mem=L1), rm(torch.tensor([[p0] * 8], dtype=torch.int32), ttnn.uint32, L1)
        I = rm(torch.where(idx < 0, 0xFFFFFFFF, idx).to(torch.uint32), ttnn.uint32, L1)
        kw = dict(cache=cache, idx=I) if NF else {}
        o = ttnn.to_torch(op(Q, KV, Kt, P, **kw)).double()[0]; got = o[:, :T].permute(1, 0, 2).reshape(T, H, DH); want = []
        for t in range(T):
            K = rk[200 + t - WIN + 1: 200 + t + 1]
            if NF: K = torch.cat([K, far[idx[t][idx[t] >= 0]]])
            l = torch.cat([rot(q[t * H:(t + 1) * H], fr[p0 + t]) @ K.t() * DH ** -0.5, sink.double()[:, None]], 1)
            want.append(rot(l.softmax(-1)[:, :-1] @ K, fr[p0 + t].conj()))
        e = rel(got, torch.stack(want)); worst = max(worst, e)
    us = time_trace(dev, lambda: op(Q, KV, Kt, P, **kw), iters=100) * 1e6
    res[f"T{T} far{NF * 128}"] = dict(us=us, worst_rel=worst); print(f"{T} tokens, 128 + {NF * 128:3d} rows: {us:5.1f} us   worst rel err {worst:.1e} over 3 cases (last {e:.1e})", flush=True)
save("s30_sparse_attention.json", res); ttnn.close_device(dev)
