"""S25: the fused window attention (kernels/attn_*.cpp) for 1..8 tokens against fp64, at positions before, across and after
the ring wrap; then ONE captured trace replayed over consecutive positions (only the position tensor changes)."""
import os, sys, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save, tt
from weights import Checkpoint
from native_ops import WindowAttention
ck = Checkpoint(); dev = open_dev(); res = {}; H, DH, WIN, RD = 64, 512, 128, 64
sink = ck.get("layers.0.attn.attn_sink").float()
inv = 1.0 / (10000.0 ** (torch.arange(0, RD, 2).double() / RD)); fr = torch.polar(torch.ones(4096, RD // 2).double(), torch.outer(torch.arange(4096).double(), inv))
def rot(x, p, sign=1):                                                     # x [.., 512] at position p
    y = x.clone(); z = torch.view_as_complex(x[..., -RD:].contiguous().view(*x.shape[:-1], -1, 2)); f = fr[p] if sign > 0 else fr[p].conj()
    y[..., -RD:] = torch.view_as_real(z * f).flatten(-2); return y
def exact(q, kvs, p):                                                      # q [64, 512]; kvs: rotated rows of positions 0..p
    K = kvs[max(0, p - WIN + 1): p + 1]
    l = torch.cat([rot(q, p) @ K.t() * DH ** -0.5, sink.double()[:, None]], 1)
    return rot(l.softmax(-1)[:, :-1] @ K, p, -1)
rel = lambda a, b: ((a - b).norm() / b.norm()).item()
pos_t = lambda p: ttnn.from_torch(torch.tensor([[p] * 8], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
torch.manual_seed(0)
for T in (1, 2, 4, 6, 8):
    op = WindowAttention(dev, fr.to(torch.complex64), sink, DH ** -0.5, tokens=T); worst = 0.0
    for p0 in (3, 120, 127, 155, 300):
        n = p0 + T
        kv = torch.randn(n, DH).bfloat16().double(); q = (torch.randn(T * H, DH) + 0.7 * kv[torch.randint(max(0, p0 - 60), p0, (T * H,))]).bfloat16().double()
        rk = torch.stack([rot(kv[i], i) for i in range(n)])
        ring = torch.zeros(WIN, DH)
        for i in range(max(0, p0 - WIN), p0): ring[i % WIN] = rk[i].float()
        Kt = op.new_ring(ring, p0); kv_in = torch.zeros(32, DH); kv_in[:T] = kv[p0:].float()
        o = ttnn.to_torch(op(tt(q.float(), dev, mem=ttnn.L1_MEMORY_CONFIG), tt(kv_in, dev, mem=ttnn.L1_MEMORY_CONFIG), Kt, pos_t(p0))).double()[0]     # [8, 32, 4096]
        got = o[:, :T].permute(1, 0, 2).reshape(T, H, DH)
        want = torch.stack([exact(q[t * H:(t + 1) * H], rk[: p0 + t + 1], p0 + t) for t in range(T)])
        worst = max(worst, rel(got, want))
    Q, KV, P = tt(q.float(), dev, mem=ttnn.L1_MEMORY_CONFIG), tt(kv_in, dev, mem=ttnn.L1_MEMORY_CONFIG), pos_t(p0)
    t = time_trace(dev, lambda: op(Q, KV, Kt, P), iters=100) * 1e6
    res[f"T{T}"] = dict(us=t, worst_rel=worst); print(f"{T} tokens: {t:5.1f} us   worst rel err {worst:.1e} over 5 positions", flush=True)
# one trace, 40 consecutive positions across two ring wraps
op = WindowAttention(dev, fr.to(torch.complex64), sink, DH ** -0.5, tokens=1); p0 = 110; N = 40
kv = torch.randn(p0 + N, DH).bfloat16().double(); rk = torch.stack([rot(kv[i], i) for i in range(p0 + N)])
ring = torch.zeros(WIN, DH); ring[:p0] = rk[:p0].float(); Kt = op.new_ring(ring, p0)
Q, KV, P = (ttnn.allocate_tensor_on_device(ttnn.Shape(s), d, l, dev, ttnn.L1_MEMORY_CONFIG) for s, d, l in
            (([H, DH], ttnn.bfloat16, ttnn.TILE_LAYOUT), ([32, DH], ttnn.bfloat16, ttnn.TILE_LAYOUT), ([1, 8], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)))
host = lambda x, d, l: ttnn.from_torch(x, dtype=d, layout=l)
ring0 = ttnn.clone(Kt); op(Q, KV, Kt, P); tid = ttnn.begin_trace_capture(dev, cq_id=0); op(Q, KV, Kt, P); ttnn.end_trace_capture(dev, tid, cq_id=0)
ttnn.copy(ring0, Kt); worst = 0.0
for i in range(N):
    p = p0 + i; q = (torch.randn(H, DH) + 0.7 * kv[torch.randint(p - 60, p, (H,))]).bfloat16().double(); k = torch.zeros(32, DH); k[0] = kv[p].float()
    ttnn.copy_host_to_device_tensor(host(q.float(), ttnn.bfloat16, ttnn.TILE_LAYOUT), Q); ttnn.copy_host_to_device_tensor(host(k, ttnn.bfloat16, ttnn.TILE_LAYOUT), KV)
    ttnn.copy_host_to_device_tensor(host(torch.tensor([[p] * 8], dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT), P)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    worst = max(worst, rel(ttnn.to_torch(op.out).double()[0, :, 0].reshape(H, DH), exact(q, rk[: p + 1], p)))
res["one_trace"] = dict(steps=N, first=p0, worst_rel=worst); print(f"one trace over positions {p0}..{p0 + N - 1}: worst rel err {worst:.1e}", flush=True)
save("s25_attention.json", res); ttnn.close_device(dev)
