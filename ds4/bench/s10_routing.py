"""S10: MoE routing variants (logits [1, 384] fp32 -> top-6 expert ids + route weights), exactness and on-card time.

R0  current engine chain: max-centred bf16 top-16 candidates, fp32 pairwise rank, top-6 (layer.exact_topk)
R1  fp32 ttnn.topk(6) directly on the biased scores, weights by fp32 gather of the unbiased scores
R1b fp32 ttnn.topk(6); weights = topk values - bias[idx] via ttnn.embedding of a static bias table (no gather)
R2  ttnn.experimental.deepseek.moe.generalized_moe_gate on bf16 scores (one op; bf16 selection)
R3  host routing: read the logits to the host, top-6 on the CPU, write ids + weights back (trace split in two)
"""
import sys, os, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
from common import open_dev, time_trace, save

dev = open_dev()
E, K, RS = 384, 6, 1.5
torch.manual_seed(0)
L1 = ttnn.L1_MEMORY_CONFIG


def case(t):
    if t == 0:   # the real layer-0 token: fp32 values within 0.002 of each other around the cut-off
        b = torch.full((E,), 10.0); b[:10] = torch.tensor([10.9284, 10.5386, 10.4402, 10.4098, 10.2494, 10.2397, 10.2301,
                                                          10.2258, 10.2235, 10.2228])
        bias = torch.zeros(E)
    else:
        bias = torch.randn(E) * 0.3
        b = 10.2 + torch.randn(E) * 0.05 + bias
    s = b - bias
    return b, s, bias


def ref(b, s):
    i = b.topk(K).indices
    w = s[i]; w = w / w.sum() * RS
    return sorted(i.tolist()), dict(zip(i.tolist(), w.tolist()))


def row(v, dt=ttnn.float32):
    x = ttnn.from_torch(v.view(1, -1).expand(32, -1).contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev,
                        memory_config=L1)
    return ttnn.slice(x, (0, 0), (1, v.numel()))


def tail_weights(w):
    w = ttnn.multiply(w, ttnn.reciprocal(ttnn.sum(w, dim=-1, keepdim=True)))
    return ttnn.typecast(ttnn.multiply(w, RS), ttnn.bfloat16)


def r0(B, S, bias_tab):
    vc = ttnn.subtract(B, ttnn.max(B, dim=-1, keepdim=True))
    _, ci = ttnn.topk(ttnn.typecast(vc, ttnn.bfloat16), 16, dim=-1)
    cv = ttnn.gather(B, -1, ci)
    gt = ttnn.gt(cv, ttnn.transpose(cv, -2, -1))
    rank = ttnn.transpose(ttnn.sum(gt, dim=-1, keepdim=True), -2, -1)
    _, pos = ttnn.topk(ttnn.typecast(ttnn.rsub(rank, 16.0), ttnn.bfloat16), K, dim=-1)
    idx = ttnn.gather(ci, -1, pos)
    return idx, tail_weights(ttnn.gather(S, -1, idx))


def r1(B, S, bias_tab):
    _, idx = ttnn.topk(B, K, dim=-1)
    return idx, tail_weights(ttnn.gather(S, -1, idx))


def r1b(B, S, bias_tab):
    v, idx = ttnn.topk(B, K, dim=-1)                                              # fp32 values
    ir = ttnn.to_layout(ttnn.typecast(idx, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
    bi = ttnn.embedding(ir, bias_tab, layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32)   # [1, K, 32]: bias[idx] in col 0
    bi = ttnn.reshape(ttnn.slice(bi, (0, 0, 0), (1, K, 1)), (1, K))
    return idx, tail_weights(ttnn.subtract(v, bi))


def bias_table(bias):
    """[E, 32] bf16 row-major: col 0 = bf16(bias), col 1 = bf16(bias - col 0), so col0 + col1 is bias to ~16 bits."""
    hi = bias.bfloat16().float(); lo = (bias - hi).bfloat16().float()
    t = torch.zeros(E, 32); t[:, 0] = hi; t[:, 1] = lo
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)


ONES2 = ttnn.from_torch(torch.cat([torch.ones(2, 1), torch.zeros(30, 1)]).expand(32, 32).contiguous(), dtype=ttnn.float32,
                        layout=ttnn.TILE_LAYOUT, device=dev)


def r1c(B, S, tab):
    v, idx = ttnn.topk(B, K, dim=-1)                                              # fp32 values [1, K]
    ir = ttnn.to_layout(ttnn.typecast(idx, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
    bi = ttnn.embedding(ir, tab, layout=ttnn.TILE_LAYOUT)                         # [1, K, 32] bf16: hi, lo
    bi = ttnn.reshape(ttnn.typecast(bi, ttnn.float32), (K, 32))
    bsum = ttnn.matmul(bi, ONES2, compute_kernel_config=CKF)                     # [K, 32]: hi + lo in every col
    bsum = ttnn.transpose(ttnn.slice(bsum, (0, 0), (K, 1)), -2, -1)               # [1, K]
    w = ttnn.subtract(v, bsum)
    return idx, ttnn.multiply(ttnn.divide(w, ttnn.sum(w, dim=-1, keepdim=True)), RS, dtype=ttnn.bfloat16)


CKF = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                             fp32_dest_acc_en=True, packer_l1_acc=False)


# generalized_moe_gate wants a per-token block layout: 2 tiles of [32, 32], 256 experts in face0 (16x16) each,
# transposed within the 16x16 block; one token per core, HEIGHT_SHARDED.
core1 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
shard_in = ttnn.create_sharded_memory_config((64, 32), core1, ttnn.ShardStrategy.HEIGHT,
                                             use_height_and_width_as_shard_shape=True)
shard_out = ttnn.create_sharded_memory_config((32, 32), core1, ttnn.ShardStrategy.HEIGHT,
                                              use_height_and_width_as_shard_shape=True)


def blocks(v, fill, dt):
    full = torch.full((512,), fill, dtype=torch.float32); full[:v.numel()] = v.float()
    t = full.view(2, 16, 16).transpose(1, 2).contiguous()      # each 256-block transposed within its 16x16 face
    return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=shard_in)


GIDX = blocks(torch.arange(512).float(), 0, ttnn.uint16)
GOUT = ttnn.from_torch(torch.zeros(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=shard_out)
GOUTI = ttnn.from_torch(torch.zeros(32, 32), dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=shard_out)


def r2_inputs(s, bias):
    return blocks(s, -1e4, ttnn.bfloat16), blocks(bias, -1e4, ttnn.bfloat16)


def r2(SB, BB):
    w, i = ttnn.experimental.deepseek.moe.generalized_moe_gate(SB, bias_tensor=BB, input_indices_tensor=GIDX, output_tensor=GOUT, output_indices_tensor=GOUTI, eps=1e-20, scaling_factor=RS,
                                                               enable_sigmoid=False, topk=K, output_softmax=False)
    return i, w


res = {}
for name, fn in [x for x in (("R0", r0), ("R1", r1), ("R1b", r1b), ("R1c", r1c), ("R2", None)) if x[0] in os.environ.get("ONLY", "R0 R1 R1c R2").split()]:
    bad = wbad = 0
    for t in range(200):
        b, s, bias = case(t)
        ids, wref = ref(b, s)
        try:
            if fn is None:
                SB, BB = r2_inputs(s, bias)
                idx, w = r2(SB, BB)
                gi = ttnn.to_torch(idx).flatten()[:K].long().tolist(); gw = ttnn.to_torch(w).float().flatten()[:K].tolist()
            else:
                tab = bias_table(bias)
                idx, w = fn(row(b), row(s), tab)
                gi = ttnn.to_torch(idx).flatten()[:K].long().tolist(); gw = ttnn.to_torch(w).float().flatten()[:K].tolist()
        except Exception as e:
            print(name, "FAILED", " / ".join(l for l in str(e).splitlines() if l.strip())[:600]); bad = -1; break
        bad += sorted(gi) != ids
        if sorted(gi) == ids:
            wbad = max(wbad, max(abs(gw[j] - wref[gi[j]]) / wref[gi[j]] for j in range(K)))
    if bad < 0:
        continue
    b, s, bias = case(1)
    if fn is None:
        SB, BB = r2_inputs(s, bias); f = lambda: r2(SB, BB)
    else:
        B, S = row(b), row(s)
        tab = bias_table(bias)
        f = lambda: fn(B, S, tab)
    us = time_trace(dev, f, iters=30) * 1e6
    res[name] = dict(us=us, wrong_sets=bad, max_weight_rel=wbad)
    print(f"{name:4s} {us:7.1f} us   wrong expert sets {bad}/200   max weight rel err {wbad:.2e}", flush=True)

if os.environ.get("ONLY"):
    ttnn.close_device(dev); sys.exit()
# ---- R3: host routing round trip ----------------------------------------------------------------------------------
# Two traces stand in for "layer up to the gate logits" and "experts onwards"; between them the host reads the
# logits, picks the experts, and writes ids + weights into preallocated device tensors.
b, s, bias = case(1)
X = row(b)
IDX = ttnn.from_torch(torch.zeros(1, 1, 1, K, dtype=torch.int32), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
W = ttnn.from_torch(torch.zeros(1, K, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
out = {}
def part_a():
    out["l"] = ttnn.add(X, 0.0)
def part_b():
    out["y"] = ttnn.multiply(W, 1.0)
def both():
    part_a(); part_b()
def capture(fn):
    fn()
    tid = ttnn.begin_trace_capture(dev, cq_id=0); fn(); ttnn.end_trace_capture(dev, tid, cq_id=0)
    return tid
ta, tb, tab_ = capture(part_a), capture(part_b), capture(both)
bias_t = bias.clone()
hidx = torch.zeros(1, 1, 1, K, dtype=torch.int32); hw = torch.zeros(1, K, 32, 32)
N = 200
for mode in ("one trace (no host step)", "split + host routing"):
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(N):
        if mode.startswith("one"):
            ttnn.execute_trace(dev, tab_, cq_id=0, blocking=False)
        else:
            ttnn.execute_trace(dev, ta, cq_id=0, blocking=False)
            lg = ttnn.to_torch(out["l"]).float().view(-1)                      # blocking read of the logits
            sc = lg - bias_t                                                   # host gate (stand-in for sqrtsoftplus)
            i = lg.topk(K).indices
            w = sc[i]; w = w / w.sum() * RS
            hidx[0, 0, 0] = i.int(); hw[0, :, :, 0] = w.view(K, 1)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(hidx, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT), IDX)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(hw, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), W)
            ttnn.execute_trace(dev, tb, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    us = (time.perf_counter() - t0) / N * 1e6
    res["R3 " + mode] = us
    print(f"R3 {mode:28s} {us:7.1f} us per layer (wall clock)", flush=True)
save("s10_routing.json", res)
ttnn.close_device(dev)
