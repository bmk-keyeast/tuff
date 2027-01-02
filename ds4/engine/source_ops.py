"""What the source layers of the compressed attention do besides their own attention (S37): append one token group to the compressed KV cache and
to the index keys (KV sources: layers 2, 8, 14, 20), and pick the 512 rows the following layers read (index sources: 2, 8, 14, 20, 24, .. 36).
One token per step. Every step runs the same ops, so one trace serves both the steps that complete a group and those that do not."""
import torch
import ttnn
from attn_ops import Indexer
from hc_ops import L1, acc, _kern, _cb
from layer import _Norm, tile
from native_ops import Fp8Dense, XS

DR = ttnn.DRAM_MEMORY_CONFIG
CORE = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})


class Source:
    def __init__(self, cfg, ck, L, freqs_cis, ratio, owns_kv, cache=None, keys=None):
        """cache [rows, 512] bf16 row-major, keys [rows, 128] bf16 tiles, both in DRAM: the shared tensors this layer appends to or reads."""
        self.next = None                                                                                   # if set: where a step leaves its kv | score; whoever set it copies it to `state` before the next step, so a step can be repeated
        dev = cfg.dev; self.cfg, self.dev, self.ratio, self.owns, self.cache, self.keys = cfg, dev, ratio, owns_kv, cache, keys
        a = f"layers.{L}.attn."; g = lambda n: ck.get(a + n)
        self.wq = Fp8Dense(dev, ck, a + "indexer.wq_b.weight", heads=4, xs=XS)                                   # -> [32 heads, 128]
        self.wp = tile((g("indexer.weights_proj.weight") / 64 * 2 ** XS).t(), dev, mem=DR)                          # 1/64 = 128^-.5 32^-.5: exact in bf16
        self.idx = Indexer(dev, ratio)
        cs = torch.stack([freqs_cis.real, freqs_cis.imag], -1).flatten(1).float()
        self.table = ttnn.from_torch(cs.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=L1 if len(cs) <= 4096 else DR)
        self.R = [tile(torch.eye(128), dev) for _ in range(2)]                                             # Rq, Rk: see src_rope.cpp
        if owns_kv:
            w = [g("compressor.wkv.weight")] + ([g("compressor.wgate.weight")] if ratio > 1 else [])
            self.wc = tile(torch.cat(w).t() * 2 ** XS, dev, mem=DR); self.pc = cfg.gemv(5120, 512 * len(w), 1, 8)
            self.wk = tile(g("indexer.wk.weight").t(), dev)
            self.n1, self.n2 = _Norm(cfg, g("compressor.norm.weight"), 8), _Norm(cfg, g("indexer.k_norm.weight"), 4)
            self.state = tile(torch.zeros(32, 1024), dev, ttnn.float32)                                    # kv | gate score of the token before

    def _op(self, f, ct, tensors, cb_bytes, rt_tensors):
        rt = ttnn.RuntimeArgs(); rt[0][0] = [t.buffer_address() for t in rt_tensors]
        ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=[_kern(f, CORE, ct + sum((acc(t) for t in tensors), []), rt, ttnn.ReaderConfigDescriptor())],
                                                        semaphores=[], cbs=[_cb(0, ttnn.uint32, cb_bytes, 1, CORE)]))

    def mm(self, a, b, pc=None, dt=ttnn.bfloat16):
        return ttnn.matmul(a, b, program_config=pc, memory_config=L1, compute_kernel_config=self.cfg.ck_hifi, dtype=dt)

    def __call__(self, x, qr, pos):
        """x: attention input, qr: q_norm(x @ wq_a), both times 2^-XS as the layer's norms give them, pos: uint32 tensor. -> the 512 rows [1, 512] uint32"""
        self._op("src_rope.cpp", [self.ratio], [pos, self.table, self.R[0]], 256 + 4096, [pos, self.table, *self.R])
        if self.owns:
            c = self.mm(x, self.wc, self.pc, ttnn.float32)
            if self.ratio > 1:                                       # softmax over the two tokens of a group = sigmoid of the score difference
                kv, sc = ttnn.slice(c, (0, 0), (32, 512)), ttnn.slice(c, (0, 512), (32, 1024))
                k0, s0 = ttnn.slice(self.state, (0, 0), (32, 512)), ttnn.slice(self.state, (0, 512), (32, 1024))
                lat = ttnn.add(k0, ttnn.multiply(ttnn.sigmoid(ttnn.subtract(sc, s0)), ttnn.subtract(kv, k0)), dtype=ttnn.bfloat16)
                ttnn.copy(c, self.state if self.next is None else self.next)
            else:
                lat = ttnn.typecast(c, ttnn.bfloat16)
            lat = self.n1(lat, 1e-20)
            key = self.mm(self.n2(self.mm(lat, self.wk), 1e-20), self.R[1])
            tail = self.mm(ttnn.slice(lat, (0, 384), (32, 512)), self.R[1])
            io = [pos, lat, tail, key, self.cache, self.keys]; self._op("src_store.cpp", [self.ratio], io, 64 + 1024 + 256, io)
        q = self.mm(self.wq(qr), self.R[0])
        return self.idx(q, self.mm(x, self.wp, self.cfg.gemv(5120, 32, 1, 16)), self.keys, pos)          # (ttnn's own config: 119 us instead of 16)
