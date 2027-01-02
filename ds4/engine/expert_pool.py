"""The experts the card holds, when it cannot hold all 384 x 40 of them. One DRAM pool of slots for all layers; a table per layer, read by the routing
kernel, turns expert numbers into slots. The host keeps the tables and replaces the experts that were not used for the longest time."""
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import ttnn
from hc_ops import KDIR, L1, acc
from native_ops import pack_fp4

NONE = 0xFFFF
DR = ttnn.DRAM_MEMORY_CONFIG
KINDS = {"W13": (("w1", "w3"), 2880), "W2": (("w2",), 1440)}             # matrices stacked in one, pages of 4608 bytes per expert
WORDS = 1152


def packed(ck, L, e, cache=os.environ.get("DS4_PACKED")):
    """(W13 pages, W2 pages) of one expert as the GEMV reads them, kept in $DS4_PACKED/experts if that is set (20 MB each; packing takes less than reading a hard disk)."""
    p = cache and os.path.join(cache, "experts", f"L{L}_E{e}.npy")
    if p and os.path.exists(p):
        a = torch.from_numpy(np.load(p))
    else:
        a = torch.cat([pack_fp4(*(torch.cat(t) for t in zip(*(ck.fp4_parts(f"layers.{L}.ffn.experts.{e}.{w}.weight") for w in ws)))) for ws, _ in KINDS.values()])
        if p:
            os.makedirs(os.path.dirname(p), exist_ok=True); t = f"{p}.{os.getpid()}.tmp.npy"; np.save(t, a.numpy()); os.replace(t, p)
    n = KINDS["W13"][1]; assert a.shape == (n + KINDS["W2"][1], WORDS)
    return a[:n], a[n:]


class ExpertPool:
    def __init__(self, dev, ck, n_layers, slots, n_experts=384):
        self.dev, self.ck, self.slots, self.E = dev, ck, slots, n_experts
        al = lambda n: ttnn.allocate_tensor_on_device(ttnn.Shape([n, WORDS]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, DR)
        self.w = {k: al(slots * n) for k, (_, n) in KINDS.items()}; self.stage = {k: al(n) for k, (_, n) in KINDS.items()}
        self.host = np.full((n_layers, n_experts), NONE, dtype=np.uint16); self.owner = [None] * slots; self.stamp = np.zeros(slots, dtype=np.int64); self.clock = 0
        self.map = [ttnn.from_torch(self._row(L), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=L1) for L in range(n_layers)]
        self.io, self.disk = ThreadPoolExecutor(6), ThreadPoolExecutor(1); self.loads = self.evictions = 0

    def _row(self, L):
        return torch.from_numpy(self.host[L].astype(np.int32)[None])

    def _copy(self, kind, slot):
        src, dst = self.stage[kind], self.w[kind]; n = KINDS[kind][1]; G = self.dev.compute_with_storage_grid_size(); nc = 24
        cores = ttnn.num_cores_to_corerangeset(nc, G, row_wise=True); rt = ttnn.RuntimeArgs(); page = WORDS * 4; assert n % nc == 0
        for i in range(nc):
            rt[i % G.x][i // G.x] = [src.buffer_address(), dst.buffer_address(), i * (n // nc), n // nc, slot * n]
        cb = ttnn.CBDescriptor(total_size=16 * page, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=page)])
        k = ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, "page_copy.cpp"), core_ranges=cores, compile_time_args=[page, 16] + acc(src) + acc(dst), runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
        ttnn.generic_op([src, dst], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))

    def missing(self, L, experts):
        return [e for e in experts if self.host[L, e] == NONE]

    def touch(self, L, experts):
        self.clock += 1
        for e in experts: self.stamp[self.host[L, e]] = self.clock

    def _slot(self):
        for i in range(self.loads, self.slots):
            if self.owner[i] is None: return i
        i = int(self.stamp.argmin()); l, e = self.owner[i]; self.host[l, e] = NONE; self.evictions += 1; self.dirty.add(l)
        return i

    def load(self, want):
        """want: [(layer, expert)], at most as many as there are slots"""
        want = sorted((k for k in dict.fromkeys(want) if self.host[k] == NONE), key=lambda k: self.ck.spans(f"layers.{k[0]}.ffn.experts.{k[1]}.")); self.dirty = set(); self.clock += 1; fut, todo = {}, list(want)
        for i, (l, e) in enumerate(want):
            while todo and len(fut) < 12: k = todo.pop(0); fut[k] = self.io.submit(lambda k, r: (r.result(), packed(self.ck, *k))[1], k, self.disk.submit(self.ck.fetch, f"layers.{k[0]}.ffn.experts.{k[1]}."))
            pages = fut.pop((l, e)).result(); s = self._slot(); self.owner[s] = (l, e); self.stamp[s] = self.clock; self.host[l, e] = s; self.dirty.add(l); self.loads += 1
            for k, p in zip(KINDS, pages):
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(p, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), self.stage[k]); self._copy(k, s)
        for l in self.dirty:
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._row(l), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT), self.map[l])
        return len(want)
