"""The experts the card holds, when it cannot hold all 384 x 40 of them. One DRAM pool of slots for all layers; a table per layer, read by the routing
kernel, turns expert numbers into slots. The host keeps the tables and replaces the experts that were not used for the longest time."""
import os
import re
import shutil
import threading
import time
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


PAGES = sum(n for _, n in KINDS.values())
SIZE = PAGES * WORDS * 4                                                 # 19.9 MB


def name(L, e, n_layers=40):
    """layers 40, 41, 42 of the pool: the draft layers mtp.0 .. 2"""
    return f"layers.{L}.ffn.experts.{e}." if L < n_layers else f"mtp.{L - n_layers}.ffn.experts.{e}."


def packed(ck, L, e):
    """[W13 pages, then W2 pages] of one expert as the GEMV reads them, from the checkpoint."""
    return torch.cat([pack_fp4(*(torch.cat(t) for t in zip(*(ck.fp4_parts(f"{name(L, e)}{w}.weight") for w in ws)))) for ws, _ in KINDS.values()])


class SsdCache:
    """Packed experts on a fast disk, one file each, at most DS4_PACKED_GB (49) of them in $DS4_PACKED. What was read from the checkpoint stays here; when it is full the
    files unused for the longest time go (modification time = last use). It stops writing when the disk has less than 10 GB left. Touches only its own L*_E*.bin files."""

    def __init__(self, path=os.environ.get("DS4_PACKED"), gb=float(os.environ.get("DS4_PACKED_GB", 49))):
        self.path, self.cap, self.hits, self.have, self.lock, self.w = path, int(gb * 1e9 // SIZE), 0, {}, threading.Lock(), ThreadPoolExecutor(1)
        if path:
            os.makedirs(path, exist_ok=True)
            for f in os.scandir(path):
                m = re.fullmatch(r"L(\d+)_E(\d+)\.bin", f.name)
                if m and f.stat().st_size == SIZE: self.have[int(m[1]), int(m[2])] = f.stat().st_mtime

    def file(self, k):
        return os.path.join(self.path, f"L{k[0]}_E{k[1]}.bin")

    def get(self, k):
        with self.lock:
            if k not in self.have: return None
            self.have[k] = time.time(); self.hits += 1
        try: a = np.fromfile(self.file(k), dtype=np.int32); os.utime(self.file(k))
        except FileNotFoundError: return None                            # left the cache just now: the caller reads it from the checkpoint
        return torch.from_numpy(a).view(PAGES, WORDS)

    def put(self, k, a):
        """in the background: the card does not wait for the write"""
        if self.path and k not in self.have: self.w.submit(self._put, k, a)

    def _put(self, k, a):
        if shutil.disk_usage(self.path).free < 10e9: return                # somebody else's data needs the room
        with self.lock:
            out = [] if len(self.have) < self.cap else sorted(self.have, key=self.have.get)[:len(self.have) - self.cap + 1]
            for o in out: del self.have[o]
        for o in out: os.remove(self.file(o))
        t = self.file(k) + f".{os.getpid()}.tmp"; a.numpy().tofile(t); os.replace(t, self.file(k))
        with self.lock: self.have[k] = time.time()


class ExpertPool:
    def __init__(self, dev, ck, n_layers, slots, n_experts=384):
        self.dev, self.ck, self.slots, self.E = dev, ck, slots, n_experts
        al = lambda n: ttnn.allocate_tensor_on_device(ttnn.Shape([n, WORDS]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, DR)
        self.w = {k: al(slots * n) for k, (_, n) in KINDS.items()}; self.stage = {k: al(n) for k, (_, n) in KINDS.items()}
        self.host = np.full((n_layers, n_experts), NONE, dtype=np.uint16); self.owner = [None] * slots; self.stamp = np.zeros(slots, dtype=np.int64); self.clock = 0
        self.map = [ttnn.from_torch(self._row(L), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=L1) for L in range(n_layers)]
        self.io, self.disk = ThreadPoolExecutor(6), ThreadPoolExecutor(1); self.loads = self.evictions = 0; self.ssd = SsdCache()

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

    def _read(self, k):
        """future of the packed pages: the SSD if they are there, else the checkpoint's disk, one expert after the other"""
        fetch = lambda: self.disk.submit(self.ck.fetch, name(*k)); r = None if k in self.ssd.have else fetch()

        def get():
            a = self.ssd.get(k) if r is None else None
            if a is None: (r or fetch()).result(); a = packed(self.ck, *k); self.ssd.put(k, a)
            return a
        return self.io.submit(get)

    def check(self, first, picks):
        """picks [layers, k] uint16: what the layers first, first + 1, .. picked (NONE: nothing). -> (the experts of each, {layer: those that are not here}) at array speed"""
        p = picks.numpy().astype(np.int64); ok = p != NONE; at = np.where(ok, p, 0); bad = ok & (self.host[first + np.arange(len(p))[:, None], at] == NONE)
        return [r[o].tolist() for r, o in zip(p, ok)], {first + int(i): p[i][bad[i]].tolist() for i in np.flatnonzero(bad.any(1))}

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
        want = sorted((k for k in dict.fromkeys(want) if self.host[k] == NONE), key=lambda k: self.ck.spans(name(*k))); self.dirty = set(); self.clock += 1; fut, todo = {}, list(want)
        for i, (l, e) in enumerate(want):
            while todo and len(fut) < 12: k = todo.pop(0); fut[k] = self._read(k)
            pages = fut.pop((l, e)).result(); s = self._slot(); self.owner[s] = (l, e); self.stamp[s] = self.clock; self.host[l, e] = s; self.dirty.add(l); self.loads += 1
            for k, p in zip(KINDS, pages.split([n for _, n in KINDS.values()])):
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(p, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), self.stage[k]); self._copy(k, s)
        for l in self.dirty:
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(self._row(l), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT), self.map[l])
        return len(want)
