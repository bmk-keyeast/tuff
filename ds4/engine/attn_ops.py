"""The indexer of the compressed-attention layers as one fused op (kernels/idx_*.cpp): which 512 rows of the compressed KV cache each token reads."""
import os
import ttnn
from hc_ops import KDIR, L1, acc, _kern, _cb, _cfg


class Indexer:
    """idx[t] = the K best rows by sum_h relu(q_h . key) w_h among the (pos + t + 1) // ratio rows token t may see, exactly (S31).
      q [tokens * 32, 128] bf16 tiles (rotated), w [tokens tiles] bf16: row 0 = the 32 head weights, keys [rows, 128] bf16 tiles in DRAM
      -> uint32 row-major [tokens, K]; 0xFFFFFFFF = no row"""

    def __init__(self, dev, ratio, tokens=1, K=512, dim=128, max_rows=131072):
        assert tokens <= 4, "one DEST register per token, and fp32 leaves four"
        self.dev, self.ratio, self.T, self.K, self.DT = dev, ratio, tokens, K, dim // 32
        G = dev.compute_with_storage_grid_size(); C = ttnn.CoreCoord
        self.W = G.x * G.y - 1                                       # workers; the last core is the root
        self.xy = [C(i % G.x, i // G.x) for i in range(self.W)]
        self.workers = ttnn.num_cores_to_corerangeset(self.W, G, row_wise=True)
        self.all = ttnn.num_cores_to_corerangeset(self.W + 1, G, row_wise=True)
        self.r = C(G.x - 1, G.y - 1); self.root = ttnn.CoreRangeSet({ttnn.CoreRange(self.r, self.r)})
        v = [dev.worker_core_from_logical_core(c) for c in (C(0, 0), self.r)]
        self.rect = [v[0].x, v[0].y, v[1].x, v[1].y]; self.keys = (max_rows // 32 + self.W - 1) // self.W * 32      # most scores on one core

    def __call__(self, q, w, keys, pos):
        T, DT, K, W, B, F, U = self.T, self.DT, self.K, self.W, ttnn.bfloat16, ttnn.float32, ttnn.uint32
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([T, K]), U, ttnn.ROW_MAJOR_LAYOUT, self.dev, L1)
        cbs = [_cb(0, B, 2048, T * DT, self.all), _cb(1, B, 2048, T, self.all), _cb(2, B, 2048, 8 * DT, self.all), _cb(3, F, 4096, T, self.all),
               _cb(4, U, 64, 1, self.all), _cb(5, U, 64, 1, self.all), _cb(6, U, 64, 1, self.all), _cb(8, U, 2048, 1, self.all), _cb(9, U, 512, 1, self.all),
               _cb(10, U, self.keys * 4, T, self.all), _cb(11, U, (max(self.keys, K) + 16) * 4, 1, self.all), _cb(16, F, 4096, 4 * T, self.all)]
        rr, rs, ro = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs(); rd = [q, w, keys, pos]
        for i, c in enumerate(self.xy):
            rr[c.x][c.y] = [t.buffer_address() for t in rd] + [i]
            rs[c.x][c.y] = [out.buffer_address(), i, self.rect[2], self.rect[3]]
        ro[self.r.x][self.r.y] = [out.buffer_address(), *self.rect]
        ks = [_kern("idx_reader.cpp", self.workers, [T, self.ratio, DT, W] + sum((acc(t) for t in rd), []), rr, ttnn.ReaderConfigDescriptor()),
              _kern("idx_compute.cpp", self.workers, [T, DT], ttnn.RuntimeArgs(), _cfg()),
              _kern("idx_select.cpp", self.workers, [T, self.ratio, K] + acc(out), rs, ttnn.WriterConfigDescriptor()),
              _kern("idx_root.cpp", self.root, [T, K, W] + acc(out), ro, ttnn.ReaderConfigDescriptor())]
        return ttnn.generic_op(rd + [out], ttnn.ProgramDescriptor(kernels=ks, cbs=cbs, semaphores=[
            ttnn.SemaphoreDescriptor(id=i, core_ranges=self.all, initial_value=0) for i in (0, 1)]))
