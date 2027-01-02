"""The output head as shortlist + exact rescoring (S38): a bfp4 copy of the head (a quarter of the bytes of the checkpoint's bf16) ranks the
vocabulary, and the bf16 rows of the K best candidates give the logits that count. Over 1257 real hidden states the true winner was never below
rank 4 of the copy. `exact=False` stops after the copy: good enough for drafts, which are verified anyway."""
import ttnn
from hc_ops import L1, acc, _kern, _cb

DR, D = ttnn.DRAM_MEMORY_CONFIG, 5120


class Head:
    def __init__(self, cfg, w, tokens=1, K=32, per_core=8):
        """w: [V, 5120] bf16 (host)"""
        dev = cfg.dev; self.cfg, self.dev, self.T, self.K, self.P, self.V = cfg, dev, tokens, K, per_core, w.shape[0]
        self.w4 = ttnn.from_torch(w.t().contiguous(), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DR)
        self.rows = ttnn.from_torch(w, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=DR)
        G = cfg.G; n = G.x * G.y; self.W = n - 1; C = ttnn.CoreCoord
        self.pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=G, in0_block_w=4, out_subblock_h=1, out_subblock_w=4, per_core_M=1,
                                                                    per_core_N=-(-self.V // 32 // n // 4) * 4, fuse_batch=True, fused_activation=None, mcast_in0=True)
        self.ck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True, fp32_dest_acc_en=True, packer_l1_acc=True)
        self.xy = [C(i % G.x, i // G.x) for i in range(self.W)]; self.r = C(G.x - 1, G.y - 1)
        self.workers, self.all = (ttnn.num_cores_to_corerangeset(k, G, row_wise=True) for k in (self.W, n)); self.root = ttnn.CoreRangeSet({ttnn.CoreRange(self.r, self.r)})

    def pick(self, lg):
        """-> [1, T * K] uint32: the K best tokens of each row, best first (the best `per_core` are certain, the rest up to ties in one core)"""
        T, K, P, W, U = self.T, self.K, self.P, self.W, ttnn.uint32; out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T * K]), U, ttnn.ROW_MAJOR_LAYOUT, self.dev, L1)
        size = (max(T * P * 8, K * 4) + 63) // 64 * 64; cbs = [_cb(0, U, 8192, 1, self.all), _cb(1, U, size, 1, self.all), _cb(2, U, (W * T * P * 8 + 63) // 64 * 64, 1, self.all)]
        v = self.dev.worker_core_from_logical_core(self.r); rt, ro = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(); NT = self.V // 32
        for i, c in enumerate(self.xy):
            a, b = i * NT // W, (i + 1) * NT // W; rt[c.x][c.y] = [lg.buffer_address(), a, b - a, i, v.x, v.y]
        ro[self.r.x][self.r.y] = [out.buffer_address()]
        ks = [_kern("pick_scan.cpp", self.workers, [T, P] + acc(lg), rt, ttnn.ReaderConfigDescriptor()), _kern("pick_root.cpp", self.root, [T, P, K, W] + acc(out), ro, ttnn.ReaderConfigDescriptor())]
        return ttnn.generic_op([lg, out], ttnn.ProgramDescriptor(kernels=ks, cbs=cbs, semaphores=[ttnn.SemaphoreDescriptor(id=0, core_ranges=self.all, initial_value=0)]))

    def __call__(self, x, exact=True):
        """x [32, 5120], row t = token t -> candidates [1, T * K] and their exact fp32 logits [T * K, 32] (row t * K + k, column t)"""
        ids = self.pick(ttnn.matmul(x, self.w4, program_config=self.pc, memory_config=L1, compute_kernel_config=self.ck, dtype=ttnn.bfloat16))
        if not exact:
            return ids
        r = ttnn.reshape(ttnn.embedding(ids, self.rows, layout=ttnn.TILE_LAYOUT, memory_config=L1), (self.T * self.K, D))
        return ids, ttnn.matmul(r, x, transpose_b=True, memory_config=L1, compute_kernel_config=self.cfg.ck_hifi, dtype=ttnn.float32)
