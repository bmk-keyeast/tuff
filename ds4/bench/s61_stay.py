"""S61: the homelab wants the p150a's answer in every layer, so its program has to stay on the card and talk to the host without a dispatch per stage. What does one round trip cost,
without any weights? (a) on the card: a multicast of the input to 99 cores, a piece of the output back from each (no PCIe: holds anywhere). (b) host -> one core's L1 -> host.
(c) both in one. (d) today's way: copy, trace, read. (b), (c) for several sizes, so that the fixed part separates from the part that goes with PCIe's bandwidth (Gen2 x16 here).
    python s61_stay.py"""
import os, sys, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
from common import open_dev, save
from native_ops import KDIR
dev = open_dev(32); G = dev.compute_with_storage_grid_size(); C = ttnn.CoreCoord; NW = G.x * (G.y - 1); grid = ttnn.CoreRangeSet({ttnn.CoreRange(C(0, 0), C(G.x - 1, G.y - 1))}); MHz = 1350
root, rset, wset = C(0, G.y - 1), ttnn.CoreRangeSet({ttnn.CoreRange(C(0, G.y - 1), C(0, G.y - 1))}), ttnn.CoreRangeSet({ttnn.CoreRange(C(0, 0), C(G.x - 1, G.y - 2))})
buf = ttnn.allocate_tensor_on_device(ttnn.Shape([G.x * G.y, 12288]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(grid, [1, 12288], ttnn.ShardOrientation.ROW_MAJOR)))
v = lambda c: dev.worker_core_from_logical_core(c); a, b, r = v(C(0, 0)), v(C(G.x - 1, G.y - 2)), v(root); at = buf.buffer_address(); al = lambda n, k: (n + k - 1) // k * k; res = {}
def start(rounds, IN, OUT, piece, flags, h=0, d=0):
    lim = 2_000_000_000; rr, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(); rr[root.x][root.y] = [at, a.x, a.y, b.x, b.y]
    for i in range(NW): rw[i % G.x][i // G.x] = [at, r.x, r.y, i]
    K = lambda f, cores, ct, rt: ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, f), core_ranges=cores, compile_time_args=ct, runtime_args=rt, defines=[(f_, "1") for f_ in flags], config=ttnn.ReaderConfigDescriptor(), compiler_include_paths=[KDIR])
    ks = [K("stay_root.cpp", rset, [NW, rounds, IN, OUT, lim, h, d], rr)] + ([K("stay_worker.cpp", wset, [rounds, piece, lim], rw)] if "CARD" in flags else [])
    ttnn.generic_op([buf, buf], ttnn.ProgramDescriptor(kernels=ks, cbs=[], semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in (0, 1)]))
def log(rounds):
    ttnn.synchronize_device(dev); l = ttnn.to_torch(buf)[G.x * (G.y - 1)].long()[8192:]; assert int(l[1]) == 0 and int(l[0]) == rounds, ("timed out", l[:4].tolist()); return (l[2:2 + min(rounds, 2000)].double() / MHz).sort().values
def q(x): n = len(x); return dict(median=float(x[n // 2]), p10=float(x[n // 10]), p99=float(x[n * 99 // 100]))
for IN, piece in ((64, 16), (2048, 16), (10240, 16), (10240, 112)):
    start(2000, IN, 0, piece, ["CARD"]); k = f"card: {IN} B out to 99 cores, {piece} B back from each"; res[k] = q(log(2000)); print(k, {a: round(b, 2) for a, b in res[k].items()}, "us", flush=True)
coord = ttnn.MeshCoreCoord(ttnn.MeshCoordinate(0, 0), root)
def host(IN, OUT, piece, flags, rounds=2000):
    h = ttnn.H2DSocket(dev, coord, ttnn.BufferType.L1, al(IN, 64) * 4, ttnn._ttnn.hd_socket.H2DMode.HOST_PUSH); d = ttnn.D2HSocket(dev, coord, al(OUT, 64) * 4); h.set_page_size(IN); d.set_page_size(OUT)
    x, y = torch.arange(IN // 4, dtype=torch.int32), torch.zeros(OUT // 4, dtype=torch.int32); start(rounds, IN, OUT, piece, flags, h.get_config_buffer_address(), d.get_config_buffer_address()); w = []; now = time.perf_counter; bad = 0
    for i in range(rounds):
        x[0] = i; t = now(); h.write_tensor(x)
        while not d.has_data():
            if now() - t > 3: raise SystemExit("no answer from the card")
        d.read_tensor(y); w.append(now() - t)
        if "CARD" not in flags: bad += int(y[0]) != i or int(y[-1]) != (int(x[-1]) if OUT == IN else int(y[-1]))
        else: p = y[:NW * piece // 4].view(NW, piece // 4); bad += int((p != x[:piece // 4]).any())        # every core's piece is the start of this round's input
    h.barrier(1000); d.barrier(1000); c = log(rounds); assert not bad; n = 200; return dict(**q(torch.tensor(w[n:]).double().sort().values * 1e6), card_part=float(c[len(c) // 2]))
for IN, OUT in ((64, 64), (1024, 64), (4096, 64), (10240, 64), (64, 1024), (64, 4096), (64, 10240), (10240, 10240)):
    k = f"host: {IN} B in, {OUT} B back, one core"; res[k] = host(IN, OUT, 16, ["HOST"]) ; print(k, {a: round(b, 2) for a, b in res[k].items()}, "us", flush=True)
for IN, piece in ((64, 16), (10240, 112)):
    OUT = al(NW * piece, 64); k = f"host and card: {IN} B in, 99 cores, {OUT} B back"; res[k] = host(IN, OUT, piece, ["HOST", "CARD"]); print(k, {a: round(b, 2) for a, b in res[k].items()}, "us", flush=True)
xs = ttnn.from_torch(torch.zeros(1, 5120).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT); xd = ttnn.to_device(xs, dev, memory_config=ttnn.L1_MEMORY_CONFIG)
op = lambda: ttnn.copy(xd, yd); yd = ttnn.clone(xd); op(); tid = ttnn.begin_trace_capture(dev, cq_id=0); op(); ttnn.end_trace_capture(dev, tid, cq_id=0); w = []
for i in range(300): t = time.perf_counter(); ttnn.copy_host_to_device_tensor(xs, xd); ttnn.execute_trace(dev, tid, cq_id=0, blocking=False); yd.cpu(); w.append(time.perf_counter() - t)
k = "today's way: 10240 B copied in, a trace of one op, 10240 B read back"; res[k] = q(torch.tensor(w[50:]).double().sort().values * 1e6); print(k, {a: round(b, 2) for a, b in res[k].items()}, "us", flush=True)
save("s61_stay.json", res); ttnn.close_device(dev)
