"""S62: the host's side of S61 taken apart. (a) a read of host memory timed by the card: PCIe's latency and bandwidth, no software. (b) where the sockets' round trip goes on the host:
the call that writes, the wait, the call that reads, with the process on one CPU core.
    python s62_pcie.py"""
import os, sys, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
from common import open_dev, save
from native_ops import KDIR
dev = open_dev(32); C = ttnn.CoreCoord; core = C(0, 9); one = ttnn.CoreRangeSet({ttnn.CoreRange(core, core)}); MHz = 1350; res = {}; M = ttnn._ttnn.hd_socket.H2DMode
buf = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 12288]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(one, [1, 12288], ttnn.ShardOrientation.ROW_MAJOR)))
coord = ttnn.MeshCoreCoord(ttnn.MeshCoordinate(0, 0), core); sizes = [64, 256, 1024, 2048, 4096, 8192, 10240, 16384]; N = 400; med = lambda v: sorted(v)[len(v) // 2]
def run(f, ct, args, defines=()):
    rt = ttnn.RuntimeArgs(); rt[core.x][core.y] = args
    k = ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, f), core_ranges=one, compile_time_args=ct, runtime_args=rt, defines=[(d, "1") for d in defines], config=ttnn.ReaderConfigDescriptor(), compiler_include_paths=[KDIR])
    ttnn.generic_op([buf, buf], ttnn.ProgramDescriptor(kernels=[k], cbs=[], semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=one, initial_value=0) for i in (0, 1)]))
h = ttnn.H2DSocket(dev, coord, ttnn.BufferType.L1, 65536, M.DEVICE_PULL); run("pcie_read_bench.cpp", [h.get_config_buffer_address(), len(sizes), N], [buf.buffer_address(), *sizes]); ttnn.synchronize_device(dev)
l = ttnn.to_torch(buf)[0].long()[8192:8192 + len(sizes) * N].view(len(sizes), N).double() / MHz; us = l.median(1).values; x = torch.tensor(sizes).double(); A = torch.stack([torch.ones_like(x), x], 1); s = torch.linalg.lstsq(A, us[:, None]).solution[:, 0]
res["read of host memory"] = dict(us={str(a): round(b, 3) for a, b in zip(sizes, us.tolist())}, fixed_us=s[0].item(), GB_s=1e-3 / s[1].item()); print("read of host memory", res["read of host memory"], flush=True)
os.sched_setaffinity(0, {sorted(os.sched_getaffinity(0))[2]}); torch.set_num_threads(1)
for mode, name in ((M.HOST_PUSH, "push"),):
    for IN, OUT in ((64, 64), (10240, 10240)):
        h = ttnn.H2DSocket(dev, coord, ttnn.BufferType.L1, IN * 4, mode); d = ttnn.D2HSocket(dev, coord, OUT * 4); h.set_page_size(IN); d.set_page_size(OUT); R = 3000
        a, b = torch.zeros(IN // 4, dtype=torch.int32), torch.zeros(OUT // 4, dtype=torch.int32); run("stay_root.cpp", [99, R, IN, OUT, 2_000_000_000, h.get_config_buffer_address(), d.get_config_buffer_address()], [buf.buffer_address(), 0, 0, 0, 0], ["HOST"]); now = time.perf_counter; p = [[], [], [], []]
        for i in range(R):
            t0 = now(); h.write_tensor(a); t1 = now(); n = 0
            while not d.has_data():
                n += 1
                if now() - t0 > 3: raise SystemExit("no answer from the card")
            t2 = now(); d.read_tensor(b); t3 = now(); [v.append(u * 1e6) for v, u in zip(p, (t1 - t0, t2 - t1, t3 - t2, t3 - t0))]
        h.barrier(1000); d.barrier(1000); ttnn.synchronize_device(dev); t = now(); [d.has_data() for _ in range(10000)]; poll = (now() - t) * 100
        r = res[f"{name}, {IN} B each way"] = dict(zip(("write call", "wait", "read call", "all"), (med(v[500:]) for v in p)), least=min(p[3]), one_poll=poll); print(name, IN, {k: round(v, 2) for k, v in r.items()}, flush=True)
save("s62_pcie.json", res); del h, d; ttnn.close_device(dev)          # sockets go before the device
