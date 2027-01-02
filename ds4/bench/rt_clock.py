"""Red-team: the wall-clock rate behind S61/S62's microseconds. A kernel spins for N ticks; the host times 2e8 and 1e9 ticks, the difference / 8e8 gives seconds per tick."""
import os, sys, time, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
from common import open_dev
from native_ops import KDIR
dev = open_dev(32); C = ttnn.CoreCoord; one = ttnn.CoreRangeSet({ttnn.CoreRange(C(0, 0), C(0, 0))})
buf = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 32]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
def run(n):
    rt = ttnn.RuntimeArgs(); rt[0][0] = [n]
    k = ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, "clock_check.cpp"), core_ranges=one, compile_time_args=[], runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
    t = time.perf_counter(); ttnn.generic_op([buf, buf], ttnn.ProgramDescriptor(kernels=[k], cbs=[], semaphores=[])); ttnn.synchronize_device(dev); return time.perf_counter() - t
run(1000); r = {}
for n in (200_000_000, 1_000_000_000, 200_000_000, 1_000_000_000): r.setdefault(n, []).append(run(n))
a, b = min(r[200_000_000]), min(r[1_000_000_000]); print(f"times {r}; ticks per second {8e8 / (b - a) / 1e6:.1f} MHz", flush=True); ttnn.close_device(dev)
