"""Shared helpers for the p150a on-chip benchmarks.

Everything a benchmark times lives on the card: weights and activations are uploaded once, outside the timed
region, and the timed region is a captured trace replayed many times. So PCIe bandwidth (this host trains at
Gen2) never enters a number, only the card's own DRAM, NoC, cores and the trace replay itself.
"""
import time, json, os
import torch
import ttnn

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def open_dev(trace_mb=256, l1_small=32768):
    dev = ttnn.open_device(device_id=0, trace_region_size=trace_mb << 20, l1_small_size=l1_small)
    dev.enable_program_cache()
    return dev


def sync(dev):
    ttnn.synchronize_device(dev)


def time_eager(dev, fn, iters=50, warm=5):
    for _ in range(warm):
        fn()
    sync(dev)
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    sync(dev)
    return (time.perf_counter() - t) / iters


def time_trace(dev, fn, iters=200, warm=3):
    """Seconds per replay of fn captured as a trace. fn must not allocate new persistent tensors each call in a way
    that breaks trace (outputs are allocated during capture and reused)."""
    for _ in range(warm):
        fn()
    sync(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    sync(dev)
    for _ in range(3):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    sync(dev)
    t = time.perf_counter()
    for _ in range(iters):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    sync(dev)
    dt = (time.perf_counter() - t) / iters
    ttnn.release_trace(dev, tid)
    return dt


def save(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f, indent=1)


def tt(x, dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mem=None):
    return ttnn.from_torch(x, dtype=dtype, layout=layout, device=dev,
                           memory_config=mem or ttnn.DRAM_MEMORY_CONFIG)
