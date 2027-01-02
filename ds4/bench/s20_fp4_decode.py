"""S20: FP4 (e2m1) kept packed on the card and expanded to bfp8 by a custom kernel: correctness and cycles per tile on
one core (kernels/fp4_lut.h). Real expert weights. The raw codes go through the unpacker as BFP4, one SFPLUTFP32 per 32
elements maps code -> value, the packer writes bfp8.
"""
import os, sys, time, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, sync, save
from weights import Checkpoint, FP4_TABLE

KDIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "kernels"))
CLK = 1.35e9


def bfp4_raw(codes, exp=127):
    """[n, 32, 32] uint8 codes -> [n, 144] int32 words in the packed tile layout: 512 bytes of codes (faces in
    order, low nibble first), then 64 bytes of bfp8 exponents. With Force_shared_exp the unpacker reads no exponent section."""
    n = codes.shape[0]
    f = codes.view(n, 2, 16, 2, 16).permute(0, 1, 3, 2, 4).reshape(n, 1024)
    by = (f[:, 0::2] | (f[:, 1::2] << 4)).to(torch.uint8)
    e = torch.full((n, 64), exp, dtype=torch.uint8) if isinstance(exp, int) else exp
    return torch.cat([by, e], 1).contiguous().view(torch.int32)


def main():
    ck = Checkpoint()
    codes, _ = ck.fp4_parts("layers.0.ffn.experts.0.w1.weight")
    N = 64
    codes = torch.where(codes == 8, 0, codes)                                    # FP4 -0 -> +0 (the unpacker turns a BFP -0 into -inf)
    t = codes[:32, :32 * N].view(32, N, 32).transpose(0, 1).contiguous()          # N tiles of 32 x 32
    want = FP4_TABLE[t.long()]
    dev = open_dev()
    core = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    shard = lambda s: ttnn.create_sharded_memory_config(s, core, ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True)
    junk = torch.randint(100, 140, (N, 64), dtype=torch.uint8)                     # trailing bytes the unpacker must ignore
    x = ttnn.from_torch(bfp4_raw(t, junk), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=shard((N, 144)))
    res = {}
    for lut, reps, fmt in ((1, 1, ttnn.bfloat8_b), (2, 1, ttnn.bfloat16), (2, 1, ttnn.bfloat8_b), (0, 500, ttnn.bfloat8_b), (1, 500, ttnn.bfloat8_b), (2, 500, ttnn.bfloat8_b)):
        y = ttnn.from_torch(torch.zeros(N * 32, 32), dtype=fmt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=shard((N * 32, 32)))
        cin = ttnn.cb_descriptor_from_sharded_tensor(0, x)
        cin.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat4_b, page_size=576)]
        cout = ttnn.cb_descriptor_from_sharded_tensor(16, y)
        k = ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, "fp4_decode_bench.cpp"), core_ranges=core,
                                  compile_time_args=[N, reps, lut], config=ttnn.ComputeConfigDescriptor(),
                                  compiler_include_paths=[KDIR])
        pd = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cin, cout])
        ttnn.generic_op([x, y], pd); sync(dev)
        t0 = time.perf_counter()
        for _ in range(3):
            ttnn.generic_op([x, y], pd)
        sync(dev)
        dt = (time.perf_counter() - t0) / 3
        got = ttnn.to_torch(y).float().view(N, 32, 32)
        if reps == 1:
            if lut:
                s = (got[want != 0] / want[want != 0])
                print(f"{fmt}: ratio card/FP4 value min {s.min():.4f} max {s.max():.4f}; zeros ok {bool((got[want == 0] == 0).all())}")
                print("   at FP4 zeros:", torch.unique(got[want == 0])[:6].tolist(), " table:", {v: torch.unique(got[want == v])[:5].tolist() for v in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -6.0)})
                print(f"   lut={lut} wrong elements: {int((got != want).sum())} of {want.numel()}")
                res[f"wrong lut{lut} {fmt}"] = int((got != want).sum())
            else:
                c = (t & 7).float() * torch.where(t > 7, -1.0, 1.0)
                m = c != 0
                print("raw unpack / code:", torch.unique(got[m] / c[m])[:8].tolist())
        else:
            cyc = dt * CLK / (N * reps)
            nm = ("copy + pack", "copy + LUT + pack", "copy + LUT (SFPLOADMACRO) + pack")[lut]
            res["cycles_per_tile " + nm] = cyc
            print(f"{nm:34s}: {cyc:6.1f} cycles/tile")
    save("s20_fp4_decode.json", res)
    ttnn.close_device(dev)


if __name__ == "__main__":
    main()
