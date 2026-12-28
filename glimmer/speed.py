"""What a pass must read from the card's DRAM, and the speed that allows. An estimate until a card runs it: the read rates
are others' measurements on Blackhole, the time of everything that is not a weight product is a guess.

    python glimmer/speed.py [--attn-bits 4] [--bits 4]
"""
import argparse

B = {4: 576 / 1024, 8: 1088 / 1024}                                      # bytes per weight, tiles with exponents
D, F, V, QKVG, O = 6656, 19968, 202048, 8704, 4096
ap = argparse.ArgumentParser()
ap.add_argument("--attn-bits", type=int, default=4)
ap.add_argument("--bits", type=int, default=4)
a = ap.parse_args()
at, ml = B[a.attn_bits], B[a.bits]
head = D * V * ml
target = 52 * ((QKVG + O) * D * at + 3 * D * F * ml) + head
draft = 5 * ((6144 + O) * D * at + 3 * D * F * ml + 2 * D * 1664 * B[8] + D * D * ml) + 10240 * D * at + 256 * D * B[8] + head
print(f"weights read: target pass {target / 1e9:.2f} GB, drafting {draft / 1e9:.2f} GB")
# 352 GB/s: products inside a whole verify pass, 468: one LM head in a loop (README); other ops: 5-9 ms and 2-3 ms
for name, rate, rest_t, rest_d in (("cautious", 352e9, 9, 3), ("good", 468e9, 5, 2)):
    t, d = target / rate * 1e3 + rest_t, draft / rate * 1e3 + rest_d
    print(f"{name:9s} pass {t:.0f} ms, drafting {d:.0f} ms, no drafts {1e3 / t:.0f} tokens/s;",
          ", ".join(f"{k} ({n} per pass) {n * 1e3 / (t + d + 2):.0f}" for k, n in (("code", 3.6), ("sampled code", 3.9), ("Korean", 2.9))), "tokens/s")
