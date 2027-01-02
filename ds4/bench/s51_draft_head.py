"""S51: DSpark's five draft tokens on the card, from real draft states (accept.py --drafts-only), against the exact bf16 heads on the CPU."""
import os, sys, torch, ttnn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import open_dev, time_trace, save
from weights import Checkpoint
from layer import Cfg, tile
from head_ops import Head, DraftHead
T_ = os.environ.get("DS4_TMP", "/mnt/data500/dsv41-accept"); S = torch.load(T_ + "/draft_states.pt"); torch.set_num_threads(16)
ck = Checkpoint(); W = ck.raw("head.weight").clone(); me, mh = ck.raw("mtp.2.markov_head.embed.weight").clone(), ck.raw("mtp.2.markov_head.head.weight").clone();
dev = open_dev(); cfg = Cfg(dev); d = DraftHead(cfg, Head(cfg, W), me, mh); same = tot = 0; n_each = 40; Wf, mf, ef = W.float(), mh.float(), me.float(); torch.manual_seed(0)
for k, v in S.items():
    x, firsts = v["x"], v["first"]
    for r in torch.randperm(len(x))[:n_each].tolist():
        first = int(firsts[r]); X = torch.zeros(32, 5120); X[:5] = x[r]; cur = first; want = []; lg = x[r] @ Wf.t()
        for i in range(5): cur = int((lg[i] + ef[cur] @ mf.t()).argmax()); want.append(cur)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([[first] + [0] * 15]).int(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), d.toks)
        got = ttnn.to_torch(d(tile(X, dev))).flatten()[1:6].tolist(); same += sum(a == b for a, b in zip(got, want)); tot += 5
X = tile(X, dev); us = time_trace(dev, lambda: d(X), iters=20) * 1e6; res = dict(us=us, same_as_exact=same / tot, drafts=tot); print(f"draft head: {us:.1f} us for 5 drafts; {same} of {tot} equal to the exact bf16 heads"); save("s51_draft_head.json", res); ttnn.close_device(dev)
