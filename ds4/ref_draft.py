"""DSpark's drafts on the CPU without the checkpoint's activation quantization (what the card computes), from the same main hidden states as accept.py: {text: drafts, x, ps} -> draft_ideal.pt
    PYTHONPATH=<dir with tokenizers 0.22> python ref_draft.py 160 "korean prose" "code (python)" """
import os, sys, tempfile, torch
import accept as A, ref as R
from weights import Checkpoint
n, names = int(sys.argv[1]), sys.argv[2:]; torch.set_default_dtype(torch.float32); torch.set_num_threads(10)
M = R.import_reference(act_quant_on=False); args = R.make_args(M); ck = Checkpoint(); main = torch.load(A.TMP + "/main.pt", mmap=True); ids = A.sequences(320)[1]; out_dir = A.TMP
with tempfile.TemporaryDirectory(dir=out_dir) as t:                    # dspark() saves its states under accept.py's name: keep those
    A.TMP = t; d = A.dspark(M, args, ck, {k: torch.as_tensor(ids[k])[:n] for k in names}, {k: dict(mh=main[k]["mh"][:n].float()) for k in names}); st = torch.load(t + "/draft_states.pt")
torch.save({k: dict(d[k], x=st[k]["x"]) for k in names}, out_dir + "/draft_ideal.pt"); ref = torch.load(out_dir + "/drafts.pt")
for k in names:
    a, b = d[k]["drafts"], ref[k]["drafts"][:len(d[k]["drafts"])]; print(k, "same drafts with and without activation quantization:", round((a == b).float().mean().item(), 4), "first 3:", round((a[:, :3] == b[:, :3]).all(1).float().mean().item(), 4))
