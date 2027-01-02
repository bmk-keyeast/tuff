"""DeepSeek-V4.1-Flash-1214 checkpoint reader: tensors by name, dequantized to float32.

Experts:   int8 (two e2m1 per byte, low nibble first) + e8m0 scale per 32 along `in`.
Dense:     float8_e4m3 + e8m0 scale per 32x32 block (wo_a included; the reference dequantizes it to bf16).
Others:    bf16 / f32 as stored.
Reads with safetensors' mmap, so only the bytes of the tensors asked for are touched.
"""
import json, os
import torch
from safetensors import safe_open

ROOT = os.environ.get("DS4_ROOT", "/mnt/data500/dsv41-1214")
FP4_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


class Checkpoint:
    def __init__(self, root=ROOT):
        self.root = root
        self.map = json.load(open(os.path.join(root, "model.safetensors.index.json")))["weight_map"]
        self.cfg = json.load(open(os.path.join(root, "config.json")))["text_config"]
        self._files = {}

    def has(self, name):
        f = self.map.get(name)
        return f is not None and os.path.exists(os.path.join(self.root, f))

    def _open(self, fname):
        if fname not in self._files:
            self._files[fname] = safe_open(os.path.join(self.root, fname), framework="pt")
        return self._files[fname]

    def spans(self, prefix):
        """(file, [(first byte, last byte + 1) of the scales and of the weights]) of the expert `prefix`: each is one piece of its shard."""
        f = self.map[prefix + "w1.weight"]; self._hdr = getattr(self, "_hdr", {})
        if f not in self._hdr:
            with open(os.path.join(self.root, f), "rb") as fd:
                n = int.from_bytes(fd.read(8), "little"); self._hdr[f] = 8 + n, json.loads(fd.read(n))
        o, h = self._hdr[f]; out = []
        for k in ("scale", "weight"):
            d = [h[f"{prefix}{w}.{k}"]["data_offsets"] for w in ("w1", "w2", "w3")]; out.append((o + min(a for a, _ in d), o + max(b for _, b in d)))
        return os.path.join(self.root, f), out

    def fetch(self, prefix):
        """Reads those pieces in one go, so that the tensors then come from the page cache: a hard disk loses most of its speed to the page faults of several threads."""
        f, ps = self.spans(prefix)
        with open(f, "rb", buffering=0) as fd:
            for a, b in ps:
                fd.seek(a)
                while a < b:
                    n = len(fd.read(min(b - a, 8 << 20))); assert n; a += n

    def raw(self, name):
        d = os.environ.get("DS4_DENSE")
        if d and ".experts." not in name and ".engram." not in name:
            return self._dense(d, name).get_tensor(name)
        return self._open(self.map[name]).get_tensor(name)

    def _dense(self, d, name):
        """Everything of a layer but its experts (or embedding, head, final norm) as one file on a fast disk, made when it is first needed: in the checkpoint these
        170 MB are spread over 7.8 GB."""
        p = name.split("."); k = f"{p[0]}.{p[1]}." if p[0] in ("layers", "mtp") else p[0] + "."; f = os.path.join(d, f"dense_{k}safetensors")
        if f not in self._files:
            if not os.path.exists(f):
                from safetensors.torch import save_file
                os.makedirs(d, exist_ok=True); names = [n for n in self.map if n.startswith(k) and ".experts." not in n and ".engram." not in n]; t = f + f".{os.getpid()}.tmp"
                save_file({n: self._open(self.map[n]).get_tensor(n).clone() for n in names}, t); os.replace(t, f)
            self._files[f] = safe_open(f, framework="pt")
        return self._files[f]

    def get(self, name):
        """float32, dequantized. `name` is the weight's name (…weight), its scale is found by itself."""
        t = self.raw(name)
        sname = name[: -len("weight")] + "scale" if name.endswith("weight") else None
        if sname and sname in self.map:
            s = self.raw(sname).float()
            if t.dtype == torch.int8:
                return fp4_dequant(t, s)
            if t.dtype == torch.float8_e4m3fn:
                return fp8_dequant(t, s)
        return t.float()

    def fp4_parts(self, name):
        """(codes uint8 [out, in] 0..15, scale exponent int16 [out, in/32]) of an FP4 expert weight."""
        t = self.raw(name).view(torch.uint8)
        codes = torch.stack([t & 0x0F, t >> 4], dim=-1).flatten(-2)
        s = self.raw(name[: -len("weight")] + "scale")
        exp = s.view(torch.uint8).to(torch.int16) - 127
        return codes, exp


def fp4_dequant(t, s):
    u = t.view(torch.uint8)
    v = torch.stack([FP4_TABLE[(u & 0x0F).long()], FP4_TABLE[(u >> 4).long()]], dim=-1).flatten(-2)
    return (v.unflatten(-1, (-1, 32)) * s.unsqueeze(-1)).flatten(-2)


def fp8_dequant(t, s):
    out, inn = t.shape
    bo, bi = out // s.shape[0], inn // s.shape[1]
    return (t.float().unflatten(0, (-1, bo)).unflatten(-1, (-1, bi)) * s[:, None, :, None]).flatten(2).flatten(0, 1)
