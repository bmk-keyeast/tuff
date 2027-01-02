"""OpenAI-compatible server over the whole model on one p150a: /v1/chat/completions (also streamed), /v1/completions, /v1/models, /health. One request at a time, the others wait.
The caches of the last conversation stay on the card, so its next turn only pays for what was added.

    PYTHONPATH=<dir with tokenizers 0.22> python server.py [--host 127.0.0.1] [--port 8150]

Listens on this machine only unless told otherwise; there is no authentication. ENGRAM ROWS: without a local copy of the two engram tables their rows come by HTTP range from the
public checkpoint, and which rows a text needs tells something about the text. The server therefore refuses to start without the tables unless --remote-engram is given."""
import argparse, json, os, signal, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "engine"), os.path.join(HERE, "bench"), HERE]
NAME = "deepseek-v4.1-flash-1214"


class Text:
    """tokens -> text pieces that are complete characters; stops before any of the stop strings"""

    def __init__(self, decode, stop=()):
        self.decode, self.stop, self.ids, self.done, self.sent = decode, [s for s in stop if s], [], False, 0

    def add(self, toks, last=False):
        self.ids += toks; t = self.decode(self.ids); hit = [i for i in (t.find(s) for s in self.stop) if i >= 0]
        if hit: t, self.done = t[:min(hit)], True
        elif not last:
            t = t.rstrip("\ufffd"); hold = max((k for s in self.stop for k in range(1, len(s)) if t.endswith(s[:k])), default=0); t = t[:len(t) - hold]        # may be the start of a stop string
        new, self.sent = t[self.sent:], max(self.sent, len(t)); return new


def make_engine(a):
    """-> (generate(ids, n, temperature, top_p, seed), encode_chat, tokenizer, stats)"""
    import torch, ttnn
    import ref as R
    from accept import patch_small_engram
    from card_model import Model
    from common import open_dev
    from generate import EngramRows
    from session import Session, sampler
    from weights import ROOT, Checkpoint
    sys.path.insert(0, os.path.join(ROOT, "encoding")); import encoding as enc
    torch.set_default_dtype(torch.float32); torch.set_num_threads(8); M = R.import_reference(); args = R.make_args(M, max(4096, a.context)); ck = Checkpoint(); patch_small_engram(ck, (1, 14)); rows = EngramRows(ck, args)
    m = Model(open_dev(700), ck, M, args, a.slots, max_rows=a.context, tokens=4, drafts=True, log=lambda s: print(s, flush=True)); m.compile(lambda s: None); s = Session(m, rows, a.cost)

    class Tok: backend_tokenizer = rows.tok
    chat = lambda msgs, mode, effort=None: enc.tokenize_prompt(enc.encode_messages(msgs, thinking_mode=mode, reasoning_effort=effort), Tok())
    gen = lambda ids, n, temp, top_p, seed: s.generate(ids, n, sampler(temp, top_p, seed)); gen.close = lambda: ttnn.close_device(m.dev)
    return gen, chat, rows.tok, lambda: s.stats


class Api(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"; eng = lock = None; stopping = False; max_ctx = 2048

    def log_message(self, f, *a): pass                                         # no request content in any log

    def _json(self, o, code=200):
        b = json.dumps(o, ensure_ascii=False).encode(); self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def _err(self, msg, code=400): self._json(dict(error=dict(message=msg, type="invalid_request_error")), code)

    def do_GET(self):
        if self.path == "/health": return self._json(dict(status="ok", busy=self.lock.locked(), last={k: v for k, v in self.eng[3]().items() if k != "loads"}))       # counts only, no text
        if self.path == "/v1/models": return self._json(dict(object="list", data=[dict(id=NAME, object="model", owned_by="local")]))
        self._err("not found", 404)

    def do_POST(self):
        try:
            q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)))); gen, chat, tok, stats = self.eng; is_chat = self.path == "/v1/chat/completions"
            if not is_chat and self.path != "/v1/completions": return self._err("not found", 404)
            think = bool(q.get("thinking", {}).get("type") == "enabled" or q.get("reasoning_effort") or (q.get("chat_template_kwargs") or {}).get("thinking")); mode = "thinking" if is_chat and think else "chat"
            if is_chat:
                if q.get("tools"): return self._err("tools are not supported yet")
                ids = chat(q["messages"], mode, q.get("reasoning_effort"))
            else: ids = [0] + tok.encode(q["prompt"], add_special_tokens=False).ids
            n = int(q.get("max_completion_tokens") or q.get("max_tokens") or 256); temp, top_p, seed = float(q.get("temperature", 1.0) if q.get("temperature") is not None else 1.0), float(q.get("top_p") or 1.0), q.get("seed")
            stop = q.get("stop") or []; stop = [stop] if isinstance(stop, str) else stop
            if len(ids) + n > self.max_ctx: return self._err(f"{len(ids)} prompt tokens + {n} new ones are more than the context of {self.max_ctx}")
        except (KeyError, TypeError, ValueError, AssertionError) as e: return self._err(f"bad request: {type(e).__name__}: {e}")
        rid, t0 = ("chatcmpl-" if is_chat else "cmpl-") + uuid.uuid4().hex[:24], int(time.time()); kind = "chat.completion" if is_chat else "text_completion"; stream = bool(q.get("stream"))
        text = Text(lambda i: tok.decode(i, skip_special_tokens=False), stop + ["<｜end▁of▁sentence｜>"]); state = dict(thinking=mode == "thinking", buf=""); parts = dict(reasoning_content="", content="")

        def split(piece, last=False):
            """text before </think> is reasoning, what follows is content"""
            if not state["thinking"]: return [("content", piece)] if piece else []
            b = state["buf"] + piece; i = b.find("</think>")
            if i >= 0: state.update(thinking=False, buf=""); return [(k, v) for k, v in (("reasoning_content", b[:i]), ("content", b[i + 8:])) if v]
            hold = 0 if last else max((k for k in range(1, 8) if b.endswith("</think>"[:k])), default=0); state["buf"] = b[len(b) - hold:]; b = b[:len(b) - hold]; return [("reasoning_content", b)] if b else []

        def event(d): self.wfile.write(b"data: " + (d if isinstance(d, bytes) else json.dumps(d, ensure_ascii=False).encode()) + b"\n\n"); self.wfile.flush()
        chunk = lambda delta, fin=None: dict(id=rid, object=kind + ".chunk" if is_chat else kind, created=t0, model=NAME, choices=[dict(index=0, finish_reason=fin, **(dict(delta=delta) if is_chat else dict(text=delta.get("content", ""))))])
        with self.lock:
            if stream:
                self.send_response(200); self.send_header("Content-Type", "text/event-stream; charset=utf-8"); self.send_header("Cache-Control", "no-cache"); self.send_header("Connection", "close"); self.end_headers(); self.close_connection = True
            count, fin, t1, g = 0, "length", time.time(), gen(ids, n, temp, top_p, seed)
            try:
                if stream and is_chat: event(chunk(dict(role="assistant")))
                for toks in g:
                    if self.stopping: break
                    if not toks:                                               # still reading the prompt: shows that the connection lives, or that it does not
                        if stream: self.wfile.write(b": reading the prompt\n\n"); self.wfile.flush()
                        continue
                    count += len(toks)
                    for k, v in split(text.add(toks)):
                        parts[k] += v
                        if stream: event(chunk({k: v}))
                    if text.done: fin = "stop"; break
                if not text.done:
                    for k, v in split(text.add([], last=True), last=True):
                        parts[k] += v
                        if stream: event(chunk({k: v}))
            except (BrokenPipeError, ConnectionResetError): return                   # the reader left: the caches are as far as the last whole step
            finally: g.close()
            st, dt = stats(), time.time() - t1; print(f"{len(ids)} prompt tokens ({st['reused']} reused), {count} new in {dt:.1f} s, {st['accepted']} of {st['drafts']} drafts right, {st.get('loaded', 0)} experts loaded", flush=True)
            use = dict(prompt_tokens=len(ids), completion_tokens=count, total_tokens=len(ids) + count, prompt_tokens_details=dict(cached_tokens=st["reused"]))
            if stream: event(chunk({}, fin)); (q.get("stream_options") or {}).get("include_usage") and event(dict(id=rid, object=kind + ".chunk", created=t0, model=NAME, choices=[], usage=use)); return event(b"[DONE]")
        msg = dict(role="assistant", content=parts["content"], **({"reasoning_content": parts["reasoning_content"]} if mode == "thinking" else {}))
        self._json(dict(id=rid, object=kind, created=t0, model=NAME, choices=[dict(index=0, finish_reason=fin, **(dict(message=msg) if is_chat else dict(text=parts["content"])))], usage=use))


def serve(engine, host, port, max_ctx=2048):
    Api.eng, Api.lock, Api.max_ctx = engine, threading.Lock(), max_ctx; s = ThreadingHTTPServer((host, port), Api); s.daemon_threads = True; return s


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8150); p.add_argument("--slots", type=int, default=1150); p.add_argument("--context", type=int, default=2048, help="tokens the caches hold"); p.add_argument("--remote-engram", action="store_true")
    p.add_argument("--cost", type=lambda s: [float(v) for v in s.split(",")], default=[41, 46, 51, 54], help="ms of a step with 0,1,2,3 drafts (S58)"); a = p.parse_args()
    if not a.remote_engram: sys.exit("no local engram tables: their rows would be fetched from the public checkpoint, which shows something of every text. Start with --remote-engram to accept that.")
    e = make_engine(a); s = serve(e, a.host, a.port, a.context); print(f"http://{a.host}:{a.port}/v1", flush=True)

    def end(*_): raise KeyboardInterrupt
    for v in (signal.SIGINT, signal.SIGTERM): signal.signal(v, end)            # also when started in the background, where SIGINT is ignored
    try: s.serve_forever()
    except KeyboardInterrupt: pass
    Api.stopping = True
    with Api.lock: e[0].close()                                                 # a running answer ends after its present step; then the card is closed properly
    os._exit(0)
