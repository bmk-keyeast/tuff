"""Two turns of a chat with the running server, streamed: what it answers, how long the first token and the rest take, how much of the second prompt came from the caches.
    python chat_once.py [port] [max_tokens] "first message" "second message" """
import http.client, json, sys, time
port, n, turns = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]; msgs = []
for u in turns:
    msgs.append(dict(role="user", content=u)); c = http.client.HTTPConnection("127.0.0.1", port, timeout=1800); t = time.time(); first = None; text = ""; use = {}
    c.request("POST", "/v1/chat/completions", json.dumps(dict(messages=msgs, max_tokens=n, temperature=0, stream=True, stream_options=dict(include_usage=True)))); r = c.getresponse(); assert r.status == 200, r.read()
    for l in r:
        if not l.startswith(b"data: {"): continue
        d = json.loads(l[6:]); use = d.get("usage") or use
        for ch in d["choices"]:
            s = ch["delta"].get("content")
            if s: first = first or time.time() - t; text += s
    print(f"{u!r} -> {text!r}\n  first text after {first or 0:.1f} s, all after {time.time() - t:.1f} s, {use}", flush=True); msgs.append(dict(role="assistant", content=text))
