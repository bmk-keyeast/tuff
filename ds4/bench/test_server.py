"""The server's HTTP side (chat, streaming, stop strings, thinking, errors, several requests at once) with a stand-in engine. CPU only.
    PYTHONPATH=<dir with tokenizers 0.22> python test_server.py"""
import os, sys, json, threading, time, http.client; sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]; from weights import ROOT; sys.path.insert(0, os.path.join(ROOT, "encoding"))
import server as V, encoding as enc
from tokenizers import Tokenizer
tok=Tokenizer.from_file(os.path.join(ROOT, "tokenizer.json"))
class T: backend_tokenizer=tok
ans={"v":"안녕하세요 🙂 반갑습니다. STOP 뒤"}; seen=[]; closed=[0]
def gen(ids,n,temp,top_p,seed):
    seen.append((ids,temp,top_p)); o=tok.encode(ans["v"],add_special_tokens=False).ids+[1]; o=o[:n]
    try:
        yield []
        for i in range(0,len(o),3): yield o[i:i+3]; time.sleep(.005)
    finally: closed[0]+=1
chat=lambda m,mode,eff=None: enc.tokenize_prompt(enc.encode_messages(m,thinking_mode=mode,reasoning_effort=eff),T())
s=V.serve((gen,chat,tok,lambda:dict(reused=0,accepted=0,drafts=0)),"127.0.0.1",0); port=s.server_address[1]; threading.Thread(target=s.serve_forever,daemon=True).start()
def post(path,b,raw=False):
    c=http.client.HTTPConnection("127.0.0.1",port,timeout=10); c.request("POST",path,json.dumps(b) if not raw else b); r=c.getresponse(); return r.status,r.read().decode()
def sse(t): return [json.loads(l[6:]) for l in t.split("\n\n") if l.startswith("data: {")], t.strip().endswith("data: [DONE]")
M=[{"role":"user","content":"안녕"}]; ok=[]
a,b=post("/v1/chat/completions",dict(messages=M)); j=json.loads(b); ok.append(("chat",a==200 and j["choices"][0]["message"]["content"]==ans["v"] and j["choices"][0]["finish_reason"]=="stop")); print(repr(tok.decode(seen[-1][0],skip_special_tokens=False)))
ev,d=sse(post("/v1/chat/completions",dict(messages=M,stream=True,stream_options=dict(include_usage=True)))[1]); t="".join(e["choices"][0]["delta"].get("content","") for e in ev if e["choices"]); ok.append(("stream",t==ans["v"] and d and "usage" in ev[-1] and "\ufffd" not in t))
j=json.loads(post("/v1/chat/completions",dict(messages=M,stop="STOP"))[1]); ok.append(("stop",j["choices"][0]["message"]["content"]=="안녕하세요 🙂 반갑습니다. "))
ev,d=sse(post("/v1/chat/completions",dict(messages=M,stop=["STOP"],stream=True))[1]); ok.append(("stop stream","".join(e["choices"][0]["delta"].get("content","") for e in ev)=="안녕하세요 🙂 반갑습니다. "))
j=json.loads(post("/v1/chat/completions",dict(messages=M,max_tokens=2))[1]); ok.append(("length",j["choices"][0]["finish_reason"]=="length" and j["usage"]["completion_tokens"]==2))
ans["v"]="생각 중 < 계속</think>답입니다"
for st in (False,True):
    r=post("/v1/chat/completions",dict(messages=M,thinking=dict(type="enabled"),stream=st))[1]
    if st: ev,_=sse(r); rc,ct=("".join(e["choices"][0]["delta"].get(k,"") for e in ev) for k in ("reasoning_content","content"))
    else: m=json.loads(r)["choices"][0]["message"]; rc,ct=m["reasoning_content"],m["content"]
    ok.append((f"thinking stream={st}",rc=="생각 중 < 계속" and ct=="답입니다"))
j=json.loads(post("/v1/completions",dict(prompt="대한민국의 수도는",temperature=0))[1]); ok.append(("completions",j["choices"][0]["text"]==ans["v"] and seen[-1][1]==0 and seen[-1][0][0]==0))
ok.append(("errors",[post("/v1/chat/completions",b"{x",True)[0],post("/v1/chat/completions",{})[0],post("/nope",{})[0],post("/v1/chat/completions",dict(messages=M,max_tokens=99999))[0]]==[400,400,404,400]))
r=[None]*4; th=[threading.Thread(target=lambda i=i:r.__setitem__(i,post("/v1/chat/completions",dict(messages=M))[0])) for i in range(4)]; [x.start() for x in th]; [x.join() for x in th]; ok.append(("4 at once",r==[200]*4)); ok.append(("generators closed",closed[0]==len(seen)))
print(ok); print("ALL OK" if all(v for _,v in ok) else "FAILED")
