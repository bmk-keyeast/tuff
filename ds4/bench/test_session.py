"""The session (prefill, drafts, stop tokens, reuse of the caches over turns) against a stand-in model that checks every call: 9000 random turns. CPU only."""
import os, sys, random, torch; sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine")]
from types import SimpleNamespace as NS
import session as X
V=50
def nxt(ids): return (sum((i+1)*t for i,t in enumerate(ids[-5:]))*7+3)%V
class Fake:                                    # keeps its own cache and checks every call against it
    T=4
    def __init__(s,acc): s.pool=NS(loads=0); s.acc=acc; s.draft=s._draft; s._draft.__func__.conf=[.8]*5; s.reset()
    def reset(s): s.cache=[]; s.prev=[]; s.at=0; s.dat=0
    def commit(s,pos,kept):
        if kept is not None: s.cache=s.cache[:s.at]+s.prev[:kept]
        assert len(s.cache)==pos,(len(s.cache),pos)
    def go(s,toks,pos):
        assert 1<=len(toks)<=4; s.prev=list(toks); s.at=pos; full=s.cache+list(toks); lg=torch.zeros(4,V)
        for i in range(4): lg[i,nxt(full[:pos+min(i,len(toks)-1)+1])]=9
        s.logits=torch.arange(V).expand(4,V),lg; return lg.argmax(1).tolist()
    def step(s,toks,pos,rows,kept=None,again=False):
        assert rows==len(toks)
        if not again: s.commit(pos,kept)
        s.pool.loads+=random.random()<.5; return s.go(toks,pos)
    def fast(s,toks,pos,rows,kept=None,again=False):
        s.commit(pos,kept); return s.go(toks,pos),([3] if random.random()<.3 else [])
    def _draft(s,tok,pos,kept):
        full=s.cache[:pos]+s.prev[:kept]; assert pos==s.dat; s.dat=pos+kept; full.append(tok); d=[]
        for _ in range(5): d.append(nxt(full) if random.random()<s.acc else random.randrange(V)); full.append(d[-1])
        return d
bad=0; c=0
for trial in range(3000):
    random.seed(trial); m=Fake(random.choice([0,.5,.9,1])); se=X.Session(m,lambda ids,a:len(ids)-a,random.choice([None,[44,50,54,57]])); ids=[random.randrange(V) for _ in range(random.randrange(1,12))]
    for turn in range(3):
        n=random.randrange(1,20); stop=(random.randrange(V),); want=list(ids)
        while len(want)<len(ids)+n and not (len(want)>len(ids) and want[-1] in stop): want.append(nxt(want))
        got=[t for o in se.generate(ids,n,stop=stop) for t in o]; c+=1; bad+=ids+got!=want; reused=se.stats["reused"]
        if turn and ids0==ids[:len(ids0)]: bad+= reused<len(ids0)-4
        ids0=ids+got[:-1]; ids=ids+got+[random.randrange(V) for _ in range(random.randrange(1,6))] if random.random()<.8 else [random.randrange(V) for _ in range(5)]
print(c,"runs,",bad,"wrong")
