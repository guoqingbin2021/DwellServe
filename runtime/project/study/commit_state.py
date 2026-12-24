"""Per-session ACK fence. Storage is in memory on a surviving coordinator and GPU."""
import hashlib,json
UNIT=36*2*8*128*2
def tag(ids):return hashlib.sha256(json.dumps(list(ids),separators=(',',':')).encode()).hexdigest()
def key_of(m):return tuple(m[k]for k in ['sid','epoch','prompt','start','end','history','blob'])
def validate(m,raw):
    n=m['end']-m['start']
    return 0<n<=7 and len(raw)==n*UNIT and hashlib.sha256(raw).hexdigest()==m['blob']
class Stream:
    def __init__(self,sid,prompt):
        self.sid=sid;self.prompt=prompt
        self.epoch=0;self.tokens=[];self.accepted=[];self.expected={};self.frontier=0
    def emit(self,epoch,pos,token):
        if epoch!=self.epoch:return 'stale'
        if pos<0 or pos>len(self.tokens):return 'gap'
        if pos<len(self.tokens):return 'duplicate'if self.tokens[pos]==token else 'conflict'
        self.tokens.append(token)
        return 'ok'
    def offer(self,m):
        if (m['sid'],m['epoch'],m['prompt'])!=(self.sid,self.epoch,self.prompt):return False
        k=m['start'];e=m['end']
        if not (k==self.frontier and k<e<len(self.tokens) and m['history']==tag(self.tokens[:e])):return False
        if k in self.expected and self.expected[k]!=key_of(m):return False
        self.expected[k]=key_of(m);return True
    def ack(self,m):
        if m['epoch']!=self.epoch:return 'stale'
        if key_of(m) in self.accepted:return 'duplicate'
        k=m['start']
        if k!=self.frontier or self.expected.get(k)!=key_of(m):return 'unverified'
        self.frontier=m['end']
        self.accepted.append(key_of(m))
        return 'ok'
    def fence(self,atomic=False):
        self.epoch+=1
        k=self.frontier if not atomic or self.frontier==7 else 0
        allowed=[list(a)for a in self.accepted if a[4]<=k]
        self.frontier=0;self.accepted=[];self.expected={}
        return dict(epoch=self.epoch,k=k,accepted=allowed,tokens=self.tokens[:],sid=self.sid,prompt=self.prompt)
def approved(t,staged):
    """No bytes become visible until a full chain has been validated; return zero on failure."""
    pos=0;valid=[]
    for a in t['accepted']:
        k=tuple(a)
        if (k[0],k[1],k[2])!=(t['sid'],t['epoch']-1,t['prompt']) or k[3]!=pos:return []
        if not pos<k[4]<len(t['tokens']) or k[5]!=tag(t['tokens'][:k[4]]) or k not in staged:return []
        pos=k[4];valid.append(k)
    return valid if pos==t['k']else []

