"""One primary with local coordinator, one TCP receiver. Never compare timestamps across hosts."""
from pathlib import Path
import os,sys,socket,select,hmac,secrets,random,itertools,ipaddress
HERE=Path(__file__).resolve().parent
os.environ.setdefault("DS_MODEL",str(HERE.parents[3]/"work/weights/Qwen3-8B"))
sys.path.insert(0,str(HERE/'engine'))
import workers,plan
from workers import *
PORT=38612
class Wire:
    def __init__(self,sock,key,server):
        self.sock=sock;self.key=key
        self.sign=b'B' if server else b'A'
        self.seq=self.got=0;self.written=self.read=0
        sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1);sock.settimeout(200)
    def poll(self,timeout=0):return bool(select.select([self.sock],[],[],timeout)[0])
    def exact(self,n):
        b=bytearray()
        while len(b)<n:
            z=self.sock.recv(n-len(b))
            if not z:raise EOFError()
            b.extend(z)
        self.read+=len(b)
        return bytes(b)
    def send(self,v):
        b=json.dumps(v,separators=(',',':'),allow_nan=False).encode()
        assert len(b)<=2000000
        hd=struct.pack('!II',len(b),self.seq)
        self.seq+=1
        m=hd+hmac.digest(self.key,self.sign+hd+b,'sha256')+b
        self.sock.sendall(m);self.written+=len(m)
    def recv(self):
        hd=self.exact(8);n,k=struct.unpack('!II',hd);assert 0<n<=2000000 and k==self.got
        tag=self.exact(32);b=self.exact(n)
        assert hmac.compare_digest(tag,hmac.digest(self.key,(b'A'if self.sign==b'B'else b'B')+hd+b,'sha256'))
        self.got+=1
        return json.loads(b)
    def close(self):self.sock.close()
def serve(host,client,device,key):
    for a in [host,client]:
        assert ipaddress.ip_address(a).is_private and a!='0.0.0.0'
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        s.bind((host,PORT));s.listen(1);s.settimeout(600)
        print('LISTEN',flush=True)
        c,addr=s.accept();assert addr[0]==client
        with c:receiver(Wire(c,key,True),device)
def schedule(smoke):
    # Rotate the three methods in balanced permutations, without inspecting results.
    orders=list(itertools.permutations(('cold','serial','mixed')))
    rr=random.Random(260923)
    rr.shuffle(orders)
    lines=[]
    for i,j in enumerate(plan.jobs()[:18]):
        if smoke and j['id']!=17:continue
        for m in orders[i%6]:
            z={k:v for k,v in j.items()if k not in ('phase','warm','cold')}
            lines.append(dict(z,seed=j['seed']+(7500 if not smoke else 9500),mode=m))
    return lines
def trial(ctx,j,tok,p):
    a,worker=spawn(ctx,primary,0)
    c,n=j['ctx'],j['n']
    try:
        raw=prompt(tok,c,j['seed'])
        fronts=[prompt(tok,x,561931+j['seed']+i)for i,x in enumerate(j['fg'])]
        a.send((j,raw))
        # No injection age or tick is passed to the receiver.
        p.send(({k:j[k]for k in ['b','fg','mode','ctx','extra']},fronts))
        key,ref=receive(a,200);assert key=='prepared'
        assert receive(p,150)=='ready'
        w0,r0=p.written,p.read
        confirmed=p0=0;live=[];times=[];acked=[];offers=[]
        t0=clock();p.send('go');issue=clock();a.send('go')
        tick=float('inf')
        while True:
            if clock()>t0+80:raise TimeoutError('primary')
            if p.poll():
                key,ack,stamp,idx=p.recv()
                assert key=='ack' and confirmed<ack<=p0
                confirmed=ack;acked.append([ack,clock(),stamp,idx])
            if a.poll(.0005):
                token,started,created=a.recv();now=clock()
                live.append(token);times.append([created,now])
                if len(live)==1 and j['mode']!='cold':tick=now+j['tick']
                if len(live)==n:break
            if clock()>=tick:
                top=max(c,(c+len(live)-1)//128*128)
                if top>p0:
                    ids=(raw+live)[p0:top];sent=clock()
                    p.send(('offer',top,ids))
                    offers.append([top,sent,clock(),len(ids),len(live)]);p0=top
                tick+=1.
        cut=clock();assert worker.is_alive();worker.terminate();requested=clock()
        if not wait([worker.sentinel],timeout=60):raise TimeoutError('death detection')
        worker.join(6);detected=clock()
        assert worker.exitcode not in (0,None)
        w1,r1=p.written,p.read
        history=raw+live
        p.send(('recover',cut,confirmed,history));sent=clock()
        late=[]
        while True:
            ans=receive(p);received=clock()
            if ans[0]=='ack':
                late.append([*ans[1:],received]);continue
            if ans[0]=='token':
                new=ans[1];arrival=received;w2,r2=p.written,p.read
            else:
                assert ans[0]=='done';v=ans[1];break
        assert v['prefix']==confirmed and v['end']==len(history)
        valid=live==ref[:n] and v['continuation']==ref[n:] and new==ref[n]
        return dict(job=j,exitcode=worker.exitcode,primary_digest=digest(history),given=digest(raw),
           committed_ok=live==ref[:n],expected=ref[n:],correct=valid,t0=t0,issue=issue,times=times,cut=cut,
           requested=requested,detected=detected,sent=sent,arrival=arrival,ttft=times[0][1]-issue,
           cut_s=arrival-cut,pause_s=times[0][1]-issue+arrival-cut,confirmed=confirmed,offers=offers,
           ack=acked,late=late,pre_bytes=[w1-w0,r1-r0],post_bytes=[w2-w1,r2-r1],receiver=v)
    finally:
        if worker.is_alive():worker.terminate()
        worker.join(12);a.close();worker.close()
def run(dst,peer=None,key=None):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(W/'tokenizer.json'))
    ctx=mp.get_context('spawn')
    roster=schedule('smoke'in dst)
    folder=HERE/dst;folder.mkdir(exist_ok=True)
    save(folder/'roster.json',roster)
    proc=None
    if peer is None:
        peer='127.0.0.1';key=secrets.token_bytes(32)
        proc=ctx.Process(target=serve,args=(peer,peer,1,key));proc.start()
    sock=None
    try:
        for _ in range(100):
            try:sock=socket.create_connection((peer,PORT),timeout=3);break
            except OSError:time.sleep(.25)
        assert sock is not None
        p=Wire(sock,key,False)
        info=receive(p,200);print('booted',info,flush=True)
        meta=dict(engine={k.name:sha(k)for k in (HERE/'engine').glob('*.py')},net=sha(Path(__file__)),
            system=platform.system(),loopback=bool(proc),device=info,tokenizer=sha(W/'tokenizer.json'))
        save(folder/'record.json',meta)
        for j in roster:
            out=folder/('%02d-%s.json'%(j['id'],j['mode']))
            if out.exists():
                assert json.loads(out.read_bytes())['job']==j;continue
            start=clock()
            z=trial(ctx,j,tok,p)
            save(out,z)
            print(j['id'],j['mode'],z['correct'],z['confirmed'],round(z['pause_s'],4),z['receiver']['peak_reserved'],round(clock()-start,1),flush=True)
        p.send(None)
        if proc:proc.join(30);assert proc.exitcode==0
    finally:
        if sock:sock.close()
        if proc:
            if proc.is_alive():proc.terminate()
            proc.join(12)
if __name__=='__main__':
    if sys.argv[1]=='local':run(sys.argv[2])
    else:
        secret=bytes.fromhex(sys.stdin.readline().strip());assert len(secret)==32
        if sys.argv[1]=='serve':serve(sys.argv[2],sys.argv[3],0,secret)
        elif sys.argv[1]=='client':run(sys.argv[2],sys.argv[3],secret)
