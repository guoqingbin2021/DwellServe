"""An instrumented receiver. Source requests and termination protocol unchanged."""
from pathlib import Path
import os,sys,json,inspect,hashlib,time,random,multiprocessing as mp,socket,secrets
Q=Path(__file__).resolve().parent
T=Q.parent/'test27'
sys.path.insert(0,str(T))
import net,workers,steady
from plan import sha,save
def handler(rates):
    src=inspect.getsource(workers.receiver)
    def change(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    change('bank.zero_()',"""bank.zero_()
        mode=j['mode']
        width=124 if mode=='mixed' else int(mode[1:])
        price=width*rates[str(b)+'-'+mode]
        spent=0.;gpu=[];recgpu=[]
        def event():
            e=torch.cuda.Event(enable_timing=True);e.record();return e""")
    change('nonlocal ready,at','nonlocal ready,at,spent')
    change("if mixed and j['mode']=='serial':","""if mixed and spent+price>2.0+1.e-10:mixed=False
            if mixed:spent+=price
            tick=event()
            if mixed and mode!='mixed':""")
    change('ready+1024','ready+width')
    change('end=clock()\n            live.append','gpu.append((tick,event()))\n            end=clock()\n            live.append')
    change('t=clock();z=net.forward','t=clock();rt=event();z=net.forward')
    change('segments.append([k,e,t,finished])','recgpu.append((rt,event()));segments.append([k,e,t,finished])')
    change("pipe.send(('done',dict(admitted=","""pipe.send(('done',dict(width=width,spent=spent,price=price,gpu=[l.elapsed_time(r)*.001 for l,r in gpu],
                 recgpu=[l.elapsed_time(r)*.001 for l,r in recgpu],admitted=""")
    # boot() assigns torch and sync in workers' module namespace.
    env=vars(workers)
    env['rates']=rates
    old=env['receiver']
    exec(compile(src,'<width receiver>','exec'),env)
    receiver=env['receiver'];env['receiver']=old
    return receiver
def serve(host,client,device,key,rates):
    net.receiver=handler(rates)
    net.serve(host,client,device,key)
def schedule():
    order=['s256','mixed','s1024','s128','s512']
    a=[]
    for i,j in enumerate(net.schedule(False)[::3]):
        z=i%5
        for m in order[z:]+order[:z]:a.append(dict(j,mode=m))
    return a
def main(root):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(net.W/'tokenizer.json'))
    ctx=mp.get_context('spawn');roster=schedule();root.mkdir(exist_ok=True)
    src=Q/'steady/rates.json'
    if root.name=='live':
        while not src.exists():time.sleep(5)
    rates=json.loads(src.read_bytes())
    save(root/'roster.json',roster)
    save(root/'plan.json',dict(protocol=sha(Q/'protocol.json'),code=sha(Path(__file__)),rates=sha(src),net=sha(T/'net.py'),worker=sha(T/'engine/workers.py')))
    addr='127.0.0.1';key=secrets.token_bytes(32)
    proc=ctx.Process(target=serve,args=(addr,addr,1,key,rates));proc.start();s=None
    try:
        for _ in range(120):
            try:s=socket.create_connection((addr,net.PORT),timeout=2);break
            except OSError:
                assert proc.is_alive()
                time.sleep(.35)
        assert s is not None
        pipe=net.Wire(s,key,False)
        info=net.receive(pipe,200);print(info,flush=True)
        for n,j in enumerate(roster):
            dest=root/('%02d-%s.json'%(j['id'],j['mode']))
            if dest.exists():
                assert json.loads(dest.read_bytes())['job']==j;continue
            t=time.perf_counter();z=net.trial(ctx,j,tok,pipe)
            save(dest,z)
            print(n+1,j['id'],j['mode'],z['correct'],z['confirmed'],round(z['pause_s'],4),round(time.perf_counter()-t,2),flush=True)
        pipe.send(None);proc.join(30);assert proc.exitcode==0
    finally:
        if s:s.close()
        if proc.is_alive():proc.terminate()
        proc.join(12)
if __name__=='__main__':main(Q/sys.argv[1])
