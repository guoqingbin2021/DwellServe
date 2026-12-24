"""Isolated bridge. A coordinator drives 16 partitions and combines serialized control decisions."""
from service import decide_part
import model,json,sys,socket,struct,time,concurrent.futures
P=9146
def send(fd,d):
    b=json.dumps(d,separators=(',',':')).encode()
    fd.sendall(struct.pack('!I',len(b))+b)
def read(fd,n):
    b=bytearray()
    while len(b)<n:
        x=fd.recv(n-len(b))
        if not x:raise EOFError
        b.extend(x)
    return b
def receive(fd):
    size=struct.unpack('!I',read(fd,4))[0]
    assert 0<size<24<<20
    return json.loads(read(fd,size))
def server(i):
    done=False
    with socket.socket()as s:
        s.bind(('',P));s.listen(3);s.settimeout(900)
        while True:
            fd,_=s.accept()
            with fd:
                fd.settimeout(900)
                k,arg=receive(fd)
                if k=='init':send(fd,i)
                elif k=='decide':
                    assert not done
                    send(fd,decide_part(i));done=True
                elif k=='snapshot':
                    assert done
                    send(fd,model.check_local(i,4096,arg))
                elif k=='stop':
                    assert done
                    send(fd,'ok');return
                else:raise ValueError(k)
def call(ip,k,v):
    with socket.create_connection((ip,P),timeout=900)as c:
        send(c,[k,v]);return receive(c)
def hello(ip):
    for it in range(300):
        try:return call(ip,'init',None)
        except OSError:time.sleep(.2)
    raise TimeoutError(ip)
def collect(ips):
    assert len(set(ips))==model.W==16
    assert list(map(hello,ips))==list(range(16))
    with concurrent.futures.ThreadPoolExecutor(8)as pool:
        parts=list(pool.map(lambda ip:call(ip,'decide',None),ips))
        for i,q in enumerate(parts):
            print('SHARD',i,q[0])
            for r in q[1]:print('DECISION',json.dumps(r,separators=(',',':')))
        for load in (75,100):
            summary,nodes=model.prepare(4096,load,'recorded')
            state=list(pool.map(lambda a:call(a[0],'snapshot',a[1]),zip(ips,nodes)))
            row=model.combine(4096,summary,state)
            print('SNAPSHOT',load,json.dumps(row,sort_keys=True,separators=(',',':')))
    # The outside supervisor records the pre-shutdown daemon log and drains one container at a time.
    print('DECISIONS_DONE',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='node':server(int(sys.argv[2]))
    else:collect(sys.argv[2:])
