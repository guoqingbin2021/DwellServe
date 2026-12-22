"""Decide from observations, never from a success label. One sequential controller per schedule."""
import json,sys,zlib,base64,gzip,hashlib
from pathlib import Path
from ds_retire_gate import *
PATH=Path(__file__).resolve().parent
def answer(key,tape,requests):
    flags=bytearray((len(tape)+7)//8)
    earned=spent=probes=donations=retired=0
    for k,e in enumerate(tape):
        if e[0]==0:
            _,gap,rate,cap=e
            choice=retire(gap,rate,cap,True,False)
            assert choice==int(gap>=14)
            retired+=choice
        else:
            kind,inc,slots,overdue,active,urgent=e
            assert kind==1 and inc>=0
            probes+=1
            earned+=inc
            choice=protect(earned-spent,1,slots,overdue,active,urgent)
            if choice:spent+=UNIT
            assert spent<=earned
        flags[k//8]|=choice<<(k%8)
    for free,tagged,amount in requests:
        n=consume(free,tagged,amount)
        assert 0<n<=amount and free>=amount>free-tagged
        donations+=n
    bits=base64.b64encode(zlib.compress(flags,5)).decode()
    return [key,len(tape),retired,probes,spent//UNIT,len(requests),donations,bits]
def decide_part(i):
    file=PATH/f'inputs{i}.gz'
    result=[]
    with gzip.open(file,'rb')as stream:
        for raw in stream:
            key,tape,requests=json.loads(raw)
            assert key%16==i
            result.append(answer(key,tape,requests))
    return [hashlib.sha256(file.read_bytes()).hexdigest(),result]
