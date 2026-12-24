from mixed import *
def run(card):
    torch.manual_seed(16849)
    net=Merge(card);bank=net.empty(26000).zero_()
    path=Q/f'gpu{card}.json'
    out=[];assert not path.exists()
    for b in [1,2,3]:
        # The projections pad to 128 for both 124 and 125 useful rows.
        sizes=[0,60,124]
        graphs={m:capture(net,bank,b,m)for m in sizes}
        for p in [0,2048,4096,6144,8192,10240,11776]:
            for target in [512,8000]:
                avg=min((24576-p)//b-192,target)
                starts=[avg-128+i*43 for i in range(b)]+[p]
                offsets=layout(starts)
                for m,(g,ids,pos,base,z) in graphs.items():
                    cnt=b+int(m!=0)
                    pos.copy_(torch.tensor(starts[:cnt]));base.copy_(torch.tensor(offsets[:cnt]))
                    ids.random_(17,50100)
                times={m:[]for m in sizes}
                for it in range(17):
                    for m in (sizes if (it%2==0) else reversed(sizes)):
                        g,ids,pos,base,z=graphs[m]
                        sync();start=time.perf_counter();g.replay();ids[:b].copy_(z.argmax(-1));sync()
                        times[m].append(time.perf_counter()-start)
                print(card,b,p,avg,[round(median(z[3:])*1000,3)for z in times.values()],flush=True)
                out.append(dict(b=b,p=p,fg=avg,starts=starts,times=times))
                path.write_text(json.dumps(out))
if __name__=='__main__':run(int(sys.argv[1]))
