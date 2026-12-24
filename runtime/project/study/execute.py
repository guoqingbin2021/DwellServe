"""Resumable immutable panels. Workers process every assigned cell once."""
from workload import *
from observe import run_one
from concurrent.futures import ProcessPoolExecutor,as_completed
from time import perf_counter
import gzip,platform,shutil
from factor import factory
def dump(o):return json.dumps(o,allow_nan=False,ensure_ascii=False,default=lambda v:v.item())
def spec(name):
    if name=="factor":
        grid=[(a,m,w)for a in ["risk_full","risk_need","load_full","load_need"]for m,w in
            ([(m,12)for m in range(0,31,5)]+[(20,1),(20,4)])]
        return dict(name=name,files=["workload.py","observe.py","execute.py","factor.py"],
            grid=grid,jobs=schedules("train"),scope="development: two inspected pilot jobs retained. Same 8B, 1 s tick, fixed 1024. No cloud.",
            analysis="D per 10k and all-cause A, H, G, on-time recovery, exposure. Paired schedule differences risk minus load; interaction need minus full. Bootstrap whole jobs grouped by site or size of shock. Descriptive, no acceptance from development.")
    from trials import design
    return design(name)
def freeze(name):
    plan=spec(name)
    assert len({j["seed"]for j in plan["jobs"]})==len(plan["jobs"])
    plan.update(sources=source_map(plan["files"]),version=platform.python_version(),numpy=np.__version__,cloud=False)
    out=HERE/"runs"/name
    out.mkdir(exist_ok=False,parents=True)
    (out/"source").mkdir()
    for f in plan["files"]:shutil.copyfile(HERE/f,out/"source"/f)
    (out/"plan.json").write_text(dump(plan),encoding="utf8")
    print("locked",name,len(plan["grid"]),len(plan["jobs"]),digest(out/"plan.json"),flush=True)
def worker(arg):
    job,grid,name,indices=arg
    pack=prepare(job)
    out=HERE/"runs"/name
    if name=="factor":create=factory
    else:from trials import factory as create
    for i in indices:
        dest=out/f"{job['seed']}-{i:02d}.json.gz"
        if dest.exists():continue
        arm,m,w=grid[i]
        try:row=run_one(job,pack,arm,m,w,create)
        except Exception as e:
            raise RuntimeError((name,job,arm,m,w)) from e
        tmp=dest.with_suffix(".tmp")
        with gzip.open(tmp,"wt",encoding='utf8')as f:f.write(dump(row))
        tmp.replace(dest)
    return job['seed'],len(indices)
def launch(name,n):
    out=HERE/"runs"/name
    cfg=d.load(out/"plan.json")
    require(source_map(cfg["files"])==cfg["sources"],"source changed")
    grid=cfg["grid"]
    start=perf_counter()
    todo=[]
    for j in cfg["jobs"]:
        L=[i for i in range(len(grid)) if not (out/f"{j['seed']}-{i:02d}.json.gz").exists()]
        for i in range(0,len(L),6):todo.append((j,grid,name,L[i:i+6]))
    total=sum(len(q[-1])for q in todo)
    random.Random(537).shuffle(todo)
    done=0
    errors=[]
    with ProcessPoolExecutor(max_workers=n)as pool:
        futures=[pool.submit(worker,item)for item in todo]
        for q in as_completed(futures):
            try:
                s,k=q.result()
                done+=k
                print(s,done,total,round(perf_counter()-start,1),flush=True)
            except Exception as e:
                import traceback
                traceback.print_exc()
                errors.append(str(e))
    if errors:raise RuntimeError(errors[:3])
if __name__=="__main__":
    key=sys.argv[1]
    if "freeze" in sys.argv:freeze(key)
    if "run" in sys.argv:launch(key,int(sys.argv[-1]))

