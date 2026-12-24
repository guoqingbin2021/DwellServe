"""Run a local simulation using the released inputs. Nothing is downloaded."""
import argparse,gzip,sys,json,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
S=ROOT/'runtime/project/final_study/submission27/freeze27'
sys.path.insert(0,str(S))
def main():
    import replay_day as rd
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=928700018)
    parser.add_argument('--load',type=int,choices=(4,8),default=4)
    parser.add_argument('--arms',nargs='+',choices=rd.C['arms'],default=['keep_joint_marg','both_load_marg'])
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    j=next(j for _,j in rd.C['tasks']if j['seed']==args.seed)
    name=f"{args.seed}-{args.load}-20.gz"
    with tempfile.TemporaryDirectory()as f:
        rd.run((j,args.load,args.arms,f,'replay'))
        file=Path(f)/name
        data=rd.d.read(file)['rows']
        ref=ROOT/'evidence/panel'/name
        for key,x in data.items():
            u=x['row']
            if ref.exists():
                old=rd.d.read(ref)['rows'][key]
                for fld in ('N','turns','A','D','A_drain','gen','gen_ok','within','loss','gpu_us','wait1','late','peak','onsite'):
                    assert old['row'][fld]==u[fld],(fld,u[fld],old['row'][fld])
                assert old['mask']==x['mask'] and old['detail']==x['detail']
            print(args.seed,key,u['gen_ok'],u['gen'],u['A'],u['D'],u['gpu_us'])
        if args.out:
            with args.out.open('xb')as fh:fh.write(file.read_bytes())
if __name__=='__main__':main()
