"""Map the original two workers to two locally visible GPU indices in an isolated copy."""
from pathlib import Path
import argparse,os,subprocess,tempfile,shutil,sys
P=Path(__file__).resolve().parent
S=P/'runtime/project/final_study/submission27'
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--devices',nargs=2,type=int,default=[0,1])
    a=p.parse_args()
    assert len(set(a.devices))==2 and min(a.devices)>=0
    assert list(a.weights.glob('model-*.safetensors')) and not a.out.exists()
    with tempfile.TemporaryDirectory()as t:
        root=Path(t)/'release/project/final_study/submission27'
        for part,files in [('restart27',['fixed_batch','broadcast','fast','live']),('fuse27',['kernel','mixed']),('freeze27',['local_gpu'])]:
            d=root/part;d.mkdir(parents=True)
            for name in files:
                f=d/(name+'.py')
                s=(S/part/f.name).read_text(encoding='utf8')
                if name=='fast':s=s.replace("W=D/'work/weights/Qwen3-8B'","W=Path("+repr(str(a.weights.resolve()))+")")
                if name=='local_gpu':
                    s=s.replace('net=Merge(1);','net=Merge(PRIMARY);').replace('net=Merge(2);','net=Merge(SECONDARY);')
                    s=s.replace('for i in [1,2]','for i in [PRIMARY,SECONDARY]')
                    s='PRIMARY,SECONDARY='+repr(a.devices)+'\n'+s
                f.write_text(s,encoding='utf8')
        subprocess.run([sys.executable,'-B',str(root/'freeze27/local_gpu.py')],check=True)
        shutil.copytree(root/'freeze27/device',a.out)
if __name__=='__main__':main()
