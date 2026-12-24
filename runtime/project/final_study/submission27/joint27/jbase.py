from jfront import protect,DEPS as D
import fcontrol,ftrack,fsimple,fexposure
DEPS=D+['jfront.py','../fuse27/fsimple.py','../fuse27/fexposure.py']
def build(j,a,pred):
    src=a.split('_')[0]
    fn=fsimple if src in ['shortest','complete'] else fexposure if src=='price' else fcontrol
    return protect(fn.build(j,a,pred),'both')
