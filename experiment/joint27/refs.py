from fcontrol import DEPS as D
import fcontrol,ftrack
DEPS=['../fuse27/'+x for x in [*D,'fcontrol.py','fprotect.py','ftrack.py']]
def build(j,a,pred):
    fn=ftrack if a.startswith('lease_') else fcontrol
    return fn.build(j,a,pred)
