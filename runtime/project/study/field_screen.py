from field import *
def clean_inputs(j):
    p=inputs(j)
    if j['domain']=='trace':
        # Calendar departure timestamps are minute-granular. Allow the last process notification to drain.
        assert p[6]['t_end']==162000
        p[6]['t_end']+=1
    return p
protect_run.prepare=clean_inputs
if __name__=='__main__':
    launch('field_screen',dev(),['base.bound','base.short','base.density','base.risk_need','base.load_need','bayes.bound','idle.bound','bayes.short'],Placement,
    'Replay all development cases with one additional second after 45h for calendar notifications. Measurement window unchanged. Secondary.', ['field_screen.py'])
