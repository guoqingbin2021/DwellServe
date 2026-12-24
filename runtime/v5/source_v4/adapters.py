"""External serving adapters are outside this replay. Fail on an unexpected selection."""
def unsupported(*a,**kw):
    raise NotImplementedError("External server integration is outside the frozen experiment")
llumnix=sglang=spot=unsupported
