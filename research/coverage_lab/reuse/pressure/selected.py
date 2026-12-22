"""Active research configuration. Needs the original replay project on the host."""
from matched_pressure import model
def retire_controller(phase,job,*,active_reclaim=True):
    """phase is 'legacy' or 'transfer'. The host supplies the fixed risk inputs.
    FIFO admission and the original least-occupied placement are shared.
    Turning off active reclaim preserves mandatory eviction and all other mechanisms."""
    assert phase in ('legacy','transfer')
    return model(phase,job,'spread' if active_reclaim else 'keep')

