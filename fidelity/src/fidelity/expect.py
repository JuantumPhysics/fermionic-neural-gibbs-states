import netket as nk

from .sampled import infidelity_and_grad as infidelity_and_grad_mc
from .sampled import infidelity as infidelity_mc
from .exact import infidelity_and_grad as infidelity_and_grad_exact
from .exact import infidelity as infidelity_exact
    
def infidelity(psi, *args, **kwargs):
    if isinstance(psi, nk.vqs.FullSumState):
        return infidelity_exact(psi, *args, **kwargs)
    else:
        return infidelity_mc(psi, *args, **kwargs)

def infidelity_and_grad(psi, *args, **kwargs):
    if isinstance(psi, nk.vqs.FullSumState):
        return infidelity_and_grad_exact(psi, *args, **kwargs)
    else:
        return infidelity_and_grad_mc(psi, *args, **kwargs)
