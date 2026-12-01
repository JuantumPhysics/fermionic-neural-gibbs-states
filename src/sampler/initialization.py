"""Sampler initialization for physical and doubled fermion states."""
import jax
import jax.numpy as jnp
import netket as nk
from fidelity.src.utils import printr


def initialize_diagonal_samples(vs):
    if not hasattr(vs, "samples"):
        return vs
    if not hasattr(vs.sampler_state, "σ"):
        return vs
    
    printr("Reinitialize on diagonal...", flush=True)
    s = vs.sampler_state.σ
    @jax.jit
    def _copy_double(s, variables):
        sp = jnp.split(s, 2, axis=-1)[0]
        sd = jnp.concatenate([sp, sp], axis=-1)
        log_pdf_fn = lambda variables, x: vs.sampler.machine_pow * vs._apply_fun(variables, x).real
        log_sd = nk.jax.apply_chunked(
            log_pdf_fn, in_axes=(None, 0), chunk_size=vs.chunk_size
        )(variables, sd)
        return sd, log_sd

    new_s, new_log_prob = _copy_double(s, vs.variables)    
    vs.sampler_state = vs.sampler_state.replace(
        σ=new_s,
        log_prob=new_log_prob
    )
    vs.reset()
    return vs



def initialize_physical_samples(vs):
    """Initialize physical samples in the fixed-particle sector."""
    if vs.hilbert.spin is None:
        printr("Keeping valid spinless physical sampler configurations", flush=True)
        return vs
    return initialize_diagonal_samples(vs)
