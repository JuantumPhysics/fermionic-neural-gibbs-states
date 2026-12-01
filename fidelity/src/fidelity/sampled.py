from functools import partial
import jax
import jax.numpy as jnp
import netket.jax as nkjax
from netket.stats import statistics
# from .stats import statistics
from netket.utils import mpi
from ..utils import mpi_logsumexp_jax, safe_log, mpi_logmeanexp_jax, printr, verbose_wrap
# from ..utils import map_parameters
from netket.vqs.mc.common import force_to_grad
from netket.utils import timing
import os, sys
import matplotlib.pyplot as plt
import numpy as np
from .logO import (
    get_local_logO_kernel_args,
    get_local_logO_kernel,
    apply_fun_kernel_chunked,
)
from ..blur import ess_from_weights, blurred_sample_general
    

# computes gradients wrt psi parameters only
def infidelity_and_grad(psi, phi, real_part=False, O=None, O_unitary=False, minSR=None, cv_coeff=-0.5, psi_sampler=None, ncut=None, imp_y_psi=False, clip=None, return_aux=False, cache=None, blur=None):
    return infidelity(psi, phi, real_part=real_part, O=O, return_grad=True, O_unitary=O_unitary, minSR=minSR, cv_coeff=cv_coeff, psi_sampler=psi_sampler, ncut=ncut, imp_y_psi=imp_y_psi, clip=clip, return_aux=return_aux, cache=cache, blur=blur)

def jax_print_range(name, x, n=2):
    x = jnp.sort(x.ravel())
    jax.debug.print("{name} = {a} -> {b}", name=name, a=x[:n], b=x[-n:])

@timing.timed
def infidelity(psi, phi, O=None, real_part=False, return_grad=False, O_unitary=False, minSR=None, cv_coeff=-0.5, psi_sampler=None, ncut=None, imp_y_psi=False, clip=None, return_aux=False, cache=None, blur=None):
    # remove cached samples
    psi.reset()
    phi.reset()
    
    if psi_sampler is not None:
        # this is not relevant here (!)
        # psi_sampler.variables = psi.variables
        psi_sampler.reset()
    
    # compute the local fidelity
    # doing things separately because netket is shit
    # return _infidelity_params(psi.parameters), nkjax.grad(_infidelity_params, argnums=0, has_aux=False)(psi.parameters)
    
    kernel_args = get_infidelity_args(
        psi, phi, 
        O=O, real_part=real_part, 
        O_unitary=O_unitary, 
        cv_coeff=cv_coeff, 
        psi_sampler=psi_sampler,
        ncut=ncut,
        clip=clip,
        imp_y_psi=imp_y_psi,
        cache=cache,
        blur=blur,
    )
    aux_fid = {}
    
    # print(_infidelity_params(psi.parameters))
    if return_grad:
        if minSR is not None:
            with timing.timed_scope(name="_local_fidelity_estimators"):
                out = _local_fidelity_estimators(    
                    *kernel_args,
                    return_bwd_locs=True,
                    return_aux=return_aux,
                )
                out = jax.block_until_ready(out) # let's try to keep it gathered first
                if return_aux:
                    Fstats, DHloc_x_uw, log_w_x, cache, aux_fid = out
                else:
                    Fstats, DHloc_x_uw, log_w_x, cache = out
            Istats = Fstats.replace(mean=1-Fstats.mean)
            DHloc_x_uw *= -1 # minus sign for infidelity
            if jnp.any(jnp.isnan(DHloc_x_uw)):
                printr("Found nans in DHloc_x_uw", flush=True)
            if log_w_x is not None and jnp.any(jnp.isnan(log_w_x)):
                printr("Found nans in log_w_x", flush=True)
            psi_samples = kernel_args[6] # ORDER!
            updates = minSR(DHloc_x_uw, log_w=log_w_x, samples=psi_samples) # VERY IMPORTANT: COMPUTE ON SAME SAMPLES!!!
            if return_aux:
                return Istats, updates, cache, aux_fid
            else:
                return Istats, updates, cache               
        else:
            Istats, I_grad, cache = _infidelity_and_grad(*kernel_args)
            return Istats, I_grad, cache
    else:
        # return _infidelity_params(psi.parameters)
        I, Istats, _ = _infidelity(*kernel_args)
        return Istats
            
@timing.timed
def get_infidelity_args(psi, phi, *, O, real_part, O_unitary, cv_coeff, psi_sampler, ncut, clip, imp_y_psi, cache, blur):
    if cache is None:
        cache = {}
    
    if O is None:
        O_unitary = True
    
    log_O_kernel = get_local_logO_kernel(O)
    log_O_kernel_args = get_local_logO_kernel_args(O)
        
    # important to do this outside of the grad function,
    # since otherwise we'll get tracer errors:
    # this caches things if not already sampled
    log_pdf_fun_x = None
    sampler_vars = None
    if psi_sampler is None:
        x_samples = psi.samples
    else:
        x_samples = psi_sampler.samples
        # this function must take the same parameters as psi
        log_pdf_fun_x = psi_sampler.sampler.log_pdf(psi_sampler._apply_fun)
        sampler_vars = psi_sampler.variables

    if not x_samples.ndim >= 3:
        raise NotImplementedError("Handle this case when consider (1)")


    w_x_blur = None
    if blur is not None:
        assert O is not None, f"Blurring only makese sense with an operator"
        assert psi_sampler is None, f"Cannot combine blurring with another sampler for now"
        x_shape = x_samples.shape
        x_samples = x_samples.reshape(-1, x_shape[-1])
        # Split a fresh sub-key for blur from the sampler's rng,
        # and advance the sampler's rng so the next call gets a different key.
        blur_key, new_rng = jax.random.split(psi.sampler_state.rng)
        psi.sampler_state = psi.sampler_state.replace(rng=new_rng)
        x_samples, w_x_blur, _ = blurred_sample_general(x_samples, blur_key, psi.parameters, blur, psi._apply_fun, O, psi.chunk_size)
        x_samples = x_samples.reshape(*x_shape)
        w_x_blur = w_x_blur.real.reshape(*x_shape[:-1])
        # cache["Eloc_x"] = Eloc_blur.reshape(*x_shape[:-1])
        
    if not x_samples.ndim >= 3:
        raise NotImplementedError("Handle this case when consider (2)")
            
    if not O_unitary and imp_y_psi:
        if psi_sampler is not None:
            raise NotImplementedError("Implement importance sampler in this case")
        # make sure we have a new set of samples
        psi.reset()
        y_samples = psi.samples
    else:
        y_samples = cache.get("y_samples", None)
        if y_samples is None:
            y_samples = phi.samples
    
    chunk_size = psi.chunk_size
    # jax.config.update("jax_disable_jit", True)
    args = (
        chunk_size, real_part,
        psi._apply_fun, phi._apply_fun,
        psi.parameters, phi.parameters,
        x_samples, y_samples,
        psi.model_state, phi.model_state,
        log_O_kernel, log_O_kernel_args, O_unitary,
        log_pdf_fun_x,
        cv_coeff,
        ncut,
        clip,
        imp_y_psi,
        sampler_vars,
        cache,
        w_x_blur,
    )
    return args
        
@timing.timed
@partial(jax.jit, static_argnums=(0, 1, 2, 3, 10, 12, 13, 17))
def _infidelity_and_grad(
        chunk_size, real_part,
        log_psi_fun, log_phi_fun,
        params_psi, params_phi,
        x, y,
        model_state_psi, model_state_phi,
        log_O_kernel, log_O_kernel_args, O_unitary,
        log_pdf_fun_x,
        cv_coeff,
        ncut,
        clip,
        imp_y_psi,
        sampler_vars,
        cache,
        w_x_blur,
    ):
    """ otherwise gets rejitted all the time. """
    def _infidelity_params(params):
        I, I_stats, updated_cache = _infidelity(
            chunk_size, real_part,
            log_psi_fun, log_phi_fun,
            params, params_phi,
            x, y,
            model_state_psi, model_state_phi,
            log_O_kernel, log_O_kernel_args, O_unitary,
            log_pdf_fun_x,
            cv_coeff,
            ncut,
            clip,
            imp_y_psi,
            sampler_vars,
            cache,
            w_x_blur,
        )
        return I, (I_stats, updated_cache) # has aux (!)
    
    # watch out: wrong results if the vjp below is netket vjp
    # this is induced by the pullback vector being 4 different values, including -1j
    # ALSO: DON'T DO THIS MULTIPLE TIMES, YOU JUST WANT TO TRIGGER THE CUSTOM VJP!
    I, vjp_fun, aux = jax.vjp(
        _infidelity_params,
        params_psi,
        has_aux=True,
    )
    Istats, cache = aux
    I_grad = vjp_fun(jnp.ones_like(I))[0]

    I_grad = force_to_grad(I_grad, params_psi)
    return Istats, I_grad, cache

@partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2, 3, 10, 12, 13, 17))
@partial(jax.jit, static_argnums=(0, 1, 2, 3, 10, 12, 13, 17))
def _infidelity(
    chunk_size, real_part,
    log_psi_fun, log_phi_fun,
    params_psi, params_phi,
    x, y,
    model_state_psi, model_state_phi,
    log_O_kernel, log_O_kernel_args, O_unitary,
    log_pdf_fun_x,
    cv_coeff, # variance reduction
    ncut,
    clip,
    imp_y_psi,
    sampler_vars,
    cache,
    w_x_blur,
):
    out, _ = _infidelity_fwd(
        chunk_size, real_part,
        log_psi_fun, log_phi_fun,
        params_psi, params_phi,
        x, y,
        model_state_psi, model_state_phi,
        log_O_kernel, log_O_kernel_args, O_unitary,
        log_pdf_fun_x,
        cv_coeff,
        ncut,
        clip,
        imp_y_psi,
        sampler_vars,
        cache,
        w_x_blur,
    )
    I, I_stats, updated_cache = out
    return I, I_stats, updated_cache

# @partial(verbose_wrap, name="_local_fidelity_estimators")
@partial(jax.jit, static_argnums=(0, 1, 2, 3, 10, 12, 13, 17, 21, 22))
def _local_fidelity_estimators(    
        chunk_size, real_part,
        log_psi_fun, log_phi_fun,
        params_psi, params_phi,
        x, y,
        model_state_psi, model_state_phi,
        log_O_kernel, log_O_kernel_args, O_unitary,
        log_pdf_fun_x,
        cv_coeff,
        ncut,
        clip,
        imp_y_psi,
        sampler_vars,
        cache,
        w_x_blur,
        return_bwd_locs=True,
        return_aux=False,
    ):
    """
    NOTE: conventions !
    """
    # if x.shape != y.shape: # no longer true, only same number of chains
    #     raise ValueError("Requires equal number of samples for both states")
    aux = {}
    if cache is None:
        cache = {}
    cache["y_samples"] = y

    n_chains_x = x.shape[0]
    if x.ndim < 3:
        raise NotImplementedError(f"must contain chains axis, got x.shape={x.shape}")
    n_chains_y = y.shape[0]
    if y.ndim < 3:
        raise NotImplementedError(f"must contain chains axis, got x.shape={y.shape}")
    
    # cache["O_stats"] = statistics(Eloc_blur)

    # x = x.reshape(-1, x.shape[-1])
    # y = y.reshape(-1, y.shape[-1])

    psi_variables = {"params": params_psi, **model_state_psi}
    phi_variables = {"params": params_phi, **model_state_phi}

    # <Psi|O|Phi><Phi|Odag|Psi> / <Psi|Psi> / <Phi|Odag @ O|Phi>
    # = E_x [OPhi(x) / Psi(x)] * E_y [Psi(y) / OPhi(y)]
    # when the samples y are from OPhi^2
    # = E_x [OPhi(x) / Psi(x)] * E_y [w(y) Psi(y) / OPhi(y)] where w(y) = | OPhi(y) / Phi(y) |^2 
    # when the samples y are from Phi^2
    log_psi_x = apply_fun_kernel_chunked(log_psi_fun, psi_variables, x, chunk_size=chunk_size).reshape(n_chains_x,-1)
    log_psi_y = apply_fun_kernel_chunked(log_psi_fun, psi_variables, y, chunk_size=chunk_size).reshape(n_chains_y,-1) # very small and negative
    log_Ophi_x = log_O_kernel(log_phi_fun, phi_variables, x, log_O_kernel_args, chunk_size=chunk_size).reshape(n_chains_x,-1)
    log_Ophi_y = cache.get("log_Ophi_y", None)
    if log_Ophi_y is None:
        log_Ophi_y = log_O_kernel(log_phi_fun, phi_variables, y, log_O_kernel_args, chunk_size=chunk_size).reshape(n_chains_y,-1)
        cache["log_Ophi_y"] = log_Ophi_y
    
    aux["log_psi_x"] = log_psi_x
    aux["log_psi_y"] = log_psi_y
    aux["log_Ophi_x"] = log_Ophi_x
    aux["log_Ophi_y"] = log_Ophi_y
    
    

    log_F1_x = log_Ophi_x - log_psi_x
    log_F2_y = log_psi_y - log_Ophi_y # very small and negative
    
    
    aux["log_F1_x"] = log_F1_x
    aux["log_F2_y"] = log_F2_y
    
    if clip is not None:
        # we will also compute the sample probabilities
        log_x_sprob = 2*log_psi_x.real
        log_y_sprob = 2*log_Ophi_y.real # in principle this is what we sample from
        
        # jax_print_range("log_x_sprob before", log_x_sprob)
        # jax_print_range("log_y_sprob before", log_y_sprob)

    # CHANGE OF CONVENTION:
    # WEIGHTS ARE NOW SUMMING TO 1 (NO LONGER MEAN)
        
    log_w_y = None
    if not O_unitary:
        if imp_y_psi:
            # we save a computation of phi(y)
            log_w_y = 2*(log_Ophi_y.real - log_psi_y.real)
        else:
            # default case !!!
            # only in this case is the denominator relevant
            log_phi_y = cache.get("log_phi_y", None)
            if log_phi_y is None:
                log_phi_y = apply_fun_kernel_chunked(log_phi_fun, phi_variables, y, chunk_size=chunk_size).reshape(n_chains_y,-1)
                cache["log_phi_y"] = log_phi_y
            log_w_y = 2*(log_Ophi_y.real - log_phi_y.real)
        
    if log_w_y is not None:
        log_w_y -= mpi_logsumexp_jax(log_w_y) # normalize over all the samples
        log_w_y = log_w_y.real # always positive w_y
        if clip is not None:
            log_y_sprob += log_w_y
        aux["log_w_y"] = log_w_y

    # reweight for importance sampling
    # this one we want to actually pass around as well (for SR)
    log_w_x = None
    if log_pdf_fun_x is not None:
        assert sampler_vars is not None, f"provide the variables"
        log_pdf_x = apply_fun_kernel_chunked(log_pdf_fun_x, sampler_vars, x, chunk_size=chunk_size).reshape(n_chains_x,-1)
        #log_pdf_x = log_pdf_fun_state(params_psi, x).reshape(n_chains_x,-1)
        log_w_x = 2*log_psi_x.real - log_pdf_x
        log_w_x -= mpi_logsumexp_jax(log_w_x) # normalize over all the samples
        log_w_x = log_w_x.real
        if clip is not None:
            log_x_sprob += log_w_x
        aux["log_w_x"] = log_w_x
    # the part below could be done in a more stable way:
    # pull out some maximal log_F2_y factor
    # F1_x = jnp.exp(log_F1_x)
    # F2_y = jnp.exp(log_F2_y)
    # jax.debug.print("F1_stats = {a}", a=statistics_exp_weighted(log_F1_x, log_w=log_w_x).mean)
    # jax.debug.print("F2_stats = {a}", a=statistics_exp_weighted(log_F2_y, log_w=log_w_y).mean)
    if w_x_blur is not None:
        # need to stabilize this
        ess = ess_from_weights(w_x_blur)
        if log_w_x is None:
            log_w_x = jnp.zeros_like(w_x_blur)
        log_w_x += jnp.log(w_x_blur)
        log_w_x -= mpi_logsumexp_jax(log_w_x) # normalize over all the samples
        log_w_x = log_w_x.real
        # aux["log_w_x"] = log_w_x
        aux["ESS_x"] = ess


    if log_w_x is not None: 
        aux["log_F1_x_w"] = log_F1_x + log_w_x
    if log_w_y is not None: 
        aux["log_F2_y_w"] = log_F2_y + log_w_y
        
    if ncut is not None:
        # note: we don't do both together, we either clip, or we cut n_sigma's
        # cutting is given priority, since it's standard
        clip = None        
        
    if clip is not None:
        # these are the empirical probabilities that we can use to clip
        # we use mean here to make it independent of the number of samples
        # jax_print_range("log_x_sprob", log_x_sprob)
        # jax_print_range("log_y_sprob", log_y_sprob)
        
        # NOTE: here we take the mean to make it independent of the number of samples (!!!)
        log_x_sprob -= mpi_logmeanexp_jax(log_x_sprob).real # normalize
        log_y_sprob -= mpi_logmeanexp_jax(log_y_sprob).real # normalize
        aux["log_x_sprob"] = log_x_sprob
        aux["log_y_sprob"] = log_y_sprob
        # jax_print_range("log_x_sprob after", log_x_sprob)
        # jax_print_range("log_y_sprob after", log_y_sprob)
        
        # clip > 0, always
        # if we clip, we always weight, so irrespective of whether we have a log_w_x etc or not
        if log_w_x is None:
            # just put the average in this case
            # log_w_x = jnp.zeros(log_psi_x.shape) # mean log probability (log_w_x = log(1) = 0, since it's meaned)
            log_w_x = jnp.ones(log_psi_x.shape)
            log_w_x -= mpi_logsumexp_jax(log_w_x).real # normalize with sum, as it will always be
        keep_x = log_x_sprob > jnp.log(clip)
        # jax.debug.print("keep_x = {a}", a=keep_x.sum())
        log_w_x = jnp.where(keep_x, log_w_x, -jnp.inf)
        
        
        if log_w_y is None:
            # just put the average in this case
            # log_w_y = jnp.zeros(log_Ophi_y.shape) # mean log probability
            log_w_y = jnp.ones(log_Ophi_y.shape) # mean log probability
            log_w_y -= mpi_logsumexp_jax(log_w_y).real
        keep_y = log_y_sprob > jnp.log(clip)
        # jax.debug.print("keep_y = {a}", a=keep_y.sum())
        log_w_y = jnp.where(keep_y, log_w_y, -jnp.inf)
        
        # we will renormalize the weights to correct for the removed samples
        log_w_x -= mpi_logsumexp_jax(log_w_x).real # normalize with sum
        log_w_y -= mpi_logsumexp_jax(log_w_y).real # normalize with sum

        aux["keep_x"] = keep_x
        aux["keep_y"] = keep_y
        aux["log_w_x_corr"] = log_w_x
        aux["log_w_y_corr"] = log_w_y
        aux["clip"] = clip
        aux["n_clipped_x"] = jnp.sum(~keep_x)
        aux["n_clipped_y"] = jnp.sum(~keep_y)
    
    # do the reweighting with the weights taken into account
    if log_w_y is None:
        M = mpi.mpi_max_jax(log_F2_y.real.max())[0] # pull out and cancel in other
    else:
        # not sure it's a good idea to do this...
        # we might something separate for the control variates?
        M = mpi.mpi_max_jax((log_F2_y.real + log_w_y).max())[0]
    log_F2_y -= M
    log_F1_x += M
    aux["M"] = M
    
    F2_stats = statistics_exp_weighted(log_F2_y, log_w=log_w_y)
    aux["F2_stats"] = F2_stats

    F1_x = exp_weighted(log_F1_x, log_w=log_w_x)
    # jax.debug.print("M = {a}", a=M)
    # jax.debug.print("I1_stats = {a}", a=statistics(F1_x).mean)
    # jax.debug.print("I2_stats = {a}", a=F2_stats.mean)
    # important: Hloc_x is always still the complex object (before real)
    Hloc_x = F1_x*F2_stats.mean # indep of M
    
    Floc_x = Hloc_x.copy() # indep of M
    if real_part:
        Floc_x = Floc_x.real        
        
    # estimate it a first time, to see if we need to cut off the CV
    if cv_coeff is not None:
        F_stats = statistics(Floc_x)
        # cv only works for F ~ 1 (!!!)
        # or I = 1-F ~ 0
        _I_est = 1 - F_stats.mean
        cv_coeff = jnp.where(_I_est > 0.01, 0, cv_coeff)
        # jax.print.debug("I, cv = {I}, {cv}", I=_I_est, cv=cv_coeff)
        
    aux["Floc_x"] = Floc_x
    if cv_coeff is not None:
        F1_sqr_x = exp_weighted(2*log_F1_x.real, log_w=log_w_x)
        F2_sqr_y_mean = statistics_exp_weighted(2*log_F2_y.real, log_w=log_w_y).mean
        Floc_x_cv = F1_sqr_x*F2_sqr_y_mean - 1 # baseline?
        # jax.debug.print("Floc_x UNT = {a}", a=statistics(Floc_x).mean)
        # jax.debug.print("Floc_x_cv = {a}", a=statistics(Floc_x_cv).mean)
        # cv_coeff = estimate_cv(
        #     log_F1_x + jnp.log(F2_stats.mean+0j), 
        #     2*log_F1_x.real + jnp.log(F2_sqr_y_mean.mean+0j), 
        #     log_w=log_w_x
        # )
        # jax.debug.print("cv_coeff = {a}", a=cv_coeff)
        Floc_x += cv_coeff*Floc_x_cv
        aux["Floc_x_cvd"] = Floc_x
        
    
    
    F_stats = statistics(Floc_x) # components already weighted before
    aux["F_stats"] = F_stats
    # jax.debug.print("I_stats = {a}", a=1-F_stats.mean)
    # WATCH OUT: SIGMA NOT RELIABLE WHEN WEIGHTING!!!
    if log_w_x is not None:
        F_stats = F_stats.replace(variance=0., error_of_mean=0.)
        
    # the locals contain an unmeaned log_w_x
    if not return_bwd_locs:
        return F_stats
    else:
        # WE RETURN UNWEIGHTED LOCALS!, and pass the weights separately
        # THAT'S TO MAKE THE minSR CLEARER (!!!)
        # this would be the standard way:
        # w_x = jnp.exp(log_w_x)
        # DHloc_x = Hloc_x - w_x*statistics(Hloc_x).mean
        # it's simpler to just reconstruct it at this point....
        Hloc_x_uw = jnp.exp(log_F1_x)*F2_stats.mean
        DHloc_x_uw = Hloc_x_uw - statistics(Hloc_x).mean # the last is weighted
        aux["DHloc_x_uw"] = DHloc_x_uw
        
        # pass flat arrays
        # and do not pass the real part here...
        DHloc_x_uw = DHloc_x_uw.flatten()
        if log_w_x is not None:
            log_w_x = log_w_x.flatten()
            
        if return_aux:
            return F_stats, DHloc_x_uw, log_w_x, cache, aux
        else:
            return F_stats, DHloc_x_uw, log_w_x, cache

@jax.jit
def exp_weighted(log_Olocs, log_w=None):
    if log_w is not None:
        assert log_Olocs.shape == log_w.shape
        # hack, statistics will always use the mean, using the below count
        # this prepared values to be used in statistics
        log_N = jnp.log(log_w.size * mpi.n_nodes)
        log_w += log_N # make it average
        log_Olocs = log_Olocs + log_w
    return jnp.exp(log_Olocs)

# @jax.jit
def statistics_exp_weighted(log_Olocs, log_w=None):
    Olocs_w = exp_weighted(log_Olocs, log_w=log_w)
    return statistics(Olocs_w)

def estimate_cv(log_f_uw, log_g_uw, log_w=None):
    """Estimate the control variate for the infidelity estimator."""
    f_mean = statistics_exp_weighted(log_f_uw, log_w=log_w).mean
    g_mean = statistics_exp_weighted(log_g_uw, log_w=log_w).mean
    fg_conj_mean = statistics_exp_weighted(log_f_uw + log_g_uw.conj(), log_w=log_w).mean
    cov_fg = fg_conj_mean - f_mean * g_mean.conj()
    var_g = statistics_exp_weighted(2*log_g_uw.real, log_w=log_w).mean - jnp.abs(g_mean)**2
    cv_coeff = -cov_fg/var_g
    jax.debug.print("f_mean = {a}, g_mean = {b}, fg_conj_mean = {c}, cov_fg = {d}, var_g = {e}, cv_coeff = {f}",
                   a=f_mean, b=g_mean, c=fg_conj_mean, d=cov_fg, e=var_g, f=cv_coeff)
    return cv_coeff

@partial(jax.jit, static_argnums=(0, 1, 2, 3, 10, 12, 13, 17))
def _infidelity_fwd(
    chunk_size, real_part,
    log_psi_fun, log_phi_fun,
    params_psi, params_phi,
    x, y,
    model_state_psi, model_state_phi,
    log_O_kernel, log_O_kernel_args, O_unitary,
    log_pdf_fun_x,
    cv_coeff,
    ncut,
    clip,
    imp_y_psi,
    sampler_vars,
    cache,
    w_x_blur,
):
    input_cache = cache
    F_stats, DHloc_x_uw, log_w_x, cache = _local_fidelity_estimators(
        chunk_size, real_part,
        log_psi_fun, log_phi_fun,
        params_psi, params_phi,
        x, y,
        model_state_psi, model_state_phi,
        log_O_kernel, log_O_kernel_args, O_unitary,
        log_pdf_fun_x,
        cv_coeff,
        ncut,
        clip,
        imp_y_psi,
        sampler_vars,
        cache,
        w_x_blur,
        return_bwd_locs=True,
        return_aux=False,
    )
    
    I_stats = F_stats.replace(mean=1 - F_stats.mean)
    
    return (I_stats.mean, I_stats, cache), (params_psi, params_phi, x, y, model_state_psi, model_state_phi, log_O_kernel_args, cv_coeff, DHloc_x_uw, log_w_x, ncut, clip, sampler_vars, input_cache, w_x_blur)

@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4, 5, 6, 7))
def _infidelity_bwd(
    chunk_size, real_part,
    log_psi_fun, log_phi_fun,
    log_O_kernel,
    O_unitary,
    log_pdf_x,
    imp_y_psi,
    residuals, 
    dout
):
    params_psi, params_phi, x, y, model_state_psi, model_state_phi, log_O_kernel_args, cv_coeff, DHloc_x_uw, log_w_x, ncut, clip, sampler_vars, cache, w_x_blur = residuals
    dI, dI_stats, _ = dout
    n_samples = DHloc_x_uw.size * mpi.n_nodes
    
    vjp_fun = nkjax.vjp_chunked(
        lambda w, x: log_psi_fun({"params": w, **model_state_psi}, x, mutable=False),
        params_psi, 
        x.reshape(-1, x.shape[-1]),
        conjugate=True,
        has_aux=False,
        chunk_argnums=(1,),
        chunk_size=chunk_size,
        nondiff_argnums=(1,),
        return_forward=False,
    )

    # center instead of the jacobian
    # and weight
    
    DHloc_x = DHloc_x_uw
    # here, vjp SUMs, does not AVERAGE
    if log_w_x is not None:
        # could become unstable when we do importance sampling (!!!)
        DHloc_x *= jnp.exp(log_w_x) # already sums
    else:
        DHloc_x /= n_samples
        
    # if ncut is not None and log_w_x is None: # for now only in the w_y case
    #     DHloc_x = cut_dlocal_values(DHloc_x, ncut=ncut)
        
    # we should actually do *dI inside here
    # make sure we conjugate Hloc
    """
        WATCH OUT: THINK ABOUT THE PULLBACK VECTOR dI HERE. THIS ONE CHANGES TO 4 VALUES WHEN USING nk.jax.vjp,
        NOT WHEN USING jax.vjp
    """
    # jax.debug.print("out = {a}", a=DHloc_x)
    F_grad = vjp_fun(jnp.conjugate(DHloc_x.flatten()))[0] # already summing to 1
    F_grad = jax.tree.map(lambda x: x*dI, F_grad) # not sure
    # F_grad = vjp_fun(DHloc_x.flatten() / n_samples)[0]
    # sum because we already divided by n_samples
    F_grad, _ = mpi.mpi_sum_jax(F_grad)
    
    I_grad = jax.tree_util.tree_map(lambda x: -x, F_grad)
    # must return same parameter structure, but with gradients plugged in
    out_rest = (
        params_phi,
        x, y,
        model_state_psi, model_state_phi,
        log_O_kernel_args,
        cv_coeff,
        ncut,
        clip,
        sampler_vars,
        cache,
        w_x_blur,
    )
    out = (
        I_grad,
        *out_rest
    )
    # print("OUTPUT:", out[0])
        
    return out
    # return I_stats, I_grad

_infidelity.defvjp(_infidelity_fwd, _infidelity_bwd)
