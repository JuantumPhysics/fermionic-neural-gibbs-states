"""Method-5 on-the-fly minSR and its explicit-Jacobian fallback.

Includes adapted NetKet code, distributed under the Apache License 2.0;
see licenses/Apache-2.0.txt in the release root.
"""
from collections.abc import Callable
from functools import partial

from einops import rearrange

import jax
import jax.numpy as jnp
from jax.tree_util import tree_map

from jax.sharding import NamedSharding, PartitionSpec as P

from netket import jax as nkjax
from netket import config
from netket.jax._jacobian.default_mode import JacobianMode
from netket.utils import timing
from netket.utils.types import Array

from netket.jax import _ntk as nt
# from .solve_stable import solve_until_not_nan



@timing.timed
@partial(
    jax.jit,
    static_argnames=(
        "log_psi",
        "solver_fn",
        "chunk_size",
        "mode",
        "store"
    ),
)
def srt_onthefly(
    log_psi,
    d_local_energies_uw,
    parameters,
    model_state,
    samples,
    *,
    diag_shift: float | Array,
    solver_fn: Callable[[Array, Array], Array],
    mode: JacobianMode,
    proj_reg: float | Array | None = None,
    momentum: float | Array | None = None,
    adaptive: float | Array | None = None,
    old_updates: Array | None = None,
    old_second_moment: Array | None = None,
    chunk_size: int | None = None,
    log_w: Array | None = None,
    store: bool = False,
):
    
    if store:
        raise NotImplementedError("Stored NTK is not part of the supported implementation")
    
    if proj_reg is not None:
        raise NotImplementedError("TODO")
    # if momentum is not None:

    # if old_updates is not None:

    
    N_mc = d_local_energies_uw.size

    # Split all parameters into real and imaginary parts separately
    parameters_real, rss = nkjax.tree_to_real(parameters)

    # complex: (Nmc) -> (Nmc,2) - splitting real and imaginary output like 2 classes
    # real:    (Nmc) -> (Nmc,)  - no splitting
    def _apply_fn(parameters_real, samples):
        variables = {"params": rss(parameters_real), **model_state}
        log_amp = log_psi(variables, samples)

        if mode == "complex":
            re, im = log_amp.real, log_amp.imag
            return jnp.concatenate(
                (re[:, None], im[:, None]), axis=-1
            )  # shape [N_mc,2]
        else:
            return log_amp.real  # shape [N_mc, ]

    def jvp_f_chunk(parameters, vector, samples):
        r"""
        Creates the jvp of the function `_apply_fn` with respect to the parameters.
        This jvp is then evaluated in chunks of `chunk_size` samples.
        """
        f = lambda params: _apply_fn(params, samples)
        _, acc = jax.jvp(f, (parameters,), (vector,))
        return acc

    # compute rhs of the linear system
    d_local_energies_uw = d_local_energies_uw.flatten()
    if config.netket_experimental_sharding:
        # make sure we have the correct sharding
        d_local_energies_uw = jax.lax.with_sharding_constraint(
            d_local_energies_uw, NamedSharding(jax.sharding.get_abstract_mesh(), P("S"))
        )
    
    # compute extra quantities
    # convention: sum pdf to 1
    if log_w is None:
        pdf = jnp.full(d_local_energies_uw.shape, 1/N_mc)
    else:
        pdf = jnp.exp(log_w.flatten()) # already sharded
    if config.netket_experimental_sharding:
        # same sharding as de
        pdf = jax.lax.with_sharding_constraint(
            pdf, NamedSharding(jax.sharding.get_abstract_mesh(), P("S"))
        )
    # de = d_local_energies_uw - jnp.mean(d_local_energies_uw)
    # e_mean = jnp.sum(pdf * d_local_energies_uw)
    # de = d_local_energies_uw - e_mean
    de = d_local_energies_uw # since we already centered it
    sqrt_pdf = jnp.sqrt(pdf)        

    # At the moment the final vjp is centered by centering the auxiliary vector a.
    # This is the same as centering the jacobian but may have larger variance.
    # dv = 2.0 * de / jnp.sqrt(N_mc)    # shape [N_mc,]
    dv = 2.0 * de * sqrt_pdf            # shape [N_mc,]
    if mode == "complex":
        dv = jnp.stack([jnp.real(dv), jnp.imag(dv)], axis=-1)  # shape [N_mc,2]
    else:
        dv = jnp.real(dv)  # shape [N_mc,]


    if momentum is not None:
        if old_updates is None:
            old_updates = tree_map(jnp.zeros_like, parameters_real)
        else:
            # this sum runs over the parameters
            # computes sum_k O_k(x) phi_k for all x
            acc = nkjax.apply_chunked(
                jvp_f_chunk, in_axes=(None, None, 0), chunk_size=chunk_size
            )(parameters_real, old_updates, samples)
            assert acc.shape == dv.shape, f"shape = {acc.shape}" # [N_mc, 2]
            
            # let's make our life a bit easier
            if dv.ndim == 1:
                acc = acc[:,None]
            
            # this takes <O> over the samples
            # avg = jnp.mean(acc, axis=0)
            # acc = (acc - avg) / jnp.sqrt(N_mc)
            avg = jnp.sum(pdf[:,None] * acc, axis=0) # not over cmplx
            acc = (acc - avg) * sqrt_pdf[:,None]
            
            if dv.ndim == 1:
                acc = acc.squeeze(-1)

            dv -= momentum * acc

    if mode == "complex":
        dv = jax.lax.collapse(dv, 0, 2)  # shape [2*N_mc,] or [N_mc, ] if not complex

    # Collect all samples on all MPI ranks, those label the columns of the T matrix
    all_samples = samples
    if config.netket_experimental_sharding:
        samples = jax.lax.with_sharding_constraint(
            samples, NamedSharding(jax.sharding.get_abstract_mesh(), P("S", None))
        )
        all_samples = jax.lax.with_sharding_constraint(
            samples, NamedSharding(jax.sharding.get_abstract_mesh(), P())
        )
        
    # print("de")
    # jax.debug.visualize_array_sharding(de)
    # print("log_w")
    # jax.debug.visualize_array_sharding(log_w)
    # print("pdf")
    # jax.debug.visualize_array_sharding(pdf)
    # print("SAMPLES")
    # jax.debug.visualize_array_sharding(samples)
    # print("all_samples")
    # jax.debug.visualize_array_sharding(all_samples)
    
    # print("de")
    # jax.debug.inspect_array_sharding(de, callback=print)
    # print("samples")
    # jax.debug.inspect_array_sharding(samples, callback=print)
    # print("all_samples")
    # jax.debug.inspect_array_sharding(all_samples, callback=print)

    if adaptive is not None:
        if old_second_moment is None:
            factor = None
        else:        
            # let's just wrap it to rescale the Ok's
            factor = jax.tree.map(lambda p: 1/(jnp.power(p, 1/4) + 1e-8), old_second_moment)
            _apply_fn = with_grad_multipliers(_apply_fn, argnums=0, grad_mul=factor)

    _jacobian_contraction = nt.empirical_ntk_by_jacobian(
        f=_apply_fn,
        trace_axes=(),
        vmap_axes=0,
    )

    def jacobian_contraction(samples, all_samples, parameters_real):
        if config.netket_experimental_sharding:
            parameters_real = jax.lax.pcast(parameters_real, "S", to="varying")
        if chunk_size is None:
            # STRUCTURED_DERIVATIVES returns a complex array, but the imaginary part is zero
            # shape [N_mc/p.size, N_mc, 2, 2]
            return _jacobian_contraction(samples, all_samples, parameters_real).real
        else:
            _all_samples, _ = nkjax.chunk(all_samples, chunk_size=chunk_size)
            ntk_local = jax.lax.map(
                lambda batch_lattice: _jacobian_contraction(
                    samples, batch_lattice, parameters_real
                ).real,
                _all_samples,
            )
            if mode == "complex":
                return rearrange(ntk_local, "nbatches i j z w -> i (nbatches j) z w")
            else:
                return rearrange(ntk_local, "nbatches i j -> i (nbatches j)")

    # If we are sharding, use shard_map manually
    if config.netket_experimental_sharding:
        mesh = jax.sharding.get_abstract_mesh()
        # SAMPLES, ALL_SAMPLES, PARAMETERS_REAL
        in_specs = (P("S", None), P(), P())
        out_specs = P("S", None)

        # By default, I'm not sure whether the jacobian_contraction of NeuralTangents
        # Is correctly automatically sharded across devices. So we force it to be
        # sharded with shard map to be sure

        jacobian_contraction = jax.shard_map(
            jacobian_contraction,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
        )

    # This disables the nkjax.sharding_decorator in here, which might appear
    # in the apply function inside.
    with nkjax.sharding._increase_SHARD_MAP_STACK_LEVEL():
        ntk_local = jacobian_contraction(samples, all_samples, parameters_real).real

    # shape [N_mc, N_mc, 2, 2] or [N_mc, N_mc]
    if config.netket_experimental_sharding:
        # make sure every device has the ntk copy (gather the rows)
        ntk = jax.lax.with_sharding_constraint(
            ntk_local, NamedSharding(jax.sharding.get_abstract_mesh(), P())
        )
        pdf = jax.lax.with_sharding_constraint(
            pdf, NamedSharding(jax.sharding.get_abstract_mesh(), P())
        )
        sqrt_pdf = jax.lax.with_sharding_constraint(
            sqrt_pdf, NamedSharding(jax.sharding.get_abstract_mesh(), P())
        )
    else:
        ntk = ntk_local
        
    # print("ntk_local")
    # jax.debug.inspect_array_sharding(ntk_local, callback=print)
    # print("ntk")
    # jax.debug.inspect_array_sharding(ntk, callback=print)
        
    # Center the NTK by efficiently evaluating delta.T @ ntk @ delta
    # without constructing the dense matrix, where delta = I - pdf * 1^T
    # this form averages over the rows when used as delta^T v on a vector (!!!)
    pt_ntk = jnp.tensordot(pdf, ntk, axes=(0, 0)) # (N,) or (N, 2, 2)
    ntk_p = jnp.tensordot(ntk, pdf, axes=(1, 0))  # (N,) or (N, 2, 2)
    pt_ntk_p = jnp.tensordot(pdf, ntk_p, axes=(0, 0)) # () or (2, 2)

    if mode == "complex":
        ntk = ntk - pt_ntk[None, ...] - ntk_p[:, None, ...] + pt_ntk_p[None, None, ...]
        # shape [2*N_mc, 2*N_mc] checked with direct calculation of J^T J
        ntk = rearrange(ntk, "i j z w -> (i z) (j w)")
    else:
        ntk = ntk - pt_ntk[None, :] - ntk_p[:, None] + pt_ntk_p
    
    # assert ntk.shape[0] == 2 * sqrt_pdf.size
    # sqrt_pdf_double = jnp.stack([sqrt_pdf]*2, axis=-1) # (N_mc, 2)
    # sqrt_pdf_double = rearrange(sqrt_pdf_double, "i z -> (i z)") # use same ordering as the NTK!    
    
    if mode == "complex":
        assert ntk.shape[0] == 2 * sqrt_pdf.size
        sqrt_pdf_vec = jnp.repeat(sqrt_pdf, 2)  # (2N,) use same ordering as the NTK!    
    else:
        assert ntk.shape[0] == sqrt_pdf.size
        sqrt_pdf_vec = sqrt_pdf  # (N,)
    
    ntk = ntk * sqrt_pdf_vec[:,None] * sqrt_pdf_vec[None,:]
    # print("sqrt_pdf_double")
    # jax.debug.inspect_array_sharding(sqrt_pdf_double, callback=print)
    # print("ntk")
    # jax.debug.inspect_array_sharding(ntk, callback=print)
    
    # add diag shift
    ntk_shifted = ntk + diag_shift * jnp.eye(ntk.shape[0])

    # add projection regularization
    if proj_reg is not None:
        raise NotImplementedError("TODO")
        ntk_shifted = ntk_shifted + proj_reg / N_mc

    # print("ntk_shifted")
    # jax.debug.inspect_array_sharding(ntk_shifted, callback=print)
        
    # print("dv")
    # jax.debug.inspect_array_sharding(dv, callback=print)
    
    # below, dv will automatically be moved locally to every rank

    # after you set ntk, pdf, sqrt_pdf to P()
    if config.netket_experimental_sharding:
        mesh = jax.sharding.get_abstract_mesh()
        dv = jax.lax.with_sharding_constraint(dv, NamedSharding(mesh, P()))  # <— replicate RHS
    # some solvers return a tuple, some others do not.
    
    aus_vector = solver_fn(ntk_shifted, dv)
    if isinstance(aus_vector, tuple):
        aus_vector, info = aus_vector
    else:
        info = {}
    # aus_vector is available on every rank

    # print("aus_vector")
    # jax.debug.inspect_array_sharding(aus_vector, callback=print)

    if info is None:
        info = {}

    # # Center the vector, equivalent to centering
    # # The Jacobian
    # # aus_vector = aus_vector / jnp.sqrt(N_mc)
    # aus_vector = aus_vector * sqrt_pdf_double

    # # print("aus_vector")
    # # jax.debug.inspect_array_sharding(aus_vector, callback=print)

    # aus_vector = delta_conc @ aus_vector
    
    # print("aus_vector")
    # jax.debug.inspect_array_sharding(aus_vector, callback=print)
    
    # Center the vector, equivalent to centering
    # The Jacobian

    # aus_vector = aus_vector / jnp.sqrt(N_mc)
    # aus_vector = delta_conc @ aus_vector
    # apply first to aus_vector what needs to be applied to O last (!!!)
    # the following factor is to include the one from the vjp already here
    # since we can't really do it inside the vjp below...

    
    # summary:
    # 1/sqrt(N_mc) * dO
    # = sqrt_pdf * (Delta^T O)
    # we need (sqrt_pdf * (Delta^T O))^\dagger dv
    # which we rewrite as
    # O^\dagger (Delta @ (dv * sqrt_df))
    # where the first is given by the vjp    
    # so, we first want to apply the centering to O,
    # which means it needs to go last on dv
    aus_vector = aus_vector * sqrt_pdf_vec
    # aus_vector = delta_conc @ aus_vector # note: no .T (!!!)
    # Apply delta to the aus_vector efficiently
    if mode == "complex":
        # shape [N_mc, 2]
        aus_vector = aus_vector.reshape(-1, 2)
        aus_vector_sum = jnp.sum(aus_vector, axis=0) # (2,)
        aus_vector = aus_vector - pdf[:, None] * aus_vector_sum[None, :]
    else:
        aus_vector_sum = jnp.sum(aus_vector)
        aus_vector = aus_vector - pdf * aus_vector_sum
    # shape [N_mc // p.size,2]
    if config.netket_experimental_sharding:
        aus_vector = jax.lax.with_sharding_constraint(
            aus_vector,
            NamedSharding(
                jax.sharding.get_abstract_mesh(),
                P("S", *(None,) * (aus_vector.ndim - 1)),
            ),
        )
        
    # print("aus_vector", aus_vector.shape)
    # jax.debug.inspect_array_sharding(aus_vector, callback=print)
    # assert False
    
    # part below will automatically shard the aus_vector again


    # _, vjp_fun = jax.vjp(f, parameters_real)
    vjp_fun = nkjax.vjp_chunked(
        _apply_fn,
        parameters_real,
        samples,
        chunk_size=chunk_size,
        chunk_argnums=1,
        nondiff_argnums=1,
    )

    (updates,) = vjp_fun(aus_vector)  # pytree [N_params,]

    if adaptive is not None:
        if old_updates is None:
            # we don't have any information yet, so just skip for now
            pass
        elif factor is not None: 
            # we are still missing a factor vk^-1/4
            updates = tree_map(lambda v, g: g*v, factor, updates)
                       
    if momentum is not None:
        updates = tree_map(lambda x, y: x + momentum * y, updates, old_updates)
    
    # FINISHED.
        
    # STORE THINGS FOR THE NEXT ROUND
    if adaptive is not None:
        if old_second_moment is None:
            # this multiplies, so ones to have no effect initially
            old_second_moment = tree_map(jnp.ones_like, parameters_real)
        else:
            # now also store the information for the next round
            old_second_moment = tree_map(
                lambda vprev, theta, thetaprev: adaptive*vprev + (theta - thetaprev)**2, 
                old_second_moment, updates, old_updates,
            )

        
    if momentum is not None or adaptive is not None:
        # store for next round (!)
        old_updates = updates
        
        

    return rss(updates), old_updates, old_second_moment, info

import jax
import jax.numpy as jnp
from jax import tree_util as jtu
from typing import Callable, Iterable, Tuple, Union, Any

# ---------- 1) Primitive: pass-through value, scaled gradient ----------
@jax.custom_vjp
def scale_grad(x, scale):
    """Forward: returns x unchanged.
       Backward: multiplies dL/dx by `scale`. No grads w.r.t. `scale` (returns zeros)."""
    return x

def _scale_grad_fwd(x, scale):
    return x, (scale,)

def _scale_grad_bwd(res, g):
    (scale,) = res
    # cast/broadcast scale to g's dtype so it multiplies cleanly
    scale = jnp.asarray(scale, dtype=g.dtype)
    dx = g * scale
    dscale = jnp.zeros_like(scale)  # no gradient w.r.t. the multiplier
    return dx, dscale

scale_grad.defvjp(_scale_grad_fwd, _scale_grad_bwd)


def _broadcast_like(mul, tree):
    """If `mul` is a scalar/array, broadcast it to the structure of `tree`."""
    if isinstance(mul, (int, float, jnp.ndarray)):
        return jtu.tree_map(lambda _: mul, tree)
    return mul

def _apply_scaled(tree, mul_tree):
    """Apply scale_grad leafwise (mul can be scalar or a pytree matching `tree`)."""
    mul_tree = _broadcast_like(mul_tree, tree)
    return jtu.tree_map(lambda x, m: scale_grad(x, m), tree, mul_tree)

# ---------- 2) Wrapper: apply scaling to chosen positional args ----------

def with_grad_multipliers(f: Callable, grad_mul, argnums=(0,)):
    if isinstance(argnums, int):
        argnums = (argnums,)
    gm = (grad_mul,) if len(argnums) == 1 else tuple(grad_mul)
    def wrapped(*args, **kwargs):
        if gm is None:
            return f(*args, **kwargs)
        a = list(args)
        for idx, mul in zip(argnums, gm):
            a[idx] = _apply_scaled(a[idx], mul)
        return f(*a, **kwargs)
    return wrapped






from netket.utils import mpi

@timing.timed
@partial(jax.jit, static_argnames=("mode", "solver_fn"))
def SRt(
    O_L, d_local_energies_uw, diag_shift, *, mode, solver_fn, params_structure, pdf=None
):
    """
    For more details, see `https://arxiv.org/abs/2310.05715'. In particular,
    the following parallel implementation is described in Appendix "Distributed SR computation".
    
    We do:
    O^T (O O^T)^{-1} dE
    = (wO)^T (O O^T)^{-1} (wdE)
    
    THIS MIGHT NOT BE A GOOD IDEA TO NOT HAVE THE WEIGHTS INSIDE THE INVERSION!
    """
    N_params = O_L.shape[-1]
    N_mc = O_L.shape[0] * mpi.n_nodes
    
    d_local_energies_uw = d_local_energies_uw.flatten()
    de = jnp.conj(d_local_energies_uw).squeeze()

    # * in this case O_L should be padded with zeros
    assert (N_params % mpi.n_nodes) == 0

    # corrections
    # we will apply these to F and O to avoid double counting
    # convention: pdf sums to 1
    # note: to work with MPI, we need to use the same, pdf, but with just shape of local part
    pdf = jnp.full((O_L.shape[0],), 1/N_mc) if pdf is None else pdf
    sqrt_pdf = jnp.sqrt(pdf)

    # we will correct for this in certain places
    O_L = O_L * sqrt_pdf[:,None,None]
    dv = -2.0 * de * sqrt_pdf
    
    if mode == "complex":
        # O_L =  (N_samples, 2 (reim), n_parameters)
        pdf = jnp.broadcast_to(pdf, (O_L.shape[0],))
        # Concatenate the real and imaginary derivatives of the ansatz
        # O_L = jnp.concatenate((O_L[:, 0], O_L[:, 1]), axis=0)
        O_L = jnp.transpose(O_L, (1, 0, 2)).reshape(-1, O_L.shape[-1])
        dv = jnp.concatenate((jnp.real(dv), -jnp.imag(dv)), axis=-1)
        pdf = jnp.concatenate((pdf, pdf), axis=-1)
    elif mode == "real":
        dv = dv.real
    else:
        raise NotImplementedError()

    # twons, (np, n_nodes) -> twons, np, n_nodes
    O_LT = O_L.reshape(O_L.shape[0], -1, mpi.n_nodes)
    # twons, np, n_nodes -> n_nodes, twons, np
    O_LT = jnp.moveaxis(O_LT, -1, 0)

    dv, token = mpi.mpi_gather_jax(dv)
    dv = dv.reshape(-1, *dv.shape[2:])
    O_LT, token = mpi.mpi_alltoall_jax(O_LT, token=token)

    # proc, twons, np -> (proc, twons) np
    O_LT = O_LT.reshape(-1, O_LT.shape[-1])

    matrix, token = mpi.mpi_reduce_sum_jax(O_LT @ O_LT.T, token=token)
    matrix_side = matrix.shape[-1]  # * it can be Ns or 2*Ns, depending on mode

    if mpi.rank == 0:
        matrix = matrix + diag_shift * jnp.eye(
            matrix_side
        )  # * shift diagonal regularization
        aus_vector = solver_fn(matrix, dv)
        # some solvers return a tuple, some others do not.
        # We check and try to support both
        if isinstance(aus_vector, tuple):
            aus_vector, _ = aus_vector

        aus_vector = aus_vector.reshape(mpi.n_nodes, -1)
        aus_vector, token = mpi.mpi_scatter_jax(aus_vector, token=token)
    else:
        shape = jnp.zeros((int(matrix_side / mpi.n_nodes),), dtype=jnp.float64)
        aus_vector, token = mpi.mpi_scatter_jax(shape, token=token)

    updates = O_L.T @ aus_vector
    updates, token = mpi.mpi_allreduce_sum_jax(updates, token=token)
    
    # If complex mode and we have complex parameters, we need
    # To repack the real coefficients in order to get complex updates
    if mode == "complex" and nkjax.tree_leaf_iscomplex(params_structure):
        np = updates.shape[-1] // 2
        updates = updates[:np] + 1j * updates[np:]

    return -updates


from collections.abc import Callable

from textwrap import dedent
import warnings
from jax.flatten_util import ravel_pytree
import jax
import jax.numpy as jnp

from netket import jax as nkjax
from netket import stats as nkstats
from netket.driver import AbstractVariationalDriver
from netket.errors import UnoptimalSRtWarning
from netket.jax import sharding
from netket.operator import AbstractOperator
from netket.utils import timing
from netket.utils.types import ScalarOrSchedule, Optimizer, PyTree
from netket.vqs import MCState


from netket.optimizer.solver import cholesky, svd




import jax


class minSR:
    def __init__(
            self, 
            vstate, 
            solver=None, 
            diag_shift=0, 
            jacobian_mode: str | None = None, 
            use_ntk: bool = True,
            chunk_size=None, # we should allow you to overwrite it, but for now we take it from the state if none
            method='5', 
            my_contraction: bool = False,
            proj_reg = None,
            momentum = None,
            adaptive = None,
        ):
        if method != '5':
            raise Exception("We will only do 5 from now on.")
        if not use_ntk and (momentum is not None or adaptive is not None or proj_reg is not None):
            raise NotImplementedError(
                "The non-NTK minSR path does not implement momentum, adaptive "
                "updates, or proj_reg; select use_ntk=True or disable these options."
            )
        self.state = vstate
        if solver is None:
            # solver = lambda A, b: jsp.linalg.solve(A, b, assume_a="pos")
            # print("Take cholesky")
            # solver = lambda A, b: cholesky(A, b)
            solver = lambda A, b: svd(A, b)
        # print("Take svd")
        # solver = lambda A, b: svd(A, b)
        self._linear_solver_fn = solver
        
        self.diag_shift = diag_shift
        self.momentum = momentum
        self.adaptive = adaptive
        self.proj_reg = proj_reg
        
        self.mode = jacobian_mode
        self._params_structure = jax.tree_util.tree_map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), self.state.parameters
        )
        if not nkjax.tree_ishomogeneous(self._params_structure):
            raise ValueError(
                "SRt only supports neural networks with all real or all complex "
                "parameters. Hybrid structures are not yet supported (but we would welcome "
                "contributions. Get in touch with us!)"
            )
        self.use_ntk = use_ntk
        self.method = str(method)
        _, unravel_params_fn = ravel_pytree(self.state.parameters)
        self._unravel_params_fn = jax.jit(unravel_params_fn)
        self.reset()
        
        n_devices = jax.device_count()
        if self.state.n_parameters % jax.device_count() != 0:
            if not use_ntk:
                raise NotImplementedError(f"todo in netket, got {self.state.n_parameters} parameters and {n_devices} devices")
            # else:

        if not nkjax.tree_ishomogeneous(self._params_structure):
            raise ValueError(
                "SRt only supports neural networks with all real or all complex "
                "parameters. Hybrid structures are not yet supported (but we would welcome "
                "contributions. Get in touch with us!)"
            )
        
        if chunk_size is None:
            self.nbatches = 1
        elif self.state.n_samples % chunk_size != 0:
            raise ValueError("Chunk size must divide number of samples!")
        elif chunk_size > self.state.n_samples:
            self.nbatches = 1
        else:
            self.nbatches = self.state.n_samples // chunk_size
            
        self._my_contraction = my_contraction
        
        self._old_updates = None
        self._old_second_moment = None
        
        self._info = None

    def __repr__(self):
        use_momentum = self.momentum is not None
        use_adaptive = self.adaptive is not None
        return f"minSR(diag_shift={self.diag_shift}, ntk={self.use_ntk}, method={self.method}, nbatches={self.nbatches}, use_momentum={use_momentum}, use_adaptive={use_adaptive})"
        
    def reset(self):
        self.step_count = 0
        self._old_updates = None
        self._old_second_moment = None
        
    @timing.timed
    def __call__(self, d_local_estimators_uw, log_w=None, samples=None):

        # self._loss_stats = ...
        self._info = None

        if log_w is not None and samples is None:
            raise Exception("when weights are provided, provide the importance samples as well")
        if samples is None:
            samples = self.state.samples
        samples = _flatten_samples(samples)        
        
        # Extract the hyperparameters which might be iteration dependent
        diag_shift = self.diag_shift
        proj_reg = self.proj_reg
        momentum = self.momentum
        adaptive = self.adaptive
        if callable(diag_shift):
            diag_shift = diag_shift(self.step_count)
        if callable(proj_reg):
            proj_reg = proj_reg(self.step_count)
        if callable(momentum):
            momentum = momentum(self.step_count)
        if callable(adaptive):
            adaptive = adaptive(self.step_count)

        # These fields can also be assigned after construction. Do not accept
        # them here and then silently skip them in the explicit-Jacobian path.
        if not self.use_ntk and (momentum is not None or adaptive is not None or proj_reg is not None):
            raise NotImplementedError(
                "The non-NTK minSR path does not implement momentum, adaptive "
                "updates, or proj_reg; select use_ntk=True or disable these options."
            )

        if self.mode != 'complex':
            raise NotImplementedError("Only works for complex outputs for now.")

        if self.use_ntk:
            chunk_size = self.state.n_samples // self.nbatches
            updates, self._old_updates, self._old_second_moment, self._info = srt_onthefly(
                self.state._apply_fun,
                d_local_estimators_uw,
                self.state.parameters,
                self.state.model_state,
                samples,
                diag_shift=diag_shift,
                chunk_size=chunk_size,
                log_w=log_w,
                mode=self.mode,
                solver_fn=self._linear_solver_fn,
                momentum=momentum,
                proj_reg=proj_reg,
                old_updates=self._old_updates,
                adaptive=adaptive,
                old_second_moment=self._old_second_moment,
                store=False,
            )
            self._dp = updates
        else:
            
            # The fidelity estimator supplies log weights normalized to sum
            # to one, as required by NetKet's weighted Jacobian and SRt.
            # Dividing by the sample count a second time changes both the
            # centering and the effective regularization.
            pdf = None if log_w is None else jnp.exp(log_w.reshape(-1))
            jacobians = nkjax.jacobian(
                self.state._apply_fun,
                self.state.parameters,
                samples,
                self.state.model_state,
                mode=self.mode,
                dense=True,
                center=True,
                pdf=pdf, # for centering, we still need to also weight correctly
                chunk_size=self.state.chunk_size,
                _sqrt_rescale=False,
            )  # jacobians is centered


            # Apply the weighted Jacobian and local-estimator conventions:
            # convention: we will rescale everything with sqrt(pdf), as in notes
            # this is consistent with _sqrt_rescale below
            # N_mc = jacobians.shape[0] * mpi.n_nodes
            # d_local_estimators_uw *= 1/N_mc**0.5 if pdf is None else jnp.sqrt(pdf)
            # undo netket stuff, since we already sqrt_rescaled instead above (!!!)
            # we have sqrt(pdf) inside instead
            # (unrelated to the things above)
            # jacobians *= N_mc**0.5
            # d_local_estimators_uw *= N_mc**0.5
            # e_mean = 0.0 # we already centered local_estimators it with correct weights (!!!)

            updates = SRt(
                jacobians, # not scaled with pdf
                d_local_estimators_uw,
                diag_shift,
                mode=self.mode,
                solver_fn=self._linear_solver_fn,
                # e_mean=e_mean, 
                params_structure=self._params_structure,
                pdf=pdf, # NEW
            )
                
            self._dp = self._unravel_params_fn(updates)
            
        if self._info is None:
            self._info = {}
        elif not isinstance(self._info, dict):
            self._info = {}
        
        if log_w is not None:
            self._info["n_clipped"] = jnp.sum(jnp.isinf(log_w))
            self._info["w_avg"] = jnp.mean(jnp.exp(log_w))
        
        self.step_count += 1

        return self._dp
        
    
    @property
    def mode(self) -> str:
        """
        The mode used to compute the jacobian of the variational state. Can be `'real'`
        or `'complex'`.

        Real mode truncates imaginary part of the wavefunction, while `complex` does not.
        This internally uses :func:`netket.jax.jacobian`. See that function for a more
        complete documentation.
        """
        return self._mode

    @mode.setter
    def mode(self, mode: str | None):
        if mode is None:
            mode = nkjax.jacobian_default_mode(
                self.state._apply_fun,
                self.state.parameters,
                self.state.model_state,
                self.state.samples,
                warn=False,
            )

        if mode not in ["complex", "real"]:
            raise ValueError(
                "`mode` only supports 'real' for real-valued wavefunctions and"
                "'complex'.\n\n"
                "`holomorphic` is not yet supported, but could be contributed in the future."
            )
        self._mode = mode

@jax.jit
def _flatten_samples(x):
    return x.reshape(-1, x.shape[-1])
