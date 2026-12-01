import jax
import jax.flatten_util
import jax.numpy as jnp
import netket as nk
import numpy as np
import optax
import flax
from functools import partial
from src.utils import printr

class SlaterCondonDriver(nk.driver.AbstractVariationalDriver):
    preconditioner: object = nk.utils.struct.field(pytree_node=False, serialize=False)
    energy_fn: object = nk.utils.struct.field(pytree_node=False, serialize=False)
    _energy_grad_fn: object = nk.utils.struct.field(pytree_node=False, serialize=False)
    _loss_grads: object = nk.utils.struct.field(pytree_node=True, serialize=False)
    def __init__(
        self,
        variational_state,
        *,
        energy_fn, # can also be free energy
        optimizer,
        variable_transformation = None,
        use_hessian: bool = True,
    ):
        energy_transf_fn = energy_with_transformation(energy_fn, variable_transformation=variable_transformation)
        if optimizer is None:
            if use_hessian: # don't double count
                optimizer = nk.optimizer.Sgd(1e-1)
            else:
                optimizer = nk.optimizer.Adam(1e-1)
        if use_hessian:
            self.preconditioner = hessian_preconditioner(variational_state, energy_transf_fn)
        else:
            self.preconditioner = None
        self.energy_fn = energy_transf_fn
        self._energy_grad_fn = jax.jit(jax.value_and_grad(self.energy_fn))
        super().__init__(variational_state, optimizer, minimized_quantity_name="Energy")
        # self._key = jax.random.PRNGKey(0)
        
    def _forward_and_backward(self):
        # self._key, key = jax.random.split(self._key, 2)
        # self.state.parameters = randomly_rotate(key, self.state.parameters)
        self._loss_stats, self._loss_grads = self._energy_grad_fn(self.state.parameters)
        if self.preconditioner is None:
            dp = self._loss_grads
        else:
            dp = self.preconditioner(self._loss_grads, self.state.parameters)
        return dp
    
# def randomly_rotate(key, parameters):
#     def _rotate(key, p):
#         U = jax.random.normal(key, shape=(p.shape[0], p.shape[0]), dtype=jnp.float64)
#         U = U + U.conj().T # hermitian
#         U = jax.scipy.linalg.expm(1j*U)
#         p = p @ jnp.asarray([1, 1j])
#         p = U @ p
#         return jnp.stack([p.real, p.imag], axis=-1)
#     l, tree_def = jax.tree.flatten(parameters)
#     keys = jax.random.split(key, len(l))
#     keys = jax.tree.unflatten(tree_def, keys)
#     return jax.tree.map(_rotate, keys, parameters)
    
        
def energy_with_transformation(energy_fn, variable_transformation=None):
    def _energy_fn(params):
        if variable_transformation is None:
            # keys = list(params.keys())
            # keys = list(sorted(keys)) # just to be sure we don't have any issues
            # p = {}
            # for k, mat in params.items():
            #     if k.endswith("_reim"):
            #         mat = jax.lax.complex(mat[..., 0], mat[..., 1])
            #     p[k] = mat
            p = params
        else:
            p = variable_transformation(params)
        # printr("PARAMETER SHAPE", p)
        return energy_fn(p).real # it's an energy
    return jax.jit(_energy_fn)

@partial(jax.jit, static_argnames=("energy_fn",))
def compute_hessian(energy_fn, parameters, diag_shift=0):
    _, unravel_params_fn = jax.flatten_util.ravel_pytree(parameters)
    _flatten = lambda p: jax.flatten_util.ravel_pytree(p)[0]
    _unflatten = lambda p: unravel_params_fn(p)

    flat_p = _flatten(parameters)
    hessian_fn = jax.hessian(lambda p: energy_fn(_unflatten(p)).real)
    flat_hess = hessian_fn(flat_p)
    if not np.isclose(diag_shift, 0):
        flat_hess += jnp.eye(flat_hess.shape[0])*diag_shift
    return flat_hess


def hessian_preconditioner(vs, energy_fn, diag_shift=0):
    _, unravel_params_fn = jax.flatten_util.ravel_pytree(vs.parameters)
    _flatten = lambda p: jax.flatten_util.ravel_pytree(p)[0]
    _unflatten = lambda p: unravel_params_fn(p)
    def _preconditioner(grads, parameters):
        flat_p = _flatten(parameters)
        flat_g = _flatten(grads)
        hessian_fn = jax.hessian(lambda p: energy_fn(_unflatten(p)).real)
        flat_hess = hessian_fn(flat_p)
        if not np.isclose(diag_shift, 0):
            flat_hess += jnp.eye(flat_hess.shape[0])*diag_shift
        flat_dp = jnp.linalg.solve(flat_hess, flat_g)
        dp = _unflatten(flat_dp)
        return dp
    return jax.jit(_preconditioner)
        
        
# def newton_transform(loss_fn):
#     """
#     Returns an optax.GradientTransformation that implements a simple Newton method.
#     It computes the gradient and Hessian of `loss_fn` at the current parameters,
#     and then computes the update: delta = - (Hessian^{-1} * gradient).
#     """
#     grad_fn = jax.grad(loss_fn)
#     hessian_fn = jax.hessian(loss_fn)
    
#     def init_fn(params):
#         # This optimizer does not need to maintain additional state.
#         return None
    
#     def update_fn(grads, state, params):
#         # Compute the Hessian at the current parameters.
#         hess = hessian_fn(params)
#         # Solve for the Newton step: hess * delta = grads, hence delta = solve(hess, grads)
#         delta = jnp.linalg.solve(hess, grads)
#         # The update is the negative of the Newton step.
#         updates = -delta
#         return updates, state

#     return optax.GradientTransformation(init_fn, update_fn)