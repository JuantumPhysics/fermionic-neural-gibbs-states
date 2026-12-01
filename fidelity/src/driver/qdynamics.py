import netket as _compat_nk
from typing import Callable, Optional, Union
from collections.abc import Sequence

import jax.numpy as jnp
import jax
import glob
import numpy as np
from tqdm import tqdm
import os
import flax
import warnings
import netket as nk
from netket.driver import AbstractVariationalDriver
from collections.abc import Iterable
def _to_iterable(value):
    return tuple(value) if isinstance(value, Iterable) else (value,)
from netket.logging import JsonLog
from netket.operator import AbstractOperator
from netket.utils import mpi
from netket.vqs import VariationalState
from netket.optimizer import (
    identity_preconditioner,
    PreconditionerT,
)
from netket.utils import timing
import h5py
from netket.jax.sharding import shard_along_axis
import re


from .fidelity import InfidelityOptimizer
from ..seed import derive_seed
from ..propagator.tre import TREGenerator
from ..utils import (
    TrackBestModel, 
    add_noise_to_param_dict,
    copy_variational_state,
    to_list,
    default_inner_callback,
    printr,
    is_root_node,
)
from ..logging import load_and_update_dynamics_json_logger, get_iters_and_data_from_filename
from .helpers import DynamicsCheckpointer, DynamicsCheckpoint, DtThetaGuess


def _fresh_projection_callbacks(callback):
    """Reset loss history for each independent projection target.

    NetKet's convergence callback carries its smoothing window and patience
    counter between calls. Sharing that state between different operators or
    timesteps can prematurely stop the next optimization. Other callbacks
    retain their original identity and behavior.
    """
    callbacks = to_list(callback)
    return [nk.callbacks.ConvergenceStopping(
        target=cb.target, monitor=cb.monitor,
        smoothing_window=cb.smoothing_window, patience=cb.patience)
        if type(cb) is nk.callbacks.ConvergenceStopping else cb
        for cb in callbacks]


def _ceil_to_digit(x, digit=0):
    factor = 10 ** digit
    return jnp.ceil(x * factor) / factor

@jax.jit
def _max_value(a, b):
    a = jnp.array([a, b])
    return jnp.max(a)

@jax.jit
def _min_value(a, b):
    a = jnp.array([a, b])
    return jnp.min(a)

class VarianceAdaptiveDt:
    """ Only use jax numpy inside this when using distributed sharding. """
    def __init__(self, dt0=None, Ic=None, dtmin=None, dtmax=None, ceil_digit=None, var_cutoff=1e-8):
        self.Ic = Ic
        self.dt0 = dt0
        self.dtmin = dtmin
        self.dtmax = dtmax
        self.ceil_digit = ceil_digit
        self.var_cutoff = jnp.asarray(var_cutoff)

    def __call__(self, state, generator, t=0, dt=None):
        # print("PROCESS GET GENERATOR:", mpi.node_number, jax.process_index(), flush=True)
        op_t = generator(t)
        # print("PROCESS EXPECT:", mpi.node_number, jax.process_index(), flush=True)
        Estats = state.expect(op_t)
        # print("PROCESS VARIANCE:", mpi.node_number, jax.process_index(), flush=True)
        # print("PROCESS ENERGY:", mpi.node_number, jax.process_index(), Estats, flush=True)
        VarH = Estats.variance
        # print("PROCESS VarH:", mpi.node_number, jax.process_index(), VarH, flush=True)
        # print("PROCESS MAX VALUE:", mpi.node_number, jax.process_index(), flush=True)
        VarH = _max_value(VarH, self.var_cutoff)
        # print("PROCESS IC IF:", mpi.node_number, jax.process_index(), flush=True)
        if self.Ic is None:
            if self.dt0 is None:
                raise ValueError("Either Ic or dt0 must be provided")
            # print("PROCESS IC RES:", mpi.node_number, jax.process_index(), flush=True)
            self.Ic = self.dt0**2 * VarH # just get it from the first run in this case...
            # print("PROCESS IC DONE:", mpi.node_number, jax.process_index(), flush=True)
            printr("Estimate Ic from dt:", self.Ic, flush=True)
        # print("PROCESS POSTPROCESS DT ADAPTIVE:", mpi.node_number, jax.process_index(), flush=True)
        dt_adapt = jnp.sqrt(jnp.real(self.Ic / VarH))
        if self.ceil_digit is not None:
            dt_adapt = _ceil_to_digit(dt_adapt, digit=self.ceil_digit)
        if self.dtmin is not None:
            dt_adapt = _max_value(dt_adapt, self.dtmin)
        if self.dtmax is not None:
            dt_adapt = _min_value(dt_adapt, self.dtmax)
        Iest = jnp.real(dt_adapt**2 * VarH)
        printr("Adaptive dt estimate = ", dt_adapt, "with Iest = ", Iest, flush=True)
        return dt_adapt
    

class QDynamics(AbstractVariationalDriver):
    _seed: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _Iinits: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _adaptive_dt_fn: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _checkpointer: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _current_dt: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _dt: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _dthetadt_est: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _dynamics_factor: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _generator_repr: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _initial_state: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _log_generator: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _loss_name: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _loss_store: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _n_burn_in: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _burn_state_as_target: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _n_samples_obs: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _op_nr: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _optimizer_fn: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _postfix: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _proj_counter: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _proj_opt: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _projection_convergence_reset: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _propagator_t: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _reuse_dthetadt: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _save_uchpt_every: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _stop_count: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    keep_best: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    method: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    method_kwargs: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    min_sr_conditioner: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    operator: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    preconditioner: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    propagation_type: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    random_noise: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    t: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    t0: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    target_state: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    tevo_generator: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    def __init__(
        self,
        operator: Union[Callable, AbstractOperator],
        variational_state: VariationalState,
        dt: float,
        *,
        t0: float = 0.0,
        initial_state: VariationalState = None,
        optimizer: Callable = None,
        optimizer_fn: Callable = None,
        tevo_generator: TREGenerator = None,
        preconditioner: PreconditionerT = None,
        min_sr_conditioner: Callable = None,
        propagation_type: str = 'real',
        method: str = "fidelity",
        method_kwargs: dict = None,
        n_samples_obs: int = None,  # number of samples to use for evaluation of the observables, None means same as standard
        n_samples_target: int = None,
        keep_best: bool = True,
        random_noise: float = None,
        reuse_dthetadt: bool = False,
        log_generator: bool = True,
        n_burn_in: int = 10,
        burn_state_as_target: bool = False,
        save_uchpt_every: int | None = 10,
        adaptive_dt_fn: Optional[Callable] = None,
        seed: int | None = None,
        projection_convergence_reset: bool = False,
    ):
        self._seed = seed
        self._projection_convergence_reset = projection_convergence_reset
        self.t0 = float(t0)
        self.t = float(t0)
        self.keep_best = keep_best
        self.random_noise = random_noise
        self._reuse_dthetadt = reuse_dthetadt
        self._n_burn_in = n_burn_in
        self._burn_state_as_target = burn_state_as_target
        self._adaptive_dt_fn = adaptive_dt_fn
        self._checkpointer = None
        self._save_uchpt_every = save_uchpt_every

        super().__init__(
            variational_state, optimizer=optimizer, minimized_quantity_name=""
        )
        self._generator_repr = repr(operator)
        if isinstance(operator, AbstractOperator):
            op = operator.collect()
            self.operator = lambda _: op
        else:
            self.operator = operator

        self.propagation_type = propagation_type
        if propagation_type == "real":
            self._dynamics_factor = 1
        elif propagation_type == "imag":
            self._dynamics_factor = -1j
        else:
            raise ValueError("propagation_type must be one of 'real', 'imag'")

        if tevo_generator is None:
            tevo_generator = TREGenerator(self.state.hilbert, operator, order=2)
        self.tevo_generator = tevo_generator

        self.method = method.lower()
        if method_kwargs is None:
            method_kwargs = {}
        self.method_kwargs = method_kwargs
        if preconditioner is None:
            preconditioner = identity_preconditioner
        self.preconditioner = preconditioner
        self.min_sr_conditioner = min_sr_conditioner

        self.target_state = copy_variational_state(
            variational_state,
            n_hot=5,
            copy_samples=True,
            copy_variables=True,
            sampler_seed=derive_seed(seed, "target-sampler"),
            # variables=flax.core.copy(variational_state.variables),
        )
        if initial_state is None:
            # make sure we remove it if loaded
            self._initial_state = None
        else:
            printr("Detected initial state!...", flush=True)
            self._initial_state = initial_state
        
        if n_samples_target is not None:
            self.target_state.n_samples = n_samples_target
        
        self._n_samples_obs = n_samples_obs

        self._dt = dt
        self._current_dt = dt
        self._proj_counter = 0
        self._proj_opt = None
        self._optimizer_fn = optimizer_fn

        self._loss_store = None
        self._propagator_t = (
            None  # will store the actual propagator for each projection
        )
        self._Iinits = []
        
        self._dthetadt_est = {}
        self._log_generator=log_generator

        self._stop_count = 0
        self._postfix = {}
        
    def reset(self):
        raise Exception("Should never be called. E.g. what to do with initial_state etc.")
        super().reset()
        self._proj_counter = 0
        self._dthetadt_est = {}

    def _estimate_stats(self, observable):
        """
        We use a separate model for this part which might have more samples.
        """
        return self.state.expect(observable)
        # if self._obs_state is None:
        #     return self.state.expect(observable)
        # else:
        #     self._obs_state.variables = self.state.variables
        #     self._obs_state.reset()
        #     return self._obs_state.expect(observable)
        
    def _maybe_save_unique_checkpoint(self):
        if self._save_uchpt_every is None:
            return
        do_chpt = self._step_count % self._save_uchpt_every == 0
        if not do_chpt:
            return
        chpt = DynamicsCheckpoint(self)
        filename = self._checkpointer._filename.replace(".chpt", f"_t{self.t:.5f}.chpt")
        assert filename.endswith(".chpt"), f"what happened -> {filename}"
        self._checkpointer._flush(chpt, filename=filename)

    def info(self, depth=0):
        lines = [
            # f"{name}: {driver_info(obj, depth=depth + 1)}"
            f"{name}:"
            for name, obj in [
                ("generator      ", self._generator_repr),
                ("state          ", self.state),
                ("dt             ", self._dt),
                ("method         ", self.method),
                ("preconditioner ", self.preconditioner),
            ]
        ]
        return "\n{}".format(" " * 3 * (depth + 1)).join([str(self), *lines])

    def _project(self, n_iter, U=None, callback=None, **kwargs):
        with timing.timed_scope(name="dynamics_step_projection"):
            # first make sure we use the latest time state
            self.target_state.parameters = flax.core.copy(self.state.parameters)  
            first_time_step = self._step_count == 0
            if self._initial_state is not None:
            # if first_time_step and self._proj_counter == 0 and self._initial_state is not None:
                # this is really the first time then
                printr("DETECTED INITIAL STATE!!!", flush=True)
                target_state = self._initial_state
                self._initial_state = None # remove to be 100% sure we never use it again
            else:
                target_state = self.target_state

            target_state.reset()
            # just for ease
            self.state.reset()
            
            optimizer = self.optimizer
            if self._optimizer_fn is not None:
                optimizer = self._optimizer_fn(self, n_iter)
                
            self._proj_opt = InfidelityOptimizer( # no burn in automatically
                target_state,
                optimizer,
                variational_state=self.state,
                O=U,
                preconditioner=self.preconditioner,
                min_sr_conditioner=self.min_sr_conditioner,
                is_unitary=False,
                # sample_sqrt=False,
                **self.method_kwargs,
            )
            if kwargs.get("show_progress", False):
                Finit = self._proj_opt.estimate_fidelity()
                self._Iinits.append(Finit)
                printr("Initial infidelity before anything (not accounted) = ", Finit.mean, flush=True)
            
            # what we do below is directly applied to the fidelity optimizer as well
            should_reuse = self._reuse_dthetadt and (
                (not first_time_step) or (self._op_nr in self._dthetadt_est)
            )
            if should_reuse: # skip the first step, it's usually different

                theta_estimator = self._dthetadt_est.get(self._op_nr, None)
                if theta_estimator is None:
                    theta_estimator = DtThetaGuess(self.state)
                else:
                    # should we do this differently?
                    self.state.parameters = theta_estimator.guess_thetas(self.state.parameters, self._current_dt)
                theta_estimator.reset()
                # important: take the original untouched parameters from the target state
                # this avoids taking the already updated one from above
                theta_estimator.set_initial_thetas(self.target_state.parameters) # that's the untouch value
                if jax.tree.structure(self.state.parameters) == jax.tree.structure(self.target_state.parameters):
                    self._dthetadt_est[self._op_nr] = theta_estimator
            
            # we might need to add some noise to the variational state to get gradients
            random_noise = self.random_noise
            if random_noise is not None:
                if hasattr(self.state, "samples") and hasattr(self.state.sampler_state, "rng"):
                    key = self.state.sampler_state.rng
                elif hasattr(self.state, "samples") and hasattr(self.state.sampler_state, "key"):
                    key = self.state.sampler_state.key
                elif hasattr(self.state, "samples") and hasattr(self.state.sampler_state, "keys"):
                    key = self.state.sampler_state.keys[0]
                else:
                    # FullSumState has no sampler RNG. For explicitly seeded
                    # runs use a deterministic key per timestep/operator;
                    # the unseeded path retains NetKet's original entropy.
                    noise_seed = None if self._seed is None else derive_seed(
                        self._seed, f"noise/step/{self._step_count}/op/{self._op_nr}"
                    )
                    key = nk.jax.PRNGKey(noise_seed)
                if callable(random_noise):
                    self.state.parameters = random_noise(key, self.state.parameters, self)
                else:
                    self.state.parameters = add_noise_to_param_dict(
                        key, self.state.parameters, stddev=random_noise
                    )
            self.state.reset()
            
            # burn in now (it can be a big jump)
            # always for the target state, sometimes for the other states as well
            n_burn_in = self._n_burn_in
            if callable(n_burn_in):
                n_burn_in = n_burn_in(self)
            # to see whether this is a good idea...
            # note that the state itself doesn't change from previous iteration
            # only the target does
            self._proj_opt.burn_in(n_burn_in_target=n_burn_in,
                n_burn_in_state=n_burn_in if self._burn_state_as_target else 1)

            # Optionally reset convergence history for each projection.
            callback = (_fresh_projection_callbacks(callback)
                        if self._projection_convergence_reset else to_list(callback))
            if len(callback) == 0:
                callback.append(default_inner_callback)
            if self.keep_best:
                # Rank model checkpoints using the absolute loss.
                tracker = TrackBestModel(upper_value=False, absolute_value=True)
                callback.append(tracker)
                

            # if self.method in ("fidelity", "infidelity", "fid", "infid"):
            
            # else:
            #     raise Exception("projection method unknown.")
            self._proj_opt.run(n_iter, callback=callback, **kwargs)

            if self.keep_best:
                best_step, best_loss, best_variables = tracker.get_best_step()
                if best_variables is None:
                    if kwargs.get("show_progress", False):
                        printr(
                            f"Trying to take best params at step {best_step} with loss {best_loss}, but found None params",
                            flush=True,
                        )
                    self.state.parameters = self._proj_opt.state.parameters
                else:
                    if kwargs.get("show_progress", False):
                        printr(
                            f"Found best model at step {best_step} with loss {best_loss.mean}",
                            flush=True,
                        )
                    self.state.variables = best_variables
                self._loss_store.append(best_loss)
            else:
                self._loss_store.append(self._proj_opt.loss)
                self.state.parameters = self._proj_opt.state.parameters
            
            if self._reuse_dthetadt and not first_time_step:
                # now always exists
                self._dthetadt_est[self._op_nr].set_final_thetas(self.state.parameters, self._current_dt)
        self._proj_counter += 1

    def _advance_step(
        self,
        n_iter=250,
        show_inner_progress=False,
        out=None,
        inner_callback=None,
        minimal=False,
        t_end=None,
    ):

        # print("PROCESS ENTER ADVANCE STEP:", mpi.node_number, jax.process_index(), flush=True)

        self._loss_store = []
        self._Iinits = []
        
        # dt is the same for all expansion operators
        # print_mpi("Current dt = ", self._dt)
        self._current_dt = self._dt
        # print("PROCESS CALL ADAPTIVE:", mpi.node_number, jax.process_index(), flush=True)

        if self._adaptive_dt_fn is not None:
            self._current_dt = self._adaptive_dt_fn(self.state, self.operator, t=self.t, dt=self._current_dt)
        # print_mpi("Adaptive dt = ", self._current_dt)
        # print("PROCESS CORRECT ADAPTIVE:", mpi.node_number, jax.process_index(), flush=True)
        if t_end is not None:
            self._current_dt = min(self._current_dt, t_end - self.t)
        # print_mpi("Corrected dt = ", self._current_dt)
        # print_mpi("Remainder dt = ", t_end - self.t, flush=True)
        # print_mpi("End t_end = ", t_end, flush=True)
        # print_mpi("Current t = ", self.t, flush=True)
        # print("PROCESS GOT DT:", mpi.node_number, jax.process_index(), flush=True)

        if show_inner_progress:
            printr("+" * 100)
            printr("t = ", self.t, f"  (t_end={t_end})")
            printr("dt = ", self._current_dt, flush=True)
        
        # print("PROCESS START LOOPING DT:", mpi.node_number, jax.process_index(), flush=True)

        for op_nr, op in enumerate(
            self.tevo_generator(self.t)(dt=self._current_dt*self._dynamics_factor) #.items()
        ):
            # print("PROCESS LOOP STEP:", mpi.node_number, jax.process_index(), flush=True)
            self._propagator_t = op
            self.state.reset()
            if show_inner_progress:
                printr("Op = ", op, "max_conn_size = ", op.max_conn_size, flush=True)
            addendum = f"inner_t{self.t:.5f}_op{op_nr}"
            out_inner = os.path.join(out, addendum) if out is not None else addendum
            # create a json logger here to avoid that the parameters are being logged!!!
            # print("PROCESS MAKE LOGGER:", mpi.node_number, jax.process_index(), flush=True)
            out_inner = nk.logging.JsonLog(
                out_inner, save_params=False, autoflush_cost=0, write_every=20, # when autoflush_cost=0, it never flushes anyway
            )  # this will use less cpu
            if callable(n_iter):
                n_iter_val = n_iter(self)
            else:
                n_iter_val = n_iter
                
            self._op_nr = op_nr # for the dt guess
            # print("PROCESS START PROJECTING:", mpi.node_number, jax.process_index(), flush=True)

            self._project(
                n_iter_val,
                U=op,
                out=out_inner,
                show_progress=show_inner_progress,
                callback=inner_callback,
            )

        self.t += self._current_dt
        printr(f"Loss (t={self.t:.3f}, dt={self._current_dt:.3f}):")
        printr("-" * 10)
        for i, loss in enumerate(self._loss_store):
            printr(f"L({i}) = ", loss.mean)
        printr("-" * 10, flush=True)

    def _iter(
        self,
        T: float,
        tstops: Optional[Sequence[float]] = None,
        callback: Optional[Callable] = None,
        **iter_kwargs,
    ):
        """
        Implementation of :code:`iter`. This method accepts and additional `callback` object, which
        is called after every accepted step.
        """
        t_end = self.t + T
        if tstops is not None and (
            np.any(np.less(tstops, self.t)) or np.any(np.greater(tstops, t_end))
        ):
            raise ValueError(f"All tstops must be in range [t, t + T]=[{self.t}, {T}]")

        if tstops is not None and len(tstops) > 0:
            tstops = np.sort(tstops)
            always_stop = False
        else:
            tstops = []
            always_stop = True

        while self.t < t_end and not np.isclose(self.t, t_end):
            if always_stop or (
                len(tstops) > 0
                and (np.isclose(self.t, tstops[0]) or self.t > tstops[0])
            ):
                self._stop_count += 1
                yield self.t
                tstops = tstops[1:]

            # here comes the stepping
            with timing.timed_scope(name="dynamics_advance_step"):
                # print("PROCESS ADVANCING STEP:", mpi.node_number, jax.process_index(), flush=True)
                self._advance_step(t_end=t_end, **iter_kwargs) # this already adds dt

            self._step_count += 1
            # optionally call callback
            with timing.timed_scope(name="dynamics_step_callback"):
                if callback:
                    callback()
                    

        # Yield one last time if the remaining tstop is at t_end
        if (always_stop and np.isclose(self.t, t_end)) or (
            len(tstops) > 0 and np.isclose(tstops[0], t_end)
        ):
            yield self.t

    def run(
        self,
        T,
        out=None,
        out_inner=None,
        obs=None,
        n_iter=250,
        *,
        checkpoint_prefix="",
        tstops=None,
        show_progress=True,
        show_inner_progress=True,
        callback=None,
        inner_callback=None,
        **iter_kwargs,
    ):
        """
        Runs the time evolution.

        By default uses :class:`netket.logging.JsonLog`. To know about the output format
        check it's documentation. The logger object is also returned at the end of this function
        so that you can inspect the results without reading the json output.

        Args:
            T: The integration time period.
            out: A logger object, or an iterable of loggers, to be used to store simulation log and data.
                If this argument is a string, it will be used as output prefix for the standard JSON logger.
            obs: An iterable containing the observables that should be computed.
            tstops: A sequence of stopping times, each within the interval :code:`[self.t0, self.t0 + T]`,
                at which the driver will stop and perform estimation of observables, logging, and execute
                the callback function. By default, a stop is performed after each time step (at potentially
                varying step size if an adaptive integrator is used).
            show_progress: If true displays a progress bar (default=True)
            callback: Callable or list of callable callback functions to be executed at each
                stopping time.
        """
        if obs is None:
            obs = {}

        if callback is None:

            def callback(*_args, **_kwargs):
                return True
            
        self._checkpointer = DynamicsCheckpointer(checkpoint_prefix, verbose=show_progress)

        # # Log only non-root nodes
        # if self._mynode == 0:
        if out is None:
            loggers = ()
        # if out is a path, create an overwriting Json Log for output
        elif isinstance(out, str):
            loggers = (JsonLog(out, "w"),)
        else:   
            loggers = _to_iterable(out)
        # else:
        #     loggers = tuple()
        #     show_progress = False
        if not (jax.process_index() == 0):
            show_progress = False

        callbacks = _to_iterable(callback)

        t_end = np.asarray(self.t + T)
        with tqdm(
            total=t_end,
            disable=not show_progress or not (jax.process_index() == 0),
            unit_scale=True,
            dynamic_ncols=True,
            # position=0,
        ) as pbar:
            #
            first_step = True

            # We need a closure to pass to self._iter in order to update the progress bar even if
            # there are no tstops
            def update_progress_bar():
                # Reset the timing of tqdm after the first step to ignore compilation time
                nonlocal first_step
                if first_step:
                    first_step = False
                    pbar.unpause()

                pbar.n = min(np.asarray(self.t), t_end)
                self._postfix["n"] = self.step_count
                self._postfix.update(
                    {
                        self._loss_name: str(self._loss_stats),
                    }
                )

                pbar.set_postfix(self._postfix)
                pbar.refresh()

            for step in self._iter(
                T,
                tstops=tstops,
                show_inner_progress=show_inner_progress,
                n_iter=n_iter,
                out=out_inner,
                callback=update_progress_bar,
                inner_callback=inner_callback,
                **iter_kwargs,
            ):
                
                with timing.timed_scope(name="dynamics_checkpoint"):
                    self._checkpointer(self)
                
                change_n_samples =self._n_samples_obs is not None and self._n_samples_obs != self.state.n_samples
                if change_n_samples:
                    n_samples = self.state.n_samples
                    self.state.n_samples = self._n_samples_obs  
                                  
                with timing.timed_scope(name="dynamics_observables"):
                    log_data = self.estimate(obs)
                with timing.timed_scope(name="dynamics_additional_data"):
                    if hasattr(_compat_nk.driver, "AbstractDriver"):
                        self._log_additional_data(log_data)
                    else:
                        self._log_additional_data(log_data, step)

                self._postfix = {"n": self.step_count}
                # if the cost-function is defined then report it in the progress bar
                if self._loss_stats is not None:
                    self._postfix.update(
                        {
                            self._loss_name: str(self._loss_stats),
                        }
                    )
                    log_data[self._loss_name] = self._loss_stats
                pbar.set_postfix(self._postfix)

                # Execute callbacks before loggers because they can append to log_data
                callback_stop = False
                with timing.timed_scope(name="dynamics_callbacks"):
                    for callback in callbacks:
                        if not callback(step, log_data, self):
                            callback_stop = True

                with timing.timed_scope(name="dynamics_loggers"):
                    for logger in loggers:
                        logger(self.step_value, log_data, self.state)

                # Wait for all ranks to finish I/O before the next collective.
                # Rank 0 may spend time flushing JSON to Lustre; without this
                # barrier other ranks race ahead to mpi_any and deadlock.
                jax.effects_barrier()

                if change_n_samples:
                    self.state.n_samples = n_samples

                self._maybe_save_unique_checkpoint()
                # Same barrier after checkpoint file write.
                jax.effects_barrier()

                if len(callbacks) > 0:
                    if mpi.mpi_any(callback_stop):
                        break
                update_progress_bar()

            # Final update so that it shows up filled.
            update_progress_bar()

        # flush at the end of the evolution so that final values are saved to
        # file
        for logger in loggers:
            logger.flush(self.state)

        return loggers

    def _log_additional_data(self, log_dict, step):
        log_dict["t"] = float(self.t)
        log_dict["dt"] = float(self._current_dt)
        if self._loss_store is not None and len(self._loss_store) > 0:
            for i, v in enumerate(self._loss_store):
                log_dict[f"inner_loss{i}"] = v
        if self._log_generator:
            log_dict["Generator"] = self.state.expect(self.operator(self.t))
        if self._Iinits is not None and len(self._Iinits) > 0:
            for i, v in enumerate(self._Iinits):
                log_dict[f"inits_inner_loss{i}"] = v
            

    @property
    def step_value(self):
        return self.t

    def __repr__(self):
        return f"{type(self).__name__}(step_count={self.step_count}, t={self.t}, method={self.method})"
    
    def reinitialize_from_checkpoint(self, filebase, n_hot=10, tmax=None, from_chpt=True, final_t=None):
        assert isinstance(filebase, str)
        filebase = filebase.replace(".log", "").replace(".json", "") # just to be sure
        filename = filebase + ".log"
        printr("Filepath for reinitialization:", filename, flush=True)
        if not os.path.isfile(filename):
            printr("Initialization file not found, running from scratch:", filename, flush=True)
        else:
            printr("!"*50)
            printr("Found tevo log file:", filename)
            t_list, _ = get_iters_and_data_from_filename(filename, iter_max=tmax)
            if len(t_list) == 0:
                printr("No data found in tevo log file")
                return # nothing to do
            else:
                t = float(t_list[-1])
                print("Setting t to last time = ", t, flush=True)
            
            printr("Found times = ", t_list, flush=True)
            n_iter = len(t_list) - 1
            end_reached = False
            end_reached = (tmax is not None) and (t < tmax) and (final_t is not None) and np.isclose(final_t, t)
            if tmax is None or end_reached:
                if end_reached:
                    printr("Reached final time, so we stop here, but load the state...", flush=True)
                # in this case, we can just take the mpack file from the json logger
                mpack_filename = f"{filebase}.mpack"
                printr("Didn't provide max t, so just taking from StateLog mpack file: ", mpack_filename, flush=True)
                if not os.path.isfile(mpack_filename):
                    printr("FILE NOT FOUND, SKIP!", flush=True)
                    return
            else:
                printr("Taking up to t = ", tmax)
                n_iter = len(t_list) - 1
                mpack_filename = os.path.join(filebase, "states", f"{n_iter}.mpack") 
                printr("Searching for corresponding mpack file:", mpack_filename, flush=True)
                if not os.path.isfile(mpack_filename):
                    printr("FILE NOT FOUND! Probably didn't run with parallel StateLog at every step...", flush=True)
                    return
            printr("Also removing mpack files with larger number.")
            files = os.path.join(filebase, "states")
            for file in os.listdir(files):
                nr = int(file.replace(".mpack", ""))
                if nr >= n_iter: # this is to avoid shifting by 1 integer
                    printr("REMOV FILE:", os.path.join(files, file))
                    file_del = os.path.join(files, file)
                    if is_root_node() and os.path.isfile(file_del):
                        os.remove(file_del)
            with open(mpack_filename, 'rb') as file:
                self.state.variables = flax.serialization.from_bytes(self.state.variables, file.read())
            self.target_state.parameters = flax.core.copy(self.state.parameters)
            vstate_sampler = self.method_kwargs.get("vstate_sampler", None)
            if vstate_sampler is not None:
                if self.method_kwargs.get("evolving_sampler", False):
                    vstate_sampler.parameters = flax.core.copy(self.state.parameters)

            self.t = t
                
            chpt_exists = False  
            if from_chpt and tmax is None:
                # we overwrite everything in this case
                filename = os.path.join(filebase, "checkpoint_state.chpt")
                printr("TAKING CHECKPOINT STATE INSTEAD:", filename, flush=True)
                if os.path.exists(filename):
                    chpt_exists = True
                    # sets all properties of self in place
                    chpt = DynamicsCheckpoint.load(filename, self)
                    print("CHECKPOINT AT t = ", self.t)
                else:
                    printr("CHECKPOINT DOES NOT EXIST!!!")
            
            if not chpt_exists:
                n_hot *= 2
                self._step_count = len(t_list) - 1
                self._proj_counter = self._step_count * self.tevo_generator.n_operators

            if hasattr(self.state, "samples"):
                printr("Running state hot to burn in before continuing", flush=True)
                for _ in range(n_hot): # run hot
                    self.state.samples
                    self.state.reset()
                    self.target_state.samples
                    self.target_state.reset()
                    if vstate_sampler is not None:
                        vstate_sampler.samples
                        vstate_sampler.reset()

            printr("!"*50, flush=True)
            
    def reinitialize_from_ucheckpoint(self, folder, n_hot=5, tmax=None, final_t=None):
        assert isinstance(folder, str)
        printr("Filepath for reinitialization:", folder, flush=True)
        if not os.path.isdir(folder):
            printr("Initialization file not found, running from scratch:", folder, flush=True)
        # in the general case, we load the general checkpoint (always the latest)
        
        load_general = tmax is None
        if tmax is not None:
            if final_t is not None:
                if tmax >= final_t:
                    load_general = True
        printr("Load general", load_general, flush=True)
                    
        if load_general:
            filename = os.path.join(folder, "checkpoint_state.chpt")
            printr("Look for up to date state:", filename, flush=True)
            if os.path.exists(filename):
                # sets all properties of self in place
                chpt = DynamicsCheckpoint.load(filename, self)
                print("CHECKPOINT AT t = ", self.t, flush=True)
            else:
                printr("CHECKPOINT DOES NOT EXIST (EXIT!) ?!?", flush=True)
                return
        else: # tmax is always not None
            tmax = float(tmax)
            printr(f"Currently at too high t value, so get back ({self.t} > {tmax}) ", flush=True)
            # first load all the checkpoints
            times = get_checkpoint_times(folder)
            times = np.array(times, dtype=float)
            times = np.sort(times)
            times = times[times < (tmax + 1e-8)] # inclusive tmax
            printr("Times satisfying tmax:", times, flush=True)
            if len(times) == 0:
                printr("None of them satisfy the constraint, so start from scratch.", flush=True)
                return
            # take last time step
            t = times[-1]
            printr("Taking time = ", t, flush=True)
            filename = os.path.join(folder, f"checkpoint_state_t{t:.5f}.chpt")
            printr("Taking filename = ", filename, flush=True)
            if os.path.exists(filename):
                # sets all properties of self in place
                chpt = DynamicsCheckpoint.load(filename, self)
                print("CHECKPOINT AT t = ", self.t, flush=True)
            else:
                printr("CHECKPOINT AT T DOES NOT EXIST (EXIT!) ?!?", flush=True)
                return
            
            # if self._step_count > 0:
            #     # make sure we remove the initial state
        
            if hasattr(self.state, "samples"):
                printr("Running state hot to burn in before continuing", flush=True)
                vstate_sampler = self.method_kwargs.get("vstate_sampler", None)
                for _ in range(n_hot): # run hot
                    self.state.samples
                    self.state.reset()
                    self.target_state.samples
                    self.target_state.reset()
                    if vstate_sampler is not None:
                        vstate_sampler.samples
                        vstate_sampler.reset()
                        
        # we ALWAYS remove the initial state (will never be present if we reload)
        self._initial_state = None
        printr("Done with loading checkpoint.", flush=True)
            
            
            
def get_checkpoint_times(folder):
    import glob

    # Get all .chpt files in the folder
    
    patt = os.path.join(folder, "*.chpt")
    printr("Looking for files with pattern:", patt, flush=True)
    files = glob.glob(patt)
    times = []
    for filename in files:
        match = re.search(r"_t([0-9]+\.[0-9]{5})\.chpt$", filename)

        if match:
            t = float(match.group(1))
            times.append(t) 
    printr("Found times = ", times, flush=True)   
    return times

# def load_params_from_step(parameters, dataset, step=-1):
#     params_source = dataset["variational_state/parameters"]
#     flat_params = flax.traverse_util.flatten_dict(parameters)
#     print_mpi("Length of params list = ", jnp.array(flat_params[next(iter(flat_params))]).shape[0], "taking idx = ", step, flush=True)
#     new_flat_params = {}
#     for k, v in flat_params.items():
#         new_flat_params[k] = jnp.array(params_source["/".join(k)])[step,...]
#     return flax.traverse_util.unflatten_dict(new_flat_params)

# def load_samples_from_step(dataset, step=-1):
#     sampler_state_samples = dataset.get("variational_state/sampler_state_samples", None)
#     if sampler_state_samples is None:
#         return None
#     sampler_state_samples = jnp.array(sampler_state_samples[step,...])
#     return sampler_state_samples

# def set_sampler_samples(state, samples):
#     if samples is None:
#         return state
#     if hasattr(state.sampler_state, "σ") and np.prod(samples.shape[:-1]) == state.sampler.n_chains:
#         print_mpi("Setting sampler samples", samples.shape, flush=True)
#         samples = samples.reshape(mpi.n_nodes, -1, samples.shape[-1]) # correct shape?
#         samples = mpi.mpi_scatter_jax(samples)[0]
#         samples = samples.reshape(-1, samples.shape[-1])
#         samples = shard_along_axis(samples, axis=0)
#         print_mpi("Setting sampler samples (reshape)", samples.shape, flush=True)
#         state.sampler_state = state.sampler_state.replace(σ=samples)            
#     return state
#         state.sampler_state = state.sampler_state.replace(σ=samples)            
#     return state
