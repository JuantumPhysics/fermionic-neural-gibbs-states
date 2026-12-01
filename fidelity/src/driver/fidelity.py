import netket as _compat_nk
from typing import Optional, Callable
import jax
import jax.numpy as jnp
from netket.stats import Stats, statistics

from netket.driver import AbstractVariationalDriver
from netket.callbacks import ConvergenceStopping
import numpy as np
from netket.optimizer import (
    identity_preconditioner,
    PreconditionerT,
)
from netket.utils import mpi
import copy
from typing import Any
from netket.vqs import VariationalState
import warnings
import flax
from netket.utils import timing
from tqdm.auto import tqdm
from netket.logging import JsonLog

from ..fidelity.expect import infidelity_and_grad, infidelity
from ..utils import (
    CheckPoint,
    to_tuple,
    mcstate_burn_in,
    mcstate_long_chain_burn_in,
    printr,
)

def _legacy_convergence_callback(callback):
    """Run the convergence check before the parameter update."""
    if callable(callback):
        return callback

    def check(step, log_data, driver):
        try:
            callback.on_step_end(step, log_data, driver)
        except _compat_nk.callbacks.StopRun:
            return False
        return True

    return check

class InfidelityOptimizer(AbstractVariationalDriver):
    O: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _aux_fid: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _blur: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _cache: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _checkpoint: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _clip: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _cv: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _do_backtrack: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _evolving_sampler: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _imp_y_psi: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _is_unitary: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _loss_grad: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _min_sr_conditioner: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _ncut: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _preconditioner: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _real_part: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _reestimate_bt: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _resample_y_every: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _save_aux: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _log_weight_diagnostics: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _long_chain_warmup: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _rollback_warmups: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    _vstate_sampler: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    n_redo: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    n_sigma_check: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    preconditioner: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    target: object = _compat_nk.utils.struct.field(pytree_node=False, serialize=False)
    def __init__(
        self,
        target_state,
        optimizer,
        *,
        variational_state,
        O=None,
        preconditioner: PreconditionerT = None,
        min_sr_conditioner: Callable = None,
        is_unitary=False,
        real_part=False,
        cv_coeff=-0.5,
        n_sigma_check: float = None,
        n_redo: int = 10,
        vstate_sampler: VariationalState = None,
        evolving_sampler: bool = False,
        reestimate_bt: bool = False, # whether to reestimat when we BackTrack, to get new stats
        ncut: float | None = None,
        clip: float | None = None,
        imp_y_psi: bool = False,
        save_aux: bool = False,
        resample_y_every: int = 1,
        blur: float | None = None,
        log_weight_diagnostics: bool = False,
        long_chain_warmup: bool = False,
        rollback_warmups: int | None = None,
    ):
        super().__init__(
            variational_state, optimizer, minimized_quantity_name="Infidelity"
        )

        self._imp_y_psi = imp_y_psi
        self._ncut = ncut
        self._clip = clip
        self._cv = cv_coeff
        self._real_part = real_part
        self.n_sigma_check = n_sigma_check
        self.n_redo = n_redo
        self._checkpoint = None
        self._do_backtrack = False
        self._reestimate_bt = reestimate_bt
        self._blur = blur
        
        self.target = target_state
        
        if O is not None:
            if hasattr("O", "to_jax_operator"):
                O = O.to_jax_operator()
            if hasattr("O", "_setup"):
                O._setup()
        self.O = O
        
        
        self._is_unitary = is_unitary
        if preconditioner is not None and min_sr_conditioner is not None:
            warnings.warn("provide either conditioner or min sr, but got both")
        if preconditioner is None:
            preconditioner = identity_preconditioner
        self.preconditioner = preconditioner

        self._vstate_sampler = vstate_sampler
        if self._blur is not None:
            assert self._vstate_sampler is None, f"Cannot do both"
        self._evolving_sampler = evolving_sampler
        printr("Importance sampling on x activated:", self._vstate_sampler is not None, "evolving", self._evolving_sampler, flush=True)
        if vstate_sampler is not None and self._preconditioner is not None: 
            if hasattr(self._preconditioner, "qgt_kwargs"):
                self._preconditioner.qgt_kwargs["vstate_sampler"] = vstate_sampler
                # remove explicitly if None
                if vstate_sampler is None:
                    self._preconditioner.pop("vstate_sampler")
                    
        # make sure we reset before we start
        self._min_sr_conditioner = min_sr_conditioner
        if self._min_sr_conditioner is not None and hasattr(self._min_sr_conditioner, "reset"):
            self._min_sr_conditioner.reset() # step count, and so diagshift
            
        self._save_aux = save_aux
        self._log_weight_diagnostics = log_weight_diagnostics
        if rollback_warmups is not None and (isinstance(rollback_warmups, bool)
                or not isinstance(rollback_warmups, int) or rollback_warmups < 1):
            raise ValueError('rollback_warmups must be a positive integer or None')
        self._long_chain_warmup = long_chain_warmup
        self._rollback_warmups = rollback_warmups
        self._aux_fid = {}
        self._cache = {}
        if resample_y_every is None:
            resample_y_every = 1
        self._resample_y_every = resample_y_every
        # print("PROCESS CREATING FIDELITY:", mpi.node_number, jax.process_index(), flush=True)

    @timing.timed
    def burn_in(self, n_burn_in_state=5, n_burn_in_target=10):
        if n_burn_in_state > 0 and hasattr(self.state, "samples"):
            warmup = mcstate_long_chain_burn_in if self._long_chain_warmup else mcstate_burn_in
            if not self._imp_y_psi: # saves time, we never use the samples in this case
                warmup(self.target, n_burn_in=n_burn_in_target)
            if self._vstate_sampler is not None:
                warmup(self._vstate_sampler, n_burn_in=n_burn_in_state)
            else: # don't waste time on both...
                warmup(self.state, n_burn_in=n_burn_in_state)

    @timing.timed
    def estimate_fidelity(self, return_grad=False):
        """this now also performs a check to see if we update or not (!)."""
        if self._vstate_sampler is not None and self._evolving_sampler:
            self._vstate_sampler.parameters = flax.core.copy(self.state.parameters)
            self._vstate_sampler.reset()
        # not passing cache here...
        return infidelity(self.state, self.target, real_part=self._real_part, O=self.O, O_unitary=self._is_unitary, psi_sampler=self._vstate_sampler, cv_coeff=self._cv, return_grad=return_grad, ncut=self._ncut, clip=self._clip, imp_y_psi=self._imp_y_psi, blur=self._blur)

    @timing.timed
    def _forward_and_backward(self):
        """this now also performs a check to see if we update or not (!)."""
        self._aux_fid = {}
        if self._step_count % self._resample_y_every == 0:
            self._cache = {}
        
        # handle resetting here
        if self._vstate_sampler is not None:
            if self._evolving_sampler:
                self._vstate_sampler.parameters = flax.core.copy(self.state.parameters)
            self._vstate_sampler.reset()
        else: # don't waste time on both
            self.state.reset()
        self.target.reset()

        if self._min_sr_conditioner is not None:
            self._min_sr_conditioner.step_count = self.step_count
            
        out = infidelity_and_grad(self.state, self.target, real_part=self._real_part, O=self.O, O_unitary=self._is_unitary, minSR=self._min_sr_conditioner, psi_sampler=self._vstate_sampler, cv_coeff=self._cv, ncut=self._ncut, clip=self._clip, imp_y_psi=self._imp_y_psi, return_aux=self._save_aux, cache=self._cache, blur=self._blur)
        # keep it organized
        out = jax.block_until_ready(out)
        
        if len(out) == 4:
            self._loss_stats, self._loss_grad, self._cache, self._aux_fid = out
        else:
            self._loss_stats, self._loss_grad, self._cache = out
           
        if self._min_sr_conditioner is not None:
            """ don't double count it, we already do it inside the infidelity_and_grad """
            self._dp = self._loss_grad
        elif self.preconditioner is not None:
            # one more check
            if hasattr(self.preconditioner, "qgt_kwargs"):
                # make sure we can also remove it again
                self.preconditioner.qgt_kwargs["vstate_sampler"] = self._vstate_sampler
                # assert self.preconditioner.qgt_kwargs.get("vstate_sampler", None) == self._vstate_sampler
                # remove explicitly if None
                if self._vstate_sampler is None:
                    self._preconditioner.qgt_kwargs.pop("vstate_sampler")
            self._dp = self.preconditioner(self.state, self._loss_grad, self.step_count)
        
        # # temporary
        # jax.tree.map(lambda x: x.block_until_ready(), self._dp)
        # jax.profiler.save_device_memory_profile("memory.prof")

        # better to keep it organized
        self._dp = jax.block_until_ready(self._dp)
        return self._dp

    def iter(self, n_steps: int, step: int = 1):
        """
        Returns a generator which advances the VMC optimization, yielding
        after every `step_size` steps.

        Args:
            n_steps: The total number of steps to perform (this is
                equivalent to the length of the iterator)
            step: The number of internal steps the simulation
                is advanced between yielding from the iterator

        Yields:
            int: The current step.
        """
        n_seq_failed = 0
        max_seq_failed = self.n_redo
        # Exact-state retries can deterministically repeat an identical failed
        # update after restoring both parameters and optimizer state. Track
        # this separately from n_seq_failed, which resets at the restored point.
        exact_rejected_pair = None
        exact_repeat_count = 0
        exact_stall_warned = False
        for j in range(0, n_steps, step):
            for i in range(0, step):
                dp = self._forward_and_backward()
                new_stats = self._loss_stats
                
                if self._step_count == 0:
                    printr("Initial infidelity = ", self._loss_stats.mean, flush=True)

                if self._checkpoint is None:
                    # initialize first time
                    self._checkpoint = CheckPoint(
                        self._loss_stats, self.state, self._optimizer_state, minsr=self._min_sr_conditioner,
                    )

                # perform some checks to see whether we need to backtrack (!!!)
                # cast into some useful variable names
                prev_stats = self._checkpoint.loss_stats
                self._do_backtrack = False
                # add additional flexibility due to bad error estimate now
                # this only works for INFIDELITY CENTERED AROUND 0 (!!!)
                # if self._step_count > 0 and \
                    
                nan_dp = np.array(any_nan_leaves(dp))
                if np.isnan(new_stats.mean) or nan_dp:
                    if nan_dp:
                        printr(get_nan_string(dp), flush=True)
                    self._do_backtrack = True
                    printr("Found nan in fidelity or gradients, will backtrack...", flush=True)                    
                else:
                    failed = False
                    if self.n_sigma_check is not None:
                        if n_seq_failed > max_seq_failed:
                            failed = False # continue in all cases
                        elif np.isclose(prev_stats.error_of_mean, 0, atol=1e-12): # putting errors to zero is they are unreliable
                            failed = new_stats.mean.real > prev_stats.mean.real * self.n_sigma_check # here we just multiply the infidelity itself with a factor
                        else:
                            failed = new_stats.mean.real > prev_stats.mean.real + self.n_sigma_check * prev_stats.error_of_mean
                
                    if failed:
                        if isinstance(self.state, _compat_nk.vqs.FullSumState):
                            pair = (float(prev_stats.mean.real), float(new_stats.mean.real))
                            if exact_rejected_pair is not None and np.allclose(
                                pair, exact_rejected_pair, rtol=1e-12, atol=1e-15
                            ):
                                exact_repeat_count += 1
                            else:
                                exact_rejected_pair = pair
                                exact_repeat_count = 1
                            if exact_repeat_count >= 3 and not exact_stall_warned:
                                if jax.process_index() == 0:
                                    warnings.warn(
                                        "Full-sum fidelity repeatedly reported the same "
                                        "rejected and reference losses after rollback; "
                                        "optimization may be stalled.",
                                        RuntimeWarning,
                                    )
                                exact_stall_warned = True
                        printr(
                            "\n",
                            f"Update did not meet the requirements (step={self.step_count}):",
                            new_stats.mean.real,
                            "while previous = ",
                            prev_stats.mean.real,
                            flush=True,
                        )
                        self._do_backtrack = True
                        n_seq_failed += 1
                    else:
                        n_seq_failed = 0

                if i == 0:  # only at first step they compute things
                    yield self.step_count
                self._step_count += 1

                if self._do_backtrack:
                    self._cache = {} # reset
                    printr("BACKTRACK!", flush=True)
                    self._backtrack_parameters()
                else:
                    # this value becomes the new reference
                    self._checkpoint = CheckPoint(
                        self._loss_stats, self.state, self._optimizer_state, minsr=self._min_sr_conditioner
                    )
                    self.update_parameters(dp)
                    
                # always keep it updated
                if self._vstate_sampler is not None and self._evolving_sampler:
                    self._vstate_sampler.parameters = self.state.parameters
                    
    @timing.timed       
    def _backtrack_parameters(self):
        self._cache = {} # reset
        # reset the state to what made sense before
        # only resample if we use these samples
        n_hot = 0 if self._vstate_sampler is not None else 1
        if self._rollback_warmups is not None and self._vstate_sampler is None:
            n_hot = self._rollback_warmups
        self._checkpoint.reset_state(self.state, n_hot=n_hot, min_sr=self._min_sr_conditioner) # burn in a bit (small step though)
        self._optimizer_state = self._checkpoint.optimizer_state

        # self._loss_stats = self._checkpoint.loss_stats # overwrite it, since we didn't accept the other one.
        if self._reestimate_bt and hasattr(self.state, "samples"):
            # might need to run this hot more than 1 step
            if self._vstate_sampler is not None:
                self._vstate_sampler.reset()
            else:
                self.state.reset()
            self.target.reset()
            new_stats = self.estimate_fidelity(return_grad=False)
            printr("Updating reference infidelity from", self._checkpoint.loss_stats.mean, "to", new_stats.mean, flush=True)
            self._checkpoint.update_stats(new_stats)

    def run(
        self,
        n_iter,
        out=None,
        *args,
        target_infidelity=None,
        callback=lambda *x: True,
        **kwargs,
    ):
        """
        Executes the Infidelity optimisation, updating the weights of the network
        stored in this driver for `n_iter` steps and dumping values of the observables `obs`
        in the output `logger`. If no logger is specified, creates a json file at `out`,
        overwriting files with the same prefix.

        Args:
            n_iter: the total number of iterations
            out: A logger object, or an iterable of loggers, to be used to store simulation log and data.
            obs: An iterable containing all observables that should be computed
            target_infidelity: An optional floating point number that specifies when to stop the optimisation.
                This is used to construct a {class}`netket.callbacks.ConvergenceStopping` callback that stops
                the optimisation when that value is reached. You can also build that object manually for more
                control on the stopping criteria.
            step_size: Every how many steps should observables be logged to disk (default=1)
            show_progress: If true displays a progress bar (default=True)
            callback: Callable or list of callable callback functions to stop training given a condition
        """
        callbacks = to_tuple(callback)
        callbacks = tuple(
            _legacy_convergence_callback(cb) if isinstance(cb, ConvergenceStopping) else cb
            for cb in callbacks
        )

        if target_infidelity is not None:
            cb = ConvergenceStopping(
                target_infidelity, smoothing_window=20, patience=30
            )
            cb = _legacy_convergence_callback(cb)
            callbacks = callbacks + (cb,)

        if hasattr(_compat_nk.driver, "AbstractDriver"):
            return self._run_legacy_iteration(n_iter, out, *args, callback=callbacks, **kwargs)
        return super().run(n_iter, out, *args, callback=callbacks, **kwargs)

    def _run_legacy_iteration(
        self, n_iter, out=None, obs=None, step_size=1, show_progress=True,
        save_params_every=50, write_every=50, callback=(), timeit=False,
    ):
        """Keep the pre-3.23 iteration order, including rejection/backtracking.

        NetKet 3.23's run loop no longer calls an overridden ``iter``. This
        driver relies on the yield occurring before its parameter update.
        """
        if isinstance(out, str):
            out = JsonLog(out, "w", save_params_every, write_every)
        loggers = to_tuple(out) if out is not None else ()
        callbacks = to_tuple(callback)
        with timing.timed_scope(force=timeit) as timer:
            with tqdm(total=n_iter, disable=not show_progress or jax.process_index() != 0,
                      dynamic_ncols=True) as progress:
                previous_step = self.step_count
                first = True
                for step in self.iter(n_iter, step_size):
                    log_data = self.estimate({} if obs is None else obs)
                    self._log_additional_data(log_data)
                    if self._loss_stats is not None:
                        progress.set_postfix_str(self._loss_name + "=" + str(self._loss_stats))
                        log_data[self._loss_name] = self._loss_stats
                    stop = False
                    for cb in callbacks:
                        if not cb(step, log_data, self):
                            stop = True
                    for logger in loggers:
                        logger(self.step_count, log_data, self.state)
                    if stop:
                        break
                    if first:
                        first = False
                        progress.unpause()
                    progress.update(self.step_count - previous_step)
                    previous_step = self.step_count
                progress.update(self.step_count - previous_step)
        for logger in loggers:
            logger.flush(self.state)
        if timeit:
            self._timer = timer
            if jax.process_index() == 0:
                print(timer)
        return loggers

    @property
    def cv(self) -> Optional[float]:
        """
        Return the coefficient for the Control Variates
        """
        return self._cv

    @property
    def infidelity(self) -> Stats:
        """
        Return MCMC statistics for the expectation value of observables in the
        current state of the driver.
        """
        return self._loss_stats

    @property
    def loss(self) -> Stats:
        return self.infidelity

    @property
    def preconditioner(self):
        """
        The preconditioner used to modify the gradient.

        This is a function with the following signature

        .. code-block:: python

            precondtioner(vstate: VariationalState,
                          grad: PyTree,
                          step: Optional[Scalar] = None)

        Where the first argument is a variational state, the second argument
        is the PyTree of the gradient to precondition and the last optional
        argument is the step, used to change some parameters along the
        optimisation.

        Often, this is taken to be :func:`nk.optimizer.SR`. If it is set to
        `None`, then the identity is used.
        """
        return self._preconditioner

    @preconditioner.setter
    def preconditioner(self, val: Optional[PreconditionerT]):
        if val is None:
            val = identity_preconditioner

        self._preconditioner = val

    def __repr__(self):
        return (
            "InfidelityOptimizer("
            + f"\n  step_count = {self.step_count},"
            + f"\n  state = {self.state},"
        )

    def info(self, depth=0):
        lines = [
            # "{}: {}".format(name, driver_info(obj, depth=depth + 1))
            "{}: {}".format(name)
            for name, obj in [
                ("Propagator    ", self._op.U),
                ("Optimizer      ", self._optimizer),
                ("Preconditioner ", self.preconditioner),
                ("State          ", self.state),
            ]
        ]
        return "\n{}".format(" " * 3 * (depth + 1)).join([str(self)] + lines)
    
    def _log_additional_data(self, log_dict: dict, step: int):
        if hasattr(_compat_nk.driver, "AbstractDriver"):
            super()._log_additional_data(log_dict)
        else:
            super()._log_additional_data(log_dict, step)
        if hasattr(self, "_vstate_sampler") and self._vstate_sampler is not None:
            if hasattr(self._vstate_sampler.sampler_state, "acceptance"):
                log_dict["vstate_sampler_acceptance"] = self._vstate_sampler.sampler_state.acceptance            
        # These scalars describe only weight concentration, not Markov-chain
        # autocorrelation or the fidelity's statistical uncertainty. Compute
        # from post-clipping weights already produced by the estimator; this
        # does not resample or affect the update.
        if self._log_weight_diagnostics and self._aux_fid:
            from .weight_diagnostics import weight_diagnostics
            log_dict.update(weight_diagnostics(self._aux_fid))
        log_dict["backtrack"] = self._do_backtrack
        if self._min_sr_conditioner is not None:
            if hasattr(self._min_sr_conditioner, "_info"):
                info = self._min_sr_conditioner._info
                if info is not None and isinstance(info, dict):
                    for k, v in info.items():
                        log_dict[k] = v
        
        return log_dict



                
        # if self._save_aux is not None and len(self._aux_fid) > 0:
        #     pass
            # log_F1_x_w = self._aux_fid.get("log_F1_x_w", None)
            # if log_F1_x_w is not None:
            #     log_dict["std_F1"] = np.std(np.exp(log_F1_x_w))
            # log_F2_y_w = self._aux_fid.get("log_F2_y_w", None)
            # if log_F2_y_w is not None:
            #     log_dict["std_F2"] = np.std(np.exp(log_F2_y_w))
            # M = self._aux_fid.get("M", None)
            # if M is not None:
            #     log_dict["M"] = M
            # log_w_x = self._aux_fid.get("log_w_x", None)
            # DHloc_x_uw = self._aux_fid.get("DHloc_x_uw", None)
            # if DHloc_x_uw is not None:
            #     if log_w_x is None:
            #         w_x = 1/DHloc_x_uw.size # sums to 1
            #     else:
            #         w_x = np.exp(log_w_x)
            #     DH = statistics(DHloc_x_uw * w_x)
            #     log_dict["DHloc"] = DH.mean
            #     log_dict["DHloc_std"] = DH.error_of_mean
            # F2_stats = self._aux_fid.get("F2_stats", None)
            # if F2_stats is not None:
            #     log_dict["F2_stats"] = F2_stats

@jax.jit
def any_nan_leaves(tree):
    is_nan = jax.tree.map(lambda x: jnp.any(jnp.isnan(x)), tree)
    is_nan = jax.flatten_util.ravel_pytree(is_nan)[0]
    return jnp.any(is_nan)

def get_nan_string(tree):
    import json
    def _make_str(x):
        if np.any(np.isnan(x)):
            return "*"*10
        else:
            return ""
    return json.dumps(jax.tree.map(_make_str, tree), indent=4)
