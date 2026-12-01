"""Check default scope and actual QDynamics target-before-reset ordering."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('NETKET_SHARDING', '0')

import flax.linen as nn
import jax
import jax.numpy as jnp
import netket as nk
import numpy as np

from fidelity.src.driver.qdynamics import QDynamics
from src.l4_initial_prefactor import reset_first_work_prefactor, validate_l4_initial_prefactor


class _Model(nn.Module):
    @nn.compact
    def __call__(self, x):
        p = self.param('prefac_nmf', nn.initializers.zeros, ())
        q = self.param('other', nn.initializers.ones, ())
        return p * x[..., 0] + q * x[..., 1]


class TestL4InitialPrefactor(unittest.TestCase):
    def test_scope(self):
        valid = (4, 4, True, True, False, False, '/tmp/checkpoint', False, False, None, False)
        validate_l4_initial_prefactor(True, *valid)
        for index, value in ((0,8), (2,False), (3,False), (4,True), (5,True),
                             (6,None), (7,True), (8,True), (9,'restart'), (10,True)):
            bad = list(valid)
            bad[index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                validate_l4_initial_prefactor(True, *bad)
            validate_l4_initial_prefactor(False, *bad)
        for kwargs in ({'load_chpt':'checkpoint'}, {'load_chpt2':'checkpoint'},
                       {'force_restart':True}, {'prefactor':float('nan')},
                       {'prefactor':float('inf')}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                validate_l4_initial_prefactor(True, *valid, **kwargs)
            validate_l4_initial_prefactor(False, *valid, **kwargs)

    def test_only_first_factor_changed(self):
        original = {'prefac_nmf': jnp.array(0.0), 'other': jnp.array(3.0)}
        first = SimpleNamespace(t=0., _step_count=0, _proj_counter=0)
        later = SimpleNamespace(t=0., _step_count=0, _proj_counter=1)
        advanced = SimpleNamespace(t=.005, _step_count=1, _proj_counter=0)
        updated = reset_first_work_prefactor(None, original, first, value=.05)
        self.assertAlmostEqual(float(updated['prefac_nmf']), .05)
        self.assertEqual(float(original['prefac_nmf']), 0.)
        self.assertEqual(float(updated['other']), 3.)
        self.assertIs(reset_first_work_prefactor(None, original, later, value=.05), original)
        self.assertIs(reset_first_work_prefactor(None, original, advanced, value=.05), original)
        with self.assertRaises(ValueError):
            reset_first_work_prefactor(None, {'other': jnp.array(0.)}, first, value=.05)

    def test_real_qdynamics_copies_target_before_first_reset(self):
        hilbert = nk.hilbert.Qubit(2)
        state = nk.vqs.FullSumState(hilbert, _Model(), seed=123)
        state.parameters = {'prefac_nmf': jnp.asarray(0.), 'other': jnp.asarray(1.)}
        ham = nk.operator.spin.sigmax(hilbert, 0).to_jax_operator()
        seen = []

        def record_and_reset(key, parameters, driver):
            target_before = float(driver.target_state.parameters['prefac_nmf'])
            result = reset_first_work_prefactor(key, parameters, driver, value=.05)
            seen.append((driver._proj_counter, target_before,
                         float(parameters['prefac_nmf']), float(result['prefac_nmf'])))
            return result

        driver = QDynamics(ham, state, dt=.05, optimizer=nk.optimizer.Sgd(0.),
            preconditioner=nk.optimizer.SR(nk.optimizer.qgt.QGTJacobianDense, diag_shift=.01),
            propagation_type='imag', random_noise=record_and_reset, keep_best=False,
            method_kwargs={'n_sigma_check': None})
        driver._advance_step(n_iter=1, show_inner_progress=False)
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0][:3], (0, 0., 0.))
        self.assertAlmostEqual(seen[0][3], .05)
        self.assertEqual(seen[1][0], 1)
        for number in seen[1][1:]:
            self.assertAlmostEqual(number, .05)

    def test_work_burn_in_state_is_opt_in(self):
        from unittest.mock import patch
        from fidelity.src.driver.fidelity import InfidelityOptimizer
        hilbert = nk.hilbert.Qubit(2)
        ham = nk.operator.spin.sigmax(hilbert, 0).to_jax_operator()
        for enabled in (False, True):
            state = nk.vqs.FullSumState(hilbert, _Model(), seed=123)
            state.parameters = {'prefac_nmf': jnp.asarray(0.), 'other': jnp.asarray(1.)}
            driver = QDynamics(ham, state, dt=.05, optimizer=nk.optimizer.Sgd(0.),
                preconditioner=nk.optimizer.SR(nk.optimizer.qgt.QGTJacobianDense, diag_shift=.01),
                propagation_type='imag', keep_best=False, n_burn_in=4,
                burn_state_as_target=enabled, method_kwargs={'n_sigma_check': None})
            with patch.object(InfidelityOptimizer, 'burn_in', autospec=True) as burn:
                driver._advance_step(n_iter=1, show_inner_progress=False)
            self.assertEqual(burn.call_count, 2)
            for call in burn.call_args_list:
                self.assertEqual(call.kwargs['n_burn_in_target'], 4)
                self.assertEqual(call.kwargs['n_burn_in_state'], 4 if enabled else 1)

    def test_qdynamics_callback_reset_is_explicitly_opt_in(self):
        from fidelity.src.driver import qdynamics
        hilbert = nk.hilbert.Qubit(2)
        ham = nk.operator.spin.sigmax(hilbert, 0).to_jax_operator()
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                state = nk.vqs.FullSumState(hilbert, _Model(), seed=123)
                state.parameters = {'prefac_nmf': jnp.asarray(0.), 'other': jnp.asarray(1.)}
                driver = QDynamics(ham, state, dt=.05, optimizer=nk.optimizer.Sgd(0.),
                    preconditioner=nk.optimizer.SR(nk.optimizer.qgt.QGTJacobianDense, diag_shift=.01),
                    propagation_type='imag', keep_best=False,
                    projection_convergence_reset=enabled, method_kwargs={'n_sigma_check': None})
                stopping = nk.callbacks.ConvergenceStopping(target=0., smoothing_window=3, patience=1)
                with patch.object(qdynamics, '_fresh_projection_callbacks',
                                  wraps=qdynamics._fresh_projection_callbacks) as fresh:
                    driver._advance_step(n_iter=1, show_inner_progress=False,
                                         inner_callback=[stopping])
                self.assertEqual(fresh.call_count, 2 if enabled else 0)


if __name__ == '__main__':
    unittest.main()
