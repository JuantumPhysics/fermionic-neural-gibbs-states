"""Explicit L4-only sampling controls; historical RNG is not reconstructed."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('NETKET_SHARDING', '0')

import jax
import netket as nk
import numpy as np

from fidelity.src.driver.fidelity import InfidelityOptimizer
from fidelity.src.utils import CheckPoint, mcstate_long_chain_burn_in
from src.l4_schedule import validate_l4_sampling_controls


class _CachedState:
    """MCState-like samples property, including its otherwise hidden draw."""
    def __init__(self, name, events):
        self.name, self.events, self.cached = name, events, False
        self.chain_length = 8

    @property
    def samples(self):
        if not self.cached:
            self.sample(chain_length=self.chain_length)
        return 1

    def sample(self, *, chain_length):
        self.events.append((self.name, 'sample', chain_length))
        self.cached = True

    def reset(self):
        self.events.append((self.name, 'reset'))
        self.cached = False


class TestL4HistoricalSampling(unittest.TestCase):
    def test_scope_and_default(self):
        valid = (4, 4, True, True, False, False, False, False, None, True)
        validate_l4_sampling_controls(True, 3, *valid)
        for index, value in ((0,8), (2,False), (3,False), (4,True),
                             (5,True), (6,True), (7,True), (8,.5)):
            bad = list(valid)
            bad[index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                validate_l4_sampling_controls(True, 3, *bad)
            validate_l4_sampling_controls(False, None, *bad)
        with self.assertRaises(ValueError):
            validate_l4_sampling_controls(True, None, *valid[:-1], False)
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_l4_sampling_controls(False, value, *valid)

    def test_long_warmup_keeps_outer_property_side_effect(self):
        events = []
        state, target = _CachedState('state', events), _CachedState('target', events)
        driver = SimpleNamespace(state=state, target=target, _imp_y_psi=False,
                                 _vstate_sampler=None, _long_chain_warmup=True)
        InfidelityOptimizer.burn_in(driver, n_burn_in_state=4, n_burn_in_target=10)
        self.assertEqual(events, [('state','sample',8), ('target','sample',80),
                                  ('target','reset'), ('state','sample',32),
                                  ('state','reset')])

    def test_actual_mcstate_matches_direct_long_sample(self):
        hi = nk.hilbert.Spin(s=0.5, N=4)
        sampler = nk.sampler.MetropolisLocal(hi, n_chains=32)
        def make_state():
            return nk.vqs.MCState(sampler, nk.models.RBM(alpha=1), n_samples=1024,
                                  n_discard_per_chain=2, seed=123, sampler_seed=456)
        actual, reference = make_state(), make_state()
        # Simulate the driver outer hasattr(state, 'samples') before warmup.
        np.testing.assert_array_equal(np.asarray(actual.samples), np.asarray(reference.samples))
        mcstate_long_chain_burn_in(actual, 4)
        reference.sample(chain_length=reference.chain_length * 4)
        reference.reset()
        self.assertIsNone(actual._samples)
        self.assertIsNone(reference._samples)
        for a, b in zip(jax.tree.leaves(actual.sampler_state), jax.tree.leaves(reference.sampler_state)):
            if jax.dtypes.issubdtype(a.dtype, jax.dtypes.prng_key):
                a, b = jax.random.key_data(a), jax.random.key_data(b)
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        np.testing.assert_array_equal(np.asarray(actual.samples), np.asarray(reference.samples))

    def test_sampled_optimizer_dispatches_long_warmup(self):
        hi = nk.hilbert.Spin(s=0.5, N=4)
        sampler = nk.sampler.MetropolisLocal(hi, n_chains=32)
        def make_state(sampler_seed):
            return nk.vqs.MCState(sampler, nk.models.RBM(alpha=1), n_samples=1024,
                                  n_discard_per_chain=2, seed=123, sampler_seed=sampler_seed)
        state, target = make_state(456), make_state(457)
        optimizer = InfidelityOptimizer(target, nk.optimizer.Sgd(.01), variational_state=state,
                                        long_chain_warmup=True, rollback_warmups=3)
        state.reset(); target.reset()
        events=[]
        original = type(state).sample
        def record_sample(obj, **kwargs):
            events.append(('state' if obj is state else 'target', kwargs.get('chain_length')))
            return original(obj, **kwargs)
        with patch.object(type(state), 'sample', record_sample):
            optimizer.burn_in(n_burn_in_state=2, n_burn_in_target=3)
        self.assertEqual(events, [('state', None), ('target', 96), ('state', 64)])
        self.assertIsNone(state._samples)
        self.assertIsNone(target._samples)

    def test_rejected_update_uses_explicit_warmup_and_reestimates(self):
        for configured, expected in ((None,1), (3,3)):
            events=[]
            class Checkpoint:
                optimizer_state='saved optimizer'
                loss_stats=SimpleNamespace(mean=1.0)
                def reset_state(self, state, n_hot, min_sr):
                    events.append(('restore', n_hot, min_sr))
                def update_stats(self, stats):
                    events.append(('reference', stats.mean))
            state, target = _CachedState('state', events), _CachedState('target', events)
            driver=SimpleNamespace(_cache={'stale':True}, _vstate_sampler=None,
                _rollback_warmups=configured, _checkpoint=Checkpoint(),
                state=state, target=target, _min_sr_conditioner='method5',
                _optimizer_state='new optimizer', _reestimate_bt=True,
                estimate_fidelity=lambda **kw: SimpleNamespace(mean=.5))
            InfidelityOptimizer._backtrack_parameters(driver)
            self.assertIn(('restore', expected, 'method5'), events)
            self.assertIn(('reference', .5), events)
            self.assertEqual(driver._optimizer_state, 'saved optimizer')
            self.assertEqual(driver._cache, {})

    def test_real_sampled_checkpoint_rollback_warmup_count(self):
        hi = nk.hilbert.Spin(s=0.5, N=4)
        sampler = nk.sampler.MetropolisLocal(hi, n_chains=32)
        for configured, expected in ((None,1), (3,3)):
            state = nk.vqs.MCState(sampler, nk.models.RBM(alpha=1), n_samples=1024,
                                  n_discard_per_chain=2, seed=123, sampler_seed=456)
            saved = jax.tree.map(lambda x: x.copy(), state.parameters)
            checkpoint = CheckPoint(SimpleNamespace(mean=1.), state, 'saved')
            state.parameters = jax.tree.map(lambda x: x + 1., state.parameters)
            events=[]
            original = type(state).sample
            def record_sample(obj, **kwargs):
                if obj is state:
                    events.append(kwargs)
                return original(obj, **kwargs)
            driver = SimpleNamespace(_cache={}, _vstate_sampler=None,
                _rollback_warmups=configured, _checkpoint=checkpoint, state=state,
                target=SimpleNamespace(reset=lambda: None), _min_sr_conditioner=None,
                _optimizer_state='new', _reestimate_bt=True,
                estimate_fidelity=lambda **kw: SimpleNamespace(mean=.5))
            with patch.object(type(state), 'sample', record_sample):
                InfidelityOptimizer._backtrack_parameters(driver)
            # CheckPoint.reset_state first probes the samples property via
            # hasattr after restoring variables, which draws one extra batch.
            self.assertEqual(len(events), expected + 1)
            for a, b in zip(jax.tree.leaves(state.parameters), jax.tree.leaves(saved)):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
            self.assertEqual(driver._optimizer_state, 'saved')
            self.assertEqual(checkpoint.loss_stats.mean, .5)


if __name__ == '__main__':
    unittest.main()
