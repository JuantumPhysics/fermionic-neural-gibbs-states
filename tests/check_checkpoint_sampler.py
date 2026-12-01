"""Test dynamics-checkpoint restoration of a distinct importance sampler.

Run with NETKET_SHARDING=0 or NETKET_SHARDING=1 and logical CPU devices,
or initialize distributed JAX on all ranks before running this script. This
checks serialized state and the next Markov sample, not a full trajectory.
"""
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import flax.serialization as serialization
import jax
import netket as nk
import numpy as np

from fidelity.src.driver.helpers import DynamicsCheckpoint
from jax.experimental.multihost_utils import process_allgather

def host(x):
    if isinstance(x, jax.Array) and not x.is_fully_addressable:
        return process_allgather(x, tiled=True)
    return np.asarray(x)


def make_state(seed, sampler_seed):
    hilbert = nk.hilbert.Spin(s=0.5, N=4)
    sampler = nk.sampler.MetropolisLocal(hilbert, n_chains=8, sweep_size=4)
    return nk.vqs.MCState(sampler, nk.models.RBM(alpha=1), n_samples=1024,
                          seed=seed, sampler_seed=sampler_seed)


def driver(seed, evolving):
    return SimpleNamespace(
        state=make_state(seed, seed + 100),
        target_state=make_state(seed + 1, seed + 101),
        method_kwargs={"vstate_sampler": make_state(seed + 2, seed + 102),
                       "evolving_sampler": evolving},
        t=1.25, _step_count=7, _proj_counter=14, _dthetadt_est={},
    )


def assert_state_equal(a, b):
    sa = serialization.to_state_dict(a)
    sb = serialization.to_state_dict(b)
    assert jax.tree_util.tree_structure(sa) == jax.tree_util.tree_structure(sb)
    for x, y in zip(jax.tree_util.tree_leaves(sa), jax.tree_util.tree_leaves(sb)):
        np.testing.assert_array_equal(host(x), host(y))


def assert_live_sampler_equal(a, b):
    for x, y in zip(jax.tree_util.tree_leaves(serialization.to_state_dict(a.sampler_state)),
                    jax.tree_util.tree_leaves(serialization.to_state_dict(b.sampler_state))):
        np.testing.assert_array_equal(host(x), host(y))
    assert (a._samples is None) == (b._samples is None)
    if a._samples is not None:
        np.testing.assert_array_equal(host(a._samples), host(b._samples))


def test_roundtrip(evolving):
    source = driver(10, evolving)
    dest = driver(20, evolving)
    dest._proj_counter = 0
    # Advance all RNGs independently so copying the primary state cannot pass.
    for state in (source.state, source.target_state, source.method_kwargs["vstate_sampler"]):
        state.sample()
    # A custom sampling call is possible: the cache length need not equal the
    # default MCState chain length. No guessed replay should be required.
    source.target_state.sample(chain_length=256, n_discard_per_chain=0)
    original_sampler = source.method_kwargs["vstate_sampler"]
    assert not np.array_equal(host(original_sampler.sampler_state.σ),
                              host(source.state.sampler_state.σ))
    checkpoint = serialization.to_bytes(DynamicsCheckpoint(source))
    serialization.from_bytes(DynamicsCheckpoint(dest), checkpoint)
    assert dest.t == source.t and dest._step_count == source._step_count
    assert dest._proj_counter == source._proj_counter
    assert_state_equal(source.state, dest.state)
    assert_state_equal(source.target_state, dest.target_state)
    assert_live_sampler_equal(source.state, dest.state)
    assert_live_sampler_equal(source.target_state, dest.target_state)
    restored_sampler = dest.method_kwargs["vstate_sampler"]
    assert_state_equal(original_sampler, restored_sampler)
    assert_live_sampler_equal(original_sampler, restored_sampler)
    # NetKet serializes the pre-sampling state when a sample batch is cached,
    # so the first access after restoration must reproduce that cached batch.
    np.testing.assert_array_equal(host(original_sampler.samples),
                                  host(restored_sampler.samples))
    # Once the replayed batch has been consumed, both states should also
    # generate the same subsequent batch after clearing their caches.
    original_sampler.reset()
    restored_sampler.reset()
    np.testing.assert_array_equal(host(original_sampler.samples),
                                  host(restored_sampler.samples))
    assert_state_equal(original_sampler, restored_sampler)
    # Dynamics discards target caches before the next projection. Its next
    # draw must still match the uninterrupted post-cache sampler state.
    source.target_state.reset()
    dest.target_state.reset()
    np.testing.assert_array_equal(host(source.target_state.samples), host(dest.target_state.samples))


def test_legacy_missing_sampler(evolving):
    source = driver(30, evolving)
    dest = driver(40, evolving)
    source.state.sample()
    saved_sampler = serialization.to_bytes(dest.method_kwargs["vstate_sampler"])
    state = serialization.to_state_dict(DynamicsCheckpoint(source))
    del state["vstate_sampler"]
    del state["proj_counter"]
    del state["sampler_cache"]
    dest._proj_counter = 3
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        serialization.from_state_dict(DynamicsCheckpoint(dest), state)
    assert dest._proj_counter == 3
    assert any("lacks the projection counter" in str(w.message) for w in caught)
    assert any("lacks sampler cache metadata" in str(w.message) for w in caught)
    restored_sampler = dest.method_kwargs["vstate_sampler"]
    if evolving:
        assert_state_equal(source.state, restored_sampler)
    else:
        assert serialization.to_bytes(restored_sampler) == saved_sampler


def test_uncached_roundtrip():
    source, dest = driver(50, True), driver(60, True)
    for state in (source.state, source.target_state, source.method_kwargs["vstate_sampler"]):
        state.sample()
        state.reset()
    serialization.from_bytes(DynamicsCheckpoint(dest), serialization.to_bytes(DynamicsCheckpoint(source)))
    for a, b in ((source.state, dest.state), (source.target_state, dest.target_state),
                 (source.method_kwargs["vstate_sampler"], dest.method_kwargs["vstate_sampler"])):
        assert_live_sampler_equal(a, b)
        np.testing.assert_array_equal(host(a.samples), host(b.samples))


for evolving in (False, True):
    test_roundtrip(evolving)
    test_legacy_missing_sampler(evolving)
test_uncached_roundtrip()
print(f"Checkpoint sampler and legacy fallback passed on {len(jax.devices())} device(s)")
