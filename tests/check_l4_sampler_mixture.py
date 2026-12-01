#!/usr/bin/env python3
"""Check actual zero-swap L4 Metropolis proposals and Hastings factors.

Use at least 1024 draws; this is a kernel check, not a mixing benchmark.
"""
import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
from src.sampler import DiagonalExchangeRule, PASwapRule
from src.sampler_probabilities import doubled_exchange_probabilities


def main():
    graph = nk.graph.Grid((4, 4), pbc=True)
    hi = nk.hilbert.SpinOrbitalFermions(16, n_fermions=8)
    doubled = nk.hilbert.DoubledHilbert(hi)
    rules = (nk.sampler.rules.ExchangeRule(graph=nk.graph.DoubledGraph(graph)),
             DiagonalExchangeRule(doubled, physical_graph=graph), PASwapRule())
    probabilities = doubled_exchange_probabilities(.2, 0)
    mixture = nk.sampler.rules.MultipleRules(rules, probabilities)
    sampler = nk.sampler.MetropolisSampler(doubled, mixture, n_chains=4096)

    def constant(_variables, x):
        return jnp.zeros(x.shape[:-1])

    state = sampler.init_state(constant, {}, seed=4)
    phys = np.r_[np.ones(8, dtype=np.int8), np.zeros(8, dtype=np.int8)]
    aux = np.asarray([(i // 4) % 2 for i in range(16)], dtype=np.int8)
    initial = np.r_[phys, aux]
    batch = jnp.asarray(np.broadcast_to(initial, (4096, 32)))
    proposal, log_ratio = mixture.transition(sampler, constant, {}, state, jax.random.PRNGKey(7), batch)
    proposal, log_ratio = np.asarray(proposal), np.asarray(log_ratio)
    assert np.array_equal(np.sum(proposal[:, :16], axis=1), np.full(4096, 8))
    assert np.array_equal(np.sum(proposal[:, 16:], axis=1), np.full(4096, 8))
    assert not np.any(np.all(proposal == np.r_[aux, phys], axis=1)), 'zero-weight PA swap was selected'

    edges = np.asarray(graph.edges())
    def counts(x):
        p, q = x[:16], x[16:]
        dp = p[edges[:, 0]] != p[edges[:, 1]]
        dq = q[edges[:, 0]] != q[edges[:, 1]]
        return int(dp.sum() + dq.sum()), int((dp & dq).sum())

    old_single, old_diag = counts(initial)
    seen = set()
    for candidate, correction in zip(proposal, log_ratio):
        changed_p = np.any(candidate[:16] != phys)
        changed_a = np.any(candidate[16:] != aux)
        new_single, new_diag = counts(candidate)
        if changed_p and changed_a:
            expected = np.log(old_diag / new_diag)
            seen.add('diagonal')
        elif changed_p or changed_a:
            expected = np.log(old_single / new_single)
            seen.add('single')
        else:
            expected = 0.0
        # This is log q(reverse)/q(forward); Metropolis uses it to enforce
        # detailed balance against any nonzero target, including the uniform one.
        np.testing.assert_allclose(correction, expected, rtol=1e-6, atol=1e-6)
    assert seen == {'single', 'diagonal'}
    print('4096 L4 proposals preserve sectors, select no swap and have correct Hastings factors')


if __name__ == '__main__':
    main()
