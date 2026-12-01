#!/usr/bin/env python3
"""Exact spinful 2x2 Hubbard work reference, NetKet's four-edge convention.

Uses one particle of each spin, free initial H0, U=4 and beta0=beta=0.2.
Intermediate work time is not thermal inverse temperature. No sampling or
variational optimization is involved.
"""
import jax
jax.config.update('jax_enable_x64', True)
import netket as nk
import numpy as np
from scipy.linalg import expm
from src.operator import FermiHubbardJax, ThermofieldDoubledOperatorJax


def energy(a, h):
    return float(np.trace(a.conj().T @ h @ a).real / np.vdot(a, a).real)


def main():
    graph = nk.graph.Grid((2, 2), pbc=True)
    hi = nk.hilbert.SpinOrbitalFermions(4, s=.5, n_fermions_per_spin=(1, 1))
    h0, h1 = [FermiHubbardJax(hi, graph, t=1, U=u, V=None) for u in (0, 4)]
    a, b = np.asarray(h0.to_dense()), np.asarray(h1.to_dense())
    n = len(a)
    work = np.asarray(ThermofieldDoubledOperatorJax(h1, op_tf=h0).to_dense())
    np.testing.assert_allclose(work, np.kron(b, np.eye(n))-np.kron(np.eye(n), a), atol=1e-12)
    initial = expm(-.1*a)
    print('spinful 2x2 Nup=Ndown=1 U=4, beta0=beta=0.2; four distinct edges')
    print('stage,time,energy')
    for t in (0., .025, .05, .075, .1):
        state = expm(-t*b) @ initial @ expm(t*a)
        print(f'work,{t:.3f},{energy(state, b):.12f}')
    # At the work endpoint verify the physical state and energy independently.
    target = expm(-.1*b)
    np.testing.assert_allclose(expm(-.1*b) @ initial @ expm(.1*a), target, atol=1e-12)
    eig = np.linalg.eigvalsh(b)
    weights = np.exp(-.2*eig)
    np.testing.assert_allclose(energy(target,b), eig @ weights/weights.sum(), atol=1e-12)
    for beta in (.2, .3, .5, 1.):
        print(f'cooling,{beta:.3f},{energy(expm(-.5*beta*b), b):.12f}')


if __name__ == '__main__':
    main()
