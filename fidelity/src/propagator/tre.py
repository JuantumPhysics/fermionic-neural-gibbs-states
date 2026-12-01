from typing import Optional, Callable, Union
from functools import partial
from numbers import Integral

import numpy as np

import jax
import jax.numpy as jnp

from netket.utils.types import DType, PyTree, Array
import netket.jax as nkjax
from netket.hilbert import AbstractHilbert
from netket.operator import ContinuousOperator, AbstractOperator
from netket.utils import HashableArray
from .jax_operators import UFromHamiltonian

COEFFS = [
    (),
    (1,),
    ((1 + 1j) / 2, (1 - 1j) / 2),
    (
        0.18673085336460016 + 0.4807738845503311j,
        0.18673085336460016 - 0.4807738845503311j,
        0.6265382932707997 + 0j,
    ),
    (
        0.042626656502702476 + 0.39463295317211333j,
        0.042626656502702476 - 0.39463295317211333j,
        0.4573733434972975 + 0.23510048799854277j,
        0.4573733434972975 - 0.23510048799854277j,
    ),
]


class TREGenerator:
    def __init__(self, hilbert: AbstractHilbert, H : AbstractOperator, order: int = 2):
        self.hilbert = hilbert
        if isinstance(H, AbstractOperator):
            op = H.collect()
            self.H = lambda _: op
        else:
            self.H = H
        if isinstance(order, bool) or not isinstance(order, Integral):
            raise ValueError("Taylor-root order must be an integer")
        if not 0 <= order < len(COEFFS):
            raise ValueError(f"Taylor-root order must be between 0 and {len(COEFFS) - 1}")
        self.coeffs = COEFFS[order]
        self.order = order
        
    def __repr__(self):
        return f"TREGenerator(order={self.order})"
        
    def __call__(self, t):
        def _generator(dt=1e-2):
            return self._zigzag_method(t, dt=dt)
        return _generator
    
    @property
    def n_operators(self):
        return len(self.__call__(0.0)())
        
    def _zigzag_method(self, t, dt=1e-2):
        # op_dict = {}
        op_list = []
        Ht = self.H(t)
        for i, ck in enumerate(self.coeffs):
            # (k, (op, op_dag, op_dt))
            # k = ("Hreim", i)
            # The terms below use first-order propagation.
            op = UFromHamiltonian(Ht, dt=ck*dt, order=1)
            # op_dag = UFromHamiltonian(Ht, dt=-ck*dt, order=1)
            # op_dt = dt
            # op_dict[k] = (op, op_dag, op_dt)
            op_list.append(op)
        return op_list
        # return op_dict
            
