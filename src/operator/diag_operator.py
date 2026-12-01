import netket as nk
import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_pytree_node_class
import copy
import warnings
import jax
from functools import partial

from netket.vqs import FullSumState, expect, expect_and_grad, get_local_kernel, get_local_kernel_arguments
import netket.jax as nkjax
from netket.utils import mpi
from netket.stats import Stats, statistics
from netket.vqs import MCState
from netket.operator import AbstractOperator

@register_pytree_node_class
class DiagonalOperator(nk.operator.DiscreteJaxOperator):
    def __init__(self, hilbert=None, operator=None, afun=None):
        self._operator = None
        self._afun = None
        self._dtype = None
        if isinstance(hilbert, AbstractOperator) and operator is None:
            # shuffle, we clearly didn't intend this
            hilbert, operator = None, hilbert            
        if afun is not None:
            assert hilbert is not None, "provide hilbert if afun is given"
            assert operator is None, "provide a single thing"
            self._afun = afun
        elif operator is not None:
            self._operator = operator
            if hilbert is not None:
                if hilbert != operator.hilbert:
                    warnings.warn("mismatching hilbert spaces, taking the one from the operator")
            hilbert = operator.hilbert
        else:
            raise ValueError("provide something") 
        super().__init__(hilbert)
        self._initialized = False
                
    def __repr__(self):
        return f"DiagonalOperator(op={self._operator}, afun={self._afun})"
    
    def operator_string(self):
        return self.__repr__()
        
    def tree_flatten(self):
        self._setup()
        if self._operator is not None:
            array_data_O, struct_data_O = self._operator.tree_flatten()
            array_data = array_data_O
            struct_data = {
                "cls_O" : self._operator.__class__, 
                "struct_data_O" : struct_data_O,
            }
        else:
            array_data = ()
            struct_data = {
                "afun" : self._afun,
            }
        struct_data["hilbert"] = self.hilbert
        struct_data["dtype"] = self._dtype
        return array_data, struct_data

    @classmethod
    def tree_unflatten(cls, struct_data, array_data):
        dtype = struct_data["dtype"]
        hilbert = struct_data["hilbert"]
        operator = None
        afun = None
        if "cls_O" in struct_data.keys():
            # we have an operator
            cls_O = struct_data["cls_O"]
            struct_data_O = struct_data["struct_data_O"]
            array_data_O = array_data
            operator = cls_O.tree_unflatten(struct_data_O, array_data_O)   
        else:
            afun = struct_data["afun"]
            
        obj = cls(hilbert=hilbert, operator=operator, afun=afun)
        obj._dtype = dtype
        obj._initialized = True
        return obj
        
    @property
    def max_conn_size(self) -> int:
        return 1
            
    def _setup(self, force=False):
        if not self._initialized or force:
            if self._operator is not None:
                self._operator._setup(force=force)
                self._dtype = self._operator.dtype
            else:
                # make a dummy
                key = jax.random.PRNGKey(0)
                x = self.hilbert.random_state(key, size=(1,))
                mels = self._afun(x)
                self._dtype = mels.dtype
            self._initialized = True       
      
    @property
    def dtype(self):
        """The dtype of the operator's matrix elements ⟨σ|Ô|σ'⟩."""
        self._setup()
        return self._dtype                

    def get_conn_padded(self, x):
        self._setup()
        if self._operator is not None:
            xp, mels = self._operator.get_conn_padded(x)
            # if we are absolutely (!) sure that the operator is diagonal, then the contirbutions must be diagona, so we add the mels
            if mels.shape[-1] > 1:
                mels = jnp.sum(mels, axis=-1, keepdims=True)
            xp = x[...,None,:]
        else:
            x = x.reshape(-1, x.shape[-1])
            xp = x[:,None,:]
            mels = self._afun(x).reshape(x.shape[0],1)
        return xp, mels
        
#####
# MONTE CARLO
#####

def _diag_kernel(x, O):
    xp, mels = O.get_conn_padded(x)
    assert xp.shape[-2] == 1, f"does not appear to be scalar, got shape == {xp.shape} from samples={x.shape} for operator={O}"
    return mels

@get_local_kernel.dispatch
def get_local_kernel(vstate: MCState, O: DiagonalOperator):
    return _diag_kernel

@get_local_kernel.dispatch
def get_local_kernel(vstate: MCState, O: DiagonalOperator, chunk_size:int):
    return _diag_kernel


@get_local_kernel_arguments.dispatch
def get_local_kernel_arguments(vstate: MCState, O: DiagonalOperator):  # noqa: F811
    return vstate.samples, O

@get_local_kernel_arguments.dispatch
def get_local_kernel_arguments(vstate: MCState, O: DiagonalOperator, chunk_size:int):  # noqa: F811
    return vstate.samples, O

@expect.dispatch
def expect(vstate: MCState, operator: DiagonalOperator, chunk_size: int):
    return expect(vstate, operator) # nu chunking here

@expect.dispatch
def expect(vstate: MCState, operator: DiagonalOperator, chunk_size: None):
    if operator.hilbert != vstate.hilbert:
        raise TypeError("Hilbert spaces should match")

    kernel = get_local_kernel(vstate, operator)
    x, args = get_local_kernel_arguments(vstate, operator)

    return _expect_diag(
        kernel,
        x,
        args,
    )

@partial(jax.jit, static_argnames=("kernel",))
def _expect_diag(kernel, x, kernel_args):
    # no chunking, that would be rediculous
    n_chains = x.shape[0]
    if x.ndim >= 3:
        x = jax.lax.collapse(x, 0, 2)
    mels = kernel(x, kernel_args)
    O_stats = statistics(mels.reshape((n_chains, -1)))
    return O_stats
    