import netket.jax as nkjax
from netket.utils.types import DType
from typing import Optional
import jax
import jax.numpy as jnp
import numpy as np

from netket.hilbert import DoubledHilbert
from netket.operator import DiscreteJaxOperator, LocalOperator, AbstractSuperOperator
import netket as nk
from .jax_operators import IdentityOperatorJax, ZeroOperatorJax
from jax.tree_util import register_pytree_node_class

@register_pytree_node_class
class ThermofieldDoubledOperatorJax(DiscreteJaxOperator):
    r""" Implements: op \otimes 1 + (sign)* 1 \otimes op_tf """
    def __init__(self, op, op_tf=None, sign: float=-1, dtype: Optional[DType] = None, coeff_tf: float = 1.0):
        if op_tf is None:
            op_tf = ZeroOperatorJax(op.hilbert)
        super().__init__(DoubledHilbert(op.hilbert)) # no longer using superoperator
        # super().__init__(op.hilbert) # already doubles it (!)
        self._dtype = dtype
        self._op = op
        self._op_tf = op_tf      
        self._coeff_tf = coeff_tf
        self._sign = sign
        self._initialized = False
    
    @property
    def dtype(self):
        return self._dtype
    
    @property
    def is_hermitian(self):
        self._setup()
        return self._op.is_hermitian and self._op_tf.is_hermitian
    
    @property
    def physical_operator(self):
        return self._op
    
    @property
    def thermofield_operator(self):
        return self._op_tf

    @property
    def max_conn_size(self) -> int:
        """The maximum number of non zero ⟨x|O|x'⟩ for every x."""
        self._setup()
        return self._op.max_conn_size + self._op_tf.max_conn_size

    def _setup(self, force=False):
        if not self._initialized:
            self._op._setup()
            self._op_tf._setup()
            self._coeff_tf = jnp.array(self._coeff_tf, dtype=jnp.float64)
            if self._dtype is None:
                self._dtype = jnp.promote_types(self._op.dtype, self._op_tf.dtype)
        self._initialized = True
        
    def _reset_caches(self):
        super()._reset_caches()
        self._initialized = False
    
    def tree_flatten(self):
        self._setup()
        op_data, op_meta = self._op.tree_flatten()
        op_tf_data, op_tf_meta = self._op_tf.tree_flatten()
        data = [op_data, op_tf_data, self._sign, self._coeff_tf]        
        metadata = {
            # "hilbert": self.hilbert,
            "op" : op_meta,
            "op_tf" : op_tf_meta,
            "dtype": self.dtype,
            "op_class" : self._op.__class__,
            "op_tf_class" : self._op_tf.__class__,
        }
        return data, metadata   
    
    
    @classmethod
    def tree_unflatten(cls, metadata, data):
        op_data, op_tf_data, sign, coeff_tf = data
        
        # hi = metadata["hilbert"]
        op_meta = metadata["op"]
        op_tf_meta = metadata["op_tf"]
        dtype = metadata["dtype"]
        op_class = metadata["op_class"]
        op_tf_class = metadata["op_tf_class"]
        
        op = op_class.tree_unflatten(op_meta, op_data)
        op_tf = op_tf_class.tree_unflatten(op_tf_meta, op_tf_data)

        op = cls(op=op, op_tf=op_tf, sign=sign, dtype=dtype, coeff_tf=coeff_tf)
        op._initialized = True
        return op 
    
    def get_conn_padded(self, x):
        self._setup()
        assert x.shape[-1] == self.hilbert.size, f"got {x.shape} for hilbert={self.hilbert}"
        x_1, x_2 = jnp.split(x, 2, axis=-1)
        assert x_1.shape == x_2.shape
        xp_1, mels_1 = self._op.get_conn_padded(x_1)
        xp_1 = combine_xp_x(xp_1, x_2)
        xp_2, mels_2 = self._op_tf.get_conn_padded(x_2)
        xp_2 = combine_xp_x(x_1, xp_2)
        xp = jnp.concatenate([xp_1, xp_2], axis=-2)
        mels = jnp.concatenate([mels_1, self._sign*self._coeff_tf*mels_2], axis=-1) # thermofield gets a minus sign
        assert xp.shape[-1] == self.hilbert.size
        return xp, mels.astype(self.dtype)

@jax.jit
def combine_xp_x(x1, x2):
    if x1.ndim == x2.ndim + 1:
        x2 = x2[..., None,:]
    else:
        x1 = x1[..., None,:]
    assert x1.ndim == x2.ndim
    x1, x2 = jnp.broadcast_arrays(x1, x2)
    assert x1.shape == x2.shape
    return jnp.concatenate([x1, x2], axis=-1)

def work_operator_dense(ham_dense1, ham_dense2):
    eye1 = jnp.eye(ham_dense1.shape[0])
    eye2 = jnp.eye(ham_dense2.shape[0])
    return doubled_hamiltonian_dense(ham_dense1, eye2) - doubled_hamiltonian_dense(eye1, ham_dense2)

@jax.jit
def doubled_hamiltonian_dense(ham_dense1, ham_dense2):
    return jnp.kron(ham_dense1, ham_dense2)
    