import netket as nk
import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class

@register_pytree_node_class
class IdentityOperatorJax(nk.operator.DiscreteJaxOperator):
    """Identity operator for the thermofield Hilbert space."""
    def __init__(self, hilbert):
        super().__init__(hilbert)
        self._dtype = jnp.float32
    
    def _setup(self):
        pass       
    
    @property
    def is_hermitian(self) -> bool:
        """Returns true if this operator is hermitian."""
        return True 
    
    def tree_flatten(self):
        self._setup()
        array_data = ()
        struct_data = {
            "hilbert" : self.hilbert,
        }
        return array_data, struct_data
    
    @classmethod
    def tree_unflatten(cls, struct_data, array_data):
        hilbert = struct_data['hilbert']
        obj = cls(hilbert)
        return obj

    @property
    def dtype(self):
        """The dtype of the operator's matrix elements ⟨σ|Ô|σ'⟩."""
        return self._dtype
    
    def get_conn_padded(self, x):
        self._setup()
        x = x.reshape(-1, x.shape[-1])
        xp = x[:,None,:]
        mels = jnp.ones(xp.shape[:-1], dtype=self.dtype)
        return xp, mels
    
@register_pytree_node_class
class ZeroOperatorJax(nk.operator.DiscreteJaxOperator):
    def __init__(self, hilbert):
        super().__init__(hilbert)
        self._dtype = jnp.float32
        
    @property
    def max_conn_size(self):
        return 1
    
    def _setup(self):
        pass       
    
    @property
    def is_hermitian(self) -> bool:
        """Returns true if this operator is hermitian."""
        return True 
    
    def tree_flatten(self):
        self._setup()
        array_data = ()
        struct_data = {
            "hilbert" : self.hilbert,
        }
        return array_data, struct_data
    
    @classmethod
    def tree_unflatten(cls, struct_data, array_data):
        hilbert = struct_data['hilbert']
        obj = cls(hilbert)
        return obj

    @property
    def dtype(self):
        """The dtype of the operator's matrix elements ⟨σ|Ô|σ'⟩."""
        return self._dtype
    
    def get_conn_padded(self, x):
        self._setup()
        x = x.reshape(-1, x.shape[-1])
        xp = x[:,None,:]
        mels = jnp.zeros(xp.shape[:-1], dtype=self.dtype)
        return xp, mels
