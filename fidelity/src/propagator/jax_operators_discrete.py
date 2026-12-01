import netket as nk
import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_pytree_node_class
import copy

@register_pytree_node_class
class UFromHamiltonianDiscrete(nk.operator.DiscreteJaxOperator):
    def __init__(self, ham, dt=1e-2, order=2):
        self.ham = ham
        self.dt = dt
        self.order = int(order)
        super().__init__(ham.hilbert)
        
    def copy(self):
        return UFromHamiltonianDiscrete(self.ham, dt=copy.copy(self.dt), order=self.order)
        
    def __repr__(self):
        return f"UFromHamiltonianDiscrete(ham={self.ham}, dt={self.dt}, order={self.order})"
    
    def operator_string(self):
        return self.__repr__()
        
    def tree_flatten(self):
        self._setup()
        array_data_H, struct_data_H = self.ham.tree_flatten()
        array_data = (self.dt, array_data_H)
        struct_data = {
            "cls_H" : self.ham.__class__, 
            "struct_data_H" : struct_data_H,
            "order" : self.order,
        }
        return array_data, struct_data

    @classmethod
    def tree_unflatten(cls, struct_data, array_data):
        cls_H = struct_data["cls_H"]
        struct_data_H = struct_data["struct_data_H"]
        order = struct_data["order"]
        dt, array_data_H = array_data        
        H = cls_H.tree_unflatten(struct_data_H, array_data_H)        
        obj = cls(H, dt=dt, order=order)
        return obj
        
    @property
    def max_conn_size(self) -> int:
        # this can be made shorter if the terms are commuting in the hamiltonian,
        # since then A B and B A occur, which are now taken as separate terms
        # also terms like A*A are vanishing for fermions (or anything that contains it)
        return sum(self.ham.max_conn_size**i for i in range(self.order+1))
            
    def _setup(self, force=False):
        if hasattr(self.ham, "_setup"):
            self.ham._setup(force=force)
      
    @property
    def dtype(self):
        """The dtype of the operator's matrix elements ⟨σ|Ô|σ'⟩."""
        return nk.jax.dtype_complex(self.ham.dtype)

    def get_conn_padded(self, x):
        self._setup()
        # we assume that the first one is the diagonal part, and it's always present !
        # 1-i dt H
        assert x.ndim == 2
        x0 = x[:,None,:]
        mels0 = jnp.ones((*x.shape[:-1], 1), dtype=self.dtype)
        xp_list = [x0]    
        mels_list = [mels0]
        
        if self.order > 0:
            xp1, mels1 = self.ham.get_conn_padded(x)
            xp_list.append(xp1)
            mels_list.append(-1j*self.dt*mels1)
            
        if self.order > 1:
            def handle_second_order(xp1, mel1):
                xp2, mels2 = self.ham.get_conn_padded(xp1)
                mels2 *= mel1[:,None]
                return xp2, mels2
            xp2, mels2 = jax.vmap(handle_second_order, in_axes=(-2, -1), out_axes=(-2,-1))(xp1, mels1) # over connected elements
            xp2 = xp2.reshape(x.shape[0], -1, x.shape[-1])
            mels2 = mels2.reshape(x.shape[0], -1)
            xp_list.append(xp2)
            mels_list.append(-0.5*self.dt**2*mels2)
            
        if self.order > 2:
            # can easily reuse the above if needed
            raise NotImplementedError("order > 2 not implemented")

        mels = jnp.concatenate(mels_list, axis=-1).astype(self.dtype)
        xp = jnp.concatenate(xp_list, axis=-2).astype(x.dtype)
        return xp, mels
