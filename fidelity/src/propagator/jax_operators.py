from .jax_operators_continuous import UFromHamiltonianContinuous
from .jax_operators_discrete import UFromHamiltonianDiscrete
from netket.operator import DiscreteOperator

def UFromHamiltonian(ham, **kwargs):
    if isinstance(ham, DiscreteOperator):
        return UFromHamiltonianDiscrete(ham, **kwargs)
    else:
        return UFromHamiltonianContinuous(ham, **kwargs)
