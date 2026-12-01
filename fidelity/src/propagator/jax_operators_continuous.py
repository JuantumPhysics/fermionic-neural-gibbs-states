from netket.utils.types import DType, PyTree, Array, Callable
from netket.operator import ContinuousOperator


class UFromHamiltonianContinuous(ContinuousOperator):
    def __init__(self, ham, dt=1e-2, order=1):
        super().__init__(ham.hilbert)
        self.ham = ham
        self.dt = dt
        
    @property
    def dtype(self) -> DType:
        return self.ham.dtype

    def _expect_kernel(
        self, logpsi: Callable, params: PyTree, x: Array, data: PyTree | None
    ):
        dt, H_data = data
        ham_kernel = self.ham._expect_kernel(logpsi, params, x, H_data)
        return 1 - 1j*dt*ham_kernel

    def _pack_arguments(self) -> PyTree | None:
        return (self.dt, self.ham._pack_arguments())

    def _attrs(self):
        return self.ham._pack_arguments()