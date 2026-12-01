import itertools
import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Sequence, Union, Any

class CircularConv(nn.Module):
    """
    Circular (periodic) convolution for 1D or 2D, implemented via nn.Dense and jnp.roll.

    Attributes:
      features: number of output channels.
      kernel_size: int or sequence of ints for spatial kernel size.
      use_bias: whether to include bias.
      param_dtype: dtype for parameters.
    """
    features: int
    kernel_size: Union[int, Sequence[int]]
    use_bias: bool = True
    param_dtype: Any = jnp.float64

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # x shape: [batch, *spatial_dims, in_channels]
        batch = x.shape[0]
        spatial_shape = x.shape[1:-1]
        in_ch = x.shape[-1]
        spatial_ndim = len(spatial_shape)
        if spatial_ndim not in (1, 2):
            raise ValueError(f"CircularConv only supports 1D or 2D, got {spatial_ndim}D")

        # Normalize kernel_size to tuple
        if isinstance(self.kernel_size, int):
            ks = (self.kernel_size,) * spatial_ndim
        else:
            ks = tuple(self.kernel_size)
        if len(ks) != spatial_ndim:
            raise ValueError("kernel_size must match number of spatial dims")

        # Precompute pad amounts and axes for jnp.roll
        pads = [k // 2 for k in ks]
        axes = tuple(range(1, 1 + spatial_ndim))

        # Generate rolled versions for each offset in kernel window
        rolls = []
        for index in itertools.product(*[range(k) for k in ks]):
            shifts = tuple(-i + p for i, p in zip(index, pads))
            rolled = jnp.roll(x, shift=shifts, axis=axes)
            rolls.append(rolled)

        # Stack into patch dimension after spatial dims
        K = int(jnp.prod(jnp.array(ks)))
        stacked = jnp.stack(rolls, axis=1 + spatial_ndim)
        # Reshape to combine patch and channel dims
        patches = stacked.reshape(batch, *spatial_shape, K * in_ch)

        # Apply local linear map via Dense
        conv = nn.Dense(
            features=self.features,
            use_bias=self.use_bias,
            dtype=self.param_dtype,
        )
        y = conv(patches)
        return y
