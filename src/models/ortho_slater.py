import flax.linen as nn
import jax.numpy as jnp

from functools import partial

import numpy as np

from netket.hilbert import SpinOrbitalFermions
from netket.utils.types import NNInitFunc, DType
from netket.nn.masked_linear import default_kernel_init
from netket import jax as nkjax
import jax

class Slater2ndOrtho(nn.Module):
    r"""
    A slater determinant ansatz for second-quantised spinless or spin-full
    fermions.

    When working with spin-full fermionic hilbert spaces (where the number of degrees of
    freedom is a multiple of the number of orbitals) :class:`~netket.models.Slater2nd`
    may behave in 3 different ways, depending on some flags.  Those modes differ by how
    the orbitals are represented.

    The more restrictions we impose, the lower the number of parameters,
    the higher the number of imposed symmetries, but the expressivity will be worse and it will
    be less likely to attain accurate ground-state energies.

    Those options are summarised in this table, while the details are discussed below.

    =================  =====================================================================  =============================================
    Hartree Fock type  Number of Parameters                                                   Options
    =================  =====================================================================  =============================================
    Generalized        :math:`n_{\mathrm{M}} \times n_{\mathrm{f}}`                           :code:`generalized = True`
    Unrestricted       :math:`n_{\mathrm{S}} \times n_{\mathrm{L}} \times n_{\textrm{f, s}}`  :code:`generalized=False, restricted=False`
    Restricted         :math:`n_{\mathrm{L}} \times n_{\textrm{f, s}}`                        :code:`generalized=False, restricted=True`
    =================  =====================================================================  =============================================


    Where we use :math:`n_{\textrm{M}}` to denote the number of fermionic modes, :math:`n_{\textrm{L}}`
    the number of spatial orbitals, and :math:`n_{\textrm{S}}` the number of spin states. The number
    of fermions is denoted :math:`n_{\mathrm{f}}`, or :math:`n_{\textrm{f}, \alpha}` for the number of
    fermions in a given spin sector :math:`\alpha`. We assume the same number of fermions in each spin
    sector for simplicity.


    Details about different hartree Fock types
    ==========================================

    Assume we introduce a set of orbitals :math:`\phi_\mu(r, s)` with orbital index :math:`\mu`.

    - **Generalized Hartree-Fock** (:code:`generalized = True`) is the most general case
      where we impose no restrictions. In particular, we do not restrict the orbitals
      to have definite spin or orbital quantum numbers.
      The total number of parameters is :math:`n_{\mathrm{M}} \times n_{\mathrm{f}}`. Hence,
      any fermion can occupy any of the fermionic modes.
    - **Hartree-Fock (Spin-Conserving)** (:code:`[generalized=False,] restricted=True/False`).
      Most physical Hamiltonians are spin conserving, and hence we can impose it also on the
      wave-function. In this case, we separate the orbital index :math:`\mu \to (l, \alpha)` into
      a spin and spatial orbital part: :math:`\phi_\mu(r, s)=\varphi_{l,\alpha}(r) \chi_{\alpha}(s)`.
      Here, :math:`l` and :math:`\alpha` indicate the orbital and spin quantum numbers associated
      with the orbital, and :math:`(r, s)` are the position vector and spin quantum number at which
      we aim to evaluate the orbital (i.e. properties of a given fermion). Furthermore,
      :math:`\varphi_{l,\alpha}(r)` is the spatial orbital at position :math:`r`, and and
      :math:`\chi_\alpha(s)` the spin part.

      - **Unrestricted Hartree Fock (UHF)** (:code:`[generalized=False,] restricted=False`),
        the orbitals can have a different spatial
        orbital :math:`\varphi` for different spin states. Since e.g. the up
        spin fermions cannot occupy the down spin orbitals and vice versa, the Slater matrix becomes block
        diagonal. This allows us to write the determinant as a product of determinants of the two spin sectors.
        The total number of parameters is :math:`n_{\mathrm{S}} \times n_{\mathrm{L}} \times n_{\textrm{f, s}}`. For
        more information, see
        `Wikipedia: Unrestricted Hartree-Fock <https://en.wikipedia.org/wiki/Unrestricted_Hartree%E2%80%93Fock>`_
      - **Restricted Hartree-Fock (RHF)** (:code:`[generalized=False, restricted=True]`), which assumes
        that different spin states have the same spatial orbitals
        in :math:`\phi_\mu(r, s)=\varphi_l(r) \chi_\alpha(s)`, and hence :math:`\varphi_l` only depends
        on the spatial orbital index :math:`l`. The number of
        parameters now reduces to :math:`n_{\mathrm{L}} \times n_{\textrm{f, s}}`.

    """

    hilbert: SpinOrbitalFermions
    """The Hilbert space upon which this ansatz is defined. Used to determine the number of orbitals
    and spin subspectors."""

    generalized: bool = True
    """Uses Generalized Hartree-Fock if True (defaults to `False`, corresponding to the
    standard spin-conserving Hartree-Fock).
    """

    restricted: bool = False
    """Flag to select the restricted- or unrestricted- Hartree Fock orbitals
    (Defaults to restricted).

    This flag is ignored if :code:`generalized=True`.

    - If restricted, only one set of orbitals are parametrised, and they are
      used for all spin subsectors. This only works if every spin subsector
      holds the same number of fermions.
    - If unrestricted, a different set of orbitals are parametrised and used
      for each spin subsector.
    """

    kernel_init: NNInitFunc = jax.nn.initializers.normal()
    """Initializer for the orbital parameters."""

    param_dtype: DType = float
    """Dtype of the orbital amplitudes."""

    def __post_init__(self):
        if not isinstance(self.hilbert, SpinOrbitalFermions):
            raise TypeError(
                "Slater2nd only supports 2nd quantised fermionic hilbert spaces."
            )
        if self.hilbert.n_fermions is None:
            raise TypeError(
                "Slater2nd only supports hilbert spaces with a "
                "fixed number of fermions."
            )
        if self.restricted:
            if not all(
                np.equal(
                    self.hilbert.n_fermions_per_spin,
                    self.hilbert.n_fermions_per_spin[0],
                )
            ):
                raise ValueError(
                    "Restricted Hartree Fock only makes sense for spaces with "
                    "same number of fermions on every subspace."
                )
        super().__post_init__()

    def setup(self):
        # Every determinant is a matrix of shape (n_orbitals, n_fermions_i) where
        # n_fermions_i is the number of fermions in the i-th spin sector.
        if self.generalized:
            N = self.hilbert.size
            self.Hflat = self.param(
                "Hflat",
                self.kernel_init,
                (n_flat_params(N),),
                self.param_dtype,
            )
        else:
            if self.restricted:
                raise NotImplementedError("TODO")
                M = self.param(
                    "M",
                    self.kernel_init,
                    (self.hilbert.n_orbitals, self.hilbert.n_fermions_per_spin[0]),
                    self.param_dtype,
                )

                self.orbitals = [M for _ in self.hilbert.n_fermions_per_spin]
            else:
                N = self.hilbert.n_orbitals
                self.Hflat = [self.param(
                    f"Hflat_{i}",
                    self.kernel_init,
                    (n_flat_params(N),),
                    self.param_dtype,
                ) for i in range(self.hilbert.n_spin_subsectors)]



    def __call__(self, n):
        """
        Assumes inputs are strings of 0,1 that specify which orbitals are occupied.
        Spin sectors are assumed to follow the SpinOrbitalFermion's factorisation,
        meaning that the first `n_orbitals` entries correspond to sector -1, the
        second `n_orbitals` correspond to 0 ... etc.
        """
        if not n.shape[-1] == self.hilbert.size:
            raise ValueError(
                f"Dimension mismatch. Expected samples with {self.hilbert.size} "
                f"degrees of freedom, but got a sample of shape {n.shape} ({n.shape[-1]} dof)."
            )
        if not jnp.issubdtype(n, int):
            n = jnp.isclose(n, 1)

        @partial(jnp.vectorize, signature="(n)->()")
        def log_sd(n):
            # Find the positions of the occupied sites
            R = n.nonzero(size=self.hilbert.n_fermions)[0]
            log_det_sum = 0
            i_start = 0

            if self.generalized:
                # extract Nf x Nf submatrix
                N = self.hilbert.size
                M = flat_hermitian_to_unitary(self.Hflat, N)
                M = M[:, :self.hilbert.n_fermions] # netket convention
                A_i = M[R, :]
                log_det_sum = nkjax.logdet_cmplx(A_i)
            else:
                N = self.hilbert.n_orbitals
                M = [flat_hermitian_to_unitary(H, N) for H in self.Hflat] 
                for i, (n_fermions_i, M_i) in enumerate(
                    zip(self.hilbert.n_fermions_per_spin, M)
                ):
                    if n_fermions_i == 0:
                        continue
                    # convert global orbital positions to spin-sector-local positions
                    R_i = (
                        R[i_start : i_start + n_fermions_i]
                        - i * self.hilbert.n_orbitals
                    )
                    # extract the corresponding Nf x Nf submatrix
                    M_i = M_i[:, :n_fermions_i] # netket convention
                    A_i = M_i[R_i]

                    log_det_sum = log_det_sum + nkjax.logdet_cmplx(A_i)
                    i_start += n_fermions_i

            return log_det_sum

        return log_sd(n)


def n_flat_params(N):
    return jnp.triu_indices(N, k=0)[0].size

def flat_hermitian_to_unitary(Hflat, N, use_jnp=True):
    triu_idxs = jnp.triu_indices(N, k=0)
    assert Hflat.shape[-1] == triu_idxs[0].size
    M = jnp.zeros((N, N), dtype=Hflat.dtype)
    M = M.at[triu_idxs].set(Hflat)
    M = M + M.conj().T # make hermitian
    if use_jnp:
        M = jax.scipy.linalg.expm(1j*M)
    else:
        import scipy
        M = scipy.linalg.expm(1j*M)
    return M