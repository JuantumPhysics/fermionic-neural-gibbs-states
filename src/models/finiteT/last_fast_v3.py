"""Thermofield model with particle-ancilla attention and backflow."""

import flax.linen as nn
from typing import Any, Callable, Sequence, List
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp
import netket as nk
from netket.hilbert import AbstractHilbert
from netket.graph import Graph
from netket.utils.types import DType, NNInitFunc
from einops import rearrange

from src.models.utils import logdetexp_cmplx
from src.models import OneTwoBodyJastrow as OneTwoBodyJastrowOld
from .jastrow_legacy import CategoricalJastrow as CategoricalJastrowOld
from .jastrow import OneTwoBodyJastrow as OneTwoBodyJastrowNew
from .jastrow import CategoricalJastrow as CategoricalJastrowNew
from .main import DeepFFNN
from src.utils import safe_log, reim_to_complex_array, dtype_double
from src.models.custom_vit import CustomViT, FMHA, get_translations_from_0
from src.models.custom_self_att import CustomSelfAttention

# Shared model components.
from .shared import (
    softabs, log_cmplx, log_sinhp1, pos_floor_param,
    split_to_int, get_distances_integers,
    minimal_displacements_and_distances_mod,
    binary_to_int, join_encodings, concat_broadcast_last_axis,
    GatedFusion, copy_subsectors,
    small_normal, small_variance_scaling,
    LayerScale, NormAndScale,
    # sub-blocks used inside BiMHA (unchanged)
    _ProjInputBlock, _HeadProjBlock, _OutProjBlock,
    # BiMHA is unchanged (cross-branch swap makes batch-concat unsafe there)
    BiMHA,
    # CombineFinalNodeInfo and PhiPairOrbitalsDet are unchanged
    CombineFinalNodeInfo,
    PhiPairOrbitalsDet, take_block_diag, _split,
)


# =============================================================================
# Optimization 1c: InterAttModel with hidden_dim*2 instead of hidden_dim*4
# =============================================================================

class InterAttModel(nn.Module):
    """Symmetric inter-attention on particle-ancilla edge features."""
    graph: nk.graph.Graph
    hidden_dim: int = 16
    activation: Callable = jax.nn.gelu
    n_heads: int = 2
    param_dtype: DType = jnp.float64
    combine_all_pa: bool = True

    @nn.compact
    def __call__(self, node_p, node_a, edge_pa):
        batch_size = node_p.shape[0]

        if self.combine_all_pa:
            node_p, node_a = BiMHA(
                self.graph,
                hidden_dim=self.hidden_dim,
                activation=self.activation,
                n_heads=self.n_heads,
                param_dtype=self.param_dtype,
            )(node_p, node_a)
        else:
            ProjVM = nn.vmap(
                _ProjInputBlock,
                variable_axes={'params': None},
                split_rngs={'params': False},
                in_axes=0, out_axes=0,
            )
            stacked = jnp.stack([node_p, node_a], axis=0)
            stacked = ProjVM(self.hidden_dim, self.param_dtype, name="InputProj")(stacked)
            node_p, node_a = stacked[0], stacked[1]

        pos_int = np.rint(self.graph.positions).astype(np.int64)
        Nvecs, distv, _, _ = get_distances_integers(pos_int, self.graph.extent, absv=True)
        alpha_emb = nn.Embed(
            Nvecs,
            self.hidden_dim,
            param_dtype=self.param_dtype,
            embedding_init=jax.nn.initializers.normal(),
            name="MaskPAadd",
        )
        alpha = 1 + alpha_emb(distv)                                    # (N, N, D)
        alpha = jnp.broadcast_to(alpha, (batch_size, *alpha.shape))     # (B, N, N, D)

        e_pa = (node_p[:, :, None, :] + node_a[:, None, :, :]) * alpha
        e_pa = nn.LayerNorm(param_dtype=self.param_dtype)(e_pa)
        e_pa = jnp.concatenate([edge_pa, e_pa], axis=-1)

        # --- 1c: hidden_dim*2 instead of hidden_dim*4 ---
        comb = nn.Sequential([
            nn.Dense(self.hidden_dim * 2, param_dtype=self.param_dtype),
            self.activation,
            nn.Dense(
                self.hidden_dim,
                kernel_init=small_variance_scaling(scale=1e-2),
                param_dtype=self.param_dtype,
            ),
        ], name="OutputProj")
        edge_pa = edge_pa + comb(e_pa)
        return edge_pa


# =============================================================================
# Optimization 1a: PAAttention with batch-concat intra-attention
# =============================================================================

class PAAttention(nn.Module):
    """Graph-aware particle-ancilla attention stack."""
    graph: nk.graph.Graph
    hidden_dim: int = 16
    n_heads: int = 2
    n_layers: int = 1
    use_qk: bool = False
    use_edge_int: bool = True
    param_dtype: DType = jnp.float64

    @nn.compact
    def __call__(self, node_P, node_A, edge_PA):
        assert node_P.ndim == 3
        assert node_P.shape == node_A.shape
        assert edge_PA.ndim == 4
        assert node_P.shape[0] == edge_PA.shape[0]
        assert node_P.shape[1] == edge_PA.shape[1], (
            f"{node_P.shape} vs {edge_PA.shape}"
        )
        assert edge_PA.shape[1] == edge_PA.shape[2]
        assert edge_PA.shape[-1] == node_P.shape[-1]
        assert node_P.shape[-1] == self.hidden_dim

        batch_size = node_P.shape[0]
        AttCls = CustomSelfAttention if self.use_qk else CustomViT

        for il in range(self.n_layers):

            # --- 1a: intra-attention on P and A via batch concatenation ---
            #
            # We create ONE attention module (shared weights for both P and A).
            # Concatenate P and A along the batch axis → (2B, N, D).
            # Apply attention → (2B, N, D).
            # Split back to (B, N, D) each.
            #
            # The Flax parameter tree is identical to the vmapped version
            # because vmap with variable_axes={'params': None} stores params
            # with the same shape as a direct (unvmapped) call.
            # Flax modules don't accept **kwargs, so branch explicitly.
            # CustomViT gets ffn_mult=2; CustomSelfAttention has its own FFN size.
            if self.use_qk:
                intra_att_fn = CustomSelfAttention(
                    graph=self.graph,
                    hidden_dim=self.hidden_dim,
                    n_heads=self.n_heads,
                    n_layers=1,
                    embed=False,
                    unembed=False,
                    transl_inv=True,
                    param_dtype=self.param_dtype,
                    name=f"IntraAtt{il}",
                )
            else:
                intra_att_fn = CustomViT(
                    graph=self.graph,
                    hidden_dim=self.hidden_dim,
                    n_heads=self.n_heads,
                    n_layers=1,
                    embed=False,
                    unembed=False,
                    transl_inv=True,
                    ffn_mult=2,   # halve FFN intermediate width vs. default *4
                    param_dtype=self.param_dtype,
                    name=f"IntraAtt{il}",
                )
            # Concatenate along batch axis: (2B, N, D)
            tiled = jnp.concatenate([node_P, node_A], axis=0)
            tiled_out = intra_att_fn(tiled)  # (2B, N, D)
            node_P = tiled_out[:batch_size]  # (B, N, D)
            node_A = tiled_out[batch_size:]  # (B, N, D)

            # Inter-attention on P-A edges (unchanged; uses local InterAttModel
            # which has the 1c width reduction)
            if self.use_edge_int:
                inter_att_fn = InterAttModel(
                    self.graph,
                    hidden_dim=self.hidden_dim,
                    param_dtype=self.param_dtype,
                    name=f"InterAttPA{il}",
                )
                edge_PA = inter_att_fn(node_P, node_A, edge_PA)

        return node_P, node_A, edge_PA


# =============================================================================
# Thermofield state.
# =============================================================================

class TFDStateLastOptimized(nn.Module):
    """Thermofield neural state with configurable backflow and Jastrow."""
    hilbert: AbstractHilbert
    graph: Graph
    n_layers: int = 1
    n_layers_orbs: int = 1
    hidden_dim: int = 8
    output_dim_orbs: int = 4
    n_heads: int = 2
    use_vit: bool = True
    use_bf: bool = True
    use_j: bool = True
    n_det: int = 1
    use_qk: bool = False
    small_det: bool = False
    orb_per_spin: bool = True
    pair_matrix_init: jax.Array = jax.nn.initializers.normal(1e-2)
    prefac_init: Callable = jax.nn.initializers.ones
    param_dtype: DType = jnp.float64
    output_activation: Callable = nk.nn.log_cosh
    include_pos: bool = True
    new_jast: bool = False
    use_edge_int: bool = True

    @nn.compact
    def __call__(self, occ_d):
        r"""Input is set of occupation numbers."""
        occ_d = jnp.rint(occ_d).astype(jnp.int8)
        occ_d = occ_d.reshape(-1, occ_d.shape[-1])
        batch_size = occ_d.shape[0]
        n_modes = self.hilbert.size
        n_sites = self.graph.n_nodes
        n_fermions = self.hilbert.n_fermions
        n_fermions_per_spin = self.hilbert.n_fermions_per_spin
        hi_d = nk.hilbert.DoubledHilbert(self.hilbert)
        assert occ_d.shape[-1] == hi_d.size
        n_spin_subsectors = self.hilbert.n_spin_subsectors
        occ_P, occ_A = jnp.split(occ_d, 2, axis=-1)

        @partial(jax.vmap, in_axes=(0, 0, 0), out_axes=0)
        def _select_matrix(M_x, occ_ph_x, occ_tf_x):
            assert M_x.shape[:2] == (n_modes, n_modes)
            assert occ_ph_x.shape == (n_modes,)
            assert occ_tf_x.shape == (n_modes,)
            idxs_ph = jnp.where(occ_ph_x == 1, size=n_fermions)[0]
            idxs_tf = jnp.where(occ_tf_x == 1, size=n_fermions)[0]
            M_x = M_x[idxs_ph, :][:, idxs_tf]
            return M_x

        pos = np.rint(self.graph.positions).astype(int)
        _, rij = minimal_displacements_and_distances_mod(pos, self.graph.extent)
        rij = jnp.asarray(rij)
        rij = copy_subsectors(rij, n_spin_subsectors, axis1=-2, axis2=-1)
        rij = jnp.broadcast_to(rij, (batch_size, n_modes, n_modes))
        rij_sel = _select_matrix(rij, occ_P, occ_A)

        # prefac
        if self.prefac_init is None:
            prefac_nmf = 1
        else:
            prefac_nmf = self.param(
                "prefac_nmf", self.prefac_init, (), self.param_dtype
            )

        # ---- local encoding ----
        VencP = []
        VencA = []
        EencPA = []

        site_int_P, n_site_ints = split_to_int(occ_P, n_spin_subsectors)
        site_int_A, _ = split_to_int(occ_A, n_spin_subsectors)
        site_encoder = nn.Embed(
            n_site_ints, self.hidden_dim,
            param_dtype=self.param_dtype, name="EmbedSite",
        )
        site_enc_P = site_encoder(site_int_P)
        site_enc_A = site_encoder(site_int_A)
        VencP.append(site_enc_P)
        VencA.append(site_enc_A)
        if self.include_pos:
            pos_enc = nn.Embed(
                n_sites, self.hidden_dim,
                param_dtype=self.param_dtype, name="EmbedPos",
            )(jnp.arange(n_sites))
            VencP.append(pos_enc)
            VencA.append(pos_enc)

        # inter relative encodings
        Nvecs, distv, Nnorms, distn = get_distances_integers(
            pos, self.graph.extent, absv=True
        )
        distv = jnp.asarray(distv)
        distn = jnp.asarray(distn)
        distv_enc = nn.Embed(
            Nvecs, self.hidden_dim, param_dtype=self.param_dtype, name="EmbedDistV"
        )(distv)
        distn_enc = nn.Embed(
            Nnorms, self.hidden_dim, param_dtype=self.param_dtype, name="EmbedDistN"
        )(distn)
        EencPA.append(distv_enc)
        EencPA.append(distn_enc)

        _join_enc = partial(join_encodings, concat=False, param_dtype=self.param_dtype)

        node_P = _join_enc(VencP)
        node_A = _join_enc(VencA)
        edge_PA = _join_enc(EencPA)

        node_P = jnp.broadcast_to(node_P, (batch_size, n_sites, self.hidden_dim))
        node_A = jnp.broadcast_to(node_A, (batch_size, n_sites, self.hidden_dim))
        edge_PA = jnp.broadcast_to(
            edge_PA, (batch_size, n_sites, n_sites, self.hidden_dim)
        )

        node_norm = nn.LayerNorm(param_dtype=self.param_dtype)
        node_P = node_norm(node_P)
        node_A = node_norm(node_A)
        edge_PA = nn.LayerNorm(param_dtype=self.param_dtype)(edge_PA)

        if self.use_bf:
            # uses local PAAttention (opt 1a + 1c via InterAttModel)
            node_P_bf, node_A_bf, edge_bf = PAAttention(
                self.graph,
                hidden_dim=self.hidden_dim,
                n_heads=self.n_heads,
                n_layers=self.n_layers,
                param_dtype=self.param_dtype,
                use_qk=self.use_qk,
                use_edge_int=self.use_edge_int,
            )(node_P, node_A, edge_PA)

            node_norm_bf = NormAndScale(
                init_value=1, param_dtype=self.param_dtype,
                per_channel=True, name="NSNodes",
            )
            node_P += prefac_nmf * node_norm_bf(node_P_bf)
            node_A += prefac_nmf * node_norm_bf(node_A_bf)
            edge_PA += prefac_nmf * NormAndScale(
                init_value=1, param_dtype=self.param_dtype,
                per_channel=True, name="NSEdges",
            )(edge_bf)

        # Combine the final node features.
        edge_PA = CombineFinalNodeInfo(
            self.graph,
            hidden_dim=self.hidden_dim,
            param_dtype=self.param_dtype,
        )(node_P, node_A, edge_PA)
        assert edge_PA.shape[:-1] == (batch_size, n_sites, n_sites)

        node_P = jnp.concatenate([node_P] * n_spin_subsectors, axis=-2)
        node_A = jnp.concatenate([node_A] * n_spin_subsectors, axis=-2)
        edge_PA = copy_subsectors(edge_PA, n_spin_subsectors, axis1=-3, axis2=-2)

        xx = edge_PA
        xx = _select_matrix(xx, occ_P, occ_A)
        assert xx.shape == (batch_size, n_fermions, n_fermions, xx.shape[-1])

        # Construct the pair orbitals.
        logpsi = PhiPairOrbitalsDet(
            self.hilbert,
            self.graph,
            n_layers_orbs=self.n_layers_orbs,
            hidden_dim=self.hidden_dim,
            output_dim_orbs=self.output_dim_orbs,
            small_det=self.small_det,
            param_dtype=self.param_dtype,
            parallel=True,
            n_det=self.n_det,
            output_activation=self.output_activation,
        )(xx, rij_sel=rij_sel)

        assert logpsi.shape == (batch_size,), f"got shape = {logpsi.shape}"

        if self.use_j:
            prefac_j = prefac_nmf
            if self.new_jast:
                j_int = OneTwoBodyJastrowNew(
                    self.hilbert, param_dtype=self.param_dtype, graph=self.graph
                )
            else:
                j_int = OneTwoBodyJastrowOld(
                    self.hilbert, param_dtype=self.param_dtype,
                    minimal=True, graph=self.graph,
                )
            logpsi += prefac_j * j_int(occ_P)
            logpsi += prefac_j * j_int(occ_A).conj()
            if self.new_jast:
                logpsi += prefac_j * CategoricalJastrowNew(
                    self.hilbert, self.graph, param_dtype=self.param_dtype
                )(occ_d)
            else:
                logpsi += prefac_j * CategoricalJastrowOld(
                    self.hilbert, self.graph,
                    param_dtype=self.param_dtype, include_internal=False,
                )(occ_d)

        return logpsi
