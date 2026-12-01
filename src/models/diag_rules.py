import flax
import numpy as np

from src.utils import printr
from src.models.basic import edge_index

def evolve_exact_diag(vs, operator, op_key, op_dt, show_inner_progress=False, *, minimal, ):
    hilbert = vs.hilbert
    has_spin = hilbert.spin is not None
    n_spin_states = 1 if hilbert.spin is None else 2
    n_nodes = operator.graph.n_nodes
    n_edges = operator.graph.n_edges
    op_type = op_key[0]
    
    if op_type == "Hint":
        u, v = op_key[1], op_key[2]
        params = flax.core.frozen_dict.unfreeze(vs.parameters)
        # exp(-1j*dt*(V or U)*ni*nj)
        if v == u + hilbert.n_orbitals and has_spin: # U can only occur with spin
            if show_inner_progress:
                printr("Doing exact 2 body: U =", operator.U)
            #print_mpi("calling U !",u, v, " --> ", n_nodes)
            W_2b = np.array(params["twob_jastrow"]["W_2b_opp"])
            if minimal: # shortest distance = 0
                n_nodes = operator.graph.n_nodes
                W_2b[0] += 1j*op_dt*operator.U/n_nodes # for all sites up-down interaction (distance=0)
            else:
                W_2b[edge_index(hilbert, u, v, include_diag=True)] += 1j*op_dt*operator.U
            params["twob_jastrow"]["W_2b_opp"] = W_2b

        else: # V interaction, always occurs (same spin)!
            if show_inner_progress:
                printr("Doing exact 2 body: V =", operator.V)
            #print_mpi("calling V!", u, v, " --> ", n_edges, n_spin_states)
            W_2b = np.array(params["twob_jastrow"]["W_2b_same"])
            if has_spin:
                assert W_2b.ndim == 2
                assert W_2b.shape[-1] == n_spin_states
            else:
                assert W_2b.ndim == 1
            if minimal: # shortest distance = 1
                W_2b[0] += 1j*op_dt*operator.V/(n_edges*n_spin_states)
            else:

                # print_mpi("--> edge = ", edge_index(hilbert, u, v, include_diag=False))
                assert W_2b.shape[0] == (n_nodes-1)*n_nodes//2
                if has_spin:
                    spin_idx = u // n_nodes  # v is in the same sector
                    W_2b[edge_index(hilbert, u, v, include_diag=False), spin_idx] += 1j*op_dt*operator.V
                else:
                    W_2b[edge_index(hilbert, u, v, include_diag=False)] += 1j*op_dt*operator.V
            params["twob_jastrow"]["W_2b_same"] = W_2b
        vs.parameters = params
    elif op_type == "Hext":
        raise Exception("has not been checked!")
        if show_inner_progress:
            printr("Doing exact 1 body: V_ext =", operator.V_ext)
        assert len(operator.V_ext) == operator.spin_graph.n_nodes
        u = k[1]
        params = flax.core.frozen_dict.unfreeze(vs.parameters)
        W_1b = np.array(params["twob_jastrow"]["W_1b"])
        if minimal:
            assert W_1b.size == n_spin_states
            W_1b[u] += 1j*op_dt*V_ext[u]/n_spin_states
        else:
            assert W_1b.size == hilbert.size
            W_1b[u] += 1j*op_dt*V_ext[u]
        # exp(-1j*dt*Vext*ni)
        params["twob_jastrow"]["W_1b"] = W_1b
        vs.parameters = params
    else:
        raise Exception(f"cannot find exact propagation rule for type: {op_type}")
    
    return vs