import netket.experimental as nkx
from tqdm import tqdm
from collections import defaultdict
import scipy
import numpy as np
import jax.numpy as jnp
import netket as nk
import jax
from functools import partial
from netket.stats import statistics, Stats
import pandas as pd
from netket.utils import mpi

def number_op(hilbert, dtype=None):
    def _n(pos, sz=None):
        return nk.operator.fermion.number(hilbert, pos, sz=sz, dtype=dtype).to_jax_operator()
    return _n

def spinz_op(hilbert, dtype=None):
    n = number_op(hilbert, dtype=dtype)
    def _sz(pos):
        return 0.5*(n(pos, sz=+1) - n(pos, sz=-1))
    return _sz

def hop_op(hilbert, hc=False, dtype=None):
    def _h(u, v, sz=None):
        out = nk.operator.fermion.create(hilbert, u, sz=sz, dtype=dtype) * \
            nk.operator.fermion.destroy(hilbert, v, sz=sz, dtype=dtype) 
        if hc:
            out += nk.operator.fermion.create(hilbert, v, sz=sz, dtype=dtype) * \
                nk.operator.fermion.destroy(hilbert, u, sz=sz, dtype=dtype)
        return out.to_jax_operator()
    return _h

def doublon_op(hilbert, dtype=None):
    def _n(pos):
        return (
            nk.operator.fermion.number(hilbert, pos, sz=+1, dtype=dtype) * 
            nk.operator.fermion.number(hilbert, pos, sz=-1, dtype=dtype) ).to_jax_operator()
    return _n


def average_Sz_correlation(hilbert, graph, dtype=None):
    """ Not around u = 0, but averaged over translations """
    """ Around u = 0 """
    Sz = spinz_op(hilbert, dtype=dtype)
    nodes = graph.nodes()
    if hilbert.spin is None:
        raise Exception("spin correlations cannot be computed for spinless hilbert spaces")

    u = 0
    obs = defaultdict(float)
    positions = np.rint(graph.positions).astype(int)
    for u in nodes:
        for v in nodes:
            op = Sz(u)*Sz(v)
            d = (positions[u,:] - positions[v,:]).tolist()
            s = "_".join([str(di) for di in d])
            s = f"SzSz_d_{s}"
            obs[s] = obs[s] + op
    return obs        

def Sz_correlations(hilbert, graph, dtype=None):
    """ Around u = 0 """
    Sz = spinz_op(hilbert, dtype=dtype)
    nodes = graph.nodes()
    if hilbert.spin is None:
        raise Exception("spin correlations cannot be computed for spinless hilbert spaces")
    # take u=0 as the central node
    u = 0
    obs = {}
    for v in nodes:
        op = Sz(u)*Sz(v)
        obs[f"Sz{u}_Sz{v}"] = op
    return obs        

def average_density_correlations(hilbert, graph, dtype=None):
    """ ON DIFFERENT EDGES """
    n_op = number_op(hilbert, dtype=dtype)
    edges = graph.edges()
    nodes = graph.nodes()
    if hilbert.spin is None:
        op = 0.
        for u, v in edges:
            op = op + n_op(u)*n_op(v)
        return {f"nne": op*(1/len(edges))}
    else:
        op_d = 0.
        op_u = 0.
        op_ud = 0.
        op_ud2 = 0.
        for u, v in edges:
            op_d = op_d + n_op(u, sz=-1)*n_op(v, sz=-1)
            op_u = op_u + n_op(u, sz=+1)*n_op(v, sz=+1)
            op_ud = op_ud + n_op(u, sz=+1)*n_op(v, sz=-1)
        for u in nodes:
            op_ud2 = op_ud2 + n_op(u, sz=+1)*n_op(u, sz=-1)
        obs = {
            "nn_d" : op_d*(1/len(edges)),
            "nn_u" : op_u*(1/len(edges)),
            "nne_ud" : op_ud*(1/len(edges)),
            "nnv_ud" : op_ud2*(1/len(nodes))
        }        
        return obs

def average_site_occupation(hilbert, graph, dtype=None):
    n_op = number_op(hilbert, dtype=dtype)
    positions = graph.nodes()
    if hilbert.spin is None:
        op = 0.
        for u in positions:
            op = op + n_op(u)
        return {f"n": op} # useless operator (!!!)
    else:
        op_d = 0.
        op_u = 0.
        for u in positions:
            op_d = op_d + n_op(u, sz=-1)
            op_u = op_u + n_op(u, sz=+1)
        Nav = 1/len(positions)
        obs = {
            "n_d" : op_d*Nav,
            "n_u" : op_u*Nav,
            "n" : (op_d + op_u)*(Nav),
        }        
        return obs

def site_occupations(hilbert, graph, pos=None, sz='ud', dtype=None):
    n_op = number_op(hilbert, dtype=dtype)
    d_op = doublon_op(hilbert, dtype=dtype)
    spins = list(sz)
    positions = graph.nodes() if pos is None else (pos,)

    if hilbert.spin is None:
        return {f"n{u}": n_op(u)for u in positions}   
    else:
        obs_up = {f"n{u}_u": n_op(u, +1)
                for u in positions} if 'u' in spins else {}
        obs_down = {f"n{u}_d": n_op(u, -1)
                    for u in positions} if 'd' in spins else {}
        obs_double = {f"n{u}_Doublon": d_op(u) for u in positions}
        obs = {**obs_up, **obs_down, **obs_double}
        return obs

def density_correlations(hilbert, graph, edge=None, sz='ud', dtype=None):
    n_op = number_op(hilbert, dtype=dtype)
    spins = list(sz)
    edges = graph.edges() if edge is None else (edge,)

    if hilbert.spin is None:
        return {f"nn{u}-{v}": n_op(u)*n_op(v) for u, v in edges}
    else:
        obs_up = {f"nn{u}-{v}_u": n_op(u, +1)*n_op(v, +1)
                for u, v in edges} if 'u' in spins else {}
        obs_down = {f"nn{u}-{v}_d": n_op(u, -1)*n_op(v, -1)
                    for u, v in edges} if 'd' in spins else {}
        obs = {**obs_up, **obs_down}
        return obs

def spin_correlations(hilbert, graph, pos=None, dtype=None):
    if hilbert.spin is None:
        raise Exception("spin correlations cannot be computed for spinless hilbert spaces")
    n_op = number_op(hilbert, dtype=dtype)
    positions = graph.nodes() if pos is None else (pos,)
    obs = {f"nn{u}_ud":n_op(u, sz=+1)*n_op(u, sz=-1) for u in positions}
    return obs

def hopping_correlations(hilbert, graph, edge=None, sz='ud', dtype=None):
    h_op = hop_op(hilbert, hc=True, dtype=dtype)
    spins = list(sz)
    edges = graph.edges() if edge is None else (edge,)

    if hilbert.spin is None:
        return {f"h{u}-{v}": h_op(u, v) for u, v in edges}
    else:
        obs_up = {f"h{u}-{v}_u": h_op(u, v, +1)
                for u, v in edges} if 'u' in spins else {}
        obs_down = {f"h{u}-{v}_d": h_op(u, v, -1)
                    for u, v in edges} if 'd' in spins else {}
        obs = {**obs_up, **obs_down}
        return obs

def compute_exact_tevo_observables(ham, times, observables, vs_init):
    assert isinstance(observables, dict), f"got {type(observables)}"

    ham_mat = ham.to_sparse()
    if isinstance(vs_init, (np.ndarray, jnp.ndarray)):
        init_state = vs_init  # normalize_vector_state(vs_init)
    else:
        init_state = vs_init.to_array(normalize=True)
    init_state = init_state.reshape(-1, 1)
    # init_state = scipy.sparse.csr_matrix(init_state)
    obs_mats = {k: obs.to_sparse().tocsc() for k, obs in observables.items()}
    tevo_exact = defaultdict(list)
    for t in tqdm(times):
        exact_tevo_op = scipy.sparse.linalg.expm(-1j*t*ham_mat)
        exact_state = exact_tevo_op.dot(init_state)

        for k, obs_mat in obs_mats.items():
            obs_exact_t = exact_state.conj().T.dot(obs_mat.dot(exact_state))
            tevo_exact[k].append(obs_exact_t.flatten()[0])

    return dict(tevo_exact)

def _get_complex_data(data):
    return np.array(data["Mean"]['real']) + \
        1j*np.array(data["Mean"]['imag'])

def _make_data(iters, cdata, with_mean=False):
    d = {
        'iters' : list(iters) 
    }
    if with_mean:
        d['Mean'] = {"real": list(cdata.real), "imag": list(cdata.imag)}
    else:
        d['value'] = cdata
    return d

def compute_charge_spin_density(sites, data):
    charge_data = {}
    spin_data = {}
    for site in sites:
        nup_data = data[f'n{site}_u']
        ndown_data = data[f'n{site}_d']
        times = nup_data['iters']
        nup = _get_complex_data(nup_data)
        ndown = _get_complex_data(ndown_data)
        
        charge = _make_data(times, nup + ndown)
        spin = _make_data(times, nup - ndown)

        charge_data[f"charge{site}"] = charge
        spin_data[f"spin{site}"] = spin
    return {**charge_data, **spin_data}

def compute_betas(times, energies, variances):
    #print(times.shape, energies.shape, variances.shape)
    dt = times[1] - times[0]
    deriv = (energies[1:] - energies[:-1])/dt
    beta_est = -np.cumsum(dt*deriv/variances)
    return beta_est

def von_neumann_entropy(state_vec, normalize=True):
    state_vec = state_vec.reshape(-1, 1)
    if normalize:
        state_vec /= np.linalg.norm(state_vec)
    rho = state_vec @ state_vec.conj().T
    eigvals = np.linalg.eigvalsh(rho)
    eigvals = eigvals.astype(complex)
    entr = np.sum(-eigvals*np.log(eigvals))
    return entr.real

def callback_extra_observables(step_nr, log_dict, driver):
    out = compute_extra_observables(driver.state)
    for k, v in out.items():
        log_dict[k] = v
    return True

def compute_extra_observables(vstate):
    samples = vstate.samples
    assert vstate.hilbert.n_spins_subsectors == 2
    nup, ndn = vstate.hilbert.n_fermions_per_spin
    n_chains = samples.shape[0]
    n_sites = vstate.hilbert.n_orbitals
    delta = (nup+ndn)/n_sites - 1 # half filling = 0, holes < 0
    out = _compute_extra_observables(samples, delta, n_chains)
    out["delta"] = delta
    return out
    
@jax.jit
def _compute_extra_observables(samples, *, pdf=None, n_chains):
    samples = samples.reshape(-1, samples.shape[-1])
    xup, xdn = jnp.split(samples, 2, axis=-1)
    n_sites = xup.shape[-1]
    Sz = (xup - xdn)*0.5
    
    # some extra ones
    hole_op = (1 - xup)*(1 - xdn)
    singlon_op = xup - xdn - 2*xup*xdn
    doublon_op = xup*xdn
    # dopant_op = jnp.where(delta < 0, hole_op, doublon_op)
    
    expval = partial(_expect_value, pdf=pdf, n_chains=n_chains)
    obs = {
        **{f"FH_Sz{i}":expval(Sz[:,i]) for i in range(n_sites)},
        **{f"FH_singlon{i}":expval(singlon_op[:,i]) for i in range(n_sites)},
        **{f"FH_doublon_op{i}":expval(doublon_op[:,i]) for i in range(n_sites)},
        **{f"FH_hole_op{i}":expval(hole_op[:,i]) for i in range(n_sites)},
    }
    return obs
    
    
@partial(jax.jit, static_argnames=("n_chains",))
def _expect_value(values, pdf=None, n_chains=None):
    if pdf is None:
        return statistics(values.reshape(n_chains,-1))
    else:
        mean = jnp.sum(pdf*values)
        variance = jnp.sum(pdf*jnp.abs(values)**2) - jnp.abs(mean)**2
        return Stats(
            mean=mean, 
            error_of_mean=0.0, 
            variance=variance
        )
        
    
        
        
        

# # computes more than one stats object, returns a dict
# def compute_spin_correlation_functions(vstate, graph):
#     samples = vstate.samples
#     assert vstate.hilbert.n_spins_subsectors == 2
#     nup, ndn = vstate.hilbert.n_fermions_per_spin
#     return _compute_spin_correlation_functions(samples, graph, nup=nup, ndn=ndn)    

# def vec_to_string(vec, sep="~", n_sign=0):
#     out = [f"{x:.10}" for x in vec]
#     if n_sign == 0:
#         out = [x[:-11] for x in vec]
#     else:
#         out = [x[:-(10-n_sign)] for x in vec]
#     return sep.join(out)

# def connected_expval_3(A, B, C, *, n_chains):
#     def _stats(a):
#         return statistics(a.reshape(n_chains, -1)).mean
#     sA = _stats(A)
#     sB = _stats(B)
#     sC = _stats(C)
#     return _stats(A*B*C) - sA*_stats(B*C) - sB*_stats(C*A) - sC*_stats(A*B) + 2*sA*sB*sC

# # @jax.jit
# def _compute_spin_correlation_functions(samples, graph, *, nup, ndn):
#     n_chains = samples.shape[0]
#     n_sites = graph.n_nodes
#     samples = samples.reshape(-1, samples.shape[-1])
#     distances, unique_d, d_idxs, d_counts = get_distances(graph)
#     xup, xdn = jnp.split(samples, 2, axis=-1)
#     Sz = (xup - xdn)*0.5
#     delta = (nup+ndn)/n_sites - 1 # half filling = 0, holes < 0
#     # some extra ones
#     hole_op = (1 - xup)*(1 - xdn)
#     singlon_op = xup - xdn - 2*xup*xdn
#     doublon_op = xup*xdn
#     dopant_op = jnp.where(delta < 0, hole_op, doublon_op)
    
#     # some mean values
#     dopant_mean = [statistics(dopant_op.reshape(n_chains, -1)).mean for Szi in Sz.T]    
#     dopant_mean = jnp.array(dopant_mean)
#     Sz_mean = [statistics(Szi.reshape(n_chains, -1)).mean for Szi in Sz.T] # loop over sites
#     Sz_mean = jnp.array(Sz_mean)
    
#     #
#     SzSz_mean = Sz_mean[:,None]*Sz_mean[None,:]
#     SzSz = Sz[:,:,None]*Sz[:,None,:]
    
#     # compute all possible combinations
#     SzSz_c = SzSz - SzSz_mean
#     # (n_samples, n_sites, n_sites)
#     SzSz_dvec_stats = defaultdict(list)
#     SzSz_dnorm_stats = defaultdict(list)
    
#     positions = np.rint(graph.positions).astype(int)
#     for u in range(SzSz_c.shape[1]):
#         u_pos = positions[u,:]
#         for v in range(SzSz_c.shape[2]):
#             v_pos = positions[v,:]
                        
#             corr_stats = statistics(
#                 4*SzSz_c[:,u,v].reshape(n_chains, -1)
#             )
            
#             d_vec = v_pos - u_pos # v_pos = u_pos + d_vec
#             d_vec_str = vec_to_string(d_vec)
#             SzSz_dvec_stats[d_vec_str].append(corr_stats)
            
#             if v >= u: # avoid double counting
#                 d_norm = np.linalg.norm(d_vec)
#                 d_norm_str = f"{d_norm:5f}"
#                 SzSz_dnorm_stats[d_norm_str].append(corr_stats)    
            
#     SzSz_dvec_stats = {k:average_stats(stats_list) for k, stats_list in SzSz_dvec_stats.items()}
#     SzSz_dnorm_stats = {k:average_stats(stats_list) for k, stats_list in SzSz_dnorm_stats.items()}
    
#     # now the dopant spin spin
#     dSzSz_stats = defaultdict(list)
#     cexpval3 = partial(connected_expval_3, n_chains=n_chains)
#     for key, i, j, k in get_dopant_spin_spin_triplets(graph, dnorm_max=2):
#         dSzSz = cexpval3(dopant_op[:,i], Sz[:,j], Sz[:,k])/dopant_mean[i]
#         dSzSz_stats[key].append(dSzSz)
#     dSzSz_stats = {k:Stats(mean=jnp.mean(v), error_of_mean=0, variance=0) for k, v in dSzSz_stats.items()}        
    
#     return {
#         **SzSz_dvec_stats,
#         **SzSz_dnorm_stats,
#         **dSzSz_stats,
#     }


# @jax.jit
# def average_stats(stats_list):
#     N = len(stats_list)
#     means = jnp.array([s.mean for s in stats_list])
#     variances = jnp.array([s.variances for s in stats_list])
#     errors = jnp.array([s.error_of_mean for s in stats_list])
    
#     mu = jnp.mean(means)
#     variance_mu = jnp.mean(variances)
#     error_of_mean = jnp.sqrt(jnp.mean(errors**2)/N)
    
#     out = Stats(
#         mean=mu,
#         error_of_mean=error_of_mean,
#         variance=variance_mu,
#     )
#     return out   

# def get_positions(graph):
#     return np.rint(graph.positions).astype(int)

# def correct_distance_vec(graph, d_vec):
#     if not graph.pbc:
#         return d_vec
#     extent = np.array(graph.extent)
#     d_vec = np.remainder(d_vec - extent/2) + extent/2
#     return d_vec

# def get_distances(graph):
#     import warnings
#     warnings.warn("CHECK!")
#     assert graph.pbc == True, f"implement"
#     positions = get_positions(graph)
#     d_vecs = positions[:,None,:] - positions[None,:,:]
#     d_vecs = correct_distance_vec(graph, d_vecs)
#     d_vecs = np.rint(d_vecs).astype(int)
#     d_norms = np.linalg.norm(d_vecs, axis=-1)
#     return d_vecs, d_norms

# def get_dopant_spin_spin_triplets(graph, dnorm_max=2):
#     assert graph.pbc == True
#     positions = get_positions(graph)
#     d_vecs, d_norms = get_distances(graph)
#     # valid = 0 + 1e-8 < d_norms <= dnorm_max + 1e-8 # roundoff
#     # valid_idxs = np.where(valid)
#     # d_vecs = d_vecs[valid_idxs,:]
#     # d_vecs = np.unique(d_vecs, axis=-1) # THIS -1 is certainly wrong
#     # d_vecs = d_vecs.reshape(-1, d_vecs.shape[-1])
#     # d_norms = np.linalg.norm(d_norms, axis=-1)
    
#     options = {
#         "rvec" : [],
#         "dvec" : [],
#         "ivec" : [],
#         "i" : [],
#         "j" : [],
#         "k" : [],
#     }
    
#     for j, j_vec in enumerate(graph.positions):
#         for k, k_vec in enumerate(graph.positions):
#             if j == k:
#                 continue
#             d_vec = d_vecs[j, k]
#             d_vec = correct_distance_vec(graph, d_vec)
#             d_norm = np.linalg.norm(d_vec, axis=-1)
#             if d_norm < 0 + 1e-8 or d_norm > dnorm_max + 1e-8:
#                 continue
#             # identify
#             for i, i_vec in enumerate(graph.positions):
#                 if i == j or i == k:
#                     continue
#                 # r is defined as follows
#                 r_vec = j_vec - i_vec - d_vec / 2
#                 r_vec = correct_distance_vec(graph, r_vec)
            
#             options["rvec"].append(vec_to_string(r_vec, n_sign=2))
#             options["dvec"].append(vec_to_string(d_vec, n_sign=5))
#             options["ivec"].append(vec_to_string(i_vec, n_sign=0))
#             options["i"].append(i)
#             options["j"].append(j)
#             options["k"].append(k)
            
#     df = pd.DataFrame(options)
#     df = df.drop_duplicates().reset_index(drop=True)
    
#     keys = (options["rvec"].str + options["dvec"].str).values
#     i, j, k = options["i"].values, options["j"].values, options["k"].values
    
#     return keys, i, j, k
                


    
    

# class spin correlation function

# class DopantSpinSpin(nk.operator.DiscreteJaxOperator):
    