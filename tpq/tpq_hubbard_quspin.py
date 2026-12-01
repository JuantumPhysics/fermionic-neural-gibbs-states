#!/usr/bin/env python3
# tpq_hubbard_quspin.py
#
# Finite-T “TPQ-style” (FTLM) for the 2D spinful Fermi–Hubbard model with PBC
# using QuSpin. Computes thermal averages vs. beta using random vectors + Lanczos,
# averages over N_rand samples (parallelizable), and saves CSV.
#
# Observables saved (with bootstrap errors): <H>, <H>/N, <N_tot>/N, <double>/N,
# lattice-averaged spin/doublon densities (n_u, n_d, n_Doublon), and per-site
# spin/doublon densities (n{i}_u, n{i}_d, n{i}_Doublon).
#
# References:
# - QuSpin FTLM/LTLM example (Ising): API & usage of FTLM_static_iteration
# - spinful_fermion_basis_general (2D Hubbard & double_occupancy flag)
#
import os, sys, argparse, json

import numpy as np
from joblib import Parallel, delayed
from quspin.basis import spinful_fermion_basis_general
from quspin.operators import hamiltonian, quantum_operator
from quspin.tools.lanczos import lanczos_full, FTLM_static_iteration, LTLM_static_iteration
import csv
from time import time
if __package__:
    from .bootstrap import bootstrap_mean
else:
    from bootstrap import bootstrap_mean

# ------------------------- helpers -------------------------
def make_neighbors_pbc(Lx, Ly):
    """Return forward-neighbor pairs (i -> j) in +x and +y with PBC for a 2D grid."""
    N = Lx * Ly
    idx = lambda x, y: x + Lx * y
    pairs = []
    for y in range(Ly):
        for x in range(Lx):
            i = idx(x, y)
            jx = idx((x + 1) % Lx, y)
            jy = idx(x, (y + 1) % Ly)
            pairs.append((i, jx))
            pairs.append((i, jy))
    return N, pairs

def build_hubbard(Lx, Ly, t, U, mu, basis):
    N, forward_pairs = make_neighbors_pbc(Lx, Ly)

    hop_fwd = [[-t, i, j] for (i, j) in forward_pairs]
    hop_bwd = [[+t, i, j] for (i, j) in forward_pairs]
    pot = [[-mu, i] for i in range(N)]
    interact = [[U, i, i] for i in range(N)]  # n_up * n_dn on site i

    static = [
        ["+-|", hop_fwd],  # up hop
        ["-+|", hop_bwd],
        ["|+-", hop_fwd],  # dn hop
        ["|-+", hop_bwd],
        ["n|", pot],       # mu * n_up
        ["|n", pot],       # mu * n_dn
        ["n|n", interact], # U n_up n_dn
    ]

    # Turn off checks that aren't implemented/needed for this basis
    hkw = dict(dtype=np.float64, basis=basis,
               check_herm=False, check_pcon=False, check_symm=False)

    print("Building hamiltonian...")
    H = hamiltonian(static, [], **hkw)

    # Lattice-summed observables (divided by N elsewhere for lattice averages)
    Ntot = hamiltonian([["n|", [[1.0, i] for i in range(N)]],
                        ["|n", [[1.0, i] for i in range(N)]]], [], **hkw)
    Nup = hamiltonian([["n|", [[1.0, i] for i in range(N)]]], [], **hkw)
    Ndn = hamiltonian([["|n", [[1.0, i] for i in range(N)]]], [], **hkw)
    Double = hamiltonian([["n|n", [[1.0, i, i] for i in range(N)]]], [], **hkw)

    obs = {"H": H, "Ntot": Ntot, "Nup": Nup, "Ndn": Ndn, "Double": Double}

    # Per-site observables: up density, down density, doublon density
    for i in range(N):
        obs[f"n{i}_u"] = hamiltonian([["n|", [[1.0, i]]]], [], **hkw)
        obs[f"n{i}_d"] = hamiltonian([["|n", [[1.0, i]]]], [], **hkw)
        obs[f"n{i}_Doublon"] = hamiltonian([["n|n", [[1.0, i, i]]]], [], **hkw)
    print("Done hamiltonian.")

    return H, obs, N

def parse_betas(args):
    if args.betas:
        print("betas = ", args.betas)
        return np.array([float(x) for x in args.betas.split(",")], dtype=np.float64)
    if args.logbeta:
        lo, hi, n = args.logbeta
        return np.logspace(np.log10(lo), np.log10(hi), int(n))
    if args.linbeta:
        lo, hi, n = args.linbeta
        return np.linspace(lo, hi, int(n))
    # sensible default
    return np.logspace(-2, 2, 41)

def one_sample(seed, H_for_lanczos, obs_dict, betas, m, full_ortho, eps, method, E0):
    """
    Compute one FTLM/LTLM sample:
      - draw random normalized real vector
      - Lanczos -> (E,V,lv); energy shift E0 to improve numerical stability
      - FTLM/LTLM static_iteration for obs_dict
      - return per-observable arrays and partition weights Z
    Only returns small arrays to keep IPC light.
    """
    print("Running one sample...")
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, 1.0, size=H_for_lanczos.Ns)
    r /= np.linalg.norm(r)

    print("Run lanczos...")
    E, V, lv = lanczos_full(H_for_lanczos, r, m, eps=eps, full_ortho=full_ortho)
    print("Done lanczos...")
    E = E - E0  # shift to avoid overflow

    if method == "LTLM":
        results, Z = LTLM_static_iteration(obs_dict, E, V, lv, beta=betas)
    else:
        results, Z = FTLM_static_iteration(obs_dict, E, V, lv, beta=betas)

    out = {k: results[k] for k in obs_dict.keys()}
    print("Done sample.")
    return out, Z

# ------------------------- main -------------------------
def main():
    print("Enter main")
    ap = argparse.ArgumentParser(description="FTLM/TPQ-style finite-T for 2D Hubbard with QuSpin (PBC).")
    ap.add_argument("--Lx", type=int, required=True)
    ap.add_argument("--Ly", type=int, required=True)
    ap.add_argument("--t", type=float, default=1.0)
    ap.add_argument("--U", type=float, default=6.5)
    ap.add_argument("--mu", type=float, default=0.0)
    ap.add_argument("--double_forbidden", action="store_true",
                    help="Exclude double occupancy (Gutzwiller constraint). Default: allow doubles.")
    ap.add_argument("--Nup", type=int, default=None, help="Fix N_up (optional).")
    ap.add_argument("--Ndn", type=int, default=None, help="Fix N_dn (optional).")
    ap.add_argument("--betas", type=str, default=None, help="Comma list, e.g. '0.1,0.5,1,2'.")
    ap.add_argument("--logbeta", type=float, nargs=3, metavar=("BMIN","BMAX","N"),
                    help="Logspace betas between BMIN and BMAX with N points.")
    ap.add_argument("--linbeta", type=float, nargs=3, metavar=("BMIN","BMAX","N"),
                    help="Linspace betas between BMIN and BMAX with N points.")
    ap.add_argument("--m", type=int, default=60, help="Krylov dimension (Lanczos).")
    ap.add_argument("--n_rand", type=int, default=50, help="Number of random vectors (samples).")
    ap.add_argument("--method", choices=["FTLM","LTLM"], default="FTLM")
    ap.add_argument("--full_ortho", action="store_true", help="Use full reorthogonalization in Lanczos.")
    ap.add_argument("--eps", type=float, default=1e-8, help="Lanczos tolerance.")
    ap.add_argument("--n_jobs", type=int, default=0, help="Parallel workers (-1: all cores), (0: no parallel).")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--bootstrap-seed", type=int, default=None,
                    help="Seed bootstrap resampling separately; default uses system entropy.")
    ap.add_argument("--outfile", type=str, default=None)
    ap.add_argument("--bootstrap", type=int, default=500, help="Bootstrap resamples for error bars.")
    args = ap.parse_args()

    betas = parse_betas(args)
    print("BETAS = ", betas)
    Lx, Ly = args.Lx, args.Ly
    N_sites = Lx * Ly
    
    n_jobs = args.n_jobs
    if n_jobs == 0:
        parallel = False
    else:
        parallel = True
        if n_jobs == -1 and len(betas) < 128:
            n_jobs = len(betas)
        elif n_jobs > len(betas):
            n_jobs = len(betas)
    
    if parallel:
        print("Running in parallel...")
        os.environ.setdefault("OMP_NUM_THREADS", "1")   # avoid oversubscription with joblib
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")  # macOS OMP quirk
    else:
        print("Not running in parallel...")

    # ---- build basis (full general 2D, optional particle-number constraints; double occupancy flag) ----
    basis_kwargs = dict(double_occupancy=(not args.double_forbidden))
    if args.Nup is not None or args.Ndn is not None:
        if args.Nup is None or args.Ndn is None:
            print("If constraining particle number, provide BOTH --Nup and --Ndn.", file=sys.stderr)
            sys.exit(2)
        basis_kwargs["Nf"] = (int(args.Nup), int(args.Ndn))
    print("Building basis...", flush=True)
    basis = spinful_fermion_basis_general(N_sites, **basis_kwargs)
    print("Done basis.")

    # ---- build Hamiltonian + observables
    H_ham, obs_dict, N_sites_check = build_hubbard(Lx, Ly, args.t, args.U, args.mu, basis)
    assert N_sites == N_sites_check
    print(f"[info] Basis dim = {basis.Ns:,d}  (sites={N_sites}, double_forbidden={args.double_forbidden})")

    # We can use H_ham directly as the 'matrix' in Lanczos:
    H_for_lanczos = H_ham

    # Ground-state energy shift for numerical stability
    print("[info] estimating ground-state energy (eigsh)...")
    t0 = time()
    [E0] = H_ham.eigsh(k=1, which="SA", return_eigenvectors=False)
    print(f"[info] E0 ≈ {E0:.8g}  (computed in {time()-t0:.2f}s)")

    # ---- parallel FTLM/LTLM over random vectors
    rng_master = np.random.default_rng(args.seed)
    seeds = rng_master.integers(0, 2**63-1, size=args.n_rand, dtype=np.int64)

    def _do(seed):
        return one_sample(seed, H_for_lanczos, obs_dict, betas, args.m,
                          args.full_ortho, args.eps, args.method, E0)

    print(f"[info] running {args.method} with n_rand={args.n_rand}, m={args.m}, n_jobs={n_jobs} ...")
                
    if parallel:    

        results = Parallel(n_jobs=n_jobs, verbose=0, prefer="processes")(
            delayed(_do)(int(s)) for s in seeds
        )
    else:
        results = list(map(_do, seeds))

    # collect per-observable arrays across samples
    Z_list = []
    obs_lists = {k: [] for k in obs_dict.keys()}
    for (res_k, Z) in results:
        Z_list.append(Z)
        for k, arr in res_k.items():
            obs_lists[k].append(arr)

    Z_arr = np.stack(Z_list, axis=0)  # (R, n_beta)
    # bootstrap means/errors
    means = {}
    errs = {}
    bootstrap_rng = (np.random.default_rng(args.bootstrap_seed)
                     if args.bootstrap_seed is not None else None)
    for k, lst in obs_lists.items():
        O_arr = np.stack(lst, axis=0)  # (R, n_beta)
        avg, err = bootstrap_mean(O_arr, Z_arr, n_bootstrap=args.bootstrap, rng=bootstrap_rng)
        means[k] = avg
        errs[k] = err

    # normalize per site where appropriate
    En = means["H"]
    En_err = errs["H"]
    nbar = means["Ntot"] / N_sites
    nbar_err = errs["Ntot"] / N_sites
    double = means["Double"] / N_sites
    double_err = errs["Double"] / N_sites
    e_per_site = En / N_sites
    e_per_site_err = En_err / N_sites

    # lattice-averaged spin-resolved densities and doublon density
    n_u = means["Nup"] / N_sites
    n_u_err = errs["Nup"] / N_sites
    n_d = means["Ndn"] / N_sites
    n_d_err = errs["Ndn"] / N_sites
    n_Doublon = means["Double"] / N_sites
    n_Doublon_err = errs["Double"] / N_sites

    # ---- assemble per-beta data columns (name, array)
    columns = [
        ("beta", betas),
        ("E", En), ("E_err", En_err),
        ("E_per_site", e_per_site), ("E_per_site_err", e_per_site_err),
        ("nbar", nbar), ("nbar_err", nbar_err),
        ("double", double), ("double_err", double_err),
        # lattice-averaged spin-resolved + doublon densities
        ("n_Doublon", n_Doublon), ("n_Doublon_err", n_Doublon_err),
        ("n_u", n_u), ("n_u_err", n_u_err),
        ("n_d", n_d), ("n_d_err", n_d_err),
    ]
    # per-site doublon and spin-resolved densities (already per-site, no normalization)
    for i in range(N_sites):
        columns.append((f"n{i}_Doublon", means[f"n{i}_Doublon"]))
        columns.append((f"n{i}_Doublon_err", errs[f"n{i}_Doublon"]))
        columns.append((f"n{i}_u", means[f"n{i}_u"]))
        columns.append((f"n{i}_u_err", errs[f"n{i}_u"]))
        columns.append((f"n{i}_d", means[f"n{i}_d"]))
        columns.append((f"n{i}_d_err", errs[f"n{i}_d"]))

    # ---- scalar metadata columns (same value for every row)
    meta_cols = [
        ("Lx", Lx), ("Ly", Ly), ("t", args.t), ("U", args.U), ("mu", args.mu),
        ("double_forbidden", int(args.double_forbidden)), ("m", args.m),
        ("n_rand", args.n_rand), ("method", args.method), ("Ns", basis.Ns),
    ]

    # ---- write CSV
    header = [name for name, _ in columns] + [name for name, _ in meta_cols]

    outfile = args.outfile
    if outfile is None:
        outfile = f"tpq_hubbard_L{Lx}x{Ly}_N{args.Nup}x{args.Ndn}_U{args.U}"
    if not outfile.endswith(".csv"):
        outfile += ".csv"
    print("Outfile = ", outfile)

    with open(outfile, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, b in enumerate(betas):
            row = [f"{arr[i]:.12g}" for _, arr in columns]
            row += [val for _, val in meta_cols]
            w.writerow(row)
    print(f"[done] wrote {outfile}")

if __name__ == "__main__":
    main()
