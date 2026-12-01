#!/usr/bin/env python3
# gs_hubbard_quspin.py
#
# Ground state of 2D spinful Fermi–Hubbard model with PBC (QuSpin).
# Optional: fix N_up/N_dn; forbid double occupancy; use translation symmetry blocks;
# optionally scan all (kx,ky) blocks in parallel and pick the absolute ground state.
#
import os, sys, argparse, csv
import numpy as np
from time import time
from joblib import Parallel, delayed, parallel_backend
from quspin.basis import spinful_fermion_basis_general
from quspin.operators import hamiltonian

# ------------------------- neighbors & symmetry -------------------------
def make_neighbors_pbc(Lx, Ly):
    """Forward neighbors (+x and +y) with PBC."""
    N = Lx*Ly
    idx = lambda x, y: x + Lx*y
    pairs = []
    for y in range(Ly):
        for x in range(Lx):
            i  = idx(x, y)
            jx = idx((x+1) % Lx, y)
            jy = idx(x, (y+1) % Ly)
            pairs.append((i, jx))
            pairs.append((i, jy))
    return N, pairs

def make_Tx_Ty(Lx, Ly):
    """Permutation arrays for one-step translations along x and y."""
    N = Lx*Ly
    s = np.arange(N)
    x = s % Lx
    y = s // Lx
    Tx = ((x + 1) % Lx) + Lx*y
    Ty = x + Lx*((y + 1) % Ly)
    return Tx, Ty

# ------------------------- Hubbard builder -------------------------
def build_hubbard(Lx, Ly, t, U, mu, basis):
    N, fwd = make_neighbors_pbc(Lx, Ly)
    hop_fwd = [[-t, i, j] for (i,j) in fwd]
    hop_bwd = [[+t, i, j] for (i,j) in fwd]  # hermitian counterpart
    pot     = [[-mu, i] for i in range(N)]
    interact = [[U, i, i] for i in range(N)]  # n_up * n_dn on site i

    static = [
        ["+-|", hop_fwd], ["-+|", hop_bwd],   # up hopping
        ["|+-", hop_fwd], ["|-+", hop_bwd],   # dn hopping
        ["n|",  pot],     ["|n",  pot],       # chemical potential
        ["n|n", interact],                    # onsite U
    ]
    hkw = dict(dtype=np.float64, basis=basis,
               check_herm=False, check_pcon=False, check_symm=False)
    H = hamiltonian(static, [], **hkw)
    Ntot = hamiltonian([["n|", [[1.0, i] for i in range(N)]],
                        ["|n", [[1.0, i] for i in range(N)]]], [], **hkw)
    Double = hamiltonian([["n|n", [[1.0, i, i] for i in range(N)]]], [], **hkw)
    return H, Ntot, Double, N

# ------------------------- filename helper -------------------------
def make_outfile(Lx, Ly, U, Nup, Ndn):
    if (Nup is None) or (Ndn is None):
        tag_n = "gc"
        nup_s = "gc"
        ndn_s = "gc"
    else:
        tag_n = f"{(Nup+Ndn)/(Lx*Ly):.2f}"
        nup_s = str(Nup)
        ndn_s = str(Ndn)
    return f"gs_hubbard_square_U{U:.2f}_n{tag_n}_Lx{Lx}_Ly{Ly}_Nup{nup_s}_Ndn{ndn_s}_GS.csv"

# ------------------------- one block solve -------------------------
def solve_block(Lx, Ly, t, U, mu, *, Nup, Ndn, double_forbidden, kx=None, ky=None, which='SA'):
    """
    Build basis (optionally in a (kx,ky) translation block) and compute the ground state.
    Returns dict with energy, observables, Ns, and block labels.
    """
    basis_kwargs = dict(double_occupancy=(not double_forbidden))
    if (Nup is not None) and (Ndn is not None):
        basis_kwargs["Nf"] = (int(Nup), int(Ndn))

    if (kx is not None) or (ky is not None):
        Tx, Ty = make_Tx_Ty(Lx, Ly)
        if kx is not None:
            basis_kwargs["kxblock"] = (Tx, int(kx))
        if ky is not None:
            basis_kwargs["kyblock"] = (Ty, int(ky))

    print("Build basis...")
    basis = spinful_fermion_basis_general(Lx*Ly, **basis_kwargs)
    print("Build hamiltonian...", flush=True)
    H, Ntot, Double, N_sites = build_hubbard(Lx, Ly, t, U, mu, basis)

    # Ground state via ARPACK Lanczos
    t0 = time()
    print("Diagonalize...", flush=True)
    E, V = H.eigsh(k=1, which=which)  # returns eigenvectors
    dt = time() - t0
    E0 = float(E[0])
    psi0 = V[:, 0]

    # Observables
    n_tot = float(Ntot.expt_value(psi0))
    d_occ = float(Double.expt_value(psi0))

    return dict(
        E0=E0, Ns=basis.Ns, N_sites=N_sites, cpu_time=dt,
        nbar=n_tot/N_sites, double=d_occ/N_sites,
        kx=(None if kx is None else int(kx)),
        ky=(None if ky is None else int(ky)),
    )

# ------------------------- main CLI -------------------------
def main():
    ap = argparse.ArgumentParser(description="Ground state of 2D spinful Hubbard (PBC) with QuSpin.")
    ap.add_argument("--Lx", type=int, required=True)
    ap.add_argument("--Ly", type=int, required=True)
    ap.add_argument("--t", type=float, default=1.0)
    ap.add_argument("--U", type=float, default=6.5)
    ap.add_argument("--mu", type=float, default=0.0)
    ap.add_argument("--Nup", type=int, default=None)
    ap.add_argument("--Ndn", type=int, default=None)
    ap.add_argument("--double_forbidden", action="store_true",
                    help="Exclude double occupancy (Gutzwiller). Default: allow doubles.")
    # translation symmetry options
    ap.add_argument("--kx", type=int, default=None, help="Use a single kx block [0..Lx-1].")
    ap.add_argument("--ky", type=int, default=None, help="Use a single ky block [0..Ly-1].")
    ap.add_argument("--scan_kblocks", action="store_true",
                    help="Scan ALL (kx,ky) blocks in parallel and pick the absolute GS.")
    ap.add_argument("--outfile", type=str, default=None)
    args = ap.parse_args()

    # Keep math libs single-threaded inside workers
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")  # macOS OMP quirk

    Lx, Ly = args.Lx, args.Ly

    if args.outfile is None:
        outfile = make_outfile(Lx, Ly, args.U, args.Nup, args.Ndn)
    else:
        outfile = args.outfile if args.outfile.endswith(".csv") else (args.outfile + ".csv")

    if args.scan_kblocks:
        # Parallel over all momentum sectors
        print(f"[info] scanning all k-blocks ({Lx}x{Ly}) ...")
        k_jobs = [(kx, ky) for kx in range(Lx) for ky in range(Ly)]

        def job(kx, ky):
            return solve_block(Lx, Ly, args.t, args.U, args.mu,
                               Nup=args.Nup, Ndn=args.Ndn,
                               double_forbidden=args.double_forbidden,
                               kx=kx, ky=ky)

        # with parallel_backend("loky", inner_max_num_threads=1):
        #     results = Parallel(n_jobs=args.n_jobs, verbose=0)(
        #         delayed(job)(kx, ky) for (kx, ky) in k_jobs
        #     )
        results = [job(kx, ky) for (kx, ky) in k_jobs]
        # pick absolute minimum E0
        best = min(results, key=lambda r: r["E0"])
        # (optional) print a few stats
        print(f"[info] best block: kx={best['kx']} ky={best['ky']}, "
              f"E0={best['E0']:.12g}, Ns={best['Ns']:,d}, "
              f"t_block≈{best['cpu_time']:.2f}s")

        # Write CSV (one row: global GS)
        header = ["E0", "E0_per_site", "nbar", "double",
                  "Lx","Ly","t","U","mu","Nup","Ndn","double_forbidden",
                  "kx","ky","Ns","scan_kblocks"]
        with open(outfile, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerow([
                f"{best['E0']:.12g}", f"{(best['E0']/best['N_sites']):.12g}",
                f"{best['nbar']:.12g}", f"{best['double']:.12g}",
                Lx, Ly, args.t, args.U, args.mu,
                "gc" if args.Nup is None else args.Nup,
                "gc" if args.Ndn is None else args.Ndn,
                int(args.double_forbidden),
                best["kx"], best["ky"], best["Ns"], 1
            ])
        print(f"[done] wrote {outfile}")

    else:
        # Single basis: either full space (no k-blocks) or a specific (kx,ky)
        res = solve_block(Lx, Ly, args.t, args.U, args.mu,
                          Nup=args.Nup, Ndn=args.Ndn,
                          double_forbidden=args.double_forbidden,
                          kx=args.kx, ky=args.ky)
        print(f"[info] E0={res['E0']:.12g}, Ns={res['Ns']:,d}, "
              f"kx={res['kx']}, ky={res['ky']}, t≈{res['cpu_time']:.2f}s")

        header = ["E0", "E0_per_site", "nbar", "double",
                  "Lx","Ly","t","U","mu","Nup","Ndn","double_forbidden",
                  "kx","ky","Ns","scan_kblocks"]
        with open(outfile, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerow([
                f"{res['E0']:.12g}", f"{(res['E0']/res['N_sites']):.12g}",
                f"{res['nbar']:.12g}", f"{res['double']:.12g}",
                Lx, Ly, args.t, args.U, args.mu,
                "gc" if args.Nup is None else args.Nup,
                "gc" if args.Ndn is None else args.Ndn,
                int(args.double_forbidden),
                res["kx"], res["ky"], res["Ns"], 0
            ])
        print(f"[done] wrote {outfile}")

if __name__ == "__main__":
    main()