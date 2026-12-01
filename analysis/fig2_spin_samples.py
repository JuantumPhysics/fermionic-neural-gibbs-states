#!/usr/bin/env python3
"""Analyze thermofield snapshots for the spin plots in Fig. 2B–E.

The notebook's factor-four structure-factor convention is explicitly selected
with --normalization factor4; --normalization unscaled omits the factor.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netket as nk
import numpy as np


def minimal_displacements(positions, L):
    """Notebook's signed minimal-image rule, including even-L half-box ties."""
    diff = positions[:, None, :] - positions[None, :, :]
    wrapped = diff % L
    half = L // 2
    subtract = (wrapped > half) | ((L % 2 == 0) & (wrapped == half) & (diff > 0))
    return wrapped - subtract * L


def analyze_snapshot(path, L, normalization):
    if normalization not in ("factor4", "unscaled"):
        raise ValueError("normalization must be 'factor4' or 'unscaled'")
    n_sites = L * L
    with np.load(path, allow_pickle=False) as snapshot:
        # The serialized occupation order is physical [up,down], then auxiliary.
        samples = np.asarray(snapshot["samples"])
        beta = float(snapshot["beta"])
    if samples.ndim != 2 or samples.shape[1] != 4 * n_sites or not samples.shape[0]:
        raise ValueError(f"{path}: expected nonempty samples with shape (n, {4*n_sites})")
    if not np.all((samples == 0) | (samples == 1)):
        raise ValueError(f"{path}: samples must be occupation numbers 0 or 1")
    physical = samples[:, :2*n_sites].astype(np.float64)
    spins = (physical[:, :n_sites] - physical[:, n_sites:]) / 2
    mean = spins.mean(axis=0)
    connected = (spins.T @ spins) / len(spins) - np.outer(mean, mean)
    # Use NetKet's lattice ordering, which is also used when generating samples.
    positions = np.rint(nk.graph.Grid((L, L), pbc=True).positions).astype(int)
    displacement = minimal_displacements(positions, L).reshape(-1, 2)
    distances = np.linalg.norm(displacement, axis=-1).astype(np.float32)
    flat = connected.reshape(-1)
    vectors = np.unique(displacement, axis=0)
    vectors = vectors[np.any(vectors != 0, axis=1)]
    correlations = np.array([flat[np.all(displacement == d, axis=-1)].mean() for d in vectors])
    radii = np.unique(distances)
    radii = radii[radii != 0]
    radial = np.array([flat[distances == d].mean() for d in radii])
    q_indices = np.stack(np.meshgrid(np.arange(L), np.arange(L), indexing="ij"), axis=-1).reshape(-1, 2)
    momenta = 2 * np.pi * q_indices / L
    rij = positions[:, None, :] - positions[None, :, :]
    phases = np.exp(1j * np.einsum("kd,ijd->ijk", momenta, rij))
    factor = 4 if normalization == "factor4" else 1
    structure = factor * np.einsum("ijk,ij->k", phases, connected).real / n_sites
    return {"beta": beta, "n_samples": len(spins), "vectors": vectors, "correlations": correlations,
            "radii": radii, "radial": radial, "momenta": momenta, "structure": structure,
            "q_indices": q_indices, "connected": connected}


def momentum_path(L):
    if L % 2:
        raise ValueError("The Γ–X–M–Γ path requires an even L")
    h = L // 2
    indices = [(x, 0) for x in range(h + 1)]
    indices += [(h, y) for y in range(1, h + 1)]
    indices += [(n, n) for n in range(h - 1, -1, -1)]
    q = 2 * np.pi * np.asarray(indices) / L
    x = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    ticks = [x[0], x[h], x[2*h], x[-1]]
    return np.asarray(indices), x, ticks


def plot_results(results, L, output_dir, normalization):
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [output_dir / name for name in (
        'fig2b_correlations.pdf', 'fig2c_radial.pdf',
        'fig2d_structure.pdf', 'fig2e_structure_path.pdf',
    )]
    outputs += [output_dir / f'snapshot_{index:02d}_analysis.npz' for index in range(len(results))]
    existing = [path for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(f'Refusing to overwrite existing output: {existing[0]}')
    betas = np.array([r["beta"] for r in results])
    colors = plt.colormaps["viridis"](np.linspace(0, 1, len(results)))

    fig, axes = plt.subplots(1, len(results), figsize=(2.3 * len(results), 2.5), squeeze=False,
                             constrained_layout=True, sharex=True, sharey=True)
    vmax = max(np.max(np.abs(r["correlations"])) for r in results)
    vmax = vmax if vmax > 0 else 1.0
    for ax, r in zip(axes[0], results):
        d, c = r["vectors"], r["correlations"]
        im = ax.scatter(d[:, 0], d[:, 1], c=c, s=60 * np.abs(c)/vmax + 2,
                        cmap="bwr_r", vmin=-vmax, vmax=vmax)
        ax.set_aspect("equal"); ax.set_title(f"β = {r['beta']:.2g}")
        ax.set_xlabel("$d_x$")
    axes[0, 0].set_ylabel("$d_y$")
    fig.colorbar(im, ax=axes, label="$C_{ss}(d)$")
    fig.savefig(output_dir / "fig2b_correlations.pdf"); plt.close(fig)

    fig, ax = plt.subplots(constrained_layout=True)
    for color, r in zip(colors, results):
        ax.plot(r["radii"], r["radial"], color=color, label=f"β={r['beta']:.2g}")
    ax.axhline(0, color="black", lw=0.7); ax.set_xlabel("$|d|$"); ax.set_ylabel("$C_{ss}(|d|)$")
    ax.legend(); fig.savefig(output_dir / "fig2c_radial.pdf"); plt.close(fig)

    fig, axes = plt.subplots(1, len(results), figsize=(2.3 * len(results), 2.5), squeeze=False,
                             constrained_layout=True, sharex=True, sharey=True)
    lo = min(np.min(r["structure"]) for r in results)
    hi = max(np.max(r["structure"]) for r in results)
    for ax, r in zip(axes[0], results):
        q = r["momenta"]
        im = ax.scatter(q[:, 0], q[:, 1], c=r["structure"], cmap="viridis", vmin=lo, vmax=hi)
        ax.set_aspect("equal"); ax.set_title(f"β = {r['beta']:.2g}"); ax.set_xlabel("$q_x$")
    axes[0, 0].set_ylabel("$q_y$")
    fig.colorbar(im, ax=axes, label=f"$S(q)$ ({normalization})")
    fig.savefig(output_dir / "fig2d_structure.pdf"); plt.close(fig)

    path, x, ticks = momentum_path(L)
    fig, ax = plt.subplots(constrained_layout=True)
    for color, r in zip(colors, results):
        lookup = {tuple(k): v for k, v in zip(r["q_indices"], r["structure"])}
        ax.plot(x, [lookup[tuple(k)] for k in path], marker="o", ms=3,
                color=color, label=f"β={r['beta']:.2g}")
    ax.set_xticks(ticks, ["Γ", "X", "M", "Γ"]); ax.set_ylabel(f"$S(q)$ ({normalization})")
    ax.legend(); fig.savefig(output_dir / "fig2e_structure_path.pdf"); plt.close(fig)

    # Machine-readable derived arrays, separate from the original snapshots.
    for index, r in enumerate(results):
        np.savez(output_dir / f"snapshot_{index:02d}_analysis.npz", **r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", nargs="+", type=Path)
    parser.add_argument("--L", type=int, default=8, help="even square lattice size (default 8)")
    parser.add_argument("--normalization", choices=("factor4", "unscaled"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.L < 2 or args.L % 2:
        parser.error("--L must be an even integer of at least 2")
    results = [analyze_snapshot(p, args.L, args.normalization) for p in args.snapshots]
    results.sort(key=lambda r: r["beta"])
    plot_results(results, args.L, args.output_dir, args.normalization)
    print(f"Wrote {len(results)} snapshot analyses and four plots to {args.output_dir}")


if __name__ == "__main__":
    main()
