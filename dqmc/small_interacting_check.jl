# Independent 2x2 free/interacting test. Its doubled hopping measurement
# convention applies to this lattice size.
using TOML
include(joinpath(@__DIR__, "hubbard_square_density_tuning.jl"))
length(ARGS) == 2 && ARGS[2] in ("free", "interacting") ||
    error("Usage: julia small_interacting_check.jl /path/to/new-output-directory free|interacting")
out = abspath(ARGS[1])
ispath(out) && (!isdir(out) || !isempty(readdir(out))) &&
    error("Choose an empty output directory; refusing to overwrite: $out")
mkpath(out)
free = ARGS[2] == "free"
cfg = Dict("description" => "2x2 diagnostic; not converged paper data", "mode" => ARGS[2],
    "L" => 2, "U" => (free ? 0.0 : 2.0), "tprime" => 0.0, "target_density" => 1.0,
    "mu_initial" => 0.0, "beta" => 1.0, "delta_tau" => 0.1,
    "N_therm" => (free ? 20 : 500), "N_updates" => (free ? 100 : 5000),
    "N_bins" => (free ? 5 : 50), "n_stab" => 2, "seed" => 37219, "sID" => 1,
    "Julia" => string(VERSION), "SmoQyDQMC" => string(pkgversion(SmoQyDQMC)),
    "MPI" => string(pkgversion(MPI)), "status" => "started")
open(joinpath(out,"run_config.toml"), "w") do io
    TOML.print(io, cfg)
end
MPI.Init()
try
    comm = MPI.COMM_WORLD
    MPI.Comm_size(comm) == 1 || error("This test only supports one MPI process")
    run_simulation(comm; sID=cfg["sID"], U=cfg["U"], t′=cfg["tprime"],
        n=cfg["target_density"], μ=cfg["mu_initial"], L=cfg["L"],
        β=cfg["beta"], Δτ=cfg["delta_tau"], N_therm=cfg["N_therm"],
        N_updates=cfg["N_updates"], N_bins=cfg["N_bins"], n_stab=cfg["n_stab"],
        checkpoint_freq=1.0, seed=cfg["seed"], filepath=out)
    cfg["status"] = "completed"
    open(joinpath(out,"run_config.toml"), "w") do io
        TOML.print(io, cfg)
    end
finally
    MPI.Finalize()
end
