# Tiny reproducible wiring test for the vendored density-tuning tutorial.
# Uses one MPI process only. It is not a converged dQMC reference.
using TOML
include(joinpath(@__DIR__, "hubbard_square_density_tuning.jl"))

length(ARGS) in (1, 2) || error("Usage: julia smoke_single_cpu.jl /path/to/new-output-directory [free]")
length(ARGS) == 2 && ARGS[2] != "free" && error("Optional mode must be 'free'")
free = length(ARGS) == 2
out = abspath(ARGS[1])
ispath(out) && (!isdir(out) || !isempty(readdir(out))) &&
    error("Choose an empty output directory; refusing to overwrite: $out")
mkpath(out)
config = Dict(
    "description" => "single-process tiny smoke; not converged",
    "L" => 4, "U" => (free ? 0.0 : 2.0), "tprime" => 0.0, "target_density" => 1.0,
    "mu_initial" => 0.0, "beta" => 0.2, "delta_tau" => 0.1,
    "N_therm" => 10, "N_updates" => 50, "N_bins" => 5,
    "n_stab" => 2, "seed" => 12345, "sID" => 1,
    "Julia" => string(VERSION), "SmoQyDQMC" => string(pkgversion(SmoQyDQMC)),
    "MPI" => string(pkgversion(MPI)), "status" => "started",
)
open(joinpath(out, "run_config.toml"), "w") do io
    TOML.print(io, config)
end
MPI.Init()
try
    comm = MPI.COMM_WORLD
    MPI.Comm_size(comm) == 1 || error("This smoke wrapper only supports one MPI process")
    run_simulation(comm; sID=config["sID"], U=config["U"], t′=config["tprime"],
        n=config["target_density"], μ=config["mu_initial"], L=config["L"],
        β=config["beta"], Δτ=config["delta_tau"], N_therm=config["N_therm"],
        N_updates=config["N_updates"], N_bins=config["N_bins"], n_stab=config["n_stab"],
        checkpoint_freq=1.0, seed=config["seed"], filepath=out)
    config["status"] = "completed"
    open(joinpath(out, "run_config.toml"), "w") do io
        TOML.print(io, config)
    end
finally
    MPI.Finalize()
end
