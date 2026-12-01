# Aligned-bin jackknife for the specific half-filled 2x2 diagnostic only.
# At L=2 the K matrix overwrites duplicate edges while measurements count
# them twice: never reuse this factor for ordinary L>=3 lattices.
using TOML
using Statistics
using SmoQyDQMC
length(ARGS) == 1 || error("Usage: julia check_interacting_bins.jl /path/to/interacting-run")
out = abspath(ARGS[1])
cfg = TOML.parsefile(joinpath(out, "run_config.toml"))
for (key,value) in Dict("status"=>"completed", "L"=>2, "U"=>2.0, "tprime"=>0.0,
                        "mu_initial"=>0.0, "target_density"=>1.0,
                        "beta"=>1.0, "delta_tau"=>0.1, "N_bins"=>50)
    get(cfg,key,nothing) == value || error("Unexpected configuration $key: this is a 2x2 diagnostic only")
end
complete = filter(p -> startswith(basename(p), "complete_hubbard_square_"), readdir(out; join=true))
length(complete) == 1 || error("Expected exactly one completed simulation")
file = joinpath(only(complete), "binned_data.jld2")
n = cfg["N_bins"]
kin = ComplexF64[]; interaction = ComplexF64[]; signs = ComplexF64[]
SmoQyDQMC.JLD2.jldopen(file, "r") do f
    for i in 1:n
        local_measure = f["local/bin-$(i)_pID-0.jld2"]
        global_measure = f["global/bin-$(i)_pID-0.jld2"]
        push!(kin, 4 * sum(local_measure["hopping_energy"][1:2]) / 2)
        push!(interaction, 4 * local_measure["hubbard_energy"][1])
        push!(signs, global_measure["sgn"])
    end
end
function ratio_jackknife(x, signs)
    abs(sum(signs)) > eps() || error("Zero total sign")
    estimate = sum(x) / sum(signs)
    leave_one_out = [(sum(x)-x[i])/(sum(signs)-signs[i]) for i in eachindex(x)]
    center = mean(leave_one_out)
    err = sqrt((length(x)-1)/length(x) * sum(abs2, leave_one_out .- center))
    return estimate, err
end
K, errK = ratio_jackknife(kin,signs)
V, errV = ratio_jackknife(interaction,signs)
H, errH = ratio_jackknife(kin .+ interaction,signs)
all(abs(imag(x)) < 1e-10 for x in (K,V,H)) || error("Unexpected imaginary observable")
println("K=$(real(K)) ± $errK, shifted U=$(real(V)) ± $errV")
println("Joint shifted total E=$(real(H)) ± $errH; joint leave-one-bin-out jackknife retains K/U covariance")
println("Mean sign=$(real(mean(signs))); this single seed is not a convergence or calibration proof")
