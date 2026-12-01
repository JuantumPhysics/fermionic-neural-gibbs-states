# One-process, one-orbital SmoQyDQMC energy from aligned sign-weighted bins.
# Produces the conventional U*n_up*n_down energy, excluding -mu*N.
# Tested with Julia 1.11.7 / SmoQyDQMC 1.0.26 only; see dqmc/README.md.
using TOML
using Statistics
using Printf
using SmoQyDQMC

function ratio_jackknife(numerators, signs; min_abs_mean_sign=1e-6)
    n = length(signs)
    n >= 2 && length(numerators) == n || error("Need at least two paired numerator/sign bins")
    all(isfinite, numerators) && all(isfinite, signs) || error("Non-finite bin values")
    abs(sum(signs)/n) >= min_abs_mean_sign || error("Mean sign too small for a stable ratio")
    leave = ComplexF64[]
    for i in 1:n
        divisor = sum(signs)-signs[i]
        abs(divisor/(n-1)) >= min_abs_mean_sign || error("A leave-one-out mean sign is too small")
        push!(leave, (sum(numerators)-numerators[i])/divisor)
    end
    pooled = sum(numerators)/sum(signs)
    corrected = n*pooled-(n-1)*mean(leave)
    uncertainty = sqrt((n-1)/n * sum(abs2,leave .- mean(leave)))
    return pooled, corrected, uncertainty
end

function energy_bins(folder)
    model = TOML.parsefile(joinpath(folder,"model_summary.toml"))
    allowed = Set(["beta", "dtau", "L_tau", "Geometry", "TightBindingModel", "HubbardModel"])
    isempty(setdiff(Set(keys(model)), allowed)) || error("Unknown model terms in summary; refusing an incomplete energy")
    lattice = model["Geometry"]["Lattice"]["L"]
    length(lattice) == 2 && all(x -> x isa Integer && x > 2, lattice) ||
        error("Requires two dimensions with L>2; short-lattice duplicate hopping requires separate treatment")
    model["Geometry"]["Lattice"]["periodic"] == [true, true] ||
        error("Only periodic lattices are supported")
    ns = prod(lattice)
    tb = model["TightBindingModel"]
    hub = model["HubbardModel"]
    model["Geometry"]["UnitCell"]["orbitals"] == 1 && hub["U_orbital_ids"] == [1] ||
        error("Only one interacting orbital per site is supported")
    tb["onsite_energy"]["e_mean"] == [0.0] && tb["onsite_energy"]["e_std"] == [0.0] ||
        error("Only uniform zero onsite energy is supported")
    length(hub["U_mean"]) == 1 && hub["U_std"] == [0.0] || error("Only uniform Hubbard U is supported")
    bonds = tb["hopping"]
    !isempty(bonds) && all(x -> x["t_std"] == 0.0, bonds) || error("Only non-random hoppings are supported")
    ids = [Int(x["HOPPING_ID"]) for x in bonds]
    length(unique(ids)) == length(ids) || error("Hopping IDs must be unique")
    infos = filter(p -> occursin(r"^simulation_info_pID\d+_sID\d+\.toml$",basename(p)), readdir(folder;join=true))
    length(infos) == 1 || error("Exactly one walker metadata file is supported")
    info = TOML.parsefile(only(infos))
    info["simulation_info"]["pID"] == 0 || error("Only one process with pID=0 is supported")
    nb = info["additional_info"]["N_bins"]
    updates = info["additional_info"]["N_updates"]
    nb >= 2 && updates % nb == 0 || error("Need equally sized complete bins with at least two bins")
    path = joinpath(folder,"binned_data.jld2")
    isfile(path) || error("Missing binned_data.jld2")
    signs = ComplexF64[]; nums = ComplexF64[]
    U = Float64(hub["U_mean"][1]); shifted = Bool(hub["shifted"])
    SmoQyDQMC.JLD2.jldopen(path,"r") do f
        wanted = Set("bin-$(i)_pID-0.jld2" for i in 1:nb)
        Set(keys(f["local"])) == wanted && Set(keys(f["global"])) == wanted ||
            error("Local and global bins must match exactly with no missing bins or extra processes")
        for i in 1:nb
            loc = f["local/bin-$(i)_pID-0.jld2"]
            glo = f["global/bin-$(i)_pID-0.jld2"]
            sign = ComplexF64(glo["sgn"])
            hopping = loc["hopping_energy"]
            all(id -> 1 <= id <= length(hopping), ids) || error("Hopping ID missing from local bin")
            numerator = ns * (sum(hopping[id] for id in ids) + loc["hubbard_energy"][1])
            # SmoQyDQMC shifted=false means U(n_up-1/2)(n_down-1/2).
            # density and sign are both sign-weighted within each bin.
            if !shifted
                numerator += ns*U*(glo["density"]/2-sign/4)
            end
            push!(nums, numerator); push!(signs,sign)
        end
    end
    return model, nums, signs
end

function main()
    length(ARGS) == 2 || error("Usage: julia export_energy_bins.jl COMPLETED_FOLDER NEW_OUTPUT.csv")
    folder, output = abspath(ARGS[1]), abspath(ARGS[2])
    ispath(output) && error("Output already exists; choose a new path")
    model, nums, signs = energy_bins(folder)
    pooled, corrected, errorbar = ratio_jackknife(nums, signs)
    mkpath(dirname(output))
    open(output,"w") do io
        println(io,"beta,delta_tau,Lx,Ly,U,n_bins,mean_sign_real,mean_sign_imag,energy_pooled_real,energy_pooled_imag,energy_jackknife_real,energy_jackknife_imag,energy_jackknife_stderr")
        @printf(io,"%.17g,%.17g,%d,%d,%.17g,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                model["beta"],model["dtau"],model["Geometry"]["Lattice"]["L"]...,
                model["HubbardModel"]["U_mean"][1],length(signs),real(mean(signs)),imag(mean(signs)),
                real(pooled),imag(pooled),real(corrected),imag(corrected),errorbar)
    end
    println("Wrote ",output,"; jackknife uses aligned bins and includes component covariances")
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
