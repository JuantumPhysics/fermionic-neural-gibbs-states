using Test
using SmoQyDQMC
include(joinpath(@__DIR__, "export_energy_bins.jl"))

@testset "joint sign-weighted ratio jackknife" begin
    signs = ComplexF64[1.0, 0.8, 0.9, 1.0, 0.7]
    hopping = ComplexF64[1, 3, 2, -1, 4]
    # Exactly anticorrelated numerator components: total / sign is constant.
    interaction = 5 .* signs .- hopping
    pooled, corrected, err = ratio_jackknife(hopping .+ interaction, signs)
    @test pooled ≈ 5
    @test corrected ≈ 5
    @test err < 1e-13
    _, _, ek = ratio_jackknife(hopping, signs)
    _, _, ev = ratio_jackknife(interaction, signs)
    @test sqrt(ek^2+ev^2) > 0.1 # naïve independent propagation is incorrect
    ref_mean, ref_err = SmoQyDQMC.jackknife(/, hopping .+ interaction, signs)
    @test corrected ≈ ref_mean
    @test err ≈ ref_err atol=1e-13
    # Nonconstant and non-unit signs exercise bias correction.
    nums = ComplexF64[2, 3, -1, 7, 1]
    pooled, corrected, err = ratio_jackknife(nums,signs)
    ref_mean, ref_err = SmoQyDQMC.jackknife(/, nums, signs)
    @test corrected ≈ ref_mean
    @test err ≈ ref_err
    @test abs(corrected-pooled) > 1e-6
    @test_throws ErrorException ratio_jackknife(nums,zeros(ComplexF64,5))
    @test_throws ErrorException ratio_jackknife(ComplexF64[1,2],ComplexF64[1,0])
end
