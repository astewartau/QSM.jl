using FFTW
using Statistics
using LinearAlgebra
#using MriResearchTools

include("../utils/fgrad.jl")   # defines fgrad(chi, voxel_size)
include("../utils/bdiv.jl")    # defines bdiv(Gx, voxel_size)
include("../utils/sphere_kernel.jl")  # defines sphere_kernel(matrix_size, voxel_size, radius) and SMV(...)
include("../utils/kernels.jl")    # use dipole_kernel from kernels.jl
include("../utils/dataterm_mask.jl")    # defines dataterm_mask(mode, N_std, Mask)
include("../utils/gradient_mask.jl")    # defines gradient_mask(mode, iMag, Mask, fgrad, voxel_size, percentage)
include("../utils/cgsolve.jl")          # defines cgsolve(A, b, tol, max_iter)

function MEDI_L1(RDF, N_std, iMag, Mask, voxel_size::NTuple{3,Float64}; 
                 lambda=1000, B0_dir=(0, 0, 1), merit=false, smv=false, radius=5.0, 
                 data_weighting=1, gradient_weighting=1, percentage=0.9, 
                 cg_max_iter=100, cg_tol=0.01, max_iter=10, tol_norm_ratio=0.1)
    
    N_std = N_std .* float.(Mask)
    tempn = copy(N_std)
    
    D = dipole_kernel(size(RDF), voxel_size; bdir=B0_dir, method=:kspace)
    
    if smv
        SphereK = sphere_kernel(size(RDF), voxel_size, radius)
        Mask = SMV(Mask, SphereK)[1] .> 0.999
        D .= (1 .- SphereK) .* D
        RDF .= RDF .- SMV(RDF, SphereK)[1]
        RDF .= RDF .* Mask
        tempn .= sqrt.(SMV(tempn.^2, SphereK)[1] .+ tempn.^2)
    end
    
    m = dataterm_mask(data_weighting, tempn, Mask)
    b0 = m .* exp.(im .* RDF)
    grad = fgrad
    div = bdiv

    wG = gradient_mask(gradient_weighting, iMag, Mask, fgrad, voxel_size, percentage)
    
    Dconv(dx) = real(ifft(D .* fft(dx)))
    
    function gaussnewton()
        iter = 0
        χ = zeros(Float64, size(RDF))
        res_norm_ratio = Inf
        cost_data_history = zeros(Float64, max_iter)
        cost_reg_history = zeros(Float64, max_iter)
        badpoint = zeros(Float64, size(RDF))
        
        while (res_norm_ratio > tol_norm_ratio) && (iter < max_iter)
            iter += 1

            Vr = 1 ./ sqrt.(abs.(wG .* fgrad(real(χ), voxel_size)).^2 .+ 1e-6)
            w = m .* exp.(im .* real(ifft(D .* fft(χ))))
            
            reg0 = (dx) -> div(wG .* (Vr .* (wG .* fgrad(real(dx), voxel_size))), voxel_size)

            fidelity(dx) = Dconv(conj(w) .* w .* Dconv(dx))

            A(dx) = reg0(dx) + 2 * lambda * fidelity(dx)
            b = reg0(χ) + 2 * lambda * Dconv(real(conj(w) .* (-im) .* (w - b0)))
            dx = cgsolve(A, -b, cg_tol, cg_max_iter)

            res_norm_ratio = norm(dx[:]) / (norm(χ[:]) + 1e-6)
            χ .+= dx
            
            wres = m .* exp.(im .* real(ifft(D .* fft(χ)))) - b0
            cost_data_history[iter] = norm(wres[:], 2)
            cost = abs.(wG .* fgrad(χ, voxel_size))
            cost_reg_history[iter] = sum(cost)
            
            if merit
                wres .= wres .- mean(wres[Mask])
                a = wres[Mask]
                factor = std(abs.(a)) * 6
                wres .= abs.(wres) ./ factor
                wres[wres .< 1] .= 1
                badpoint[wres .> 1] .= 1
                N_std[Mask] .= N_std[Mask] .* (wres[Mask].^2)
                tempn .= N_std
                if smv
                    tempn .= sqrt.(SMV(tempn.^2, SphereK)[1] .+ tempn.^2)
                end
                m = dataterm_mask(data_weighting, tempn, Mask)
                b0 .= m .* exp.(im .* RDF)
            end
        end
        
        return χ, cost_reg_history[1:iter], cost_data_history[1:iter]
    end
    
    χ, cost_reg_history, cost_data_history = gaussnewton()
    
    χ = χ .* Mask
    
    return χ, cost_reg_history, cost_data_history
end
