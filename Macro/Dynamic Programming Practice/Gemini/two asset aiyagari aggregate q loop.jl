using LinearAlgebra, NLsolve

# -------------------------------------------------------------------------
# 1. Model Parameters & Grid Setup
# -------------------------------------------------------------------------
struct ModelParams
    β::Float64      # Discount factor
    γ::Float64      # Risk aversion
    α::Float64      # Capital share
    δ::Float64      # Depreciation rate
    ϕ::Float64      # Aggregate capital adjustment cost (Tobin's q curvature)
    χ1::Float64     # Household portfolio adjustment cost (creates rb < net rk)
    τ_i::Float64    # Investment wedge/tax (set > 0 to see q != 1 in steady state)
    Bg::Float64     # Exogenous liquid bond supply
    ρz::Float64     # Persistence of idiosyncratic productivity
    σz::Float64     # Volatility of idiosyncratic productivity
    nb::Int         # Liquid bond grid size
    nk::Int         # Illiquid capital grid size
    nz::Int         # Productivity grid size
    b_grid::Vector{Float64}
    k_grid::Vector{Float64}
    z_grid::Vector{Float64}
    Πz::Matrix{Float64}
end

function rouwenhorst(n::Int, ρ::Float64, σ::Float64)
    p = (1 + ρ) / 2
    Π = [p 1-p; 1-p p]
    for i in 3:n
        Π_old = Π
        Π = zeros(i, i)
        Π[1:i-1, 1:i-1] .+= p .* Π_old
        Π[1:i-1, 2:i]   .+= (1 - p) .* Π_old
        Π[2:i, 1:i-1]   .+= (1 - p) .* Π_old
        Π[2:i, 2:i]     .+= p .* Π_old
        Π[2:i-1, :]     ./= 2
    end
    ψ = σ / sqrt(1 - ρ^2) * sqrt(n - 1)
    z_grid = exp.(range(-ψ, ψ, length=n))
    stat_dist = (Π'^1000)[:, 1]
    z_grid ./= dot(z_grid, stat_dist)
    return z_grid, Π
end

function init_model(; nb=25, nk=25, nz=3, χ1=1.5, τ_i=0.05)
    ρz, σz = 0.90, 0.20
    z_grid, Πz = rouwenhorst(nz, ρz, σz)
    
    b_grid = range(0.0, 1.0, length=nb).^2 .* 8.0
    k_grid = 0.05 .+ range(0.0, 1.0, length=nk).^2 .* 15.0
    
    return ModelParams(
        0.96, 2.0, 0.36, 0.08, 2.5, χ1, τ_i, 1.0, ρz, σz,
        nb, nk, nz, collect(b_grid), collect(k_grid), z_grid, Πz
    )
end

u(c, γ) = c <= 1e-10 ? -1e12 : (c^(1 - γ) - 1) / (1 - γ)

# Household portfolio rebalancing cost on net deposit/withdrawal d = kp - (1 - δ)k
portfolio_cost(kp, k, δ, χ1) = 0.5 * χ1 * ((kp - (1.0 - δ) * k) / k)^2 * k

# -------------------------------------------------------------------------
# 2. Household Bellman Solver Given Prices (rb, rk, w, q)
# -------------------------------------------------------------------------
function solve_household(rb::Float64, rk::Float64, w::Float64, q::Float64, p::ModelParams;
                         tol=1e-6, max_iter=300, howard_steps=20)
    nb, nk, nz = p.nb, p.nk, p.nz
    V = zeros(nb, nk, nz)
    pol_b = zeros(nb, nk, nz)
    pol_k = zeros(nb, nk, nz)
    idx_b = ones(Int, nb, nk, nz)
    idx_k = ones(Int, nb, nk, nz)
    
    for iter in 1:max_iter
        V_new = similar(V)
        EV = zeros(nb, nk, nz)
        for iz in 1:nz, izp in 1:nz
            EV[:, :, iz] .+= p.Πz[iz, izp] .* V[:, :, izp]
        end
        
        for iz in 1:nz, ik in 1:nk, ib in 1:nb
            b, k, z = p.b_grid[ib], p.k_grid[ik], p.z_grid[iz]
            income = (1.0 + rb) * b + (rk + q * (1.0 - p.δ)) * k + w * z
            
            best_val = -Inf
            best_ib, best_ik = 1, 1
            
            for ikp in 1:nk
                kp = p.k_grid[ikp]
                cost = portfolio_cost(kp, k, p.δ, p.χ1)
                rem_cash = income - q * kp - cost
                if rem_cash <= 1e-10
                    continue
                end
                
                for ibp in 1:nb
                    bp = p.b_grid[ibp]
                    c = rem_cash - bp
                    if c <= 1e-10
                        break
                    end
                    val = u(c, p.γ) + p.β * EV[ibp, ikp, iz]
                    if val > best_val
                        best_val = val
                        best_ib, best_ik = ibp, ikp
                    end
                end
            end
            
            V_new[ib, ik, iz] = best_val
            idx_b[ib, ik, iz] = best_ib
            idx_k[ib, ik, iz] = best_ik
            pol_b[ib, ik, iz] = p.b_grid[best_ib]
            pol_k[ib, ik, iz] = p.k_grid[best_ik]
        end
        
        diff = maximum(abs.(V_new .- V))
        V .= V_new
        if diff < tol
            break
        end
        
        # Howard's Policy Improvement Step
        for _ in 1:howard_steps
            V_h = similar(V)
            for iz in 1:nz, ik in 1:nk, ib in 1:nb
                ibp, ikp = idx_b[ib, ik, iz], idx_k[ib, ik, iz]
                b, k, z = p.b_grid[ib], p.k_grid[ik], p.z_grid[iz]
                bp, kp = p.b_grid[ibp], p.k_grid[ikp]
                cost = portfolio_cost(kp, k, p.δ, p.χ1)
                c = (1.0 + rb)*b + (rk + q*(1.0 - p.δ))*k + w*z - bp - q*kp - cost
                ev = sum(p.Πz[iz, izp] * V[ibp, ikp, izp] for izp in 1:nz)
                V_h[ib, ik, iz] = u(c, p.γ) + p.β * ev
            end
            V .= V_h
        end
    end
    
    return pol_b, pol_k, idx_b, idx_k
end

# -------------------------------------------------------------------------
# 3. Stationary Distribution
# -------------------------------------------------------------------------
function stationary_distribution(idx_b, idx_k, p::ModelParams; tol=1e-9, max_iter=5000)
    nb, nk, nz = p.nb, p.nk, p.nz
    μ = fill(1.0 / (nb * nk * nz), nb, nk, nz)
    
    for _ in 1:max_iter
        μ_new = zeros(nb, nk, nz)
        for iz in 1:nz, ik in 1:nk, ib in 1:nb
            mass = μ[ib, ik, iz]
            if mass > 0.0
                ibp = idx_b[ib, ik, iz]
                ikp = idx_k[ib, ik, iz]
                for izp in 1:nz
                    μ_new[ibp, ikp, izp] += mass * p.Πz[iz, izp]
                end
            end
        end
        if maximum(abs.(μ_new .- μ)) < tol
            return μ_new
        end
        μ .= μ_new
    end
    return μ
end

# -------------------------------------------------------------------------
# 4. General Equilibrium Residual Loop Solving for (rb, K, q)
# -------------------------------------------------------------------------
function ge_residuals!(F, θ, p::ModelParams)
    rb, K, q = θ[1], θ[2], θ[3]
    
    if K <= 0.1 || q <= 0.2 || rb >= (1.0 / p.β - 1.0) || rb <= -0.2
        F .= 1e4
        return
    end
    
    # 1. Production firm factor prices
    rk = p.α * K^(p.α - 1.0)
    w  = (1.0 - p.α) * K^p.α
    
    # 2. Capital-goods producer supply curve from aggregate adjustment costs
    I_supply = (p.δ + (q - 1.0 - p.τ_i) / p.ϕ) * K
    if I_supply <= 0.0
        F .= 1e4
        return
    end
    
    # 3. Household block & invariant distribution
    pol_b, pol_k, idx_b, idx_k = solve_household(rb, rk, w, q, p)
    μ = stationary_distribution(idx_b, idx_k, p)
    
    # 4. Aggregate holdings & gross investment demand
    B_agg = sum(pol_b .* μ)
    K_agg = sum(pol_k .* μ)
    k_current = reshape(p.k_grid, 1, p.nk, 1)
    I_demand = sum((pol_k .- (1.0 - p.δ) .* k_current) .* μ)
    
    # 5. Market-clearing residuals
    F[1] = B_agg - p.Bg          # Liquid bond market clearing
    F[2] = K_agg - K             # Illiquid capital stock clearing
    F[3] = I_demand - I_supply   # Capital goods / Tobin's q clearing
    
    println("Guess: rb=$(round(rb, digits=5)), K=$(round(K, digits=4)), q=$(round(q, digits=4)) | " *
            "Res: [$(round(F[1], digits=5)), $(round(F[2], digits=5)), $(round(F[3], digits=5))]")
end

function solve_combined_ge()
    # χ1 = 1.5 creates the illiquidity spread (rb < net rk); τ_i = 0.05 shifts steady-state q
    p = init_model(nb=30, nk=30, nz=3, χ1=1.5, τ_i=0.05)
    
    # Initial guess [rb, K, q]
    θ0 = [0.015, 4.2, 1.05]
    
    res = nlsolve((F, θ) -> ge_residuals!(F, θ, p), θ0, method=:broyden, ftol=1e-5)
    
    rb_eq, K_eq, q_eq = res.zero
    rk_eq = p.α * K_eq^(p.α - 1.0)
    net_rk_eq = (rk_eq + q_eq * (1.0 - p.δ)) / q_eq - 1.0
    w_eq  = (1.0 - p.α) * K_eq^p.α
    spread = (net_rk_eq - rb_eq) * 100
    
    println("\n--- Combined Two-Asset General Equilibrium ---")
    println("Liquid Bond Rate (rb):      $(round(rb_eq * 100, digits=3))%")
    println("Net Return on Capital:      $(round(net_rk_eq * 100, digits=3))%")
    println("Illiquidity Spread:         $(round(spread, digits=3)) pp")
    println("Aggregate Capital (K):      $(round(K_eq, digits=4))")
    println("Tobin's q:                  $(round(q_eq, digits=4))")
    println("Equilibrium Wage (w):       $(round(w_eq, digits=4))")
    return res
end

solve_combined_ge()
