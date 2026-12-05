using LinearAlgebra, NLsolve

# -------------------------------------------------------------------------
# 1. HANK Model Parameters & Grid Setup
# -------------------------------------------------------------------------
struct HANKParams
    β::Float64      # Household discount factor
    γ::Float64      # Risk aversion
    α::Float64      # Capital share
    δ::Float64      # Depreciation rate
    ϕ::Float64      # Aggregate capital adjustment cost (Tobin's q)
    χ1::Float64     # Household portfolio adjustment cost (illiquidity wedge)
    ε::Float64      # CES elasticity of substitution across goods
    ψp::Float64     # Rotemberg price adjustment cost parameter
    ϕπ::Float64     # Taylor rule inflation coefficient
    Bg::Float64     # Exogenous liquid government bond supply
    ρz::Float64     # Persistence of idiosyncratic productivity
    σz::Float64     # Volatility of idiosyncratic productivity
    nb::Int
    nk::Int
    nz::Int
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

function init_hank(; nb=25, nk=25, nz=3)
    ρz, σz = 0.90, 0.20
    z_grid, Πz = rouwenhorst(nz, ρz, σz)
    b_grid = range(0.0, 1.0, length=nb).^2 .* 8.0
    k_grid = 0.05 .+ range(0.0, 1.0, length=nk).^2 .* 15.0
    
    return HANKParams(
        0.96, 2.0, 0.36, 0.08, 2.5, 1.5,
        6.0,   # ε = 6 => steady-state markup = 20%, mc = 5/6
        60.0,  # ψp = 60 => NKPC slope κ = (ε - 1)/ψp ≈ 0.083
        1.5,   # Taylor rule ϕπ = 1.5
        1.0, ρz, σz, nb, nk, nz,
        collect(b_grid), collect(k_grid), z_grid, Πz
    )
end

u(c, γ) = c <= 1e-10 ? -1e12 : (c^(1 - γ) - 1) / (1 - γ)
portfolio_cost(kp, k, δ, χ1) = 0.5 * χ1 * ((kp - (1.0 - δ) * k) / k)^2 * k

# -------------------------------------------------------------------------
# 2. Single-Period Bellman Step (Used for Both Steady State & Backward Pass)
# -------------------------------------------------------------------------
function bellman_step(V_next, rb, rk, w, q, D, T_tax, p::HANKParams)
    nb, nk, nz = p.nb, p.nk, p.nz
    V_curr = similar(V_next)
    idx_b = ones(Int, nb, nk, nz)
    idx_k = ones(Int, nb, nk, nz)
    
    EV = zeros(nb, nk, nz)
    for iz in 1:nz, izp in 1:nz
        EV[:, :, iz] .+= p.Πz[iz, izp] .* V_next[:, :, izp]
    end
    
    for iz in 1:nz, ik in 1:nk, ib in 1:nb
        b, k, z = p.b_grid[ib], p.k_grid[ik], p.z_grid[iz]
        # Dividends D distributed proportional to productivity z; lump-sum tax T_tax funds rb*Bg
        income = (1.0 + rb) * b + (rk + q * (1.0 - p.δ)) * k + (w + D) * z - T_tax
        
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
        V_curr[ib, ik, iz] = best_val
        idx_b[ib, ik, iz] = best_ib
        idx_k[ib, ik, iz] = best_ik
    end
    return V_curr, idx_b, idx_k
end

# -------------------------------------------------------------------------
# 3. Stationary Household Solver & Distribution
# -------------------------------------------------------------------------
function solve_stationary_hh(rb, rk, w, q, D, T_tax, p::HANKParams; tol=1e-6, max_iter=300)
    V = zeros(p.nb, p.nk, p.nz)
    idx_b = ones(Int, p.nb, p.nk, p.nz)
    idx_k = ones(Int, p.nb, p.nk, p.nz)
    
    for _ in 1:max_iter
        V_new, idx_b, idx_k = bellman_step(V, rb, rk, w, q, D, T_tax, p)
        if maximum(abs.(V_new .- V)) < tol
            V .= V_new
            break
        end
        V .= V_new
        
        # Howard acceleration
        for _ in 1:15
            V_h = similar(V)
            for iz in 1:p.nz, ik in 1:p.nk, ib in 1:p.nb
                ibp, ikp = idx_b[ib, ik, iz], idx_k[ib, ik, iz]
                b, k, z = p.b_grid[ib], p.k_grid[ik], p.z_grid[iz]
                bp, kp = p.b_grid[ibp], p.k_grid[ikp]
                cost = portfolio_cost(kp, k, p.δ, p.χ1)
                c = (1.0 + rb)*b + (rk + q*(1.0 - p.δ))*k + (w + D)*z - T_tax - bp - q*kp - cost
                ev = sum(p.Πz[iz, izp] * V[ibp, ikp, izp] for izp in 1:p.nz)
                V_h[ib, ik, iz] = u(c, p.γ) + p.β * ev
            end
            V .= V_h
        end
    end
    
    pol_b = [p.b_grid[idx_b[ib, ik, iz]] for ib in 1:p.nb, ik in 1:p.nk, iz in 1:p.nz]
    pol_k = [p.k_grid[idx_k[ib, ik, iz]] for ib in 1:p.nb, ik in 1:p.nk, iz in 1:p.nz]
    return V, pol_b, pol_k, idx_b, idx_k
end

function forward_distribution(μ, idx_b, idx_k, p::HANKParams)
    μ_next = zeros(p.nb, p.nk, p.nz)
    for iz in 1:p.nz, ik in 1:p.nk, ib in 1:p.nb
        mass = μ[ib, ik, iz]
        if mass > 0.0
            ibp, ikp = idx_b[ib, ik, iz], idx_k[ib, ik, iz]
            for izp in 1:p.nz
                μ_next[ibp, ikp, izp] += mass * p.Πz[iz, izp]
            end
        end
    end
    return μ_next
end

function stationary_distribution(idx_b, idx_k, p::HANKParams; tol=1e-9)
    μ = fill(1.0 / (p.nb * p.nk * p.nz), p.nb, p.nk, p.nz)
    for _ in 1:5000
        μ_new = forward_distribution(μ, idx_b, idx_k, p)
        if maximum(abs.(μ_new .- μ)) < tol
            return μ_new
        end
        μ .= μ_new
    end
    return μ
end

# -------------------------------------------------------------------------
# 4. Zero-Inflation Steady State Solver (π = 0 => mc = (ε - 1)/ε, q = 1)
# -------------------------------------------------------------------------
function ss_residuals!(F, θ, p::HANKParams)
    rb, K = θ[1], θ[2]
    if K <= 0.1 || rb >= (1.0 / p.β - 1.0) || rb <= -0.15
        F .= 1e4
        return
    end
    
    # Steady-state New Keynesian block (π = 0, N = 1)
    mc = (p.ε - 1.0) / p.ε
    Y  = K^p.α
    rk = mc * p.α * K^(p.α - 1.0)
    w  = mc * (1.0 - p.α) * K^p.α
    D  = (1.0 - mc) * Y              # Monopoly profits
    T_tax = rb * p.Bg                # Fiscal budget balance
    q  = 1.0                         # Steady-state Tobin's q
    
    _, pol_b, pol_k, idx_b, idx_k = solve_stationary_hh(rb, rk, w, q, D, T_tax, p)
    μ = stationary_distribution(idx_b, idx_k, p)
    
    F[1] = sum(pol_b .* μ) - p.Bg
    F[2] = sum(pol_k .* μ) - K
end

function solve_hank_ss(p::HANKParams)
    res = nlsolve((F, θ) -> ss_residuals!(F, θ, p), [0.015, 3.8], method=:broyden, ftol=1e-5)
    rb_ss, K_ss = res.zero
    mc_ss = (p.ε - 1.0) / p.ε
    Y_ss  = K_ss^p.α
    rk_ss = mc_ss * p.α * K_ss^(p.α - 1.0)
    w_ss  = mc_ss * (1.0 - p.α) * K_ss^p.α
    D_ss  = (1.0 - mc_ss) * Y_ss
    T_ss  = rb_ss * p.Bg
    
    V_ss, pol_b, pol_k, idx_b, idx_k = solve_stationary_hh(rb_ss, rk_ss, w_ss, 1.0, D_ss, T_ss, p)
    μ_ss = stationary_distribution(idx_b, idx_k, p)
    
    println("--- Two-Asset HANK Steady State (Sticky Prices) ---")
    println("Real Liquid Rate (rb):      $(round(rb_ss * 100, digits=3))%")
    println("Net Return on Capital:      $(round((rk_ss - p.δ) * 100, digits=3))%")
    println("Aggregate Capital (K):      $(round(K_ss, digits=4))")
    println("Steady-State Output (Y):    $(round(Y_ss, digits=4))")
    println("Monopoly Dividends (D):     $(round(D_ss, digits=4))")
    
    return (rb=rb_ss, K=K_ss, Y=Y_ss, rk=rk_ss, w=w_ss, D=D_ss, V=V_ss, μ=μ_ss)
end

# -------------------------------------------------------------------------
# 5. Dynamic Transition Path (MIT Monetary Policy Shock)
#    Solves for paths {π_t, K_{t+1}, q_t} over t = 1..T
# -------------------------------------------------------------------------
function transition_residuals!(F, X, ss, ϵ_m::Vector{Float64}, T::Int, p::HANKParams)
    # Unpack guessed transition paths (t = 1..T)
    π_path = X[1:T]
    K_path = X[T+1:2T]     # K_{t+1} chosen at t
    q_path = X[2T+1:3T]
    
    # Pre-allocate aggregate paths
    rb_path = zeros(T)
    rk_path = zeros(T)
    w_path  = zeros(T)
    D_path  = zeros(T)
    T_path  = zeros(T)
    Y_path  = zeros(T)
    I_sup   = zeros(T)
    
    for t in 1:T
        K_curr = (t == 1) ? ss.K : K_path[t-1]
        π_curr = π_path[t]
        π_next = (t == T) ? 0.0 : π_path[t+1]
        q_curr = q_path[t]
        
        # Taylor Rule + Fisher Equation
        i_nom = ss.rb + p.ϕπ * π_curr + ϵ_m[t]
        rb_path[t] = (1.0 + i_nom) / (1.0 + π_next) - 1.0
        
        # Invert NKPC to get time-varying Real Marginal Cost mc_t
        Y_curr = K_curr^p.α
        Y_next = K_path[t]^p.α
        Y_path[t] = Y_curr
        
        nkpc_forward = (1.0 / (1.0 + rb_path[t])) * π_next * (1.0 + π_next) * (Y_next / Y_curr)
        mc_curr = (p.ε - 1.0) / p.ε + (p.ψp / p.ε) * (π_curr * (1.0 + π_curr) - nkpc_forward)
        
        # Factor prices & Rotemberg-adjusted monopoly dividends
        rk_path[t] = mc_curr * p.α * K_curr^(p.α - 1.0)
        w_path[t]  = mc_curr * (1.0 - p.α) * K_curr^p.α
        rotemberg_cost = 0.5 * p.ψp * π_curr^2 * Y_curr
        D_path[t]  = (1.0 - mc_curr) * Y_curr - rotemberg_cost
        T_path[t]  = rb_path[t] * p.Bg
        
Use code with caution.
# Capital producer investment supply from Tobin's q
I_sup[t] = (p.δ + (q_curr - 1.0) / p.ϕ) * K_curr
end
# Backward Induction of Household Value Functions from t = T down to 1
idx_b_path = Array{Int}(undef, p.nb, p.nk, p.nz, T)
idx_k_path = Array{Int}(undef, p.nb, p.nk, p.nz, T)
V_next = ss.V
for t in T:-1:1
V_curr, ib, ik = bellman_step(V_next, rb_path[t], rk_path[t], w_path[t],
q_path[t], D_path[t], T_path[t], p)
idx_b_path[:, :, :, t] = ib
idx_k_path[:, :, :, t] = ik
V_next = V_curr
end
# Forward Iteration of Distribution from t = 1 to T
μ_curr = ss.μ
k_grid_3d = reshape(p.k_grid, 1, p.nk, 1)
for t in 1:T
ib = idx_b_path[:, :, :, t]
ik = idx_k_path[:, :, :, t]
pol_b = [p.b_grid[ib[i, j, k]] for i in 1:p.nb, j in 1:p.nk, k in 1:p.nz]
pol_k = [p.k_grid[ik[i, j, k]] for i in 1:p.nb, j in 1:p.nk, k in 1:p.nz]
B_dem = sum(pol_b .* μ_curr)
K_dem = sum(pol_k .* μ_curr)
I_dem = sum((pol_k .- (1.0 - p.δ) .* k_grid_3d) .* μ_curr)
# 3 Market-Clearing Residuals at each period t:
F[t]      = B_dem - p.Bg         # Pins down inflation path π_t (via Taylor/Fisher)
F[T + t]  = K_dem - K_path[t]    # Pins down aggregate capital path K_{t+1}
F[2T + t] = I_dem - I_sup[t]     # Pins down Tobin's q path q_t
μ_curr = forward_distribution(μ_curr, ib, ik, p)
end
end
function run_hank_monetary_shock()
p = init_hank(nb=20, nk=20, nz=3)
ss = solve_hank_ss(p)
# Horizon T = 25 periods; +25 bps AR(1) contractionary monetary shock
T = 25
ϵ_m = [0.0025 * (0.6^(t - 1)) for t in 1:T]
# Initial guess: flat at steady state
X0 = vcat(zeros(T), fill(ss.K, T), ones(T))
println("\nSolving dynamic transition path for +25 bps monetary policy shock...")
res = nlsolve((F, X) -> transition_residuals!(F, X, ss, ϵ_m, T, p),
X0, method=:broyden, ftol=1e-4, iterations=100)
π_irf = res.zero[1:T] .* 100
K_irf = (res.zero[T+1:2T] ./ ss.K .- 1.0) .* 100
q_irf = (res.zero[2T+1:3T] .- 1.0) .* 100
println("\n--- Impact Responses (t = 1) ---")
println("Inflation (π_1):            $(round(π_irf[1], digits=3)) pp")
println("Tobin's q (q_1):            $(round(q_irf[1], digits=3))%")
println("Next-Period Capital (K_2):  $(round(K_irf[1], digits=3))%")
return res
end
run_hank_monetary_shock()