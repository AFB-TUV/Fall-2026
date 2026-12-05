using LinearAlgebra, NLsolve

# -------------------------------------------------------------------------
# 1. Model Parameters & Grid Setup
# -------------------------------------------------------------------------
struct HANKParams
    β::Float64      # Discount factor
    γ::Float64      # Risk aversion
    ν::Float64      # Inverse Frisch elasticity of labor supply
    φn::Float64     # Labor disutility weight (calibrated so N_ss = 1)
    α::Float64      # Capital share
    δ::Float64      # Depreciation rate
    ϕ::Float64      # Aggregate capital adjustment cost (Tobin's q)
    χ1::Float64     # Household portfolio adjustment cost (illiquidity wedge)
    εp::Float64     # Goods CES elasticity
    ψp::Float64     # Rotemberg price adjustment cost
    εw::Float64     # Labor union CES elasticity
    ψw::Float64     # Rotemberg wage adjustment cost
    ϕπ::Float64     # Taylor rule price inflation coefficient
    ϕw::Float64     # Taylor rule wage inflation coefficient
    Bg::Float64     # Exogenous liquid government bond supply
    ρz::Float64
    σz::Float64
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
        0.96, 2.0, 1.0, 1.0, # β, γ, ν (Frisch = 1), φn (updated in SS)
        0.36, 0.08, 2.5, 1.5,
        6.0, 60.0,           # Goods εp = 6, Rotemberg ψp = 60
        6.0, 80.0,           # Labor εw = 6, Rotemberg ψw = 80 (stickier wages)
        1.5, 0.25,           # Taylor rule weights on π and πw
        1.0, ρz, σz, nb, nk, nz,
        collect(b_grid), collect(k_grid), z_grid, Πz
    )
end

u(c, γ) = c <= 1e-10 ? -1e12 : (c^(1 - γ) - 1) / (1 - γ)
portfolio_cost(kp, k, δ, χ1) = 0.5 * χ1 * ((kp - (1.0 - δ) * k) / k)^2 * k

# -------------------------------------------------------------------------
# 2. Household Bellman Step (Separable Labor Disutility + Policy Extraction)
# -------------------------------------------------------------------------
function bellman_step(V_next, rb, rk, w, N, q, D, T_tax, p::HANKParams)
    nb, nk, nz = p.nb, p.nk, p.nz
    V_curr = similar(V_next)
    idx_b = ones(Int, nb, nk, nz)
    idx_k = ones(Int, nb, nk, nz)
    pol_c = zeros(nb, nk, nz)
    
    EV = zeros(nb, nk, nz)
    for iz in 1:nz, izp in 1:nz
        EV[:, :, iz] .+= p.Πz[iz, izp] .* V_next[:, :, izp]
    end
    
    for iz in 1:nz, ik in 1:nk, ib in 1:nb
        b, k, z = p.b_grid[ib], p.k_grid[ik], p.z_grid[iz]
        # Labor disutility from working z * N hours
        v_lab = p.φn * ((z * N)^(1.0 + p.ν)) / (1.0 + p.ν)
        income = (1.0 + rb) * b + (rk + q * (1.0 - p.δ)) * k + (w * N + D) * z - T_tax
        
        best_val = -Inf
        best_ib, best_ik = 1, 1
        best_c = 1e-10
        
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
                val = u(c, p.γ) - v_lab + p.β * EV[ibp, ikp, iz]
                if val > best_val
                    best_val = val
                    best_ib, best_ik = ibp, ikp
                    best_c = c
                end
            end
        end
        V_curr[ib, ik, iz] = best_val
        idx_b[ib, ik, iz] = best_ib
        idx_k[ib, ik, iz] = best_ik
        pol_c[ib, ik, iz] = best_c
    end
    return V_curr, idx_b, idx_k, pol_c
end

# -------------------------------------------------------------------------
# 3. Stationary Household Solver & Distribution
# -------------------------------------------------------------------------
function solve_stationary_hh(rb, rk, w, N, q, D, T_tax, p::HANKParams; tol=1e-6, max_iter=300)
    V = zeros(p.nb, p.nk, p.nz)
    idx_b = ones(Int, p.nb, p.nk, p.nz)
    idx_k = ones(Int, p.nb, p.nk, p.nz)
    pol_c = zeros(p.nb, p.nk, p.nz)
    
    for _ in 1:max_iter
        V_new, idx_b, idx_k, pol_c = bellman_step(V, rb, rk, w, N, q, D, T_tax, p)
        if maximum(abs.(V_new .- V)) < tol
            V .= V_new
            break
        end
        V .= V_new
        
        # Howard policy improvement
        for _ in 1:15
            V_h = similar(V)
            for iz in 1:p.nz, ik in 1:p.nk, ib in 1:p.nb
                ibp, ikp = idx_b[ib, ik, iz], idx_k[ib, ik, iz]
                z = p.z_grid[iz]
                c = pol_c[ib, ik, iz]
                v_lab = p.φn * ((z * N)^(1.0 + p.ν)) / (1.0 + p.ν)
                ev = sum(p.Πz[iz, izp] * V[ibp, ikp, izp] for izp in 1:p.nz)
                V_h[ib, ik, iz] = u(c, p.γ) - v_lab + p.β * ev
            end
            V .= V_h
        end
    end
    
    pol_b = [p.b_grid[idx_b[ib, ik, iz]] for ib in 1:p.nb, ik in 1:p.nk, iz in 1:p.nz]
    pol_k = [p.k_grid[idx_k[ib, ik, iz]] for ib in 1:p.nb, ik in 1:p.nk, iz in 1:p.nz]
    return V, pol_b, pol_k, pol_c, idx_b, idx_k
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
# 4. Zero-Inflation Steady State (π = πw = 0, N_ss = 1)
# -------------------------------------------------------------------------
function ss_residuals!(F, θ, p::HANKParams)
    rb, K = θ, θ
    if K <= 0.1 || rb >= (1.0 / p.β - 1.0) || rb <= -0.15
        F .= 1e4
        return
    end
    
    mc = (p.εp - 1.0) / p.εp
    Y  = K^p.α
    rk = mc * p.α * K^(p.α - 1.0)
    w  = mc * (1.0 - p.α) * K^p.α
    D  = (1.0 - mc) * Y
    T_tax = rb * p.Bg
    
    _, pol_b, pol_k, _, idx_b, idx_k = solve_stationary_hh(rb, rk, w, 1.0, 1.0, D, T_tax, p)
    μ = stationary_distribution(idx_b, idx_k, p)
    
    F = sum(pol_b .* μ) - p.Bg
    F = sum(pol_k .* μ) - K
end

function solve_hank_ss(p::HANKParams)
    res = nlsolve((F, θ) -> ss_residuals!(F, θ, p), [0.015, 3.8], method=:broyden, ftol=1e-5)
    rb_ss, K_ss = res.zero
    mc_ss = (p.εp - 1.0) / p.εp
    Y_ss  = K_ss^p.α
    rk_ss = mc_ss * p.α * K_ss^(p.α - 1.0)
    w_ss  = mc_ss * (1.0 - p.α) * K_ss^p.α
    D_ss  = (1.0 - mc_ss) * Y_ss
    T_ss  = rb_ss * p.Bg
    
    V_ss, pol_b, pol_k, pol_c, idx_b, idx_k = solve_stationary_hh(rb_ss, rk_ss, w_ss, 1.0, 1.0, D_ss, T_ss, p)
    μ_ss = stationary_distribution(idx_b, idx_k, p)
    
    # Calibrate labor disutility weight φn so steady-state NKWPC holds at N_ss = 1:
    # φn * (1^ν) = ((εw - 1)/εw) * w_ss * ∫ z * c^(-γ) dμ
    z_3d = reshape(p.z_grid, 1, 1, p.nz)
    agg_mu_c = sum(z_3d .* (pol_c .^ (-p.γ)) .* μ_ss)
    φn_cal = ((p.εw - 1.0) / p.εw) * w_ss * agg_mu_c
    
    p_cal = HANKParams(
        p.β, p.γ, p.ν, φn_cal, p.α, p.δ, p.ϕ, p.χ1,
        p.εp, p.ψp, p.εw, p.ψw, p.ϕπ, p.ϕw, p.Bg, p.ρz, p.σz,
        p.nb, p.nk, p.nz, p.b_grid, p.k_grid, p.z_grid, p.Πz
    )
    # Recompute V_ss with calibrated φn_cal (policy functions unchanged since N=1 is fixed)
    V_ss, _, _, _, _, _ = solve_stationary_hh(rb_ss, rk_ss, w_ss, 1.0, 1.0, D_ss, T_ss, p_cal)
    
    println("--- Two-Asset HANK Steady State (Sticky Prices + Sticky Wages) ---")
    println("Real Liquid Rate (rb):      $(round(rb_ss * 100, digits=3))%")
    println("Net Return on Capital:      $(round((rk_ss - p.δ) * 100, digits=3))%")
    println("Aggregate Capital (K):      $(round(K_ss, digits=4))")
    println("Real Wage (w):              $(round(w_ss, digits=4))")
    println("Calibrated Labor Weight φn: $(round(φn_cal, digits=4))")
    
    return p_cal, (rb=rb_ss, K=K_ss, Y=Y_ss, rk=rk_ss, w=w_ss, D=D_ss, V=V_ss, μ=μ_ss)
end

# -------------------------------------------------------------------------
# 5. Dynamic Transition Path with Sticky Prices & Sticky Wages
#    Solves for 4T variables: {π_t, K_{t+1}, q_t, w_t} over t = 1..T
# -------------------------------------------------------------------------
function transition_residuals!(F, X, ss, ϵ_m::Vector{Float64}, T::Int, p::HANKParams)
    π_path = X[1:T]
    K_path = X[T+1:2T]
    q_path = X[2T+1:3T]
    w_path = X[3T+1:4T]
    
    rb_path = zeros(T)
    rk_path = zeros(T)
    N_path  = zeros(T)
    D_path  = zeros(T)
    T_path  = zeros(T)
    I_sup   = zeros(T)
    πw_path = zeros(T)
    
    # Pass 1: Aggregate supply, NKPC, Taylor rule, and demand-determined labor N_t
    Y_path  = zeros(T)
    mc_path = zeros(T)
    
Use code with caution.
# Compute wage inflation path from real wage & price inflation identity:
# 1 + πw_t = (w_t / w_{t-1}) * (1 + π_t)
for t in 1:T
w_prev = (t == 1) ? ss.w : w_path[t-1]
πw_path[t] = (w_path[t] / w_prev) * (1.0 + π_path[t]) - 1.0
end
# Approximate Y_next for NKPC forward term (iterated once for accuracy)
Y_guess = fill(ss.Y, T)
for _ in 1:2
for t in 1:T
K_curr = (t == 1) ? ss.K : K_path[t-1]
π_curr = π_path[t]
π_next = (t == T) ? 0.0 : π_path[t+1]
w_curr = w_path[t]
q_curr = q_path[t]
# Taylor Rule reacting to both price and wage inflation + Fisher equation
i_nom = ss.rb + p.ϕπ * π_curr + p.ϕw * πw_path[t] + ϵ_m[t]
rb_path[t] = (1.0 + i_nom) / (1.0 + π_next) - 1.0
# Invert Price NKPC for real marginal cost mc_t
Y_next_over_curr = (t == T) ? (ss.Y / Y_guess[t]) : (Y_guess[t+1] / Y_guess[t])
nkpc_fwd = (1.0 / (1.0 + rb_path[t])) * π_next * (1.0 + π_next) * Y_next_over_curr
mc_curr = (p.εp - 1.0) / p.εp + (p.ψp / p.εp) * (π_curr * (1.0 + π_curr) - nkpc_fwd)
mc_curr = max(mc_curr, 0.1)
mc_path[t] = mc_curr
# Demand-determined labor N_t from firm labor FOC: w_t = mc_t * (1-α) * K_t^α * N_t^(-α)
N_curr = ((mc_curr * (1.0 - p.α)) / w_curr)^(1.0 / p.α) * K_curr
N_path[t] = N_curr
Y_curr = (K_curr^p.α) * (N_curr^(1.0 - p.α))
Y_path[t] = Y_curr
# Rental rate of capital, monopoly profits (net of Rotemberg costs), & taxes
rk_path[t] = mc_curr * p.α * (K_curr^(p.α - 1.0)) * (N_curr^(1.0 - p.α))
rotemberg_p = 0.5 * p.ψp * (π_curr^2) * Y_curr
D_path[t] = (1.0 - mc_curr) * Y_curr - rotemberg_p
T_path[t] = rb_path[t] * p.Bg
I_sup[t] = (p.δ + (q_curr - 1.0) / p.ϕ) * K_curr
end
Y_guess .= Y_path
end
# Pass 2: Backward Induction of Household Value Functions
idx_b_path = Array{Int}(undef, p.nb, p.nk, p.nz, T)
idx_k_path = Array{Int}(undef, p.nb, p.nk, p.nz, T)
pol_c_path = Array{Float64}(undef, p.nb, p.nk, p.nz, T)
V_next = ss.V
for t in T:-1:1
V_curr, ib, ik, pc = bellman_step(V_next, rb_path[t], rk_path[t], w_path[t],
N_path[t], q_path[t], D_path[t], T_path[t], p)
idx_b_path[:, :, :, t] = ib
idx_k_path[:, :, :, t] = ik
pol_c_path[:, :, :, t] = pc
V_next = V_curr
end
# Pass 3: Forward Distribution & 4 Market-Clearing / NKWPC Residuals per period
μ_curr = ss.μ
k_grid_3d = reshape(p.k_grid, 1, p.nk, 1)
z_grid_3d = reshape(p.z_grid, 1, 1, p.nz)
for t in 1:T
ib = idx_b_path[:, :, :, t]
ik = idx_k_path[:, :, :, t]
pc = pol_c_path[:, :, :, t]
pol_b = [p.b_grid[ib[i, j, k]] for i in 1:p.nb, j in 1:p.nk, k in 1:p.nz]
pol_k = [p.k_grid[ik[i, j, k]] for i in 1:p.nb, j in 1:p.nk, k in 1:p.nz]
B_dem = sum(pol_b .* μ_curr)
K_dem = sum(pol_k .* μ_curr)
I_dem = sum((pol_k .- (1.0 - p.δ) .* k_grid_3d) .* μ_curr)
# Aggregate marginal utility of consumption weighted by productivity z
agg_mu_c = sum(z_grid_3d .* (pc .^ (-p.γ)) .* μ_curr)
mrs_t = (p.φn * (N_path[t]^p.ν)) / agg_mu_c
πw_curr = πw_path[t]
πw_next = (t == T) ? 0.0 : πw_path[t+1]
nkwpc_rhs = (p.εw / p.ψw) * (mrs_t - ((p.εw - 1.0) / p.εw) * w_path[t]) +
p.β * πw_next * (1.0 + πw_next)
F[t]      = B_dem - p.Bg                            # 1. Bond market clearing (pins π_t)
F[T + t]  = K_dem - K_path[t]                       # 2. Capital stock clearing (pins K_{t+1})
F[2T + t] = I_dem - I_sup[t]                        # 3. Tobin's q clearing (pins q_t)
F[3T + t] = πw_curr * (1.0 + πw_curr) - nkwpc_rhs   # 4. Wage Phillips Curve (pins w_t)
μ_curr = forward_distribution(μ_curr, ib, ik, p)
end
end
function run_sticky_wage_hank()
p_init = init_hank(nb=20, nk=20, nz=3)
p, ss = solve_hank_ss(p_init)
T = 25
# +25 bps contractionary monetary policy shock
ϵ_m = [0.0025 * (0.6^(t - 1)) for t in 1:T]
# Initial guess for [π_path, K_path, q_path, w_path]
X0 = vcat(zeros(T), fill(ss.K, T), ones(T), fill(ss.w, T))
println("\nSolving sticky-price + sticky-wage HANK transition path...")
res = nlsolve((F, X) -> transition_residuals!(F, X, ss, ϵ_m, T, p),
X0, method=:broyden, ftol=1e-4, iterations=120)
π_irf = res.zero[1:T] .* 100
K_irf = (res.zero[T+1:2T] ./ ss.K .- 1.0) .* 100
q_irf = (res.zero[2T+1:3T] .- 1.0) .* 100
w_irf = (res.zero[3T+1:4T] ./ ss.w .- 1.0) .* 100
println("\n--- Impact Responses (t = 1) ---")
println("Price Inflation (π_1):      $(round(π_irf, digits=3)) pp")
println("Real Wage (w_1):            $(round(w_irf, digits=3))%")
println("Tobin's q (q_1):            $(round(q_irf, digits=3))%")
println("Next-Period Capital (K_2):  $(round(K_irf, digits=3))%")
return res
end
run_sticky_wage_hank()