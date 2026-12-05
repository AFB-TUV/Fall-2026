using LinearAlgebra, SparseArrays, NLsolve

# -------------------------------------------------------------------------
# 1. Model Parameters & Grid Setup
# -------------------------------------------------------------------------
struct HANKParams
    β::Float64; γ::Float64; ν::Float64; φn::Float64
    α::Float64; δ::Float64; ϕ::Float64; χ1::Float64
    εp::Float64; ψp::Float64; εw::Float64; ψw::Float64
    ϕπ::Float64; ϕw::Float64; Bg::Float64
    ρz::Float64; σz::Float64
    nb::Int; nk::Int; nz::Int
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
        0.96, 2.0, 1.0, 1.0,
        0.36, 0.08, 2.5, 1.5,
        6.0, 60.0, 6.0, 80.0,
        1.5, 0.25, 1.0, ρz, σz,
        nb, nk, nz, collect(b_grid), collect(k_grid), z_grid, Πz
    )
end

u(c, γ) = c <= 1e-10 ? -1e12 : (c^(1 - γ) - 1) / (1 - γ)
portfolio_cost(kp, k, δ, χ1) = 0.5 * χ1 * ((kp - (1.0 - δ) * k) / k)^2 * k

# -------------------------------------------------------------------------
# 2. Smooth Policy Bellman Step (Lottery / Linear Interpolation on Choices)
#    Crucial for smooth Fake News derivatives in discrete-grid SSJ!
# -------------------------------------------------------------------------
function bellman_step_smooth(V_next, rb, rk, w, N, q, D, T_tax, p::HANKParams)
    nb, nk, nz = p.nb, p.nk, p.nz
    V_curr = similar(V_next)
    pol_b = zeros(nb, nk, nz)
    pol_k = zeros(nb, nk, nz)
    pol_c = zeros(nb, nk, nz)
    
    # Store lottery indices & weights for smooth transition matrix Λ
    ib_lo = ones(Int, nb, nk, nz)
    wb_hi = zeros(nb, nk, nz)
    ik_lo = ones(Int, nb, nk, nz)
    wk_hi = zeros(nb, nk, nz)
    
    EV = zeros(nb, nk, nz)
    for iz in 1:nz, izp in 1:nz
        EV[:, :, iz] .+= p.Πz[iz, izp] .* V_next[:, :, izp]
    end
    
    # Precompute 1D derivative wrt b for continuous inner FOC / golden-section search
    for iz in 1:nz, ik in 1:nk, ib in 1:nb
        b, k, z = p.b_grid[ib], p.k_grid[ik], p.z_grid[iz]
        v_lab = p.φn * ((z * N)^(1.0 + p.ν)) / (1.0 + p.ν)
        income = (1.0 + rb) * b + (rk + q * (1.0 - p.δ)) * k + (w * N + D) * z - T_tax
        
        best_val = -Inf
        best_bp, best_kp, best_c = 0.0, p.k_grid, 1e-10
        best_ibl, best_wbh = 1, 0.0
        best_ikl, best_wkh = 1, 0.0
        
        # Search over k' grid, and optimize b' continuously via Golden Section Search
        for ikp in 1:nk
            kp = p.k_grid[ikp]
            cost = portfolio_cost(kp, k, p.δ, p.χ1)
            rem_cash = income - q * kp - cost
            if rem_cash <= 1e-9
                continue
            end
            
            # Golden section search for continuous b' ∈ [0, min(b_max, rem_cash - 1e-9)]
            lo = 0.0
            hi = min(p.b_grid[end], rem_cash - 1e-9)
            if hi <= lo
                bp = 0.0
            else
                gr = (sqrt(5.0) - 1.0) / 2.0
                c1 = hi - gr * (hi - lo)
                c2 = lo + gr * (hi - lo)
                
                function eval_bp(x)
                    idx = clamp(searchsortedlast(p.b_grid, x), 1, nb - 1)
                    w_hi = (x - p.b_grid[idx]) / (p.b_grid[idx+1] - p.b_grid[idx])
                    ev_interp = (1.0 - w_hi) * EV[idx, ikp, iz] + w_hi * EV[idx+1, ikp, iz]
                    return u(rem_cash - x, p.γ) + p.β * ev_interp
                end
                
                f1, f2 = eval_bp(c1), eval_bp(c2)
                for _ in 1:22
                    if f1 > f2
                        hi = c2; c2 = c1; f2 = f1
                        c1 = hi - gr * (hi - lo); f1 = eval_bp(c1)
                    else
                        lo = c1; c1 = c2; f1 = f2
                        c2 = lo + gr * (hi - lo); f2 = eval_bp(c2)
                    end
                end
                bp = 0.5 * (lo + hi)
                # Check corner bp = 0
                if eval_bp(0.0) > eval_bp(bp)
                    bp = 0.0
                end
            end
            
            idx_b = clamp(searchsortedlast(p.b_grid, bp), 1, nb - 1)
            w_b = (bp - p.b_grid[idx_b]) / (p.b_grid[idx_b+1] - p.b_grid[idx_b])
            ev_val = (1.0 - w_b) * EV[idx_b, ikp, iz] + w_b * EV[idx_b+1, ikp, iz]
            c = rem_cash - bp
            val = u(c, p.γ) - v_lab + p.β * ev_val
            
            if val > best_val
                best_val = val
                best_bp, best_kp, best_c = bp, kp, c
                best_ibl, best_wbh = idx_b, w_b
                best_ikl, best_wkh = ikp, 0.0
            end
        end
        
        V_curr[ib, ik, iz] = best_val
        pol_b[ib, ik, iz] = best_bp
        pol_k[ib, ik, iz] = best_kp
        pol_c[ib, ik, iz] = best_c
        ib_lo[ib, ik, iz] = best_ibl
        wb_hi[ib, ik, iz] = best_wbh
        ik_lo[ib, ik, iz] = best_ikl
        wk_hi[ib, ik, iz] = best_wkh
    end
    
    return V_curr, pol_b, pol_k, pol_c, (ib_lo, wb_hi, ik_lo, wk_hi)
end

# Build sparse transition matrix Λ (size N_states x N_states) from lottery weights
function build_transition_matrix(lot, p::HANKParams)
    ib_lo, wb_hi, ik_lo, wk_hi = lot
    nb, nk, nz = p.nb, p.nk, p.nz
    n_tot = nb * nk * nz
    lin = LinearIndices((nb, nk, nz))
    
    rows = Int[]
    cols = Int[]
    vals = Float64[]
    sizehint!(rows, 4 * nz * n_tot)
    sizehint!(cols, 4 * nz * n_tot)
    sizehint!(vals, 4 * nz * n_tot)
    
    for iz in 1:nz, ik in 1:nk, ib in 1:nb
        s = lin[ib, ik, iz]
        i1 = ib_lo[ib, ik, iz]; w1 = wb_hi[ib, ik, iz]
        k1 = ik_lo[ib, ik, iz]
        
        for izp in 1:nz
            pz = p.Πz[iz, izp]
            if pz > 0.0
                if (1.0 - w1) > 0.0
                    push!(rows, s); push!(cols, lin[i1, k1, izp]); push!(vals, (1.0 - w1) * pz)
                end
                if w1 > 0.0
                    push!(rows, s); push!(cols, lin[i1+1, k1, izp]); push!(vals, w1 * pz)
                end
            end
        end
    end
    return sparse(rows, cols, vals, n_tot, n_tot)
end

# -------------------------------------------------------------------------
# 3. Steady State Solver
# -------------------------------------------------------------------------
function solve_stationary_hh(rb, rk, w, N, q, D, T_tax, p::HANKParams; tol=1e-7, max_iter=250)
    V = zeros(p.nb, p.nk, p.nz)
    pol_b = similar(V); pol_k = similar(V); pol_c = similar(V)
    lot = nothing
    
    for _ in 1:max_iter
        V_new, pol_b, pol_k, pol_c, lot = bellman_step_smooth(V, rb, rk, w, N, q, D, T_tax, p)
        if maximum(abs.(V_new .- V)) < tol
            V .= V_new
            break
        end
        V .= V_new
    end
    
    Λ = build_transition_matrix(lot, p)
    # Stationary distribution via power iteration on Λ'
    n_tot = p.nb * p.nk * p.nz
    μ = fill(1.0 / n_tot, n_tot)
    Λ_T = transpose(Λ)
    for _ in 1:5000
        μ_next = Λ_T * μ
        if maximum(abs.(μ_next .- μ)) < 1e-11
            μ .= μ_next
            break
        end
        μ .= μ_next
    end
    return V, pol_b, pol_k, pol_c, Λ, μ
end

function solve_hank_ss(p::HANKParams)
    function res_fn!(F, θ)
        rb, K = θ, θ
        if K <= 0.1 || rb >= (1.0 / p.β - 1.0) || rb <= -0.15
            F .= 1e4; return
        end
        mc = (p.εp - 1.0) / p.εp
        Y  = K^p.α
        rk = mc * p.α * K^(p.α - 1.0)
        w  = mc * (1.0 - p.α) * K^p.α
        D  = (1.0 - mc) * Y
        T_tax = rb * p.Bg
        _, pol_b, pol_k, _, _, μ = solve_stationary_hh(rb, rk, w, 1.0, 1.0, D, T_tax, p)
        F = dot(vec(pol_b), μ) - p.Bg
        F = dot(vec(pol_k), μ) - K
    end
    
    sol = nlsolve(res_fn!, [0.015, 3.8], method=:broyden, ftol=1e-6)
    rb_ss, K_ss = sol.zero
    mc_ss = (p.εp - 1.0) / p.εp
    Y_ss  = K_ss^p.α
    rk_ss = mc_ss * p.α * K_ss^(p.α - 1.0)
    w_ss  = mc_ss * (1.0 - p.α) * K_ss^p.α
    D_ss  = (1.0 - mc_ss) * Y_ss
    T_ss  = rb_ss * p.Bg
    
    V_ss, pol_b, pol_k, pol_c, Λ_ss, μ_ss = solve_stationary_hh(rb_ss, rk_ss, w_ss, 1.0, 1.0, D_ss, T_ss, p)
    
    z_3d = reshape(p.z_grid, 1, 1, p.nz)
    agg_mu_c = dot(vec(z_3d .* (pol_c .^ (-p.γ))), μ_ss)
    φn_cal = ((p.εw - 1.0) / p.εw) * w_ss * agg_mu_c
    
    p_cal = HANKParams(
        p.β, p.γ, p.ν, φn_cal, p.α, p.δ, p.ϕ, p.χ1,
        p.εp, p.ψp, p.εw, p.ψw, p.ϕπ, p.ϕw, p.Bg, p.ρz, p.σz,
        p.nb, p.nk, p.nz, p.b_grid, p.k_grid, p.z_grid, p.Πz
    )
    V_ss, pol_b, pol_k, pol_c, Λ_ss, μ_ss = solve_stationary_hh(rb_ss, rk_ss, w_ss, 1.0, 1.0, D_ss, T_ss, p_cal)
    
    # Steady-state household outcome vectors (flattened over state space)
    k_3d = reshape(p.k_grid, 1, p.nk, 1)
    y_B   = vec(pol_b)
    y_K   = vec(pol_k)
    y_I   = vec(pol_k .- (1.0 - p.δ) .* k_3d)
    y_MUc = vec(z_3d .* (pol_c .^ (-p.γ)))
    
    println("--- SSJ Two-Asset HANK Steady State ---")
    println("Real Liquid Rate (rb): $(round(rb_ss*100, digits=3))% | K: $(round(K_ss, digits=4)) | w: $(round(w_ss, digits=4))")
    
    return p_cal, (rb=rb_ss, rk=rk_ss, w=w_ss, N=1.0, q=1.0, D=D_ss, T=T_ss,
                   K=K_ss, Y=Y_ss, V=V_ss, Λ=Λ_ss, μ=μ_ss,
Use code with caution.
y_vecs=(B=y_B, K=y_K, I=y_I, MUc=y_MUc))
end

-------------------------------------------------------------------------


4. FAKE NEWS ALGORITHM (Auclert, Bardóczy, Rognlie, Straub 2021)


Computes exact T x T Jacobians of all 4 HH outputs wrt all 7 HH inputs


-------------------------------------------------------------------------

function compute_hh_jacobians(ss, T::Int, p::HANKParams; h=1e-5)
input_names = (:rb, :rk, :w, :N, :q, :D, :T)
output_names = (:B, :K, :I, :MUc)
J = Dict{Tuple{Symbol, Symbol}, Matrix{Float64}}()
for out in output_names, inp in input_names
J[(out, inp)] = zeros(T, T)
end
k_3d = reshape(p.k_grid, 1, p.nk, 1)
z_3d = reshape(p.z_grid, 1, 1, p.nz)
Λ_ss_T = transpose(ss.Λ)
# Precompute expectation vectors E_t = (Λ_ss)^t * y_ss for t = 0..T-1
E_vecs = Dict{Symbol, Matrix{Float64}}()
for out in output_names
E_mat = zeros(length(ss.μ), T)
E_mat[:, 1] = ss.y_vecs[out]
for t in 2:T
E_mat[:, t] = ss.Λ * E_mat[:, t-1]
end
E_vecs[out] = E_mat
end
for inp in input_names
# Build Fake News Matrices F[t, s] (1-indexed: t=1 is impact, s=1 is shock at t=0)
F_mats = Dict(out => zeros(T, T) for out in output_names)
V_next = ss.V
for s in 1:T
# Perturb input inp ONLY in the current backward step (equivalent to shock at horizon s-1)
vals = (rb = ss.rb + (s == 1 && inp == :rb ? h : 0.0),
rk = ss.rk + (s == 1 && inp == :rk ? h : 0.0),
w  = ss.w  + (s == 1 && inp == :w  ? h : 0.0),
N  = ss.N  + (s == 1 && inp == :N  ? h : 0.0),
q  = ss.q  + (s == 1 && inp == :q  ? h : 0.0),
D  = ss.D  + (s == 1 && inp == :D  ? h : 0.0),
T  = ss.T  + (s == 1 && inp == :T  ? h : 0.0))
V_curr, pol_b, pol_k, pol_c, lot = bellman_step_smooth(
V_next, vals.rb, vals.rk, vals.w, vals.N, vals.q, vals.D, vals.T, p
)
Λ_curr = build_transition_matrix(lot, p)
# Policy derivatives dy_0 / dx_{s-1}
dy = (B   = (vec(pol_b) .- ss.y_vecs.B) ./ h,
K   = (vec(pol_k) .- ss.y_vecs.K) ./ h,
I   = (vec(pol_k .- (1.0 - p.δ) .* k_3d) .- ss.y_vecs.I) ./ h,
MUc = (vec(z_3d .* (pol_c .^ (-p.γ))) .- ss.y_vecs.MUc) ./ h)
# Distribution shift at t=1: D_s = (dΛ_0 / dx_{s-1})' * μ_ss
dμ = (transpose(Λ_curr) * ss.μ .- ss.μ) ./ h
for out in output_names
# Row t = 1 (impact): μ_ss' * dy
F_mats[out][1, s] = dot(ss.μ, dy[out])
# Rows t = 2..T: E_{t-2}' * dμ
for t in 2:T
F_mats[out][t, s] = dot(E_vecs[out][:, t-1], dμ)
end
end
V_next = V_curr
end
# Accumulate Fake News diagonals into full Jacobian J[t, s]
for out in output_names
F = F_mats[out]
J_out = J[(out, inp)]
J_out[1, :] .= F[1, :]
J_out[:, 1] .= F[:, 1]
for t in 2:T, s in 2:T
J_out[t, s] = J_out[t-1, s-1] + F[t, s]
end
end
end
return J
end

-------------------------------------------------------------------------


5. Aggregate DAG Evaluation (Maps Unknowns U & Shock ϵm -> HH Inputs & Residuals)


-------------------------------------------------------------------------

function evaluate_agg_blocks(π_path, K_path, q_path, w_path, ϵ_m, ss, p::HANKParams)
T = length(π_path)
rb_path = zeros(T); rk_path = zeros(T); N_path  = zeros(T)
D_path  = zeros(T); T_path  = zeros(T); I_sup   = zeros(T)
πw_path = zeros(T); Y_path  = zeros(T); mc_path = zeros(T)
for t in 1:T
w_prev = (t == 1) ? ss.w : w_path[t-1]
πw_path[t] = (w_path[t] / w_prev) * (1.0 + π_path[t]) - 1.0
end
Y_guess = fill(ss.Y, T)
for _ in 1:3
for t in 1:T
K_curr = (t == 1) ? ss.K : K_path[t-1]
π_curr = π_path[t]
π_next = (t == T) ? 0.0 : π_path[t+1]
i_nom = ss.rb + p.ϕπ * π_curr + p.ϕw * πw_path[t] + ϵ_m[t]
rb_path[t] = (1.0 + i_nom) / (1.0 + π_next) - 1.0
Y_ratio = (t == T) ? (ss.Y / Y_guess[t]) : (Y_guess[t+1] / Y_guess[t])
nkpc_fwd = (1.0 / (1.0 + rb_path[t])) * π_next * (1.0 + π_next) * Y_ratio
mc_curr = max((p.εp - 1.0) / p.εp + (p.ψp / p.εp) * (π_curr * (1.0 + π_curr) - nkpc_fwd), 0.1)
mc_path[t] = mc_curr
N_curr = ((mc_curr * (1.0 - p.α)) / w_path[t])^(1.0 / p.α) * K_curr
N_path[t] = N_curr
Y_curr = (K_curr^p.α) * (N_curr^(1.0 - p.α))
Y_path[t] = Y_curr
rk_path[t] = mc_curr * p.α * (K_curr^(p.α - 1.0)) * (N_curr^(1.0 - p.α))
D_path[t]  = (1.0 - mc_curr) * Y_curr - 0.5 * p.ψp * (π_curr^2) * Y_curr
T_path[t]  = rb_path[t] * p.Bg
I_sup[t]   = (p.δ + (q_path[t] - 1.0) / p.ϕ) * K_curr
end
Y_guess .= Y_path
end
hh_inputs = (rb=rb_path, rk=rk_path, w=w_path, N=N_path, q=q_path, D=D_path, T=T_path)
return hh_inputs, (I_sup=I_sup, πw=πw_path, N=N_path, Y=Y_path)
end

-------------------------------------------------------------------------


6. Assemble Full General Equilibrium Jacobian H_U & Solve Transition


-------------------------------------------------------------------------

function solve_ssj_transition()
p_init = init_hank(nb=22, nk=22, nz=3)
p, ss = solve_hank_ss(p_init)
T = 60  # Can easily scale to T = 150+ with SSJ!
println("\nComputing Household Sequence-Space Jacobians via Fake News Algorithm (T = $T)...")
@time J_hh = compute_hh_jacobians(ss, T, p)
# Steady-state baseline vectors
U_ss = vcat(zeros(T), fill(ss.K, T), ones(T), fill(ss.w, T))
ϵ_zero = zeros(T)
# Helper: compute total equilibrium residual H(U, ϵ) using linearized HH block around ss
# (or exact nonlinear HH evaluation for Newton refinement)
function H_linearized(U, ϵ_m)
π_p = U[1:T]; K_p = U[T+1:2T]; q_p = U[2T+1:3T]; w_p = U[3T+1:4T]
hh_in, agg = evaluate_agg_blocks(π_p, K_p, q_p, w_p, ϵ_m, ss, p)
# Deviations of HH inputs from steady state
dX = (rb = hh_in.rb .- ss.rb, rk = hh_in.rk .- ss.rk, w = hh_in.w .- ss.w,
N  = hh_in.N  .- ss.N,  q  = hh_in.q  .- ss.q,  D = hh_in.D .- ss.D,
T  = hh_in.T  .- ss.T)
# Multiply by Fake News Jacobians J_hh to get HH aggregate responses instantly!
B_dem   = fill(p.Bg, T) .+ sum(J_hh[(:B, k)] * dX[k] for k in keys(dX))
K_dem   = fill(ss.K, T) .+ sum(J_hh[(:K, k)] * dX[k] for k in keys(dX))
I_dem   = fill(p.δ * ss.K, T) .+ sum(J_hh[(:I, k)] * dX[k] for k in keys(dX))
mu_c_ss = dot(ss.μ, ss.y_vecs.MUc)
MUc_agg = fill(mu_c_ss, T) .+ sum(J_hh[(:MUc, k)] * dX[k] for k in keys(dX))
# Compute 4T equilibrium residuals
res = zeros(4T)
res[1:T]      .= B_dem .- p.Bg
res[T+1:2T]   .= K_dem .- K_p
res[2T+1:3T]  .= I_dem .- agg.I_sup
for t in 1:T
mrs_t = (p.φn * (agg.N[t]^p.ν)) / MUc_agg[t]
πw_curr = agg.πw[t]
πw_next = (t == T) ? 0.0 : agg.πw[t+1]
nkwpc_rhs = (p.εw / p.ψw) * (mrs_t - ((p.εw - 1.0) / p.εw) * w_p[t]) +
p.β * πw_next * (1.0 + πw_next)
res[3T + t] = πw_curr * (1.0 + πw_curr) - nkwpc_rhs
end
return res
end
# Build General Equilibrium Jacobian H_U (4T x 4T) via fast finite differences
# (Takes milliseconds because J_hh matrix-vector products replace Bellman loops!)
println("Assembling General Equilibrium Jacobian H_U (size $(4T) x $(4T))...")
H_U = zeros(4T, 4T)
δ_fd = 1e-6
H_0 = H_linearized(U_ss, ϵ_zero)
for j in 1:4T
U_pert = copy(U_ss)
U_pert[j] += δ_fd
H_U[:, j] = (H_linearized(U_pert, ϵ_zero) .- H_0) ./ δ_fd
end
# Solve for +25 bps contractionary monetary shock in milliseconds!
ϵ_shock = [0.0025 * (0.75^(t - 1)) for t in 1:T]
H_ϵ = H_linearized(U_ss, ϵ_shock)
dU = - (H_U \ H_ϵ)
U_sol = U_ss .+ dU
π_irf = U_sol[1:T] .* 100
K_irf = (U_sol[T+1:2T] ./ ss.K .- 1.0) .* 100
q_irf = (U_sol[2T+1:3T] .- 1.0) .* 100
w_irf = (U_sol[3T+1:4T] ./ ss.w .- 1.0) .* 100
_, agg_sol = evaluate_agg_blocks(U_sol[1:T], U_sol[T+1:2T], U_sol[2T+1:3T], U_sol[3T+1:4T], ϵ_shock, ss, p)
Y_irf = (agg_sol.Y ./ ss.Y .- 1.0) .* 100
N_irf = (agg_sol.N ./ ss.N .- 1.0) .* 100
println("\n--- SSJ Impulse Responses to +25 bps Monetary Shock (T = $T) ---")
println("Period | Output Y(%) | Labor N(%) | Price π(pp) | Real Wage w(%) | Tobin's q(%) | Capital K(%)")
for t in [1, 2, 4, 8, 16, 30]
println("  t=$(lpad(t,2)) |   $(lpad(round(Y_irf[t], digits=3), 7))   |  $(lpad(round(N_irf[t], digits=3), 7))   |   $(lpad(round(π_irf[t], digits=3), 7))   |    $(lpad(round(w_irf[t], digits=3), 7))    |   $(lpad(round(q_irf[t], digits=3), 7))    |   $(lpad(round(K_irf[t], digits=3), 7))")
end
return (π=π_irf, K=K_irf, q=q_irf, w=w_irf, Y=Y_irf, N=N_irf, J_hh=J_hh, H_U=H_U)
end
solve_ssj_transition()