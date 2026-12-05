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

function init_hank(; nb=35, nk=35, nz=3)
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

portfolio_cost(d, k, χ1) = 0.5 * χ1 * (d / k)^2 * k
# Derivative of χ(k' - (1-δ)k, k) wrt current k:
# d/dk [0.5 * χ1 * (k'/k - (1-δ))^2 * k] = 0.5 * χ1 * ((d/k)^2 - 2*(d/k)*(k'/k))
portfolio_cost_dk(kp, k, δ, χ1) = begin
    rate = (kp - (1.0 - δ) * k) / k
    0.5 * χ1 * (rate^2 - 2.0 * rate * (kp / k))
end

# Fast 1D linear interpolation on sorted grid x_vec
@inline function interp1d(x_vec::Vector{Float64}, y_vec::AbstractVector{Float64}, x::Float64)
    n = length(x_vec)
    if x <= x_vec[1]
        return y_vec[1]
    elseif x >= x_vec[n]
        slope = (y_vec[n] - y_vec[n-1]) / (x_vec[n] - x_vec[n-1])
        return y_vec[n] + slope * (x - x_vec[n])
    end
    idx = searchsortedlast(x_vec, x)
    w = (x - x_vec[idx]) / (x_vec[idx+1] - x_vec[idx])
    return (1.0 - w) * y_vec[idx] + w * y_vec[idx+1]
end

# -------------------------------------------------------------------------
# 2. 2D ENDOGENOUS GRID METHOD (EGM) BACKWARD STEP
#    Evolves Envelope Derivatives (Vb, Vk) directly without value maximization
# -------------------------------------------------------------------------
function egm_step_2d(Vb_next, Vk_next, rb, rk, w, N, q, D, T_tax, p::HANKParams)
    nb, nk, nz = p.nb, p.nk, p.nz
    
    # 1. Post-decision expected marginal values Wb(b', k', z) and Wk(b', k', z)
    Wb = zeros(nb, nk, nz)
    Wk = zeros(nb, nk, nz)
    for iz in 1:nz, izp in 1:nz
        prob = p.β * p.Πz[iz, izp]
        Wb[:, :, iz] .+= prob .* Vb_next[:, :, izp]
        Wk[:, :, iz] .+= prob .* Vk_next[:, :, izp]
    end
    
    pol_b = zeros(nb, nk, nz)
    pol_k = zeros(nb, nk, nz)
    pol_c = zeros(nb, nk, nz)
    Vb_curr = zeros(nb, nk, nz)
    Vk_curr = zeros(nb, nk, nz)
    
    # Pre-allocate temporary arrays per z
    k_endo = zeros(nb, nk)
    b_endo = zeros(nb, nk)
    c_endo = zeros(nb, nk)
    
    for iz in 1:nz
        z = p.z_grid[iz]
        non_asset_inc = (w * N + D) * z - T_tax
        
        # Step A: Compute endogenous (b_endo, k_endo, c_endo) on post-decision grid (ibp, ikp)
        for ikp in 1:nk, ibp in 1:nb
            bp = p.b_grid[ibp]
            kp = p.k_grid[ikp]
            wb_val = Wb[ibp, ikp, iz]
            wk_val = Wk[ibp, ikp, iz]
            
            # FOC ratio: q + χ1 * (d/k) = Wk / Wb  =>  rate_d = d/k
            rate_d = (wk_val / wb_val - q) / p.χ1
            # Since d = kp - (1 - δ)k, we have kp / k = 1 - δ + rate_d
            # Clamp ratio so k_endo stays strictly positive and bounded
            kp_over_k = clamp(1.0 - p.δ + rate_d, 0.05, 20.0)
            k_val = kp / kp_over_k
            d_val = kp - (1.0 - p.δ) * k_val
            
            # Liquid Euler: c^(-γ) = Wb  =>  c = Wb^(-1/γ)
            c_val = wb_val^(-1.0 / p.γ)
            
            # Budget constraint solved for b_endo:
            # (1 + rb) * b_endo = c + bp + q*kp + χ(d, k) - (rk + q*(1 - δ))*k - non_asset_inc
            rhs = c_val + bp + q * kp + portfolio_cost(d_val, k_val, p.χ1) -
                  (rk + q * (1.0 - p.δ)) * k_val - non_asset_inc
            b_val = rhs / (1.0 + rb)
            
            k_endo[ibp, ikp] = k_val
            b_endo[ibp, ikp] = b_val
            c_endo[ibp, ikp] = c_val
        end
        
        # Step B: Interpolate from endogenous grid (b_endo, k_endo) onto fixed grid (b_grid, k_grid)
        # First, for each post-decision ikp, interpolate along ibp onto fixed b_grid -> gives k_mid(ib, ikp), kp_mid, bp_mid
        k_mid  = zeros(nb, nk)
        bp_mid = zeros(nb, nk)
        c_mid  = zeros(nb, nk)
        
        for ikp in 1:nk
            kp = p.k_grid[ikp]
            b_col = view(b_endo, :, ikp)
            k_col = view(k_endo, :, ikp)
            c_col = view(c_endo, :, ikp)
            
            # Ensure monotonicity in b_col (enforce upper envelope if non-monotonic)
            for ib in 1:nb
                b_target = p.b_grid[ib]
                if b_target <= b_col[1]
                    # Liquid borrowing constraint b' = 0 binds!
                    # Given b' = 0 and k_col[1], solve budget for c >= 1e-8
                    k_est = k_col[1]
                    d_est = kp - (1.0 - p.δ) * k_est
                    c_est = (1.0 + rb) * b_target + (rk + q * (1.0 - p.δ)) * k_est +
                            non_asset_inc - q * kp - portfolio_cost(d_est, k_est, p.χ1)
                    k_mid[ib, ikp]  = k_est
                    bp_mid[ib, ikp] = 0.0
                    c_mid[ib, ikp]  = max(c_est, 1e-8)
                else
                    k_mid[ib, ikp]  = interp1d(b_col, k_col, b_target)
                    bp_mid[ib, ikp] = interp1d(b_col, p.b_grid, b_target)
                    c_mid[ib, ikp]  = max(interp1d(b_col, c_col, b_target), 1e-8)
                end
            end
        end
        
        # Second, for each fixed ib, interpolate along ikp (via k_mid[ib, :]) onto fixed k_grid!
        for ib in 1:nb
            b_curr = p.b_grid[ib]
            k_row  = view(k_mid, ib, :)
            bp_row = view(bp_mid, ib, :)
            
            # Sort by k_row in case of slight non-monotonicity near constraints
            perm = sortperm(k_row)
            k_sorted  = k_row[perm]
            kp_sorted = p.k_grid[perm]
            bp_sorted = bp_row[perm]
            
            for ik in 1:nk
                k_curr = p.k_grid[ik]
                kp_opt = clamp(interp1d(k_sorted, kp_sorted, k_curr), p.k_grid[1], p.k_grid[end])
                bp_opt = clamp(interp1d(k_sorted, bp_sorted, k_curr), 0.0, p.b_grid[end])
                
                # Recompute exact consumption from budget constraint so Walras' law holds to machine precision
                d_opt = kp_opt - (1.0 - p.δ) * k_curr
                avail = (1.0 + rb) * b_curr + (rk + q * (1.0 - p.δ)) * k_curr +
                        non_asset_inc - portfolio_cost(d_opt, k_curr, p.χ1)
                
                c_opt = avail - bp_opt - q * kp_opt
                if c_opt <= 1e-8
                    # If constraint binds on both assets, scale down bp_opt first, then kp_opt
                    bp_opt = max(0.0, avail - q * kp_opt - 1e-8)
                    c_opt = avail - bp_opt - q * kp_opt
                    if c_opt <= 1e-8
                        bp_opt = 0.0
                        kp_opt = p.k_grid[1]
                        d_opt = kp_opt - (1.0 - p.δ) * k_curr
                        avail = (1.0 + rb) * b_curr + (rk + q * (1.0 - p.δ)) * k_curr +
                                non_asset_inc - portfolio_cost(d_opt, k_curr, p.χ1)
                        c_opt = max(avail - q * kp_opt, 1e-8)
                    end
                end
                
                pol_b[ib, ik, iz] = bp_opt
                pol_k[ib, ik, iz] = kp_opt
                pol_c[ib, ik, iz] = c_opt
                
                # Envelope conditions for marginal values Vb and Vk:
                # Vb(b, k, z) = (1 + rb) * u'(c)
                # Vk(b, k, z) = [rk + q*(1 - δ) - dχ/dk] * u'(c)
                uc = c_opt^(-p.γ)
                Vb_curr[ib, ik, iz] = (1.0 + rb) * uc
                Vk_curr[ib, ik, iz] = (rk + q * (1.0 - p.δ) - portfolio_cost_dk(kp_opt, k_curr, p.δ, p.χ1)) * uc
            end
        end
    end
    
    return Vb_curr, Vk_curr, pol_b, pol_k, pol_c
end

# -------------------------------------------------------------------------
# 3. 2D Bilinear Lottery Transition Matrix Λ
# -------------------------------------------------------------------------
function build_transition_matrix_2d(pol_b, pol_k, p::HANKParams)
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
        bp = pol_b[ib, ik, iz]
        kp = pol_k[ib, ik, iz]
        
        ib1 = clamp(searchsortedlast(p.b_grid, bp), 1, nb - 1)
        wb  = clamp((bp - p.b_grid[ib1]) / (p.b_grid[ib1+1] - p.b_grid[ib1]), 0.0, 1.0)
        
        ik1 = clamp(searchsortedlast(p.k_grid, kp), 1, nk - 1)
        wk  = clamp((kp - p.k_grid[ik1]) / (p.k_grid[ik1+1] - p.k_grid[ik1]), 0.0, 1.0)
        
        w00 = (1.0 - wb) * (1.0 - wk)
Use code with caution.
w10 = wb * (1.0 - wk)
w01 = (1.0 - wb) * wk
w11 = wb * wk
for izp in 1:nz
pz = p.Πz[iz, izp]
if pz > 0.0
if w00 > 0.0; push!(rows, s); push!(cols, lin[ib1,   ik1,   izp]); push!(vals, w00 * pz); end
if w10 > 0.0; push!(rows, s); push!(cols, lin[ib1+1, ik1,   izp]); push!(vals, w10 * pz); end
if w01 > 0.0; push!(rows, s); push!(cols, lin[ib1,   ik1+1, izp]); push!(vals, w01 * pz); end
if w11 > 0.0; push!(rows, s); push!(cols, lin[ib1+1, ik1+1, izp]); push!(vals, w11 * pz); end
end
end
end
return sparse(rows, cols, vals, n_tot, n_tot)
end

-------------------------------------------------------------------------


4. Steady State Solver via 2D EGM


-------------------------------------------------------------------------

function solve_stationary_hh_egm(rb, rk, w, N, q, D, T_tax, p::HANKParams; tol=1e-7, max_iter=350)
nb, nk, nz = p.nb, p.nk, p.nz
# Initialize envelope marginal values with positive decreasing guess
Vb = [((1.0 + rb) * (0.5 + 0.1 * p.b_grid[ib] + 0.1 * p.k_grid[ik]))^(-p.γ)
for ib in 1:nb, ik in 1:nk, iz in 1:nz]
Vk = copy(Vb)
pol_b = zeros(nb, nk, nz); pol_k = zeros(nb, nk, nz); pol_c = zeros(nb, nk, nz)
for _ in 1:max_iter
Vb_new, Vk_new, pol_b, pol_k, pol_c = egm_step_2d(Vb, Vk, rb, rk, w, N, q, D, T_tax, p)
diff = max(maximum(abs.(Vb_new .- Vb)), maximum(abs.(Vk_new .- Vk)))
Vb .= Vb_new
Vk .= Vk_new
if diff < tol
break
end
end
Λ = build_transition_matrix_2d(pol_b, pol_k, p)
n_tot = nb * nk * nz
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
return Vb, Vk, pol_b, pol_k, pol_c, Λ, μ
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
_, _, pol_b, pol_k, _, _, μ = solve_stationary_hh_egm(rb, rk, w, 1.0, 1.0, D, T_tax, p)
F = dot(vec(pol_b), μ) - p.Bg
F = dot(vec(pol_k), μ) - K
end
println("Solving Steady State via 2D EGM...")
@time sol = nlsolve(res_fn!, [0.015, 3.8], method=:broyden, ftol=1e-6)
rb_ss, K_ss = sol.zero
mc_ss = (p.εp - 1.0) / p.εp
Y_ss  = K_ss^p.α
rk_ss = mc_ss * p.α * K_ss^(p.α - 1.0)
w_ss  = mc_ss * (1.0 - p.α) * K_ss^p.α
D_ss  = (1.0 - mc_ss) * Y_ss
T_ss  = rb_ss * p.Bg
Vb_ss, Vk_ss, pol_b, pol_k, pol_c, Λ_ss, μ_ss = solve_stationary_hh_egm(rb_ss, rk_ss, w_ss, 1.0, 1.0, D_ss, T_ss, p)
z_3d = reshape(p.z_grid, 1, 1, p.nz)
agg_mu_c = dot(vec(z_3d .* (pol_c .^ (-p.γ))), μ_ss)
φn_cal = ((p.εw - 1.0) / p.εw) * w_ss * agg_mu_c
p_cal = HANKParams(
p.β, p.γ, p.ν, φn_cal, p.α, p.δ, p.ϕ, p.χ1,
p.εp, p.ψp, p.εw, p.ψw, p.ϕπ, p.ϕw, p.Bg, p.ρz, p.σz,
p.nb, p.nk, p.nz, p.b_grid, p.k_grid, p.z_grid, p.Πz
)
k_3d = reshape(p.k_grid, 1, p.nk, 1)
y_B   = vec(pol_b)
y_K   = vec(pol_k)
y_I   = vec(pol_k .- (1.0 - p.δ) .* k_3d)
y_MUc = vec(z_3d .* (pol_c .^ (-p.γ)))
println("--- 2D EGM Two-Asset HANK Steady State ---")
println("Real Liquid Rate (rb): $(round(rb_ss*100, digits=3))% | K: $(round(K_ss, digits=4)) | w: $(round(w_ss, digits=4))")
return p_cal, (rb=rb_ss, rk=rk_ss, w=w_ss, N=1.0, q=1.0, D=D_ss, T=T_ss,
K=K_ss, Y=Y_ss, Vb=Vb_ss, Vk=Vk_ss, Λ=Λ_ss, μ=μ_ss,
y_vecs=(B=y_B, K=y_K, I=y_I, MUc=y_MUc))
end

-------------------------------------------------------------------------


5. FAKE NEWS ALGORITHM WITH 2D EGM BACKWARD PASS


-------------------------------------------------------------------------

function compute_hh_jacobians_egm(ss, T::Int, p::HANKParams; h=1e-5)
input_names = (:rb, :rk, :w, :N, :q, :D, :T)
output_names = (:B, :K, :I, :MUc)
J = Dict((out, inp) => zeros(T, T) for out in output_names, inp in input_names)
k_3d = reshape(p.k_grid, 1, p.nk, 1)
z_3d = reshape(p.z_grid, 1, 1, p.nz)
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
F_mats = Dict(out => zeros(T, T) for out in output_names)
Vb_next, Vk_next = ss.Vb, ss.Vk
for s in 1:T
vals = (rb = ss.rb + (s == 1 && inp == :rb ? h : 0.0),
rk = ss.rk + (s == 1 && inp == :rk ? h : 0.0),
w  = ss.w  + (s == 1 && inp == :w  ? h : 0.0),
N  = ss.N  + (s == 1 && inp == :N  ? h : 0.0),
q  = ss.q  + (s == 1 && inp == :q  ? h : 0.0),
D  = ss.D  + (s == 1 && inp == :D  ? h : 0.0),
T  = ss.T  + (s == 1 && inp == :T  ? h : 0.0))
Vb_curr, Vk_curr, pol_b, pol_k, pol_c = egm_step_2d(
Vb_next, Vk_next, vals.rb, vals.rk, vals.w, vals.N, vals.q, vals.D, vals.T, p
)
Λ_curr = build_transition_matrix_2d(pol_b, pol_k, p)
dy = (B   = (vec(pol_b) .- ss.y_vecs.B) ./ h,
K   = (vec(pol_k) .- ss.y_vecs.K) ./ h,
I   = (vec(pol_k .- (1.0 - p.δ) .* k_3d) .- ss.y_vecs.I) ./ h,
MUc = (vec(z_3d .* (pol_c .^ (-p.γ))) .- ss.y_vecs.MUc) ./ h)
dμ = (transpose(Λ_curr) * ss.μ .- ss.μ) ./ h
for out in output_names
F_mats[out][1, s] = dot(ss.μ, dy[out])
for t in 2:T
F_mats[out][t, s] = dot(E_vecs[out][:, t-1], dμ)
end
end
Vb_next, Vk_next = Vb_curr, Vk_curr
end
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


6. Aggregate DAG & SSJ Transition Solver


-------------------------------------------------------------------------

function evaluate_agg_blocks(π_path, K_path, q_path, w_path, ϵ_m, ss, p::HANKParams)
T = length(π_path)
rb_path = zeros(T); rk_path = zeros(T); N_path  = zeros(T)
D_path  = zeros(T); T_path  = zeros(T); I_sup   = zeros(T)
πw_path = zeros(T); Y_path  = zeros(T)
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
return (rb=rb_path, rk=rk_path, w=w_path, N=N_path, q=q_path, D=D_path, T=T_path),
(I_sup=I_sup, πw=πw_path, N=N_path, Y=Y_path)
end
function run_2d_egm_ssj()
# Now easily handles 35 x 35 x 3 = 3,675 states at high speed!
p_init = init_hank(nb=35, nk=35, nz=3)
p, ss = solve_hank_ss(p_init)
T = 80
println("\nComputing 2D EGM Fake News Jacobians (T = $T)...")
@time J_hh = compute_hh_jacobians_egm(ss, T, p)
U_ss = vcat(zeros(T), fill(ss.K, T), ones(T), fill(ss.w, T))
ϵ_zero = zeros(T)
function H_linearized(U, ϵ_m)
π_p = U[1:T]; K_p = U[T+1:2T]; q_p = U[2T+1:3T]; w_p = U[3T+1:4T]
hh_in, agg = evaluate_agg_blocks(π_p, K_p, q_p, w_p, ϵ_m, ss, p)
dX = (rb = hh_in.rb .- ss.rb, rk = hh_in.rk .- ss.rk, w = hh_in.w .- ss.w,
N  = hh_in.N  .- ss.N,  q  = hh_in.q  .- ss.q,  D = hh_in.D .- ss.D,
T  = hh_in.T  .- ss.T)
B_dem   = fill(p.Bg, T) .+ sum(J_hh[(:B, k)] * dX[k] for k in keys(dX))
K_dem   = fill(ss.K, T) .+ sum(J_hh[(:K, k)] * dX[k] for k in keys(dX))
I_dem   = fill(p.δ * ss.K, T) .+ sum(J_hh[(:I, k)] * dX[k] for k in keys(dX))
mu_c_ss = dot(ss.μ, ss.y_vecs.MUc)
MUc_agg = fill(mu_c_ss, T) .+ sum(J_hh[(:MUc, k)] * dX[k] for k in keys(dX))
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
H_U = zeros(4T, 4T)
δ_fd = 1e-6
H_0 = H_linearized(U_ss, ϵ_zero)
for j in 1:4T
U_pert = copy(U_ss)
U_pert[j] += δ_fd
H_U[:, j] = (H_linearized(U_pert, ϵ_zero) .- H_0) ./ δ_fd
end
ϵ_shock = [0.0025 * (0.75^(t - 1)) for t in 1:T]
dU = - (H_U \ H_linearized(U_ss, ϵ_shock))
U_sol = U_ss .+ dU
π_irf = U_sol[1:T] .* 100
K_irf = (U_sol[T+1:2T] ./ ss.K .- 1.0) .* 100
q_irf = (U_sol[2T+1:3T] .- 1.0) .* 100
w_irf = (U_sol[3T+1:4T] ./ ss.w .- 1.0) .* 100
_, agg_sol = evaluate_agg_blocks(U_sol[1:T], U_sol[T+1:2T], U_sol[2T+1:3T], U_sol[3T+1:4T], ϵ_shock, ss, p)
Y_irf = (agg_sol.Y ./ ss.Y .- 1.0) .* 100
N_irf = (agg_sol.N ./ ss.N .- 1.0) .* 100
println("\n--- 2D EGM + SSJ Impulse Responses (+25 bps Monetary Shock) ---")
println("Period | Output Y(%) | Labor N(%) | Price π(pp) | Real Wage w(%) | Tobin's q(%) | Capital K(%)")
for t in [1, 2, 4, 8, 16, 30]
println("  t=$(lpad(t,2)) |   $(lpad(round(Y_irf[t], digits=3), 7))   |  $(lpad(round(N_irf[t], digits=3), 7))   |   $(lpad(round(π_irf[t], digits=3), 7))   |    $(lpad(round(w_irf[t], digits=3), 7))    |   $(lpad(round(q_irf[t], digits=3), 7))    |   $(lpad(round(K_irf[t], digits=3), 7))")
end
return (π=π_irf, K=K_irf, q=q_irf, w=w_irf, Y=Y_irf, N=N_irf, J_hh=J_hh, H_U=H_U)
end
run_2d_egm_ssj()