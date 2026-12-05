julia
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

u(c, γ) = c <= 1e-10 ? -1e12 : (c^(1 - γ) - 1) / (1 - γ)
portfolio_cost(d, k, χ1) = 0.5 * χ1 * (d / k)^2 * k
portfolio_cost_dk(kp, k, δ, χ1) = begin
    rate = (kp - (1.0 - δ) * k) / k
    0.5 * χ1 * (rate^2 - 2.0 * rate * (kp / k))
end

@inline function interp1d(x_vec::AbstractVector{Float64}, y_vec::AbstractVector{Float64}, x::Float64)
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
# 2. UPPER ENVELOPE REFINEMENT (Fella 2014 / Iskhakov et al. 2017)
#    Resolves non-monotonic folds in endogenous grids (x_endo, v_endo, y_endo...)
#    and projects the global upper envelope onto target grid `x_grid`.
# -------------------------------------------------------------------------
function upper_envelope_1d(x_endo::Vector{Float64}, v_endo::Vector{Float64},
                           y1_endo::Vector{Float64}, y2_endo::Vector{Float64},
                           x_grid::Vector{Float64})
    n_e = length(x_endo)
    n_g = length(x_grid)
    
    v_out  = fill(-Inf, n_g)
    y1_out = zeros(n_g)
    y2_out = zeros(n_g)
    
    # Evaluate every monotone line segment [i, i+1] of the endogenous correspondence
    # onto all target grid points lying inside [x_lo, x_hi], keeping the maximum value.
    for i in 1:(n_e - 1)
        x1, x2 = x_endo[i], x_endo[i+1]
        v1, v2 = v_endo[i], v_endo[i+1]
        
        if abs(x2 - x1) < 1e-13
            continue
        end
        
        # Ensure x_lo <= x_hi even when endogenous grid folds backward (x2 < x1)
        if x1 < x2
            x_lo, x_hi = x1, x2
            v_lo, v_hi = v1, v2
            a_lo, a_hi = y1_endo[i], y1_endo[i+1]
            b_lo, b_hi = y2_endo[i], y2_endo[i+1]
        else
            x_lo, x_hi = x2, x1
            v_lo, v_hi = v2, v1
            a_lo, a_hi = y1_endo[i+1], y1_endo[i]
            b_lo, b_hi = y2_endo[i+1], y2_endo[i]
        end
        
        # Find target grid indices covered by [x_lo, x_hi]
        idx_start = searchsortedfirst(x_grid, x_lo)
        idx_end   = searchsortedlast(x_grid, x_hi)
        
        for j in idx_start:idx_end
            xg = x_grid[j]
            w = (xg - x_lo) / (x_hi - x_lo)
            v_interp = (1.0 - w) * v_lo + w * v_hi
            if v_interp > v_out[j]
                v_out[j]  = v_interp
                y1_out[j] = (1.0 - w) * a_lo + w * a_hi
                y2_out[j] = (1.0 - w) * b_lo + w * b_hi
            end
        end
    end
    
    # Extrapolate upper tail if x_grid[end] exceeds max(x_endo)
    max_val, idx_max = findmax(x_endo)
    for j in 1:n_g
        if x_grid[j] > max_val
            # Use the highest segment for linear extrapolation
            i = clamp(idx_max == n_e ? n_e - 1 : idx_max, 1, n_e - 1)
            dx = x_endo[i+1] - x_endo[i]
            if abs(dx) > 1e-13
                w = (x_grid[j] - x_endo[i]) / dx
                v_out[j]  = (1.0 - w) * v_endo[i]  + w * v_endo[i+1]
                y1_out[j] = (1.0 - w) * y1_endo[i] + w * y1_endo[i+1]
                y2_out[j] = (1.0 - w) * y2_endo[i] + w * y2_endo[i+1]
            else
                v_out[j]  = v_endo[idx_max]
                y1_out[j] = y1_endo[idx_max]
                y2_out[j] = y2_endo[idx_max]
            end
        end
    end
    
    return v_out, y1_out, y2_out
end

# -------------------------------------------------------------------------
# 3. 2D EGM BACKWARD STEP WITH EXACT UPPER ENVELOPE + CONSTRAINED REGIME
# -------------------------------------------------------------------------
function egm_step_2d_ue(V_next, Vb_next, Vk_next, rb, rk, w, N, q, D, T_tax, p::HANKParams)
    nb, nk, nz = p.nb, p.nk, p.nz
    
    # Post-decision expectations W, Wb, Wk
    W  = zeros(nb, nk, nz)
    Wb = zeros(nb, nk, nz)
    Wk = zeros(nb, nk, nz)
    for iz in 1:nz, izp in 1:nz
        prob = p.β * p.Πz[iz, izp]
        W[:, :, iz]  .+= prob .* V_next[:, :, izp]
        Wb[:, :, iz] .+= prob .* Vb_next[:, :, izp]
        Wk[:, :, iz] .+= prob .* Vk_next[:, :, izp]
    end
    
    pol_b   = zeros(nb, nk, nz)
    pol_k   = zeros(nb, nk, nz)
    pol_c   = zeros(nb, nk, nz)
    V_curr  = zeros(nb, nk, nz)
    Vb_curr = zeros(nb, nk, nz)
    Vk_curr = zeros(nb, nk, nz)
    
    for iz in 1:nz
        z = p.z_grid[iz]
        v_lab = p.φn * ((z * N)^(1.0 + p.ν)) / (1.0 + p.ν)
        non_asset_inc = (w * N + D) * z - T_tax
        
        # -----------------------------------------------------------------
        # REGIME 1: Interior Liquid Savings (b' > 0) via 2D EGM + Upper Envelope
        # -----------------------------------------------------------------
        k_endo = zeros(nb, nk)
        b_endo = zeros(nb, nk)
        v_endo = zeros(nb, nk)
        
        for ikp in 1:nk, ibp in 1:nb
            bp = p.b_grid[ibp]
            kp = p.k_grid[ikp]
            wb_val = Wb[ibp, ikp, iz]
            wk_val = Wk[ibp, ikp, iz]
            
            rate_d = (wk_val / wb_val - q) / p.χ1
            kp_over_k = clamp(1.0 - p.δ + rate_d, 0.05, 20.0)
            k_val = kp / kp_over_k
            d_val = kp - (1.0 - p.δ) * k_val
            
            c_val = wb_val^(-1.0 / p.γ)
            rhs = c_val + bp + q * kp + portfolio_cost(d_val, k_val, p.χ1) -
                  (rk + q * (1.0 - p.δ)) * k_val - non_asset_inc
            b_val = rhs / (1.0 + rb)
            
            k_endo[ibp, ikp] = k_val
            b_endo[ibp, ikp] = b_val
            v_endo[ibp, ikp] = u(c_val, p.γ) - v_lab + W[ibp, ikp, iz]
        end
        
        # Stage 1 Upper Envelope along b_endo -> fixed b_grid for each post-decision ikp
        v_mid  = fill(-Inf, nb, nk)
        k_mid  = zeros(nb, nk)
        bp_mid = zeros(nb, nk)
        
        for ikp in 1:nk
            v_u, k_u, bp_u = upper_envelope_1d(
                b_endo[:, ikp], v_endo[:, ikp], k_endo[:, ikp], p.b_grid, p.b_grid
            )
            v_mid[:, ikp]  .= v_u
            k_mid[:, ikp]  .= k_u
            bp_mid[:, ikp] .= bp_u
        end
        
        # Stage 2 Upper Envelope along k_mid[ib, :] -> fixed k_grid for each fixed ib
        V_int  = fill(-Inf, nb, nk)
        bp_int = zeros(nb, nk)
        kp_int = zeros(nb, nk)
        
        for ib in 1:nb
            # Filter valid segments where v_mid > -1e11
            valid = findall(x -> x > -1e11, view(v_mid, ib, :))
            if length(valid) >= 2
                v_u, kp_u, bp_u = upper_envelope_1d(
                    k_mid[ib, valid], v_mid[ib, valid], p.k_grid[valid], bp_mid[ib, valid], p.k_grid
                )
                V_int[ib, :]  .= v_u
                kp_int[ib, :] .= kp_u
                bp_int[ib, :] .= bp_u
            end
        end
        
        # -----------------------------------------------------------------
        # REGIME 2: Binding Liquid Borrowing Constraint (b' = 0)
        #           Solve constrained k' Euler equation via 1D EGM per b_grid[ib]
        # -----------------------------------------------------------------
        V_con  = fill(-Inf, nb, nk)
        kp_con = zeros(nb, nk)
        
        # Along b' = 0 (ibp = 1), we have W(1, ikp, iz) and Wk(1, ikp, iz).
        # For each fixed current liquid wealth b = b_grid[ib], vary ikp to trace (k_endo_con, v_endo_con):
        # Constrained FOC: [q + χ1 * (d/k)] * c^(-γ) = Wk(0, k', z)
        # Budget: c = (1+rb)b + [rk + q(1-δ)]k + inc - q*k' - 0.5*χ1*(d/k)^2*k
        for ib in 1:nb
            b_curr = p.b_grid[ib]
            liq_cash = (1.0 + rb) * b_curr + non_asset_inc
            
            k_e_con = zeros(nk)
            v_e_con = zeros(nk)
            
            for ikp in 1:nk
                kp = p.k_grid[ikp]
                wk_val = Wk[1, ikp, iz]
                w_val  = W[1, ikp, iz]
                
                # Solve 1D nonlinear equation in ratio r = kp / k (so k = kp / r, d/k = r - (1-δ))
                # f(r) = [q + χ1*(r - (1-δ))] * c(r)^(-γ) - wk_val = 0
Use code with caution.
r_lo = max(0.05, (1.0 - p.δ) - q / p.χ1 + 1e-4)
r_hi = 15.0
function foc_con(r)
k_tmp = kp / r
rate_tmp = r - (1.0 - p.δ)
c_tmp = liq_cash + (rk + q * (1.0 - p.δ)) * k_tmp - q * kp -
0.5 * p.χ1 * (rate_tmp^2) * k_tmp
if c_tmp <= 1e-10
return 1e8 # Too little k => negative consumption => high marginal utility
end
return (q + p.χ1 * rate_tmp) * (c_tmp^(-p.γ)) - wk_val
end
# Bisection on r ∈ [r_lo, r_hi] (monotone decreasing in r since larger r => smaller k => smaller c)
f_lo, f_hi = foc_con(r_lo), foc_con(r_hi)
r_sol = 1.0 - p.δ
if f_lo <= 0.0 && f_hi >= 0.0
a, b_bis = r_lo, r_hi
for _ in 1:25
mid = 0.5 * (a + b_bis)
if foc_con(mid) <= 0.0
a = mid
else
b_bis = mid
end
end
r_sol = 0.5 * (a + b_bis)
elseif f_lo > 0.0
r_sol = r_lo
else
r_sol = r_hi
end
k_val = kp / r_sol
rate_val = r_sol - (1.0 - p.δ)
c_val = liq_cash + (rk + q * (1.0 - p.δ)) * k_val - q * kp -
0.5 * p.χ1 * (rate_val^2) * k_val
k_e_con[ikp] = k_val
v_e_con[ikp] = u(c_val, p.γ) - v_lab + w_val
end
# Apply 1D Upper Envelope across k_e_con onto fixed p.k_grid
v_u, kp_u, _ = upper_envelope_1d(k_e_con, v_e_con, p.k_grid, p.k_grid, p.k_grid)
V_con[ib, :]  .= v_u
kp_con[ib, :] .= kp_u
end
# -----------------------------------------------------------------
# REGIME 3: Global Upper Envelope Comparing Interior (b'>0) vs Constrained (b'=0)
# -----------------------------------------------------------------
for ik in 1:nk, ib in 1:nb
b_curr = p.b_grid[ib]
k_curr = p.k_grid[ik]
# Evaluate exact budget-consistent value of Interior candidate
bp_1 = clamp(bp_int[ib, ik], 0.0, p.b_grid[end])
kp_1 = clamp(kp_int[ib, ik], p.k_grid[1], p.k_grid[end])
d_1  = kp_1 - (1.0 - p.δ) * k_curr
c_1  = (1.0 + rb) * b_curr + (rk + q * (1.0 - p.δ)) * k_curr + non_asset_inc -
bp_1 - q * kp_1 - portfolio_cost(d_1, k_curr, p.χ1)
val_1 = c_1 > 1e-10 ? V_int[ib, ik] : -Inf
# Evaluate exact budget-consistent value of Constrained (b'=0) candidate
kp_2 = clamp(kp_con[ib, ik], p.k_grid[1], p.k_grid[end])
d_2  = kp_2 - (1.0 - p.δ) * k_curr
c_2  = (1.0 + rb) * b_curr + (rk + q * (1.0 - p.δ)) * k_curr + non_asset_inc -
q * kp_2 - portfolio_cost(d_2, k_curr, p.χ1)
val_2 = c_2 > 1e-10 ? V_con[ib, ik] : -Inf
if val_1 >= val_2 && c_1 > 1e-10
bp_opt, kp_opt, c_opt, v_opt = bp_1, kp_1, c_1, val_1
elseif c_2 > 1e-10
bp_opt, kp_opt, c_opt, v_opt = 0.0, kp_2, c_2, val_2
else
# Fallback corner (b'=0, k'=k_min)
bp_opt = 0.0
kp_opt = p.k_grid[1]
d_opt  = kp_opt - (1.0 - p.δ) * k_curr
c_opt  = max((1.0 + rb) * b_curr + (rk + q * (1.0 - p.δ)) * k_curr +
non_asset_inc - q * kp_opt - portfolio_cost(d_opt, k_curr, p.χ1), 1e-8)
v_opt  = u(c_opt, p.γ) - v_lab + W[1, 1, iz]
end
pol_b[ib, ik, iz]  = bp_opt
pol_k[ib, ik, iz]  = kp_opt
pol_c[ib, ik, iz]  = c_opt
V_curr[ib, ik, iz] = v_opt
# Envelope marginal values Vb and Vk
uc = c_opt^(-p.γ)
Vb_curr[ib, ik, iz] = (1.0 + rb) * uc
Vk_curr[ib, ik, iz] = (rk + q * (1.0 - p.δ) - portfolio_cost_dk(kp_opt, k_curr, p.δ, p.χ1)) * uc
end
end
return V_curr, Vb_curr, Vk_curr, pol_b, pol_k, pol_c
end

-------------------------------------------------------------------------


4. 2D Bilinear Lottery Transition Matrix Λ


-------------------------------------------------------------------------

function build_transition_matrix_2d(pol_b, pol_k, p::HANKParams)
nb, nk, nz = p.nb, p.nk, p.nz
n_tot = nb * nk * nz
lin = LinearIndices((nb, nk, nz))
rows = Int[]; cols = Int[]; vals = Float64[]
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


5. Steady State Solver via Upper-Envelope 2D EGM


-------------------------------------------------------------------------

function solve_stationary_hh_ue(rb, rk, w, N, q, D, T_tax, p::HANKParams; tol=1e-7, max_iter=350)
nb, nk, nz = p.nb, p.nk, p.nz
V  = [u(0.5 + 0.1 * p.b_grid[ib] + 0.1 * p.k_grid[ik], p.γ) / (1.0 - p.β)
for ib in 1:nb, ik in 1:nk, iz in 1:nz]
Vb = [((1.0 + rb) * (0.5 + 0.1 * p.b_grid[ib] + 0.1 * p.k_grid[ik]))^(-p.γ)
for ib in 1:nb, ik in 1:nk, iz in 1:nz]
Vk = copy(Vb)
pol_b = zeros(nb, nk, nz); pol_k = zeros(nb, nk, nz); pol_c = zeros(nb, nk, nz)
for _ in 1:max_iter
V_new, Vb_new, Vk_new, pol_b, pol_k, pol_c = egm_step_2d_ue(
V, Vb, Vk, rb, rk, w, N, q, D, T_tax, p
)
diff = max(maximum(abs.(Vb_new .- Vb)), maximum(abs.(Vk_new .- Vk)))
V .= V_new; Vb .= Vb_new; Vk .= Vk_new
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
return V, Vb, Vk, pol_b, pol_k, pol_c, Λ, μ
end
function solve_hank_ss(p::HANKParams)
function res_fn!(F, θ)
rb, K = θ[1], θ[2]
if K <= 0.1 || rb >= (1.0 / p.β - 1.0) || rb <= -0.15
F .= 1e4; return
end
mc = (p.εp - 1.0) / p.εp
Y  = K^p.α
rk = mc * p.α * K^(p.α - 1.0)
w  = mc * (1.0 - p.α) * K^p.α
D  = (1.0 - mc) * Y
T_tax = rb * p.Bg
_, _, _, pol_b, pol_k, _, _, μ = solve_stationary_hh_ue(rb, rk, w, 1.0, 1.0, D, T_tax, p)
F[1] = dot(vec(pol_b), μ) - p.Bg
F[2] = dot(vec(pol_k), μ) - K
end
println("Solving Steady State via Upper-Envelope 2D EGM...")
@time sol = nlsolve(res_fn!, [0.015, 3.8], method=:broyden, ftol=1e-6)
rb_ss, K_ss = sol.zero
mc_ss = (p.εp - 1.0) / p.εp
Y_ss  = K_ss^p.α
rk_ss = mc_ss * p.α * K_ss^(p.α - 1.0)
w_ss  = mc_ss * (1.0 - p.α) * K_ss^p.α
D_ss  = (1.0 - mc_ss) * Y_ss
T_ss  = rb_ss * p.Bg
V_ss, Vb_ss, Vk_ss, pol_b, pol_k, pol_c, Λ_ss, μ_ss = solve_stationary_hh_ue(
rb_ss, rk_ss, w_ss, 1.0, 1.0, D_ss, T_ss, p
)
z_3d = reshape(p.z_grid, 1, 1, p.nz)
agg_mu_c = dot(vec(z_3d .* (pol_c .^ (-p.γ))), μ_ss)
φn_cal = ((p.εw - 1.0) / p.εw) * w_ss * agg_mu_c
p_cal = HANKParams(
p.β, p.γ, p.ν, φn_cal, p.α, p.δ, p.ϕ, p.χ1,
p.εp, p.ψp, p.εw, p.ψw, p.ϕπ, p.ϕw, p.Bg, p.ρz, p.σz,
p.nb, p.nk, p.nz, p.b_grid, p.k_grid, p.z_grid, p.Πz
)
V_ss, Vb_ss, Vk_ss, pol_b, pol_k, pol_c, Λ_ss, μ_ss = solve_stationary_hh_ue(
rb_ss, rk_ss, w_ss, 1.0, 1.0, D_ss, T_ss, p_cal
)
k_3d = reshape(p.k_grid, 1, p.nk, 1)
y_B   = vec(pol_b)
y_K   = vec(pol_k)
y_I   = vec(pol_k .- (1.0 - p.δ) .* k_3d)
y_MUc = vec(z_3d .* (pol_c .^ (-p.γ)))
frac_constrained = sum(μ_ss[vec(pol_b) .<= 1e-6]) * 100
println("--- Upper-Envelope 2D EGM Steady State ---")
println("Real Liquid Rate (rb):      $(round(rb_ss*100, digits=3))%")
println("Aggregate Capital (K):      $(round(K_ss, digits=4))")
println("Liquid-Constrained (b'=0):  $(round(frac_constrained, digits=2))% of households")
return p_cal, (rb=rb_ss, rk=rk_ss, w=w_ss, N=1.0, q=1.0, D=D_ss, T=T_ss,
K=K_ss, Y=Y_ss, V=V_ss, Vb=Vb_ss, Vk=Vk_ss, Λ=Λ_ss, μ=μ_ss,
y_vecs=(B=y_B, K=y_K, I=y_I, MUc=y_MUc))
end

-------------------------------------------------------------------------


6. FAKE NEWS ALGORITHM WITH UPPER-ENVELOPE 2D EGM


-------------------------------------------------------------------------

function compute_hh_jacobians_ue(ss, T::Int, p::HANKParams; h=1e-5)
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
V_next, Vb_next, Vk_next = ss.V, ss.Vb, ss.Vk
for s in 1:T
vals = (rb = ss.rb + (s == 1 && inp == :rb ? h : 0.0),
rk = ss.rk + (s == 1 && inp == :rk ? h : 0.0),
w  = ss.w  + (s == 1 && inp == :w  ? h : 0.0),
N  = ss.N  + (s == 1 && inp == :N  ? h : 0.0),
q  = ss.q  + (s == 1 && inp == :q  ? h : 0.0),
D  = ss.D  + (s == 1 && inp == :D  ? h : 0.0),
T  = ss.T  + (s == 1 && inp == :T  ? h : 0.0))
V_curr, Vb_curr, Vk_curr, pol_b, pol_k, pol_c = egm_step_2d_ue(
V_next, Vb_next, Vk_next, vals.rb, vals.rk, vals.w, vals.N, vals.q, vals.D, vals.T, p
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
V_next, Vb_next, Vk_next = V_curr, Vb_curr, Vk_curr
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


7. Aggregate DAG & SSJ Transition Solver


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
function run_ue_egm_ssj()
p_init = init_hank(nb=35, nk=35, nz=3)
p, ss = solve_hank_ss(p_init)
T = 80
println("\nComputing Upper-Envelope 2D EGM Fake News Jacobians (T = $T)...")
@time J_hh = compute_hh_jacobians_ue(ss, T, p)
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
println("\n--- Upper-Envelope 2D EGM + SSJ IRFs (+25 bps Monetary Shock) ---")
println("Period | Output Y(%) | Labor N(%) | Price π(pp) | Real Wage w(%) | Tobin's q(%) | Capital K(%)")
for t in [1, 2, 4, 8, 16, 30]
println("  t=$(lpad(t,2)) |   $(lpad(round(Y_irf[t], digits=3), 7))   |  $(lpad(round(N_irf[t], digits=3), 7))   |   $(lpad(round(π_irf[t], digits=3), 7))   |    $(lpad(round(w_irf[t], digits=3), 7))    |   $(lpad(round(q_irf[t], digits=3), 7))    |   $(lpad(round(K_irf[t], digits=3), 7))")
end
return (π=π_irf, K=K_irf, q=q_irf, w=w_irf, Y=Y_irf, N=N_irf, J_hh=J_hh, H_U=H_U)
end
run_ue_egm_ssj()

using Plots

# -------------------------------------------------------------------------
# 1. Updated Fake News Jacobian Builder (Adds `:C` to Household Outputs)
# -------------------------------------------------------------------------
function compute_hh_jacobians_with_c(ss, T::Int, p::HANKParams; h=1e-5)
    input_names  = (:rb, :rk, :w, :N, :q, :D, :T)
    output_names = (:B, :K, :I, :MUc, :C)
    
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
        V_next, Vb_next, Vk_next = ss.V, ss.Vb, ss.Vk
        
        for s in 1:T
            vals = (rb = ss.rb + (s == 1 && inp == :rb ? h : 0.0),
                    rk = ss.rk + (s == 1 && inp == :rk ? h : 0.0),
                    w  = ss.w  + (s == 1 && inp == :w  ? h : 0.0),
                    N  = ss.N  + (s == 1 && inp == :N  ? h : 0.0),
                    q  = ss.q  + (s == 1 && inp == :q  ? h : 0.0),
                    D  = ss.D  + (s == 1 && inp == :D  ? h : 0.0),
                    T  = ss.T  + (s == 1 && inp == :T  ? h : 0.0))
            
            V_curr, Vb_curr, Vk_curr, pol_b, pol_k, pol_c = egm_step_2d_ue(
                V_next, Vb_next, Vk_next, vals.rb, vals.rk, vals.w, vals.N, vals.q, vals.D, vals.T, p
            )
            Λ_curr = build_transition_matrix_2d(pol_b, pol_k, p)
            
            dy = (B   = (vec(pol_b) .- ss.y_vecs.B) ./ h,
                  K   = (vec(pol_k) .- ss.y_vecs.K) ./ h,
                  I   = (vec(pol_k .- (1.0 - p.δ) .* k_3d) .- ss.y_vecs.I) ./ h,
                  MUc = (vec(z_3d .* (pol_c .^ (-p.γ))) .- ss.y_vecs.MUc) ./ h,
                  C   = (vec(pol_c) .- ss.y_vecs.C) ./ h)
            
            dμ = (transpose(Λ_curr) * ss.μ .- ss.μ) ./ h
            
            for out in output_names
                F_mats[out][1, s] = dot(ss.μ, dy[out])
                for t in 2:T
                    F_mats[out][t, s] = dot(E_vecs[out][:, t-1], dμ)
                end
            end
            V_next, Vb_next, Vk_next = V_curr, Vb_curr, Vk_curr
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

# -------------------------------------------------------------------------
# 2. Multi-Panel IRF & Consumption Decomposition Solver + Plotter
# -------------------------------------------------------------------------
function plot_hank_irfs_and_decomp(; horizon_plot=30)
    # 1. Solve Steady State & add steady-state consumption vector y_C
    p_init = init_hank(nb=35, nk=35, nz=3)
    p, ss_base = solve_hank_ss(p_init)
    
    _, _, _, _, _, pol_c_ss, _, _ = solve_stationary_hh_ue(
        ss_base.rb, ss_base.rk, ss_base.w, ss_base.N, ss_base.q, ss_base.D, ss_base.T, p
    )
    C_ss = dot(vec(pol_c_ss), ss_base.μ)
    ss = merge(ss_base, (C=C_ss, y_vecs=merge(ss_base.y_vecs, (C=vec(pol_c_ss),))))
    
    # 2. Compute SSJ Fake News Jacobians including Consumption (:C)
    T = 80
    J_hh = compute_hh_jacobians_with_c(ss, T, p)
    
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
    
    # Build General Equilibrium Jacobian H_U
    H_U = zeros(4T, 4T)
    δ_fd = 1e-6
    H_0 = H_linearized(U_ss, ϵ_zero)
    for j in 1:4T
        U_pert = copy(U_ss)
        U_pert[j] += δ_fd
        H_U[:, j] = (H_linearized(U_pert, ϵ_zero) .- H_0) ./ δ_fd
    end
    
    # 3. Solve for +25 bps Contractionary Monetary Policy Shock
    ϵ_shock = [0.0025 * (0.75^(t - 1)) for t in 1:T]
    dU = - (H_U \ H_linearized(U_ss, ϵ_shock))
    U_sol = U_ss .+ dU
    
    π_path = U_sol[1:T]; K_path = U_sol[T+1:2T]; q_path = U_sol[2T+1:3T]; w_path = U_sol[3T+1:4T]
    hh_in, agg = evaluate_agg_blocks(π_path, K_path, q_path, w_path, ϵ_shock, ss, p)
    
    # Input deviations
    dX = (rb = hh_in.rb .- ss.rb, rk = hh_in.rk .- ss.rk, w = hh_in.w .- ss.w,
          N  = hh_in.N  .- ss.N,  q  = hh_in.q  .- ss.q,  D = hh_in.D .- ss.D,
          T  = hh_in.T  .- ss.T)
    
    # 4. Decompose Aggregate Consumption Response (% deviation from C_ss)
    c_direct   = (J_hh[(:C, :rb)] * dX.rb) ./ ss.C .* 100
    c_labor    = (J_hh[(:C, :w)] * dX.w .+ J_hh[(:C, :N)] * dX.N) ./ ss.C .* 100
    c_capital  = (J_hh[(:C, :rk)] * dX.rk .+ J_hh[(:C, :q)] * dX.q) ./ ss.C .* 100
    c_div_tax  = (J_hh[(:C, :D)] * dX.D .+ J_hh[(:C, :T)] * dX.T) ./ ss.C .* 100
    c_total    = c_direct .+ c_labor .+ c_capital .+ c_div_tax
    
    # Macroeconomic series (% or pp deviations)
    t_grid = 1:horizon_plot
    Y_irf  = (agg.Y[t_grid] ./ ss.Y .- 1.0) .* 100
    I_irf  = (agg.I_sup[t_grid] ./ (p.δ * ss.K) .- 1.0) .* 100
    N_irf  = (agg.N[t_grid] ./ ss.N .- 1.0) .* 100
    q_irf  = (q_path[t_grid] .- 1.0) .* 100
    π_irf  = π_path[t_grid] .* 100
    πw_irf = agg.πw[t_grid] .* 100
    rb_irf = (hh_in.rb[t_grid] .- ss.rb) .* 100
    w_irf  = (w_path[t_grid] ./ ss.w .- 1.0) .* 100
    
    # ---------------------------------------------------------------------
    # 5. Figure 1: 3x3 Multi-Panel Macroeconomic IRFs
    # ---------------------------------------------------------------------
    default(fontfamily="Helvetica", titlefontsize=10, guidefontsize=8,
            tickfontsize=7, legendfontsize=7, lw=2, grid=true, gridalpha=0.25)
    
    p1 = plot(t_grid, Y_irf,  title="Output (Y)", ylabel="% dev", label="", color=:navy)
    hline!(p1, [0.0], color=:black, ls=:dash, lw=0.8, label="")
    
    p2 = plot(t_grid, c_total[t_grid], title="Consumption (C)", ylabel="% dev", label="", color=:royalblue)
    hline!(p2, [0.0], color=:black, ls=:dash, lw=0.8, label="")
    
    p3 = plot(t_grid, I_irf,  title="Investment (I)", ylabel="% dev", label="", color=:teal)
    hline!(p3, [0.0], color=:black, ls=:dash, lw=0.8, label="")
    
    p4 = plot(t_grid, N_irf,  title="Labor Hours (N)", ylabel="% dev", label="", color=:darkorange)
    hline!(p4, [0.0], color=:black, ls=:dash, lw=0.8, label="")
    
    p5 = plot(t_grid, q_irf,  title="Tobin's q", ylabel="% dev", label="", color=:purple)
    hline!(p5, [0.0], color=:black, ls=:dash, lw=0.8, label="")
    
    p6 = plot(t_grid, rb_irf, title="Real Liquid Rate (rb)", ylabel="pp dev", label="", color=:crimson)
    hline!(p6, [0.0], color=:black, ls=:dash, lw=0.8, label="")
    
    p7 = plot(t_grid, π_irf,  title="Price Inflation (π)", ylabel="pp dev", xlabel="Quarters", label="", color=:firebrick)
    hline!(p7, [0.0], color=:black, ls=:dash, lw=0.8, label="")
    
    p8 = plot(t_grid, πw_irf, title="Wage Inflation (πw)", ylabel="pp dev", xlabel="Quarters", label="", color=:goldenrod)
    hline!(p8, [0.0], color=:black, ls=:dash, lw=0.8, label="")
    
    p9 = plot(t_grid, w_irf,  title="Real Wage (w)", ylabel="% dev", xlabel="Quarters", label="", color=:forestgreen)
    hline!(p9, [0.0], color=:black, ls=:dash, lw=0.8, label="")
    
    fig_irfs = plot(p1, p2, p3, p4, p5, p6, p7, p8, p9,
                    layout=(3, 3), size=(950, 720),
                    plot_title="Two-Asset HANK IRFs: +25 bps Contractionary Monetary Shock")
    savefig(fig_irfs, "hank_irfs.png")
    
    # ---------------------------------------------------------------------
    # 6. Figure 2: Stacked Bar + Line Decomposition of Consumption Response
    # ---------------------------------------------------------------------
    decomp_mat = hcat(c_direct[t_grid], c_labor[t_grid], c_capital[t_grid], c_div_tax[t_grid])
    labels_decomp = ["Direct: Real Rate (rb)",
                     "Indirect: Labor Income (w, N)",
                     "Indirect: Capital & Tobin's q (rk, q)",
                     "Indirect: Dividends & Taxes (D, T)"]
    colors_decomp = [:crimson :darkorange :purple :teal]
    
    fig_decomp = groupedbar(
        t_grid, decomp_mat,
        bar_position = :stack,
        label = permutedims(labels_decomp),
        color = colors_decomp,
        lw = 0.3,
        alpha = 0.85,
        xlabel = "Quarters after Monetary Shock",
        ylabel = "% Deviation from Steady-State C",
Use code with caution.
title = "HANK Aggregate Consumption Decomposition (Direct vs. Indirect Channels)",
legend = :bottomright,
size = (850, 480)
)
plot!(fig_decomp, t_grid, c_total[t_grid], color=:black, lw=2.5, marker=:circle,
markersize=3, label="Total Consumption Response (ΔC)")
hline!(fig_decomp, [0.0], color=:black, ls=:dash, lw=0.8, label="")
savefig(fig_decomp, "hank_consumption_decomp.png")
# Print impact decomposition table
println("\n--- Impact Consumption Decomposition (t = 1, % of Steady-State C) ---")
println("Total ΔC:                   $(round(c_total, digits=4))%")
println("  1. Direct (rb):           $(round(c_direct, digits=4))%  ($(round(c_direct/c_total100, digits=1))% share)")
println("  2. Indirect Labor (w,N):  $(round(c_labor, digits=4))%  ($(round(c_labor/c_total100, digits=1))% share)")
println("  3. Indirect Capital/q:    $(round(c_capital, digits=4))%  ($(round(c_capital/c_total100, digits=1))% share)")
println("  4. Indirect Div/Tax:      $(round(c_div_tax, digits=4))%  ($(round(c_div_tax/c_total100, digits=1))% share)")
return fig_irfs, fig_decomp
end
fig_irfs, fig_decomp = plot_hank_irfs_and_decomp()
display(fig_irfs)
display(fig_decomp)

using Plots, Statistics

# -------------------------------------------------------------------------
# MPC Heterogeneity Diagnostics Across (b, k, z) State Space
# -------------------------------------------------------------------------
function compute_mpc_diagnostics(p::HANKParams, ss, pol_c_ss; windfall_frac=0.05)
    nb, nk, nz = p.nb, p.nk, p.nz
    # Windfall Δb equal to 5% of average quarterly steady-state output
    Δb = windfall_frac * ss.Y
    mpc_grid = zeros(nb, nk, nz)
    
    # Compute individual MPC(b, k, z) by interpolating c(b + Δb, k, z) along b_grid
    for iz in 1:nz, ik in 1:nk
        c_slice = view(pol_c_ss, :, ik, iz)
        for ib in 1:nb
            b_pert = p.b_grid[ib] + Δb
            c_pert = interp1d(p.b_grid, c_slice, b_pert)
            mpc_grid[ib, ik, iz] = clamp((c_pert - pol_c_ss[ib, ik, iz]) / Δb, 0.0, 1.0)
        end
    end
    
    μ_3d = reshape(ss.μ, nb, nk, nz)
    mpc_vec = vec(mpc_grid)
    
    # 1. Population-Weighted Aggregate & Subgroup Statistics
    agg_mpc = dot(mpc_vec, ss.μ)
    
    # Classify households:
    # Low liquid: b <= 0.05 * Y_ss; High illiquid: k >= median_k (or k >= 0.5 * Y_ss)
    b_thresh = 0.05 * ss.Y
    k_thresh = 0.50 * ss.Y
    
    mask_p_htm = [(p.b_grid[ib] <= b_thresh) && (p.k_grid[ik] < k_thresh)
                  for ib in 1:nb, ik in 1:nk, iz in 1:nz]
    mask_w_htm = [(p.b_grid[ib] <= b_thresh) && (p.k_grid[ik] >= k_thresh)
                  for ib in 1:nb, ik in 1:nk, iz in 1:nz]
    mask_uncon = [p.b_grid[ib] > b_thresh
                  for ib in 1:nb, ik in 1:nk, iz in 1:nz]
    
    share_p_htm = sum(μ_3d[mask_p_htm])
    share_w_htm = sum(μ_3d[mask_w_htm])
    share_uncon = sum(μ_3d[mask_uncon])
    
    mpc_p_htm = share_p_htm > 1e-8 ? sum(mpc_grid[mask_p_htm] .* μ_3d[mask_p_htm]) / share_p_htm : NaN
    mpc_w_htm = share_w_htm > 1e-8 ? sum(mpc_grid[mask_w_htm] .* μ_3d[mask_w_htm]) / share_w_htm : NaN
    mpc_uncon = share_uncon > 1e-8 ? sum(mpc_grid[mask_uncon] .* μ_3d[mask_uncon]) / share_uncon : NaN
    
    # Weighted percentiles (10th, 50th, 90th)
    perm = sortperm(mpc_vec)
    cdf_w = cumsum(ss.μ[perm])
    p10 = mpc_vec[perm[searchsortedfirst(cdf_w, 0.10)]]
    p50 = mpc_vec[perm[searchsortedfirst(cdf_w, 0.50)]]
    p90 = mpc_vec[perm[searchsortedfirst(cdf_w, 0.90)]]
    
    println("\n=======================================================")
    println("       TWO-ASSET HANK MPC HETEROGENEITY DIAGNOSTICS")
    println("=======================================================")
    println("Windfall Size (Δb):               $(round(Δb, digits=4)) ($(round(windfall_frac*100, digits=1))% of quarterly Y)")
    println("Population-Weighted Mean MPC:     $(round(agg_mpc, digits=3))")
    println("MPC Percentiles (P10 / P50 / P90): $(round(p10, digits=3)) / $(round(p50, digits=3)) / $(round(p90, digits=3))")
    println("-------------------------------------------------------")
    println("Household Type        | Pop. Share | Mean Quarterly MPC")
    println("-------------------------------------------------------")
    println("Poor Hand-to-Mouth    |   $(lpad(round(share_p_htm*100, digits=1), 5))%   |       $(round(mpc_p_htm, digits=3))")
    println("Wealthy Hand-to-Mouth |   $(lpad(round(share_w_htm*100, digits=1), 5))%   |       $(round(mpc_w_htm, digits=3))")
    println("Unconstrained Savers  |   $(lpad(round(share_uncon*100, digits=1), 5))%   |       $(round(mpc_uncon, digits=3))")
    println("=======================================================\n")
    
    # ---------------------------------------------------------------------
    # 2. 4-Panel MPC Diagnostic Figure
    # ---------------------------------------------------------------------
    default(fontfamily="Helvetica", titlefontsize=10, guidefontsize=8,
            tickfontsize=7, legendfontsize=7, lw=2, grid=true, gridalpha=0.25)
    
    # Panel A: MPC(b) across productivity states z at median illiquid capital k
    ik_mid = clamp(searchsortedfirst(p.k_grid, ss.K), 1, nk)
    pA = plot(title="A. MPC vs. Liquid Wealth (at k ≈ K)",
              xlabel="Liquid Assets (b)", ylabel="Quarterly MPC", ylims=(0, 1.05))
    z_labels = ["Low z ($(round(p.z_grid[1], digits=2)))",
                "Mid z ($(round(p.z_grid[cld(nz,2)], digits=2)))",
                "High z ($(round(p.z_grid[end], digits=2)))"]
    z_indices = [1, cld(nz, 2), nz]
    colors_z = [:crimson, :darkorange, :navy]
    for (idx_plot, iz) in enumerate(z_indices)
        plot!(pA, p.b_grid, mpc_grid[:, ik_mid, iz], label=z_labels[idx_plot], color=colors_z[idx_plot])
    end
    
    # Panel B: 2D Heatmap of Stationary-Weighted MPC across (b, k)
    μ_bk = dropdims(sum(μ_3d, dims=3), dims=3)
    mpc_bk = dropdims(sum(mpc_grid .* μ_3d, dims=3), dims=3) ./ max.(μ_bk, 1e-12)
    # Mask zero-mass regions slightly for visual clarity
    mpc_bk_plot = [μ_bk[ib, ik] > 1e-7 ? mpc_bk[ib, ik] : NaN for ib in 1:nb, ik in 1:nk]
    
    pB = heatmap(p.k_grid, p.b_grid, mpc_bk_plot,
                 title="B. Conditional Mean MPC(b, k) Heatmap",
                 xlabel="Illiquid Capital (k)", ylabel="Liquid Bonds (b)",
                 color=:viridis, clims=(0.0, 1.0), colorbar_title="MPC")
    
    # Panel C: Wealthy Hand-to-Mouth vs. Poor Hand-to-Mouth along b = 0
    # Shows how MPC varies with illiquid capital k when b = 0 (ib = 1)
    pC = plot(title="C. Constrained Households (b = 0): MPC vs. Capital k",
              xlabel="Illiquid Capital (k)", ylabel="Quarterly MPC", ylims=(0, 1.05))
    for (idx_plot, iz) in enumerate(z_indices)
        plot!(pC, p.k_grid, mpc_grid[1, :, iz], label=z_labels[idx_plot], color=colors_z[idx_plot])
    end
    
    # Panel D: Stationary Population Distribution of MPCs (Binned Histogram)
    edges = 0.0:0.1:1.0
    bin_centers = 0.05:0.1:0.95
    bin_masses = zeros(length(bin_centers))
    for i in eachindex(mpc_vec)
        b_idx = clamp(floor(Int, mpc_vec[i] * 10) + 1, 1, 10)
        bin_masses[b_idx] += ss.μ[i] * 100
    end
    
    pD = bar(bin_centers, bin_masses, bar_width=0.085,
             title="D. Stationary Distribution of MPCs",
             xlabel="Quarterly MPC Bin", ylabel="Population Share (%)",
             color=:royalblue, alpha=0.85, label="", xticks=0.0:0.2:1.0)
    vline!(pD, [agg_mpc], color=:crimson, ls=:dash, lw=2,
           label="Mean MPC = $(round(agg_mpc, digits=2))")
    
    fig_mpc = plot(pA, pB, pC, pD, layout=(2, 2), size=(920, 680),
                   plot_title="Two-Asset HANK MPC Heterogeneity Diagnostics")
    savefig(fig_mpc, "hank_mpc_diagnostics.png")
    display(fig_mpc)
    
    return (agg_mpc=agg_mpc, mpc_grid=mpc_grid,
            shares=(poor_htm=share_p_htm, wealthy_htm=share_w_htm, unconstrained=share_uncon),
            group_mpcs=(poor_htm=mpc_p_htm, wealthy_htm=mpc_w_htm, unconstrained=mpc_uncon),
            fig=fig_mpc)
end

#Inside plot_hank_irfs_and_decomp() (right after solving for pol_c_ss), add:
#mpc_diag = compute_mpc_diagnostics(p, ss, pol_c_ss; windfall_frac=0.05)

using Plots

# -------------------------------------------------------------------------
# Size-Dependent & Asymmetric MPC Diagnostics (-25% to +50% of Quarterly Y)
# Uses exact one-period cash-on-hand shifts inside `egm_step_2d_ue` so
# negative shocks below current liquid holdings `b` are handled accurately.
# -------------------------------------------------------------------------
function compute_size_dependent_mpc(p::HANKParams, ss;
                                    shock_fracs=[-0.25, -0.15, -0.10, -0.05, -0.02, -0.005,
                                                  0.005, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40, 0.50])
    nb, nk, nz = p.nb, p.nk, p.nz
    μ_3d = reshape(ss.μ, nb, nk, nz)
    
    # Baseline steady-state consumption policy
    _, _, _, _, _, pol_c_ss = egm_step_2d_ue(
        ss.V, ss.Vb, ss.Vk, ss.rb, ss.rk, ss.w, ss.N, ss.q, ss.D, ss.T, p
    )
    C_ss = dot(vec(pol_c_ss), ss.μ)
    
    # Subgroup masks (Poor HtM, Wealthy HtM, Unconstrained)
    b_thresh = 0.05 * ss.Y
    k_thresh = 0.50 * ss.Y
    mask_p_htm = [(p.b_grid[ib] <= b_thresh) && (p.k_grid[ik] < k_thresh)
                  for ib in 1:nb, ik in 1:nk, iz in 1:nz]
    mask_w_htm = [(p.b_grid[ib] <= b_thresh) && (p.k_grid[ik] >= k_thresh)
                  for ib in 1:nb, ik in 1:nk, iz in 1:nz]
    mask_uncon = [p.b_grid[ib] > b_thresh
                  for ib in 1:nb, ik in 1:nk, iz in 1:nz]
    
    w_p_htm = sum(μ_3d[mask_p_htm])
    w_w_htm = sum(μ_3d[mask_w_htm])
    w_uncon = sum(μ_3d[mask_uncon])
    
    n_shocks = length(shock_fracs)
    mpc_agg   = zeros(n_shocks)
    mpc_phtm  = zeros(n_shocks)
    mpc_whtm  = zeros(n_shocks)
    mpc_unc   = zeros(n_shocks)
    mpk_rebal = zeros(n_shocks) # Marginal propensity to adjust illiquid capital d(k')/d(Δb)
    
    # Steady-state illiquid capital policy for rebalancing diagnostic
    _, _, _, _, pol_k_ss, _ = egm_step_2d_ue(
        ss.V, ss.Vb, ss.Vk, ss.rb, ss.rk, ss.w, ss.N, ss.q, ss.D, ss.T, p
    )
    K_pol_ss = dot(vec(pol_k_ss), ss.μ)
    
    println("\n=========================================================================")
    println("         SIZE-DEPENDENT & ASYMMETRIC MPC DIAGNOSTICS (HANK)")
    println("=========================================================================")
    println("Shock (% Y) | Δb Amount | Agg MPC | Poor HtM | Wealthy HtM | Unconstr. | dK'/dΔb")
    println("-------------------------------------------------------------------------")
    
    for (idx, frac) in enumerate(shock_fracs)
        Δb = frac * ss.Y
        # One-period unexpected lump-sum windfall Δb enters as T_pert = T_ss - Δb
        # Next period returns to steady state (ss.V, ss.Vb, ss.Vk)
        _, _, _, _, pol_k_pert, pol_c_pert = egm_step_2d_ue(
            ss.V, ss.Vb, ss.Vk, ss.rb, ss.rk, ss.w, ss.N, ss.q, ss.D, ss.T - Δb, p
        )
        
        dc_grid = pol_c_pert .- pol_c_ss
        mpc_indiv = dc_grid ./ Δb
        
        mpc_agg[idx]  = (dot(vec(pol_c_pert), ss.μ) - C_ss) / Δb
        mpc_phtm[idx] = w_p_htm > 1e-8 ? sum(mpc_indiv[mask_p_htm] .* μ_3d[mask_p_htm]) / w_p_htm : NaN
        mpc_whtm[idx] = w_w_htm > 1e-8 ? sum(mpc_indiv[mask_w_htm] .* μ_3d[mask_w_htm]) / w_w_htm : NaN
        mpc_unc[idx]  = w_uncon > 1e-8 ? sum(mpc_indiv[mask_uncon] .* μ_3d[mask_uncon]) / w_uncon : NaN
        mpk_rebal[idx] = (dot(vec(pol_k_pert), ss.μ) - K_pol_ss) / Δb
        
        println("  $(lpad(round(frac*100, digits=1), 6))%   |  $(lpad(round(Δb, digits=3), 7))  |  $(lpad(round(mpc_agg[idx], digits=3), 5))  |  $(lpad(round(mpc_phtm[idx], digits=3), 6))  |    $(lpad(round(mpc_whtm[idx], digits=3), 6))   |   $(lpad(round(mpc_unc[idx], digits=3), 6))  |  $(lpad(round(mpk_rebal[idx], digits=3), 6))")
    end
    println("=========================================================================\n")
    
    # ---------------------------------------------------------------------
    # 2-Panel Visualization: Size-Dependent MPC & Portfolio Rebalancing
    # ---------------------------------------------------------------------
    default(fontfamily="Helvetica", titlefontsize=10, guidefontsize=8,
            tickfontsize=7, legendfontsize=7, lw=2.2, grid=true, gridalpha=0.25)
    
    pct_grid = shock_fracs .* 100
    
    p1 = plot(pct_grid, mpc_agg, label="Aggregate Population MPC", color=:black, lw=2.8, marker=:circle, markersize=3.5)
    plot!(p1, pct_grid, mpc_phtm, label="Poor Hand-to-Mouth", color=:crimson, ls=:dash, marker=:diamond, markersize=3)
    plot!(p1, pct_grid, mpc_whtm, label="Wealthy Hand-to-Mouth", color=:darkorange, ls=:dashdot, marker=:square, markersize=3)
    plot!(p1, pct_grid, mpc_unc,  label="Unconstrained Savers", color=:royalblue, ls=:dot, marker=:utriangle, markersize=3)
    vline!(p1, [0.0], color=:gray, ls=:dash, lw=1.0, label="")
    title!(p1, "A. Size & Sign Asymmetry of Quarterly MPC")
    xlabel!(p1, "One-Time Liquid Transfer / Shock (% of Quarterly Y)")
    ylabel!(p1, "Average MPC = ΔC / Δb")
    ylims!(p1, (0.0, 1.05))
    
    p2 = plot(pct_grid, mpk_rebal, label="Marginal Propensity to Invest in Illiquid k (ΔK'/Δb)",
              color=:teal, lw=2.5, marker=:circle, markersize=3.5)
    vline!(p2, [0.0], color=:gray, ls=:dash, lw=1.0, label="")
    hline!(p2, [0.0], color=:black, ls=:dash, lw=0.8, label="")
    title!(p2, "B. Illiquid Portfolio Rebalancing Across Shock Sizes")
    xlabel!(p2, "One-Time Liquid Transfer / Shock (% of Quarterly Y)")
    ylabel!(p2, "ΔK' / Δb")
    
    fig_size = plot(p1, p2, layout=(1, 2), size=(950, 420),
                    plot_title="Two-Asset HANK Size-Dependent & Asymmetric Shock Diagnostics")
    savefig(fig_size, "hank_size_dependent_mpc.png")
    display(fig_size)
    
    return (shock_fracs=shock_fracs, mpc_agg=mpc_agg, mpc_phtm=mpc_phtm,
            mpc_whtm=mpc_whtm, mpc_unc=mpc_unc, mpk_rebal=mpk_rebal, fig=fig_size)
end
