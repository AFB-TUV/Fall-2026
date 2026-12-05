julia
using LinearAlgebra, Random, Statistics, Plots

# 1. Rouwenhorst Discretization
function rouwenhorst(N::Int, ρ::Float64, σ::Float64)
    p = (1 + ρ) / 2
    q = p
    Θ = [p 1-p; 1-q q]
    for n in 3:N
        Θ_new = zeros(n, n)
        Θ_new[1:n-1, 1:n-1] .+= p .* Θ
        Θ_new[1:n-1, 2:n]   .+= (1 - p) .* Θ
        Θ_new[2:n, 1:n-1]   .+= (1 - q) .* Θ
        Θ_new[2:n, 2:n]     .+= q .* Θ
        Θ_new[2:n-1, :]     ./= 2
        Θ = Θ_new
    end
    ψ = sqrt(N - 1) * (σ / sqrt(1 - ρ^2))
    z_grid = exp.(range(-ψ, ψ, length=N))
    return z_grid, Θ
end

struct FixedWageParams
    β::Float64
    b::Float64
    δ::Float64
    λ0::Float64
    λ1::Float64
    Np::Int
    Nw::Int
    Nz::Int
end

# 2. Solve Firm Value J(p, w, z) and Worker Value W(p, w, z) on Grid
function solve_fixed_wage_model(par::FixedWageParams)
    z_grid, Π = rouwenhorst(par.Nz, 0.95, 0.02)
    p_grid = collect(range(0.8, 1.8, length=par.Np))
    γ = fill(1.0 / par.Np, par.Np)

    # Wage grid wide enough to cover backloaded starting wages up to max output
    w_grid = collect(range(0.2, 1.9, length=par.Nw))

    # Helper: linear interpolation index & weight for a wage value w_val on w_grid
    function interp_weights(w_val::Float64)
        if w_val <= w_grid[1]
            return 1, 1, 1.0
        elseif w_val >= w_grid[end]
            return par.Nw, par.Nw, 1.0
        else
            idx = searchsortedlast(w_grid, w_val)
            w_lo, w_hi = w_grid[idx], w_grid[idx + 1]
            wt_lo = (w_hi - w_val) / (w_hi - w_lo)
            return idx, idx + 1, wt_lo
        end
    end

    # Step A: Solve Firm Value J[ip, iw, iz] via Value Function Iteration
    # Note: In sequential auctions, whether a worker is poached (p' > p) or receives an
    # outside offer that forces a raise (w_bid > w), the incumbent firm's continuation value
    # drops to 0! (If poached, worker leaves; if matched at p', firm p bids up to J = 0).
    # Thus, J(p, w, z) only continues if no offer p' generates a bid > w AND J(p, w, z') >= 0!
    J = zeros(par.Np, par.Nw, par.Nz)
    J_new = zeros(par.Np, par.Nw, par.Nz)
    w_bar = zeros(par.Np, par.Nz) # Maximum zero-profit wage: J(p, w_bar(p,z), z) = 0

    diff = 1.0
    while diff > 1e-8
        # Find zero-profit threshold w_bar[ip, iz] where J crosses 0
        for iz in 1:par.Nz, ip in 1:par.Np
            if J[ip, 1, iz] <= 0.0
                w_bar[ip, iz] = -Inf
            elseif J[ip, end, iz] >= 0.0
                w_bar[ip, iz] = w_grid[end]
            else
                iw = findlast(x -> x >= 0.0, view(J, ip, :, iz))
                j1, j2 = J[ip, iw, iz], J[ip, iw + 1, iz]
                w_bar[ip, iz] = w_grid[iw] + (j1 / (j1 - j2)) * (w_grid[iw + 1] - w_grid[iw])
            end
        end

        for iz in 1:par.Nz, ip in 1:par.Np, iw in 1:par.Nw
            w_val = w_grid[iw]
            EJ_next = 0.0
            for iz_next in 1:par.Nz
                j_cont = J[ip, iw, iz_next]
                if j_cont > 0.0
                    # Probability that an outside offer p' has w_bar(p', z') > w_val
                    prob_bid_exceeds = 0.0
                    for ip_prime in 1:par.Np
                        if w_bar[ip_prime, iz_next] > w_val
                            prob_bid_exceeds += γ[ip_prime]
                        end
                    end
                    prob_keep_wage = 1.0 - par.λ1 * prob_bid_exceeds
                    EJ_next += Π[iz, iz_next] * prob_keep_wage * j_cont
                end
            end
            J_new[ip, iw, iz] = z_grid[iz] * p_grid[ip] - w_val + par.β * (1.0 - par.δ) * EJ_next
        end
        diff = maximum(abs.(J_new .- J))
        J .= J_new
    end

    # Step B: Solve Worker Employment Value W[ip, iw, iz] and Unemployment Value U[iz]
    # With worker bargaining power = 0 on unemployment hires, U(z) = b + β * E[U(z')]
    U = fill(par.b / (1.0 - par.β), par.Nz)
    W = zeros(par.Np, par.Nw, par.Nz)
    W_new = zeros(par.Np, par.Nw, par.Nz)
    w_start = zeros(par.Np, par.Nz) # Starting wage for UE hires: W(p, w_start(p,z), z) = U(z)

    diff = 1.0
    while diff > 1e-8
        for iz in 1:par.Nz, ip in 1:par.Np, iw in 1:par.Nw
            w_val = w_grid[iw]
            EW_next = 0.0
            for iz_next in 1:par.Nz
                prob_z = Π[iz, iz_next]
                if J[ip, iw, iz_next] < 0.0
                    # Endogenous layoff due to rigid wage exceeding firm's reservation value
                    EW_next += prob_z * U[iz_next]
                else
                    w_cap_p = w_bar[ip, iz_next]
                    val_no_offer = W[ip, iw, iz_next]
                    val_offer = 0.0
                    for ip_prime in 1:par.Np
                        w_bid = w_bar[ip_prime, iz_next]
                        if w_bid <= w_val
                            # Offer too weak -> stay at (ip, w_val)
                            val_offer += γ[ip_prime] * W[ip, iw, iz_next]
                        elseif ip_prime <= ip
                            # Renegotiate at current firm ip to w_bid
                            i1, i2, wt = interp_weights(w_bid)
                            w_interp = wt * W[ip, i1, iz_next] + (1.0 - wt) * W[ip, i2, iz_next]
                            val_offer += γ[ip_prime] * w_interp
                        else
                            # Poached by ip_prime at w_cap_p = w_bar[ip, iz_next]
                            i1, i2, wt = interp_weights(w_cap_p)
                            w_interp = wt * W[ip_prime, i1, iz_next] + (1.0 - wt) * W[ip_prime, i2, iz_next]
                            val_offer += γ[ip_prime] * w_interp
                        end
                    end
                    EW_next += prob_z * ((1.0 - par.λ1) * val_no_offer + par.λ1 * val_offer)
                end
            end
            EU_sep = dot(Π[iz, :], U)
            W_new[ip, iw, iz] = w_val + par.β * (par.δ * EU_sep + (1.0 - par.δ) * EW_next)
        end
        diff = maximum(abs.(W_new .- W))
        W .= W_new
    end

    # Find starting wage w_start[ip, iz] where W(p, w_start, z) = U(z)
    for iz in 1:par.Nz, ip in 1:par.Np
        if w_bar[ip, iz] <= w_grid[1]
            w_start[ip, iz] = NaN
            continue
        end
        iw = findlast(x -> x <= U[iz], view(W, ip, :, iz))
        if isnothing(iw)
            w_start[ip, iz] = w_grid[1]
        elseif iw >= par.Nw
            w_start[ip, iz] = w_grid[end]
        else
            w1, w2 = W[ip, iw, iz], W[ip, iw + 1, iz]
            w_start[ip, iz] = w_grid[iw] + ((U[iz] - w1) / (w2 - w1)) * (w_grid[iw + 1] - w_grid[iw])
        end
    end

    return (p_grid=p_grid, w_grid=w_grid, z_grid=z_grid, Π=Π, γ=γ,
            J=J, W=W, w_bar=w_bar, w_start=w_start, interp_weights=interp_weights)
end

# 3. Single-Period Cohort Transition on (p, w) Grid
function step_fixed_cohorts(e_prev::Matrix{Float64}, u_prev::Float64, iz::Int,
                            par::FixedWageParams, sol)
    w_grid, γ, J, w_bar, w_start, interp_weights =
        sol.w_grid, sol.γ, sol.J, sol.w_bar, sol.w_start, sol.interp_weights
    Np, Nw = par.Np, par.Nw
    e_curr = zeros(Np, Nw)

    mass_inc, wsum_inc = 0.0, 0.0
    mass_ue, wsum_ue   = 0.0, 0.0
    mass_ee, wsum_ee   = 0.0, 0.0

    # Helper to allocate mass onto nearest grid points via linear lottery weights
    function add_mass!(mat, ip, w_val, m)
        i1, i2, wt = interp_weights(w_val)
        mat[ip, i1] += m * wt
        mat[ip, i2] += m * (1.0 - wt)
    end

    # A. New Hires from Unemployment (UE) at fixed starting wage w_start[ip, iz]
    for ip in 1:Np
        ws = w_start[ip, iz]
        if !isnan(ws) && w_bar[ip, iz] >= ws
            m_in = par.λ0 * u_prev * γ[ip]
            add_mass!(e_curr, ip, ws, m_in)
            mass_ue += m_in
            wsum_ue += m_in * ws
        end
    end

    # B. Previously Employed Workers e_prev[ip, iw]
    for ip in 1:Np, iw in 1:Nw
        m = e_prev[ip, iw]
        m == 0.0 && continue
        w_val = w_grid[iw]

        # Endogenous layoff if rigid wage exceeds firm's current value (J < 0)
        J[ip, iw, iz] < 0.0 && continue

        m_surv = (1.0 - par.δ) * m
        w_cap_p = w_bar[ip, iz]

        # 1. No outside offer
        m_no_offer = m_surv * (1.0 - par.λ1)
        e_curr[ip, iw] += m_no_offer
        mass_inc += m_no_offer
        wsum_inc += m_no_offer * w_val

        # 2. Outside offer from ip_prime
        for ip_prime in 1:Np
            m_meet = m_surv * par.λ1 * γ[ip_prime]
            w_bid = w_bar[ip_prime, iz]

            if w_bid <= w_val
                # Offer too weak -> Incumbent keeps exact rigid wage w_val
                e_curr[ip, iw] += m_meet
                mass_inc += m_meet
                wsum_inc += m_meet * w_val
            elseif ip_prime <= ip
                # Renegotiate at current firm ip -> Incumbent gets raise to w_bid
                add_mass!(e_curr, ip, w_bid, m_meet)
                mass_inc += m_meet
                wsum_inc += m_meet * w_bid
            else
                # Poached by ip_prime -> EE Switcher starts at fixed wage w_cap_p
                add_mass!(e_curr, ip_prime, w_cap_p, m_meet)
                mass_ee += m_meet
                wsum_ee += m_meet * w_cap_p
            end
        end
    end

    emp_prev = sum(e_prev)
    emp_curr = sum(e_curr)
    u_curr = 1.0 - emp_curr

    return (
        e = e_curr,
        u = u_curr,
        w_inc = wsum_inc / mass_inc,
        w_ue  = wsum_ue / mass_ue,
        w_ee  = wsum_ee / mass_ee,
        w_new = (wsum_ue + wsum_ee) / (mass_ue + mass_ee),
        ee_share = mass_ee / (mass_ue + mass_ee),
        j2j_rate = mass_ee / emp_prev
    )
end

# 4. Compute Generalized Impulse Response Functions (GIRFs)
function compute_fixed_wage_girfs(H::Int=24, M::Int=400, shock_idx::Int=2)
    par = FixedWageParams(0.996, 0.75, 0.025, 0.45, 0.15, 50, 120, 7)
    sol = solve_fixed_wage_model(par)
    Π, z_grid = sol.Π, sol.z_grid

Use code with caution.
iz_ss = ceil(Int, par.Nz / 2)
# Converge to deterministic steady state at iz_ss
e_ss = zeros(par.Np, par.Nw)
u_ss = 1.0
for _ in 1:400
res = step_fixed_cohorts(e_ss, u_ss, iz_ss, par, sol)
e_ss, u_ss = res.e, res.u
end
ss = step_fixed_cohorts(e_ss, u_ss, iz_ss, par, sol)
diff_z        = zeros(H, M)
diff_u        = zeros(H, M)
diff_w_inc    = zeros(H, M)
diff_w_ue     = zeros(H, M)
diff_w_ee     = zeros(H, M)
diff_w_new    = zeros(H, M)
diff_ee_share = zeros(H, M)
diff_j2j_rate = zeros(H, M)
Random.seed!(2026)
for m in 1:M
u_draws = rand(H)
e_shk, u_shk = copy(e_ss), u_ss
iz_shk = shock_idx
e_bas, u_bas = copy(e_ss), u_ss
iz_bas = iz_ss
for t in 1:H
if t > 1
iz_shk = findfirst(cumsum(Π[iz_shk, :]) .>= u_draws[t])
iz_bas = findfirst(cumsum(Π[iz_bas, :]) .>= u_draws[t])
end
out_shk = step_fixed_cohorts(e_shk, u_shk, iz_shk, par, sol)
out_bas = step_fixed_cohorts(e_bas, u_bas, iz_bas, par, sol)
diff_z[t, m]        = ((z_grid[iz_shk] - z_grid[iz_bas]) / z_grid[iz_ss]) * 100.0
diff_u[t, m]        = (out_shk.u - out_bas.u) * 100.0
diff_w_inc[t, m]    = ((out_shk.w_inc - out_bas.w_inc) / ss.w_inc) * 100.0
diff_w_ue[t, m]     = ((out_shk.w_ue  - out_bas.w_ue)  / ss.w_ue)  * 100.0
diff_w_ee[t, m]     = ((out_shk.w_ee  - out_bas.w_ee)  / ss.w_ee)  * 100.0
diff_w_new[t, m]    = ((out_shk.w_new - out_bas.w_new) / ss.w_new) * 100.0
diff_ee_share[t, m] = (out_shk.ee_share - out_bas.ee_share) * 100.0
diff_j2j_rate[t, m] = (out_shk.j2j_rate - out_bas.j2j_rate) * 100.0
e_shk, u_shk = out_shk.e, out_shk.u
e_bas, u_bas = out_bas.e, out_bas.u
end
end
avg(mat) = vec(mean(mat, dims=2))
return (
H = H,
z_irf        = avg(diff_z),
u_irf        = avg(diff_u),
w_inc_irf    = avg(diff_w_inc),
w_ue_irf     = avg(diff_w_ue),
w_ee_irf     = avg(diff_w_ee),
w_new_irf    = avg(diff_w_new),
ee_share_irf = avg(diff_ee_share),
j2j_rate_irf = avg(diff_j2j_rate)
)
end
irf = compute_fixed_wage_girfs(24, 400, 2)
t_grid = 1:irf.H

5. Plot 4-Panel Fixed-Wage Cohort IRF Figure

default(
fontfamily = "Computer Modern",
linewidth = 2.0,
framestyle = :box,
grid = true,
gridalpha = 0.25,
legendfontsize = 8,
guidefontsize = 9,
titlefontsize = 10
)
p1 = plot(t_grid, irf.z_irf, label="Aggregate Productivity z (% dev)", color=:black, ls=:dash)
plot!(p1, t_grid, irf.u_irf, label="Unemployment Rate Δu (pp)", color=:firebrick, lw=2.2)
hline!(p1, [0.0], color=:gray, lw=0.8, ls=:dot, label="")
title!(p1, "A. Fixed-Wage Recession & Unemployment")
xlabel!(p1, "Quarters After Shock")
ylabel!(p1, "Deviation from Steady State")
p2 = plot(t_grid, irf.w_inc_irf, label="Incumbents (Rigid Contracts)", color=:navy, lw=2.2)
plot!(p2, t_grid, irf.w_ee_irf, label="Job-to-Job Switchers (EE)", color=:crimson, lw=2.0)
plot!(p2, t_grid, irf.w_new_irf, label="All New Hires (Pooled)", color=:purple, lw=1.8, ls=:dashdot)
plot!(p2, t_grid, irf.w_ue_irf, label="Unemployed Hires (UE)", color=:teal, lw=1.8, ls=:dash)
hline!(p2, [0.0], color=:gray, lw=0.8, ls=:dot, label="")
title!(p2, "B. Fixed-Wage Cohort IRFs (% Dev.)")
xlabel!(p2, "Quarters After Shock")
ylabel!(p2, "Wage Response (%)")
p3 = plot(t_grid, irf.ee_share_irf, label="EE Share of New Hires (pp)", color=:darkorange, lw=2.2)
plot!(p3, t_grid, irf.j2j_rate_irf .* 10.0, label="J2J Transition Rate (pp × 10)", color=:darkgreen, ls=:dash)
hline!(p3, [0.0], color=:gray, lw=0.8, ls=:dot, label="")
title!(p3, "C. Hiring Composition & Ladder Mobility")
xlabel!(p3, "Quarters After Shock")
ylabel!(p3, "Percentage Point Deviation")
cohorts = ["Incumbents", "All New\nHires", "EE\nSwitchers", "UE\nHires"]
t1_vals = [irf.w_inc_irf, irf.w_new_irf, irf.w_ee_irf, irf.w_ue_irf]
t4_vals = [irf.w_inc_irf, irf.w_new_irf, irf.w_ee_irf, irf.w_ue_irf]
p4 = bar([1, 2, 3, 4] .- 0.16, t1_vals, bar_width=0.3, color=:steelblue, label="Impact (t = 1)")
bar!(p4, [1, 2, 3, 4] .+ 0.16, t4_vals, bar_width=0.3, color=:coral, label="1-Year Out (t = 4)")
xticks!(p4, [1, 2, 3, 4], cohorts)
hline!(p4, [0.0], color=:black, lw=1.0, label="")
title!(p4, "D. Impact vs. 1-Year Wage Response")
ylabel!(p4, "Wage Response (%)")
fig = plot(p1, p2, p3, p4, layout=(2, 2), size=(1100, 800), margin=5Plots.mm)
savefig(fig, "fixed_wage_cohort_irfs.png")
println("Saved fixed-wage cohort IRF figure to: fixed_wage_cohort_irfs.png")