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

struct SeqAuctionParams
    β::Float64
    b::Float64
    δ::Float64
    λ0::Float64
    λ1::Float64
    Np::Int
    Nz::Int
end

# 2. Solve Surplus & State-Contingent Wages
function solve_policies(par::SeqAuctionParams)
    z_grid, Π = rouwenhorst(par.Nz, 0.95, 0.02)
    p_grid = collect(range(0.8, 1.8, length=par.Np))
    γ = fill(1.0 / par.Np, par.Np)

    S = zeros(par.Np, par.Nz)
    S_new = zeros(par.Np, par.Nz)
    diff = 1.0
    while diff > 1e-10
        ES_next = max.(0.0, S) * Π'
        for iz in 1:par.Nz, ip in 1:par.Np
            S_new[ip, iz] = z_grid[iz] * p_grid[ip] - par.b + par.β * (1.0 - par.δ) * ES_next[ip, iz]
        end
        diff = maximum(abs.(S_new .- S))
        S .= S_new
    end

    w = zeros(par.Np, par.Np, par.Nz)
    for iz in 1:par.Nz, ip in 1:par.Np
        S[ip, iz] < 0 && continue
        for iq in 1:ip
            EV_worker = 0.0
            for iz_next in 1:par.Nz
                prob_z = Π[iz, iz_next]
                if S[ip, iz_next] >= 0
                    val_no_offer = max(0.0, S[iq, iz_next])
                    val_offer = 0.0
                    for ip_prime in 1:par.Np
                        target = ip_prime <= iq ? iq : (ip_prime <= ip ? ip_prime : ip)
                        val_offer += γ[ip_prime] * max(0.0, S[target, iz_next])
                    end
                    EV_worker += prob_z * ((1.0 - par.λ1) * val_no_offer + par.λ1 * val_offer)
                end
            end
            w[ip, iq, iz] = par.b + max(0.0, S[iq, iz]) - par.β * (1.0 - par.δ) * EV_worker
        end
    end

    return (p_grid=p_grid, z_grid=z_grid, Π=Π, γ=γ, S=S, w=w)
end

# 3. Single-Period Cohort Transition
function step_cohorts(e_prev::Matrix{Float64}, u_prev::Float64, iz::Int,
                      par::SeqAuctionParams, sol)
    S, w, γ = sol.S, sol.w, sol.γ
    Np = par.Np
    e_curr = zeros(Np, Np)

    mass_inc, wsum_inc = 0.0, 0.0
    mass_ue, wsum_ue   = 0.0, 0.0
    mass_ee, wsum_ee   = 0.0, 0.0

    # A. New Hires from Unemployment (UE)
    for ip in 1:Np
        if S[ip, iz] >= 0
            m_in = par.λ0 * u_prev * γ[ip]
            e_curr[ip, 1] += m_in
            mass_ue += m_in
            wsum_ue += m_in * w[ip, 1, iz]
        end
    end

    # B. Previously Employed Workers -> Incumbents vs. EE Switchers
    for ip in 1:Np, iq in 1:ip
        m = e_prev[ip, iq]
        (m == 0.0 || S[ip, iz] < 0) && continue

        m_surv = (1.0 - par.δ) * m
        prob_no_change = (1.0 - par.λ1) + par.λ1 * sum(γ[1:iq])
        m_stay0 = m_surv * prob_no_change
        e_curr[ip, iq] += m_stay0
        mass_inc += m_stay0
        wsum_inc += m_stay0 * w[ip, iq, iz]

        for ip_prime in (iq + 1):Np
            m_meet = m_surv * par.λ1 * γ[ip_prime]
            if S[ip_prime, iz] < 0
                e_curr[ip, iq] += m_meet
                mass_inc += m_meet
                wsum_inc += m_meet * w[ip, iq, iz]
            elseif ip_prime <= ip
                e_curr[ip, ip_prime] += m_meet
                mass_inc += m_meet
                wsum_inc += m_meet * w[ip, ip_prime, iz]
            else
                e_curr[ip_prime, ip] += m_meet
                mass_ee += m_meet
                wsum_ee += m_meet * w[ip_prime, ip, iz]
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
function compute_cohort_girfs(H::Int=24, M::Int=600, shock_idx::Int=2)
    par = SeqAuctionParams(0.996, 0.75, 0.025, 0.45, 0.15, 80, 7)
    sol = solve_policies(par)
    Π, z_grid = sol.Π, sol.z_grid

    iz_ss = ceil(Int, par.Nz / 2) # Median steady-state index (4)

    # Converge to deterministic steady state at iz_ss
    e_ss = zeros(par.Np, par.Np)
    u_ss = 1.0
    for _ in 1:500
        res = step_cohorts(e_ss, u_ss, iz_ss, par, sol)
        e_ss, u_ss = res.e, res.u
    end
    ss = step_cohorts(e_ss, u_ss, iz_ss, par, sol)

    # Storage for paired Monte Carlo simulations (Shock vs. Baseline)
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
        # Draw common uniform random numbers for variance reduction (paired paths)
        u_draws = rand(H)

        # Path 1: Recession shock at t = 1 (iz = shock_idx)
        e_shk, u_shk = copy(e_ss), u_ss
        iz_shk = shock_idx

        # Path 2: Baseline at t = 1 (iz = iz_ss)
        e_bas, u_bas = copy(e_ss), u_ss
        iz_bas = iz_ss

        for t in 1:H
            if t > 1
                iz_shk = findfirst(cumsum(Π[iz_shk, :]) .>= u_draws[t])
                iz_bas = findfirst(cumsum(Π[iz_bas, :]) .>= u_draws[t])
            end

            out_shk = step_cohorts(e_shk, u_shk, iz_shk, par, sol)
            out_bas = step_cohorts(e_bas, u_bas, iz_bas, par, sol)

            # Percentage or percentage-point differences relative to steady state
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

    # Average across M Monte Carlo draws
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

irf = compute_cohort_girfs(24, 600, 2)
t_grid = 1:irf.H

# 5. Plot 4-Panel Cohort IRF Figure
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

# Panel A: Aggregate Shock & Unemployment Response
p1 = plot(t_grid, irf.z_irf, label="Aggregate Productivity z (% dev)", color=:black, ls=:dash)
plot!(p1, t_grid, irf.u_irf, label="Unemployment Rate Δu (pp)", color=:firebrick, lw=2.2)
hline!(p1, [0.0], color=:gray, lw=0.8, ls=:dot, label="")
title!(p1, "A. Recession Shock & Unemployment IRF")
xlabel!(p1, "Quarters After Shock")
ylabel!(p1, "Deviation from Steady State")

# Panel B: Cohort Wage IRFs (% Deviation from Steady State)
p2 = plot(t_grid, irf.w_inc_irf, label="Incumbents (Stayers)", color=:navy, lw=2.2)
plot!(p2, t_grid, irf.w_ee_irf, label="Job-to-Job Switchers (EE)", color=:crimson, lw=2.0)
plot!(p2, t_grid, irf.w_new_irf, label="All New Hires (Pooled)", color=:purple, lw=1.8, ls=:dashdot)
plot!(p2, t_grid, irf.w_ue_irf, label="Unemployed Hires (UE)", color=:teal, lw=1.8, ls=:dash)
hline!(p2, [0.0], color=:gray, lw=0.8, ls=:dot, label="")
title!(p2, "B. Cohort Wage IRFs (% Dev. from SS)")
xlabel!(p2, "Quarters After Shock")
ylabel!(p2, "Wage Response (%)")

# Panel C: Hiring Composition & Job-to-Job Mobility Collapse
p3 = plot(t_grid, irf.ee_share_irf, label="EE Share of New Hires (pp)", color=:darkorange, lw=2.2)
plot!(p3, t_grid, irf.j2j_rate_irf .* 10.0, label="J2J Transition Rate (pp × 10)", color=:darkgreen, ls=:dash)
hline!(p3, [0.0], color=:gray, lw=0.8, ls=:dot, label="")
title!(p3, "C. Hiring Composition & Ladder Mobility")
xlabel!(p3, "Quarters After Shock")
ylabel!(p3, "Percentage Point Deviation")

# Panel D: Impact (t=1) vs. 1-Year (t=4) Wage Response Bar Comparison
cohorts = ["Incumbents", "All New\nHires", "EE\nSwitchers", "UE\nHires"]
t1_vals = [irf.w_inc_irf[1], irf.w_new_irf[1], irf.w_ee_irf[1], irf.w_ue_irf[1]]
t4_vals = [irf.w_inc_irf[4], irf.w_new_irf[4], irf.w_ee_irf[4], irf.w_ue_irf[4]]

p4 = groupedbar(
    cohorts,
    hcat(t1_vals, t4_vals),
    label = ["Impact (t = 1)" "1-Year Out (t = 4)"],
    color = [:steelblue :coral],
    alpha = 0.88,
    bar_width = 0.65
)
hline!(p4, [0.0], color=:black, lw=1.0, label="")
title!(p4, "D. Impact vs. 1-Year Wage Response")
ylabel!(p4, "Wage Response (%)")

fig = plot(p1, p2, p3, p4, layout=(2, 2), size=(1100, 800), margin=5Plots.mm)
savefig(fig, "cohort_recession_irfs.png")
println("Saved cohort recession IRF figure to: cohort_recession_irfs.png")
