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

# 3. Simulate Disaggregated Wage Series
function simulate_wage_cohorts(T::Int=2500, burn::Int=500)
    par = SeqAuctionParams(0.996, 0.75, 0.025, 0.45, 0.15, 80, 7)
    sol = solve_policies(par)
    S, w, γ, p_grid, z_grid, Π = sol.S, sol.w, sol.γ, sol.p_grid, sol.z_grid, sol.Π
    Np = par.Np

    Random.seed!(123)
    z_idx = zeros(Int, T)
    z_idx[1] = ceil(Int, par.Nz / 2)
    for t in 1:T-1
        z_idx[t+1] = findfirst(cumsum(Π[z_idx[t], :]) .>= rand())
    end

    e_prev = zeros(Np, Np)
    u_prev = 1.0

    u_series = zeros(T)
    y_series = zeros(T)
    w_all = zeros(T)
    w_incumbents = zeros(T)
    w_newhires_all = zeros(T)
    w_newhires_ue = zeros(T)
    w_newhires_ee = zeros(T)
    ee_share_hires = zeros(T)

    for t in 1:T
        iz = z_idx[t]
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

        emp_curr = sum(e_curr)
        u_curr = 1.0 - emp_curr
        y_curr = sum(e_curr .* (z_grid[iz] .* p_grid)) / emp_curr

        u_series[t] = u_curr
        y_series[t] = y_curr
        w_all[t] = (wsum_inc + wsum_ue + wsum_ee) / emp_curr
        w_incumbents[t] = wsum_inc / mass_inc
        w_newhires_ue[t] = wsum_ue / mass_ue
        w_newhires_ee[t] = wsum_ee / mass_ee
        w_newhires_all[t] = (wsum_ue + wsum_ee) / (mass_ue + mass_ee)
        ee_share_hires[t] = mass_ee / (mass_ue + mass_ee)

        e_prev = e_curr
        u_prev = u_curr
    end

    idx = (burn + 1):T
    return (
        u = u_series[idx],
        y = y_series[idx],
        w_all = w_all[idx],
        w_inc = w_incumbents[idx],
        w_new_all = w_newhires_all[idx],
        w_new_ue = w_newhires_ue[idx],
        w_new_ee = w_newhires_ee[idx],
        ee_share = ee_share_hires[idx]
    )
end

# 4. Run Simulation & Compute Elasticities
sim = simulate_wage_cohorts(2500, 500)

# Percentage deviations from cohort mean (in %)
pct_dev_level(v) = ((v .- mean(v)) ./ mean(v)) .* 100.0

w_inc_dev = pct_dev_level(sim.w_inc)
w_ee_dev  = pct_dev_level(sim.w_new_ee)
w_ue_dev  = pct_dev_level(sim.w_new_ue)
w_new_dev = pct_dev_level(sim.w_new_all)
y_dev     = pct_dev_level(sim.y)

# First-differences for OLS elasticity estimation
dln_y = diff(log.(sim.y)) .* 100.0
du    = diff(sim.u) .* 100.0

dw_inc = diff(w_inc_dev)
dw_ee  = diff(w_ee_dev)
dw_ue  = diff(w_ue_dev)
dw_new = diff(w_new_dev)

ols_slope(x, y) = cov(x, y) / var(x)
ols_intercept(x, y, b) = mean(y) - b * mean(x)

# 5. Generate Diagnostic Plots with Plots.jl
default(
    fontfamily = "Computer Modern",
    linewidth = 1.8,
    framestyle = :box,
    grid = true,
    gridalpha = 0.25,
    legendfontsize = 8,
    guidefontsize = 9,
    titlefontsize = 10
)

# Panel 1: Time Series of Wage Deviations (120-quarter window)
win = 1:120
p1 = plot(win, w_inc_dev[win], label="Incumbents (Stayers)", color=:navy, lw=2.0)
plot!(p1, win, w_ee_dev[win], label="Job-to-Job Switchers (EE)", color=:crimson, lw=1.8)
plot!(p1, win, w_ue_dev[win], label="Unemployed Hires (UE)", color=:teal, lw=1.6, ls=:dash)
hline!(p1, [0.0], color=:black, lw=0.8, ls=:dot, label="")
title!(p1, "A. Cyclical Wage Paths (% Dev. from Mean)")
xlabel!(p1, "Quarters")
ylabel!(p1, "Wage Deviation (%)")

# Panel 2: Productivity vs. EE Share of New Hires (Composition Mechanism)
p2 = plot(win, y_dev[win], label="Labor Productivity y (% dev)", color=:black, lw=2.0)
plot!(p2, win, (sim.ee_share[win] .- mean(sim.ee_share)) .* 100.0,
      label="EE Share of New Hires (pp dev)", color=:darkorange, lw=1.8, ls=:dashdot)
hline!(p2, [0.0], color=:black, lw=0.8, ls=:dot, label="")
title!(p2, "B. Productivity & New-Hire Composition")
xlabel!(p2, "Quarters")
ylabel!(p2, "Deviation from Mean")

# Panel 3: Scatter Plot & Fitted OLS Slopes (Δw vs Δln y)
# Subsample 400 points for clean scatter visibility while fitting lines on full sample
sub = 1:5:length(dln_y)
p3 = scatter(dln_y[sub], dw_ee[sub], label="EE Switchers", color=:crimson, alpha=0.35, ms=3, msw=0)
scatter!(p3, dln_y[sub], dw_inc[sub], label="Incumbents", color=:navy, alpha=0.35, ms=3, msw=0)
scatter!(p3, dln_y[sub], dw_ue[sub], label="UE Hires", color=:teal, alpha=0.35, ms=3, msw=0)

x_grid = range(minimum(dln_y), maximum(dln_y), length=50)
for (dw_vec, col, lbl) in [(dw_ee, :crimson, "EE Fit"), (dw_inc, :navy, "Inc Fit"), (dw_ue, :teal, "UE Fit")]
    b = ols_slope(dln_y, dw_vec)
    a = ols_intercept(dln_y, dw_vec, b)
    plot!(p3, x_grid, a .+ b .* x_grid, color=col, lw=2.2, label="")
end
title!(p3, "C. Wage Growth vs. Productivity Growth")
xlabel!(p3, "Productivity Growth Δln(y) (%)")
ylabel!(p3, "Wage Growth Δw (%)")

# Panel 4: Elasticity Comparison Bar Chart
labels = ["Incumbents", "All New Hires\n(Pooled)", "EE Switchers", "UE Hires"]
elas_y = [ols_slope(dln_y, dw_inc), ols_slope(dln_y, dw_new), ols_slope(dln_y, dw_ee), ols_slope(dln_y, dw_ue)]
colors = [:navy, :purple, :crimson, :teal]

p4 = bar(labels, elas_y, color=colors, alpha=0.85, legend=false, bar_width=0.55)
hline!(p4, [0.0], color=:black, lw=1.0)
for (i, val) in enumerate(elas_y)
    offset = val >= 0 ? 0.12 : -0.18
    annotate!(p4, i, val + offset, text(string(round(val, digits=2)), 8, :bold))
end
ylims!(p4, minimum(elas_y) - 0.4, maximum(elas_y) + 0.45)
title!(p4, "D. Productivity Elasticity η(w, y)")
ylabel!(p4, "Elasticity (Δw / Δln y)")

# Combine into a 2x2 Layout and Save
fig = plot(p1, p2, p3, p4, layout=(2, 2), size=(1100, 800), margin=5Plots.mm)
savefig(fig, "wage_cyclicality_comparison.png")
println("Saved 4-panel comparison figure to: wage_cyclicality_comparison.png")
