using LinearAlgebra, Random, Statistics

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

# 3. Simulate Disaggregated Wage Series (Incumbents vs. New Hires)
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

    # Storage vectors
    u_series = zeros(T)
    y_series = zeros(T)          # Average labor productivity E[z * p]
    w_all = zeros(T)             # All employed workers
    w_incumbents = zeros(T)      # Stayers (at same firm p as t-1)
    w_newhires_all = zeros(T)    # All new matches (UE + EE)
    w_newhires_ue = zeros(T)     # Hires out of unemployment
    w_newhires_ee = zeros(T)     # Job-to-job switchers
    ee_share_hires = zeros(T)    # Share of new hires coming from EE poaching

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

            # 1. No offer or offer <= iq -> Incumbent (same p, same q)
            prob_no_change = (1.0 - par.λ1) + par.λ1 * sum(γ[1:iq])
            m_stay0 = m_surv * prob_no_change
            e_curr[ip, iq] += m_stay0
            mass_inc += m_stay0
            wsum_inc += m_stay0 * w[ip, iq, iz]

            # 2. Offers ip_prime > iq
            for ip_prime in (iq + 1):Np
                m_meet = m_surv * par.λ1 * γ[ip_prime]
                if S[ip_prime, iz] < 0
                    # Unprofitable outside firm -> Incumbent (same p, same q)
                    e_curr[ip, iq] += m_meet
                    mass_inc += m_meet
                    wsum_inc += m_meet * w[ip, iq, iz]
                elseif ip_prime <= ip
                    # Internal renegotiation -> Incumbent (same p, new q = ip_prime)
                    e_curr[ip, ip_prime] += m_meet
                    mass_inc += m_meet
                    wsum_inc += m_meet * w[ip, ip_prime, iz]
                else
                    # Poached -> New Hire from Employment (EE Switcher)
                    e_curr[ip_prime, ip] += m_meet
                    mass_ee += m_meet
                    wsum_ee += m_meet * w[ip_prime, ip, iz]
                end
            end
        end

        emp_curr = sum(e_curr)
        u_curr = 1.0 - emp_curr

        # Aggregate Output per Worker (Labor Productivity)
        y_curr = sum(e_curr .* (z_grid[iz] .* p_grid)) / emp_curr

        u_series[t] = u_curr
        y_series[t] = y_curr
        w_all[t] = (wsum_inc + wsum_ue + wsum_ee) / emp_curr
        w_incumbents[t] = mass_inc > 0 ? wsum_inc / mass_inc : NaN
        w_newhires_ue[t] = mass_ue > 0 ? wsum_ue / mass_ue : NaN
        w_newhires_ee[t] = mass_ee > 0 ? wsum_ee / mass_ee : NaN
        w_newhires_all[t] = (mass_ue + mass_ee) > 0 ? (wsum_ue + wsum_ee) / (mass_ue + mass_ee) : NaN
        ee_share_hires[t] = (mass_ue + mass_ee) > 0 ? mass_ee / (mass_ue + mass_ee) : NaN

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

# 4. Helper for OLS Elasticity / Semi-Elasticity
ols_slope(x::Vector{Float64}, y::Vector{Float64}) = cov(x, y) / var(x)

sim = simulate_wage_cohorts(2500, 500)

# Log-differences (or percentage changes relative to mean for series that can dip near zero)
dln_y = diff(log.(sim.y))
du    = diff(sim.u) # Unemployment rate in levels (for semi-elasticity)

# Use percentage deviations from cohort mean to safely handle backloaded UE wages
pct_dev(v) = diff((v .- mean(v)) ./ mean(v))

dw_all     = pct_dev(sim.w_all)
dw_inc     = pct_dev(sim.w_inc)
dw_new_all = pct_dev(sim.w_new_all)
dw_new_ue  = pct_dev(sim.w_new_ue)
dw_new_ee  = pct_dev(sim.w_new_ee)

println("=== WAGE CYCLICALITY ELASTICITIES (Post-Burn-In Sample) ===\n")
println("Cohort                    | Mean Wage | Std Dev (%) | Elasticity wrt y | Semi-Elast wrt u")
println("-"^92)

cohorts = [
    ("All Workers", sim.w_all, dw_all),
    ("Incumbents (Stayers)", sim.w_inc, dw_inc),
    ("All New Hires (UE + EE)", sim.w_new_all, dw_new_all),
    ("New Hires: Job-to-Job (EE)", sim.w_new_ee, dw_new_ee),
    ("New Hires: Unemployed (UE)", sim.w_new_ue, dw_new_ue)
]

for (name, raw_w, dw) in cohorts
    m_w = round(mean(raw_w), digits=4)
    sd_w = round(std(raw_w) / mean(raw_w) * 100, digits=2)
    elas_y = round(ols_slope(dln_y, dw), digits=3)
    semi_u = round(ols_slope(du, dw), digits=3)
    println(
        rpad(name, 26), "| ",
        lpad(m_w, 9), " | ",
        lpad(sd_w, 11), " | ",
        lpad(elas_y, 16), " | ",
        lpad(semi_u, 16)
    )
end

println("\nMean Share of New Hires from EE Poaching: ", round(mean(sim.ee_share)*100, digits=1), "%")
println("Correlation(EE Share of Hires, Output y): ", round(cor(sim.ee_share, sim.y), digits=3))
