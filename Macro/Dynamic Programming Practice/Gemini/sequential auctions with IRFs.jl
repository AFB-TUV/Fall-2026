using LinearAlgebra, Statistics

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

# 2. Solve Value Functions & Policy Wages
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

# 3. Single-Period Transition & Exact Wage Decomposition
function step_economy(e_prev::Matrix{Float64}, u_prev::Float64, iz_prev::Int, iz_curr::Int,
                      par::SeqAuctionParams, sol)
    S, w, γ = sol.S, sol.w, sol.γ
    Np = par.Np

    # Previous period mean wage
    emp_prev = sum(e_prev)
    w_bar_prev = sum(e_prev .* w[:, :, iz_prev]) / emp_prev

    # Track flows for wage decomposition
    e_curr = zeros(Np, Np)
    
    # Mass and wage sums for decomposed groups
    mass_stayers_no_reneg = 0.0
    dw_stayers_no_reneg = 0.0

    mass_stayers_reneg = 0.0
    dw_stayers_reneg = 0.0

    mass_j2j = 0.0
    dw_j2j = 0.0

    mass_hires = 0.0
    w_sum_hires = 0.0

    mass_seps = 0.0
    w_sum_seps = 0.0

    # Active hiring probability out of unemployment
    active_p = [S[ip, iz_curr] >= 0 ? γ[ip] : 0.0 for ip in 1:Np]
    
    # A. Hires from u_prev into active firms at iz_curr
    for ip in 1:Np
        if active_p[ip] > 0.0
            inflow = par.λ0 * u_prev * active_p[ip]
            e_curr[ip, 1] += inflow
            mass_hires += inflow
            w_sum_hires += inflow * w[ip, 1, iz_curr]
        end
    end

    # B. Transitions of previously employed workers e_prev[ip, iq]
    for ip in 1:Np, iq in 1:ip
        m = e_prev[ip, iq]
        m == 0.0 && continue
        w_old = w[ip, iq, iz_prev]

        # Check endogenous separation at iz_curr OR exogenous separation δ
        if S[ip, iz_curr] < 0
            mass_seps += m
            w_sum_seps += m * w_old
            continue
        end

        # Exogenous separation
        m_exo = par.δ * m
        mass_seps += m_exo
        w_sum_seps += m_exo * w_old

        # Surviving workers search on the job
        m_surv = (1.0 - par.δ) * m
        
        # Probability of no offer or offer <= iq (no renegotiation, no move)
        prob_no_change = (1.0 - par.λ1) + par.λ1 * sum(γ[1:iq])
        m_no_change = m_surv * prob_no_change
        e_curr[ip, iq] += m_no_change
        mass_stayers_no_reneg += m_no_change
        dw_stayers_no_reneg += m_no_change * (w[ip, iq, iz_curr] - w_old)

        # Offers ip_prime > iq
        for ip_prime in (iq + 1):Np
            prob_meet = par.λ1 * γ[ip_prime]
            m_meet = m_surv * prob_meet

            if S[ip_prime, iz_curr] < 0
                # Unprofitable poaching firm -> worker stays at (ip, iq)
                e_curr[ip, iq] += m_meet
                mass_stayers_no_reneg += m_meet
                dw_stayers_no_reneg += m_meet * (w[ip, iq, iz_curr] - w_old)
            elseif ip_prime <= ip
                # Outside offer triggers renegotiation at current firm ip -> benchmark becomes ip_prime
                e_curr[ip, ip_prime] += m_meet
                mass_stayers_reneg += m_meet
                dw_stayers_reneg += m_meet * (w[ip, ip_prime, iz_curr] - w_old)
            else
                # Poached by higher productivity firm ip_prime -> benchmark becomes ip
                e_curr[ip_prime, ip] += m_meet
                mass_j2j += m_meet
                dw_j2j += m_meet * (w[ip_prime, ip, iz_curr] - w_old)
            end
        end
    end

    emp_curr = sum(e_curr)
    u_curr = 1.0 - emp_curr
    w_bar_curr = sum(e_curr .* w[:, :, iz_curr]) / emp_curr

    # Exact Decomposition of (w_bar_curr - w_bar_prev):
    # w_bar_curr - w_bar_prev = (1 / emp_curr) * [
    #     dw_stayers_no_reneg + dw_stayers_reneg + dw_j2j
    #     + mass_hires * (w_hires - w_bar_prev) - mass_seps * (w_seps - w_bar_prev)
    # ]
    decomp = (
        total_dw = w_bar_curr - w_bar_prev,
        stayers_contract = dw_stayers_no_reneg / emp_curr,
        stayers_reneg = dw_stayers_reneg / emp_curr,
        j2j_switchers = dw_j2j / emp_curr,
        turnover_net = ((w_sum_hires - mass_hires * w_bar_prev) - (w_sum_seps - mass_seps * w_bar_prev)) / emp_curr,
        j2j_rate = mass_j2j / emp_prev,
        sep_rate = mass_seps / emp_prev,
        ue_rate = mass_hires / u_prev
    )

    return e_curr, u_curr, w_bar_curr, decomp
end

# 4. Compute Deterministic IRFs (MIT Shock / Generalized IRF from Steady State)
function compute_irfs(H::Int=24, shock_idx::Int=2)
    par = SeqAuctionParams(0.996, 0.75, 0.025, 0.45, 0.15, 80, 7)
    sol = solve_policies(par)
    
    iz_ss = ceil(Int, par.Nz / 2) # Median productivity state (z = 1.0)
    
    # Converge to deterministic steady state at iz_ss
    e_ss = zeros(par.Np, par.Np)
    u_ss = 1.0
    for _ in 1:500
        e_ss, u_ss, _, _ = step_economy(e_ss, u_ss, iz_ss, iz_ss, par, sol)
    end
    w_ss = sum(e_ss .* sol.w[:, :, iz_ss]) / sum(e_ss)

    # Simulate expected path following a shock to shock_idx at t = 1
    # Using expected transition weights across z states for clean smooth IRFs
    dist_z = zeros(par.Nz)
    dist_z[shock_idx] = 1.0

    # For clarity, track the modal/deterministic path where z transitions via expected path
    # Or simulate conditional on shock_idx and reverting toward iz_ss
    e_t = copy(e_ss)
    u_t = u_ss
    iz_prev = iz_ss

    # Construct a clean mean-reverting shock path on the grid
    z_path = fill(iz_ss, H)
    z_path[1] = shock_idx
    for t in 2:H
        # Step index halfway toward iz_ss every 3 periods to mimic AR(1) decay on grid
        step_dir = sign(iz_ss - z_path[t-1])
        z_path[t] = (t % 3 == 0) ? z_path[t-1] + step_dir : z_path[t-1]
    end

    irf_u = zeros(H)
    irf_w = zeros(H)
    irf_dw_total = zeros(H)
    irf_stayers_contract = zeros(H)
    irf_stayers_reneg = zeros(H)
    irf_j2j = zeros(H)
    irf_turnover = zeros(H)

    for t in 1:H
        iz_curr = z_path[t]
        e_t, u_t, w_t, dec = step_economy(e_t, u_t, iz_prev, iz_curr, par, sol)
        
        irf_u[t] = (u_t - u_ss) * 100.0                 # Percentage point deviation
        irf_w[t] = ((w_t - w_ss) / w_ss) * 100.0        # Percent deviation
        irf_dw_total[t] = (dec.total_dw / w_ss) * 100.0
        irf_stayers_contract[t] = (dec.stayers_contract / w_ss) * 100.0
        irf_stayers_reneg[t] = (dec.stayers_reneg / w_ss) * 100.0
        irf_j2j[t] = (dec.j2j_switchers / w_ss) * 100.0
        irf_turnover[t] = (dec.turnover_net / w_ss) * 100.0

        iz_prev = iz_curr
    end

    return (z_grid=sol.z_grid, z_path=z_path, u_ss=u_ss, w_ss=w_ss,
            irf_u=irf_u, irf_w=irf_w, irf_dw_total=irf_dw_total,
            irf_stayers_contract=irf_stayers_contract,
            irf_stayers_reneg=irf_stayers_reneg,
            irf_j2j=irf_j2j, irf_turnover=irf_turnover)
end

# Run Recession Shock IRF (shock_idx = 2, below median iz_ss = 4)
irf = compute_irfs(16, 2)

println("Steady-State Unemployment: $(round(irf.u_ss*100, digits=2))% | Mean Wage: $(round(irf.w_ss, digits=4))")
println("Recession Shock: z drops from $(round(irf.z_grid[4], digits=3)) to $(round(irf.z_grid[2], digits=3)) at t=1\n")
println("t |   Δu (pp) |  w (% dev) | Total Δw (%) | Contract (%) | Reneg (%) | J2J (%) | Turnover (%)")
println("-"^92)
for t in 1:10
    println(
        lpad(t, 2), " | ",
        lpad(round(irf.irf_u[t], digits=3), 9), " | ",
        lpad(round(irf.irf_w[t], digits=3), 10), " | ",
        lpad(round(irf.irf_dw_total[t], digits=3), 12), " | ",
        lpad(round(irf.irf_stayers_contract[t], digits=3), 12), " | ",
        lpad(round(irf.irf_stayers_reneg[t], digits=3), 9), " | ",
        lpad(round(irf.irf_j2j[t], digits=3), 7), " | ",
        lpad(round(irf.irf_turnover[t], digits=3), 12)
    )
end
