using LinearAlgebra, Random

# 1. Rouwenhorst Discretization for Aggregate Productivity z_t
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

# 2. Model Parameters
struct SeqAuctionParams
    β::Float64      # Discount factor
    b::Float64      # Flow value of unemployment
    δ::Float64      # Exogenous separation rate
    λ0::Float64     # Unemployed offer arrival rate
    λ1::Float64     # Employed offer arrival rate
    Np::Int         # Firm productivity grid size
    Nz::Int         # Aggregate shock grid size
end

function solve_sequential_auction()
    par = SeqAuctionParams(0.996, 0.75, 0.025, 0.45, 0.15, 80, 7)
    
    # Aggregate state z
    z_grid, Π = rouwenhorst(par.Nz, 0.95, 0.02)
    
    # Firm productivity grid p ~ Uniform(0.8, 1.8)
    p_grid = collect(range(0.8, 1.8, length=par.Np))
    dp = p_grid - p_grid
    γ = fill(1.0 / par.Np, par.Np) # Discrete uniform sampling weights
    
    # 3. Solve for Joint Match Surplus S(p, z) via Value Function Iteration
    # Note: With worker bargaining power = 0 on initial hires (Postel-Vinay & Robin 2002),
    # U(z) = b + β * E[U(z')], so flow surplus is simply (z*p - b).
    # Furthermore, when a worker at p meets p' > p, the poaching firm pays U(z) + S(p, z),
    # meaning the worker's continuation value from poaching is STILL U(z) + S(p, z)!
    # Thus, S(p, z) satisfies:
    # S(p, z) = z*p - b + β * (1 - δ) * E_{z'}[ max(0, S(p, z')) ]
    
    S = zeros(par.Np, par.Nz)
    S_new = zeros(par.Np, par.Nz)
    tol = 1e-8
    diff = 1.0
    
    while diff > tol
        ES_next = max.(0.0, S) * Π' # Expected positive continuation surplus
        for iz in 1:par.Nz
            for ip in 1:par.Np
                S_new[ip, iz] = z_grid[iz] * p_grid[ip] - par.b + 
                                par.β * (1.0 - par.δ) * ES_next[ip, iz]
            end
        end
        diff = maximum(abs.(S_new .- S))
        S .= S_new
    end

    # 4. Recover State-Contingent Wages w(p, q, z)
    # A worker at firm p whose outside option benchmark is firm q (q <= p) receives value:
    # W(p, q, z) = U(z) + S(q, z)
    # Using W(p, q, z) - U(z) = w(p, q, z) - b + β*(1-δ)*E[ W_next - U(z') ]:
    # When meeting p' > p: worker moves to p', new benchmark is p -> value U(z') + S(p, z')
    # When meeting q < p' <= p: worker stays at p, benchmark updates to p' -> value U(z') + S(p', z')
    # When meeting p' <= q: benchmark stays q -> value U(z') + S(q, z')
    
    w = fill(NaN, par.Np, par.Np, par.Nz) # w[ip, iq, iz] for iq <= ip
    
    for iz in 1:par.Nz
        for ip in 1:par.Np
            S[ip, iz] < 0 && continue # Match does not exist if surplus < 0
            
            for iq in 1:ip
                # Expected continuation value of (W(z') - U(z')) given benchmark iq at firm ip
                EV_worker = 0.0
                for iz_next in 1:par.Nz
                    prob_z = Π[iz, iz_next]
                    if S[ip, iz_next] < 0
                        # Endogenous separation -> worker becomes unemployed (value = 0 above U)
                        EV_worker += prob_z * 0.0
                    else
                        # Probability of meeting p' > iq (which raises benchmark to min(p, p'))
                        val_no_offer = max(0.0, S[iq, iz_next])
                        val_offer = 0.0
                        for ip_prime in 1:par.Np
                            if ip_prime <= iq
                                val_offer += γ[ip_prime] * max(0.0, S[iq, iz_next])
                            elseif ip_prime <= ip
                                val_offer += γ[ip_prime] * max(0.0, S[ip_prime, iz_next])
                            else
                                val_offer += γ[ip_prime] * max(0.0, S[ip, iz_next])
                            end
                        end
                        EV_worker += prob_z * ((1.0 - par.λ1) * val_no_offer + par.λ1 * val_offer)
                    end
                end
                
                # Back out wage from W(p,q,z) - U(z) = S(q,z)
                S_q = max(0.0, S[iq, iz])
                w[ip, iq, iz] = par.b + S_q - par.β * (1.0 - par.δ) * EV_worker
            end
        end
    end

    # 5. Simulate Aggregate Dynamics & Joint Distribution e_t(p, q)
    # e_t[ip, iq] = mass of workers at firm ip with outside benchmark iq (iq <= ip)
    T = 500
    Random.seed!(42)
    z_idx = zeros(Int, T)
    z_idx = ceil(Int, par.Nz / 2)
    for t in 1:T-1
        z_idx[t+1] = findfirst(cumsum(Π[z_idx[t], :]) .>= rand())
    end
    
    e_t = zeros(par.Np, par.Np) # Start from 100% unemployment
    u_t = 1.0
    
    u_sim = zeros(T)
    mean_wage_sim = zeros(T)
    
    for t in 1:T
        iz = z_idx[t]
        
        # Step A: Endogenous separations at start of period if S(p, z_t) < 0
        for ip in 1:par.Np
            if S[ip, iz] < 0
                u_t += sum(e_t[ip, 1:ip])
                e_t[ip, 1:ip] .= 0.0
            end
        end
        
        u_sim[t] = u_t
        
        # Compute mean wage across active matches
        total_emp = sum(e_t)
        if total_emp > 0
            wage_sum = 0.0
            for ip in 1:par.Np, iq in 1:ip
                if e_t[ip, iq] > 0
                    wage_sum += e_t[ip, iq] * w[ip, iq, iz]
                end
            end
            mean_wage_sim[t] = wage_sum / total_emp
        else
            mean_wage_sim[t] = par.b
        end
        
        # Step B: Exogenous separations and job-to-job / unemployment-to-job transitions
        e_next = (1.0 - par.δ) .* e_t
        u_next = u_t + par.δ * total_emp
        
        # Hires from unemployment (benchmark iq = 1, lowest grid point)
        for ip in 1:par.Np
            if S[ip, iz] >= 0
                inflow = par.λ0 * u_t * γ[ip]
                e_next[ip, 1] += inflow
                u_next -= inflow
            end
        end
        
        # On-the-job offers for surviving employed workers
        e_surviving = (1.0 - par.δ) .* e_t
        for ip in 1:par.Np, iq in 1:ip
            mass = e_surviving[ip, iq]
            mass == 0.0 && continue
            
            for ip_prime in 1:par.Np
                S[ip_prime, iz] < 0 && continue
                prob_meet = par.λ1 * γ[ip_prime]
                
                if ip_prime > ip
                    # Poached! Moves to ip_prime with benchmark ip
                    e_next[ip, iq] -= mass * prob_meet
                    e_next[ip_prime, ip] += mass * prob_meet
                elseif ip_prime > iq
                    # Stays at ip, renegotiates benchmark up to ip_prime
                    e_next[ip, iq] -= mass * prob_meet
                    e_next[ip, ip_prime] += mass * prob_meet
                end
            end
        end
        
        e_t .= max.(0.0, e_next)
        u_t = max(0.0, u_next)
    end

    return (p_grid=p_grid, z_grid=z_grid, S=S, w=w, u_sim=u_sim, mean_wage_sim=mean_wage_sim)
end

res = solve_sequential_auction()
println("Simulated Unemployment Rate: ", round(sum(res.u_sim[100:end])/length(res.u_sim[100:end]), digits=4))
println("Simulated Mean Wage: ", round(sum(res.mean_wage_sim[100:end])/length(res.mean_wage_sim[100:end]), digits=4))
