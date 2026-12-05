using LinearAlgebra, Random

# 1. Rouwenhorst Discretization for Aggregate Shock z_t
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
struct BMParams
    β::Float64      # Discount factor
    b::Float64      # Unemployment flow benefit
    δ::Float64      # Separation rate
    λ0::Float64     # Unemployed offer arrival rate
    λ1::Float64     # Employed offer arrival rate
    Np::Int         # Grid points for firm productivity
    Nz::Int         # Grid points for aggregate shock
end

function solve_bm_aggregate()
    par = BMParams(0.996, 0.4, 0.03, 0.45, 0.15, 100, 5)
    
    # Discretize aggregate state z
    z_grid, Π = rouwenhorst(par.Nz, 0.95, 0.015)
    
    # Firm productivity grid p ~ Uniform(1.0, 2.0) for simplicity
    p_grid = collect(range(1.0, 2.0, length=par.Np))
    dp = p_grid[2] - p_grid[1]
    Γ = (p_grid .- p_grid[1]) ./ (p_grid[end] - p_grid[1]) # CDF
    γ = fill(1.0 / (p_grid[end] - p_grid[1]), par.Np)       # PDF
    
    # 3. Stationary Employment Distribution G(p) (Rank-Preserving)
    # In steady state: δ * G(p) * (1 - u) = λ0 * u * Γ(p) - λ1 * (1 - u) * G(p) * (1 - Γ(p))
    u_ss = par.δ / (par.δ + par.λ0)
    κ1 = par.λ1 / par.δ
    G_ss = Γ ./ (1.0 .+ κ1 .* (1.0 .- Γ))
    
    # Firm size l(p) = (1 - u) * g(p) / γ(p)
    # Differentiating G(p) wrt Γ(p) gives g(p)/γ(p) = (1 + κ1) / (1 + κ1*(1 - Γ(p)))^2
    l_ss = (1.0 - u_ss) .* (1.0 .+ κ1) ./ ((1.0 .+ κ1 .* (1.0 .- Γ)).^2)

    # 4. Solve for State-Contingent Wages w(p, z) via Value Function Iteration
    # Value of a filled job to a firm with productivity p in state z:
    # J(p, z) = z*p - w(p, z) + β * (1 - δ) * E[ (1 - λ1*(1 - Γ(p))) * J(p, z') ]
    
    J = zeros(par.Np, par.Nz)
    w = zeros(par.Np, par.Nz)
    
    # In a rank-preserving equilibrium, firms choose w(p,z) to equate marginal hiring gain 
    # with marginal wage cost, yielding the standard differential equation in p for each z:
    # ∂J(p,z)/∂p = z / (1 - β*(1 - δ)*(1 - λ1*(1 - Γ(p)))) -> solved via expectation over z'
    
    # First solve for marginal value of productivity J_p(p, z) = ∂J(p,z)/∂p
    J_p = zeros(par.Np, par.Nz)
    retention_prob = 1.0 .- par.λ1 .* (1.0 .- Γ)
    
    for iz in 1:par.Nz
        # Linear system for J_p(p, .) at each productivity level p
        for ip in 1:par.Np
            A = I - par.β * (1.0 - par.δ) * retention_prob[ip] .* Π
            J_p[ip, :] = A \ (z_grid .* 1.0)
        end
    end
    
    # Integrate J_p from p_min to p to get J(p, z), anchored by J(p_min, z) = 0
    for iz in 1:par.Nz
        for ip in 2:par.Np
            J[ip, iz] = J[ip-1, iz] + 0.5 * (J_p[ip, iz] + J_p[ip-1, iz]) * dp
        end
    end
    
    # Recover state-contingent wage w(p, z) from the Bellman equation
    for ip in 1:par.Np
        EV_next = Π * J[ip, :]
        for iz in 1:par.Nz
            w[ip, iz] = z_grid[iz] * p_grid[ip] + 
                        par.β * (1.0 - par.δ) * retention_prob[ip] * EV_next[iz] - J[ip, iz]
        end
    end

    # 5. Simulate Aggregate Dynamics (Law of Motion for G_t(p))
    T = 500
    Random.seed!(42)
    z_idx = zeros(Int, T)
    z_idx[1] = ceil(Int, par.Nz / 2)
    
    for t in 1:T-1
        probs = Π[z_idx[t], :]
        z_idx[t+1] = findfirst(cumsum(probs) .>= rand())
    end
    
    u_sim = zeros(T)
    mean_wage_sim = zeros(T)
    G_t = copy(G_ss)
    u_t = u_ss
    
    for t in 1:T
        iz = z_idx[t]
        u_sim[t] = u_t
        
        # Compute cross-sectional density g_t(p) via finite differences of G_t
        g_t = diff([0.0; G_t]) ./ dp
        mean_wage_sim[t] = sum(w[:, iz] .* g_t .* dp) / G_t[end]
        
        # Law of motion for employment mass E_t(p) = (1 - u_t) * G_t(p)
        E_t = (1.0 - u_t) .* G_t
        E_next = (1.0 - par.δ) .* E_t .+ par.λ0 * u_t .* Γ .- par.λ1 .* (1.0 .- Γ) .* E_t
        
        u_next = 1.0 - E_next[end]
        G_t = E_next ./ (1.0 - u_next)
        u_t = u_next
    end

    return (p_grid=p_grid, z_grid=z_grid, w=w, u_sim=u_sim, mean_wage_sim=mean_wage_sim)
end

res = solve_bm_aggregate()
println("Simulated Unemployment Mean: ", round(sum(res.u_sim)/length(res.u_sim), digits=4))
println("Simulated Mean Wage: ", round(sum(res.mean_wage_sim)/length(res.mean_wage_sim), digits=4))
