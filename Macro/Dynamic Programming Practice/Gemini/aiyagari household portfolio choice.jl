julia
using QuantEcon, Interpolations, Optim, LinearAlgebra, Statistics

# 1. Model Parameters
struct ModelParams
    β::Float64          # Discount factor
    γ::Float64          # Risk aversion
    r_b::Float64        # Risk-free bond return
    μ_k::Float64        # Mean risky return
    σ_k::Float64        # Std dev of risky return
    w::Float64          # Wage rate
    a_min::Float64      # Borrowing limit (total assets)
    a_max::Float64      # Max asset grid
    n_a::Int            # Asset grid points
    n_z::Int            # Income states
end

function create_grids(p::ModelParams)
    # Curved asset grid (more points near borrowing constraint)
    u = range(0.0, 1.0, length=p.n_a)
    a_grid = p.a_min .+ (p.a_max - p.a_min) .* (u .^ 2.5)
    
    # Discretize AR(1) log-income via Rouwenhorst
    mc = rouwenhorst(p.n_z, 0.9, 0.2)
    z_grid = exp.(mc.state_values)
    Π_z = mc.p
    
    # Gauss-Hermite quadrature for risky return shocks (3 nodes)
    gh_nodes, gh_weights = gausshermite(3)
    # Transform nodes for N(μ_k, σ_k^2)
    r_k_nodes = p.μ_k .+ sqrt(2.0) * p.σ_k .* gh_nodes
    r_k_weights = gh_weights ./ sqrt(π)
    
    return a_grid, z_grid, Π_z, r_k_nodes, r_k_weights
end

# 2. Marginal Utility & Inverse
u_prime(c, γ) = c^(-γ)
u_prime_inv(mu, γ) = mu^(-1.0 / γ)

# 3. Solve Household Problem via EGM + Portfolio Optimization
function solve_household(p::ModelParams; tol=1e-6, max_iter=1000)
    a_grid, z_grid, Π_z, r_k_nodes, r_k_weights = create_grids(p)
    
    # Initial guess: consume 10% of cash-on-hand
    c_pol = [0.1 * (p.w * z + (1.0 + p.r_b) * a) + 0.1 for a in a_grid, z in z_grid]
    α_pol = fill(0.5, p.n_a, p.n_z)
    
    c_new = similar(c_pol)
    
    for iter in 1:max_iter
        # Interpolate current consumption policy over total cash-on-hand (x)
        # Note: In portfolio models, state next period is realized cash-on-hand x'
        # Here we approximate using next-period wealth a_next_realized on a_grid
        c_interp = [linear_interpolation(a_grid, c_pol[:, iz], extrapolation_bc=Line()) for iz in 1:p.n_z]
        
        # Step A: Optimal Portfolio Share α(a', z) for each post-decision asset choice a' > 0
        for iz in 1:p.n_z
            for (ia_prime, a_prime) in enumerate(a_grid)
                if a_prime <= 1e-8
                    α_pol[ia_prime, iz] = 0.0
                    continue
                end
                
                # Expected utility maximization over α ∈ [0, 1]
                # Equivalent to minimizing -E[u(c')]
                obj(α) = begin
                    ev = 0.0
                    for iz_next in 1:p.n_z
                        prob_z = Π_z[iz, iz_next]
                        for (ir, r_k) in enumerate(r_k_nodes)
                            R_p = 1.0 + p.r_b + α * (r_k - p.r_b)
                            # Effective wealth equivalent on a_grid
                            a_eff = (R_p * a_prime) / (1.0 + p.r_b)
                            c_next = max(c_interp[iz_next](a_eff), 1e-10)
                            u_val = (c_next^(1.0 - p.γ)) / (1.0 - p.γ)
                            ev += prob_z * r_k_weights[ir] * u_val
                        end
                    end
                    return -ev
                end
                
                res = optimize(obj, 0.0, 1.0, Brent())
                α_pol[ia_prime, iz] = Optim.minimizer(res)
            end
        end
        
        # Step B: EGM Step for Consumption c(a, z) given optimal α(a', z)
        for iz in 1:p.n_z
            a_endog = zeros(p.n_a)
            c_endog = zeros(p.n_a)
            
            for (ia_prime, a_prime) in enumerate(a_grid)
                α = α_pol[ia_prime, iz]
                emu = 0.0
                for iz_next in 1:p.n_z
                    prob_z = Π_z[iz, iz_next]
                    for (ir, r_k) in enumerate(r_k_nodes)
                        R_p = 1.0 + p.r_b + α * (r_k - p.r_b)
                        a_eff = (R_p * a_prime) / (1.0 + p.r_b)
                        c_next = max(c_interp[iz_next](a_eff), 1e-10)
                        emu += prob_z * r_k_weights[ir] * R_p * u_prime(c_next, p.γ)
                    end
                end
                
                c_val = u_prime_inv(p.β * emu, p.γ)
                c_endog[ia_prime] = c_val
                # Invert budget constraint: (1 + r_b)a + w*z = c + a'
                a_endog[ia_prime] = (c_val + a_prime - p.w * z_grid[iz]) / (1.0 + p.r_b)
            end
            
            # Interpolate back onto exogenous a_grid
            egm_interp = linear_interpolation(a_endog, c_endog, extrapolation_bc=Line())
            for (ia, a) in enumerate(a_grid)
                if a <= a_endog[1]
                    # Borrowing constraint binds (a' = a_min)
                    c_new[ia, iz] = (1.0 + p.r_b) * a + p.w * z_grid[iz] - p.a_min
                else
                    c_new[ia, iz] = egm_interp(a)
                end
            end
        end
        
        diff = maximum(abs.(c_new .- c_pol))
        c_pol .= c_new
        if diff < tol
            println("Converged in $iter iterations.")
            break
        end
    end
    
    return a_grid, z_grid, Π_z, c_pol, α_pol
end

# Run Example
params = ModelParams(0.96, 3.0, 0.02, 0.06, 0.15, 1.0, 0.0, 50.0, 100, 5)
a_grid, z_grid, Π_z, c_pol, α_pol = solve_household(params)