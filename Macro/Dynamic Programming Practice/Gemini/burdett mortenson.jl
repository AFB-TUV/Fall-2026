using QuadGK, Roots

struct BurdettMortensen
    b::Float64   # Unemployment flow value
    p::Float64   # Worker productivity
    λ0::Float64  # Unemployed offer arrival rate
    λ1::Float64  # Employed offer arrival rate
    δ::Float64   # Job destruction rate
end

function solve_bm(m::BurdettMortensen)
    (; b, p, λ0, λ1, δ) = m
    κ0 = λ0 / δ
    κ1 = λ1 / δ

    # 1. Steady-state unemployment
    u = 1.0 / (1.0 + κ0)

    # 2. Reservation wage wR
    # Substituting F(w) into the reservation wage integral gives a closed form:
    # ∫_{wR}^{w̄} [1 - F(x)] / [1 + κ1(1 - F(x))] dx = (p - wR) * [κ1 / (1 + κ1)^2] ...
    # Using exact analytical simplification for general κ0, κ1:
    # wR = [ (1 + κ1)^2 * b + (κ0 - κ1) * κ1 * p ] / [ (1 + κ1)^2 + (κ0 - κ1) * κ1 ]
    wR = ((1.0 + κ1)^2 * b + (κ0 - κ1) * κ1 * p) / ((1.0 + κ1)^2 + (κ0 - κ1) * κ1)

    # 3. Upper bound of wage support
    w_bar = p - (p - wR) / (1.0 + κ1)^2

    # 4. Equilibrium functions
    F(w) = w < wR ? 0.0 : (w >= w_bar ? 1.0 : ((1.0 + κ1) / κ1) * (1.0 - sqrt((p - w) / (p - wR))))
    G(w) = F(w) / (1.0 + κ1 * (1.0 - F(w)))
    l(w) = (κ0 * (1.0 + κ1)) / ((1.0 + κ0) * (1.0 + κ1 * (1.0 - F(w)))^2)
    profit(w) = (p - w) * l(w)

    return (; u, wR, w_bar, F, G, l, profit)
end

# --- Example Usage ---
model = BurdettMortensen(
    0.4,   # b: unemployment benefit
    1.0,   # p: productivity
    0.45,  # λ0: unemployed arrival rate
    0.15,  # λ1: on-the-job arrival rate
    0.05   # δ: separation rate
)

sol = solve_bm(model)

println("Steady-state unemployment (u): ", round(sol.u, digits=4))
println("Reservation wage (wR):         ", round(sol.wR, digits=4))
println("Maximum wage (w̄):              ", round(sol.w_bar, digits=4))

# Verify equal-profit condition across wage grid
w_grid = range(sol.wR, sol.w_bar, length=5)
println("\nWage   | Offer CDF F(w) | Earn CDF G(w) | Firm Size l(w) | Firm Profit π(w)")
println("-"^75)
for w in w_grid
    println(
        rpad(round(w, digits=4), 6), " | ",
        rpad(round(sol.F(w), digits=4), 14), " | ",
        rpad(round(sol.G(w), digits=4), 13), " | ",
        rpad(round(sol.l(w), digits=4), 14), " | ",
        round(sol.profit(w), digits=6)
    )
end