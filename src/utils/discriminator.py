import cvxpy as cp

def lagrange_multiplier(Q, prepared_state_set, prior_probability, rho_list, sigma):
    Lambda = cp.Variable((len(prepared_state_set[0]), len(prepared_state_set[0])), hermitian=True)
    a = cp.Variable(nonneg=True)  # a >= 0

    constraints = []
    cons_rho = []
    for prob, rho in zip(prior_probability, rho_list):
        con = (Lambda - prob * rho >> 0)
        cons_rho.append(con)
        constraints.append(con)
    con_sigma = (Lambda - a * sigma >> 0)
    constraints.append(con_sigma)
    objective = cp.Minimize(cp.trace(Lambda) - a * Q)
    prob = cp.Problem(objective, constraints)
    result = prob.solve(solver=cp.SCS, eps=1e-6)
    opt_lambda = Lambda.value
    opt_a = a.value

    return cons_rho, con_sigma