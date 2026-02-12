from cvxpy.reductions.solvers.conic_solvers.cplex_conif import set_parameters
from scipy.optimize import nnls
from pprint import pprint
from tqdm import tqdm
from matplotlib import cm
import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
import plotly.graph_objects as go
from scipy.interpolate import interp2d


activate = {
    'toy_example_1': False,
    'toy_example_2': False,
    'toy_example_3': True
}

print_on = False
# region toy example
s_parameter = np.pi * 0.01
prior_probability = [0.5, 0.5]
prepared_state_set = np.array([
    [np.sqrt((1+s_parameter)/2), np.sqrt((1-s_parameter)/2)],
    [np.sqrt((1+s_parameter)/2), -np.sqrt((1-s_parameter)/2)],
])
# endregion

# region calculating rho and sigma
rho_list = [np.outer(s, s) for s in prepared_state_set]
sigma = sum(p * r for p, r in zip(prior_probability, rho_list))
# endregion


Q_list = np.linspace(0.01, 0.99, 50)
s_parameter_list = np.linspace(0.01, 0.99, 100)
Q_grid, Theta_grid = np.meshgrid(Q_list, s_parameter_list)
P_Success_Grid = np.full((len(s_parameter_list), len(Q_list)), np.nan)
P_Error_Grid = np.full((len(s_parameter_list), len(Q_list)), np.nan)
P_Fail_Grid = np.full((len(s_parameter_list), len(Q_list)), np.nan)
for t_idx, s_parameter in enumerate(tqdm(s_parameter_list)):

    # region toy example 1
    if activate['toy_example_1']:
        s_parameter = s_parameter
        prior_probability = [0.5, 0.5, 0]
        prepared_state_set = np.array([
            [np.sqrt((1 + s_parameter) / 2), np.sqrt((1 - s_parameter) / 2), 0],
            [np.sqrt((1 + s_parameter) / 2), -np.sqrt((1 - s_parameter) / 2), 0]
        ])
        overlap = s_parameter
    # endregion

    # region toy example 2
    elif activate['toy_example_2']:
        theta = np.pi * 0.99
        prior_probability = [1 / 3, 1 / 3, 1 / 3]
        prepared_state_set = np.array([
            [np.cos(theta), np.sin(theta)],
            [np.cos(theta + (2 * np.pi / 3)), np.sin(theta + (2 * np.pi / 3))],
            [np.cos(theta + (4 * np.pi / 3)), np.sin(theta + (4 * np.pi / 3))]
        ])
        overlap = np.abs(np.vdot(prepared_state_set[1], prepared_state_set[0]))
    # endregion

    # region toy example 3
    elif activate['toy_example_3']:
        theta = 2 * np.pi / 3
        varphi = 2 * np.pi / 3
        xi = np.pi * s_parameter

        prior_probability = [1 / 3, 1 / 3, 1 / 3, 0]
        prepared_state_set = np.array([
            [np.cos(xi), 0, np.sin(xi), 0],
            [np.cos(xi) * np.cos(theta), np.cos(xi) * np.sin(theta), np.sin(xi), 0],
            [np.cos(xi) * np.cos(varphi), -np.cos(xi) * np.sin(varphi), np.sin(xi), 0]
        ])
        overlap = -0.5 * (np.cos(xi) ** 2) + (np.sin(xi) ** 2)

    # endregion

    rho_list = [np.outer(s, s) for s in prepared_state_set]
    sigma = sum(p * r for p, r in zip(prior_probability, rho_list))

    for q_idx, Q in enumerate(Q_list):
        Lambda = cp.Variable((len(prepared_state_set[0]), len(prepared_state_set[0])), hermitian=True)
        a = cp.Variable(nonneg=True)  # a >= 0

        constraints = []
        cons_rho = []

        for prob, rho in zip(prior_probability, rho_list):
            # 이 제약조건의 Dual Value가 바로 측정 연산자 M_i가 됩니다!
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

        final_measurements = {}

        for con_idx, con in enumerate(cons_rho):
            if con.dual_value is not None:
                final_measurements[f"M{con_idx + 1}"] = con.dual_value * 2.0

        if con_sigma.dual_value is not None:
            final_measurements[f"M0"] = con_sigma.dual_value * 2.0

        P_success = 0
        P_error = 0
        P_fail = 0

        for state_idx in range(len(rho_list)):
            prob = prior_probability[state_idx]
            rho = rho_list[state_idx]
            for povm_idx in range(len(final_measurements)):
                measurement = final_measurements[f"M{povm_idx}"]
                if povm_idx == 0:
                    P_fail += prob * np.trace(rho @ measurement)
                elif povm_idx - state_idx == 1:
                    P_success += prob * np.trace(rho @ measurement)
                else:
                    P_error += prob * np.trace(rho @ measurement)

        P_Success_Grid[t_idx, q_idx] = np.real(P_success)
        P_Error_Grid[t_idx, q_idx] = np.real(P_error)
        P_Fail_Grid[t_idx, q_idx] = np.real(P_fail)

inter_kind = 'quintic'
P_Success_interpolated = interp2d(Theta_grid, Q_grid, P_Success_Grid, kind=inter_kind, copy=False, bounds_error=False)
P_Error_interpolated = interp2d(Theta_grid, Q_grid, P_Error_Grid, kind=inter_kind, copy=False, bounds_error=False)
P_Fail_interpolated = interp2d(Theta_grid, Q_grid, P_Fail_Grid, kind=inter_kind, copy=False, bounds_error=False)

fig = go.Figure(data=[
    go.Surface(x=Q_grid, y=Theta_grid, z=P_Success_Grid, opacity=0.7, color='blue'),
    go.Surface(x=Q_grid, y=Theta_grid, z=P_Error_Grid, opacity=0.7),
    go.Surface(x=Q_grid, y=Theta_grid, z=P_Fail_Grid, opacity=0.7)
])
fig.write_html("fixed_rate_QSD.html")
fig.show()
# fig = plt.figure(figsize=(5, 5))
# ax = fig.add_subplot(111, projection='3d')
# surf1 = ax.plot_surface(Q_grid, Theta_grid, P_Success_Grid, color="blue", linewidth=0, antialiased=False, alpha=0.5)
# surf2 = ax.plot_surface(Q_grid, Theta_grid, P_Error_Grid, color="orange", linewidth=0, antialiased=False, alpha=0.5)
# surf3 = ax.plot_surface(Q_grid, Theta_grid, P_Fail_Grid, color="green", linewidth=0, antialiased=False, alpha=0.5)
# ax.set_xlabel('Q')
# ax.set_ylabel('s')
# plt.tight_layout()
# plt.show()
