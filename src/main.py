import numpy as np
import cvxpy as cp

from pprint import pprint
from matplotlib import pyplot as plt
from scipy.optimize import minimize

from utils.quantum_states import get_rho_list, get_ensemble_sigma, unitary_matrix
from utils.discriminator import lagrange_multiplier


activate = {
    'toy_example_1': False,
    'toy_example_2': False,
    'toy_example_3': True
}

# region toy example 1
if activate['toy_example_1']:
    s_parameter = 0.25
    prior_probability = [0.5, 0.5, 0]
    prepared_state_set = np.array([
        [np.sqrt((1+s_parameter)/2), np.sqrt((1-s_parameter)/2), 0],
        [np.sqrt((1+s_parameter)/2), -np.sqrt((1-s_parameter)/2), 0]
    ])
    overlap = s_parameter
# endregion

# region toy example 2
elif activate['toy_example_2']:
    theta = np.pi * 0.99
    prior_probability = [1/3, 1/3, 1/3]
    prepared_state_set = np.array([
        [np.cos(theta), np.sin(theta)],
        [np.cos(theta + (2*np.pi/3)), np.sin(theta + (2*np.pi/3))],
        [np.cos(theta + (4*np.pi/3)), np.sin(theta + (4*np.pi/3))]
    ])
    overlap = np.abs(np.vdot(prepared_state_set[1], prepared_state_set[0]))
# endregion

# region toy example 3
elif activate['toy_example_3']:
    theta = 2 * np.pi / 3
    varphi = 2 * np.pi / 3
    xi = np.pi * 0.33

    prior_probability = [1/3, 1/3, 1/3, 0]
    prepared_state_set = np.array([
        [np.cos(xi), 0, np.sin(xi), 0],
        [np.cos(xi) * np.cos(theta), np.cos(xi) * np.sin(theta), np.sin(xi), 0],
        [np.cos(xi) * np.cos(varphi), -np.cos(xi) * np.sin(varphi), np.sin(xi), 0]
    ])
    overlap = -0.5*(np.cos(xi)**2) + (np.sin(xi)**2)

# endregion

# region exit when no example was selected
else:
    print("no example was selected")
    quit()
# endregion

# region parameter prepare
rho_list = get_rho_list(prepared_state_set)
sigma = get_ensemble_sigma(prior_probability, rho_list)

Q_list = np.linspace(0.01, 0.99, 100)
Q = Q_list[15]
# endregion

_lambda = 1e2
Q = 0.6
dim = len(prepared_state_set[0])

history_matrix = []

def obj(x, state_list, prior_prob_list, dim, Q, _lambda):
    vector_list = unitary_matrix(x, dim).T

    present_matrix = np.zeros(shape=(dim-1, dim))

    for row, state in enumerate(state_list):
        for col, vector in enumerate(vector_list):
            present_matrix[row, col] = prior_prob_list[row]*((np.abs(np.vdot(state, vector)))**2)

    success = np.trace(present_matrix)
    fail = np.sum(present_matrix[:, -1])
    error = np.sum(present_matrix) - (success + fail)

    history_matrix.append(present_matrix.tolist())
    return -(success - _lambda*((fail-Q)**2))


initial_params = [np.pi/4, 0, *[0 for _ in range(dim)]]

def ineq_constraint(x):
    vector_list = unitary_matrix(x, dim).T
    eig_list = []

    for i in range(len(vector_list)):
        M = np.outer(vector_list[i], vector_list[i].conj())
        eig = np.linalg.eigvalsh(M)
        eig_list.append(eig)

    return np.concatenate(eig_list)


con = {'type': 'ineq', 'fun': ineq_constraint}

res = minimize(
    obj,
    initial_params,
    args=(prepared_state_set, prior_probability, dim, Q, _lambda),
    method='SLSQP',
    constraints=con,
    options={'maxiter': 1e9, 'disp': True}
)

vector_list = unitary_matrix(res.x, dim).T
print(vector_list)

final_measurements = {f"M{np.mod(idx+1, dim)}": np.outer(vector_list[idx], vector_list[idx]) for idx in range(dim)}
# region analysis
point_success = []
point_fail = []
point_error = []
penalty= []

for present_matrix in np.array(history_matrix):
    success = np.trace(present_matrix)
    fail = np.sum(present_matrix[:, -1])
    error = np.sum(present_matrix) - (success + fail)

    point_success.append(success)
    point_fail.append(fail)
    point_error.append(error)
    penalty.append((fail-Q)**2)

# endregion

# region plotting
plt.figure(1)
plt.imshow(np.real(history_matrix[-1]), cmap='viridis')
plt.colorbar()

for idx in range(len(rho_list)-1):
    plt.hlines(0.5 + idx, -0.5, len(final_measurements.keys())-0.5, linestyle='--', color='k')
for idx in range(len(final_measurements)-1):
    plt.vlines(0.5 + idx, -0.5, len(rho_list)-0.5, linestyle='--', color='k')

state_labels = [fr"$\psi_{idx}$" for idx, rho in enumerate(rho_list)]
povm_labels = [fr"$M_{np.mod(idx+1, len(final_measurements.keys()))}$" for idx, rho in enumerate(final_measurements)]
plt.yticks(np.arange(len(rho_list)), state_labels)
plt.xticks(np.arange(len(final_measurements.keys())), povm_labels)
plt.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False)

plt.figure(2)
plt.plot(point_success, label="success")
plt.plot(point_error, label="error")
plt.plot(point_fail, label="fail")
plt.plot(penalty, label="penalty")
plt.legend()

plt.hlines(0, 0, len(history_matrix), linestyle='--', color='k')
plt.hlines(point_success[-1]+point_error[-1]+point_fail[-1], 0, len(history_matrix), linestyle='--', color='k')

plt.show()
# endregion
