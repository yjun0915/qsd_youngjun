import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

from utils.quantum_states import get_rho_list, get_ensemble_sigma, unitary_matrix
from utils.discriminator import lagrange_multiplier


history = []
fail_history = []


def objective_function(params, prepared_state_set, priors, Q, k, dim, _lambda):

    N = len(prepared_state_set[0])
    unitary = unitary_matrix(params, N)

    povms = unitary.conj().T

    success = sum(priors[i] * (np.vdot(prepared_state_set[i], povms[i]).real**2)
                  for i in range(N-1))

    fail_povms = povms[N:]

    fail = 0
    for i in range(N-1):
        state_fail_prob = sum((np.vdot(prepared_state_set[i], M_f).real**2) for M_f in fail_povms)
        fail += priors[i] * state_fail_prob

    loss = -success + _lambda * (fail - Q) ** 2

    current_success.append(success)
    fail_equality.append((fail - Q) ** 2)

    return loss


current_success = []
fail_equality = []


def callback(xk):
    if current_success:
        history.append(current_success[-1])

    if fail_equality:
        fail_history.append(fail_equality[-1])

activate = {
    'toy_example_1': False,
    'toy_example_2': False,
    'toy_example_3': True
}

# region toy example 1
if activate['toy_example_1']:
    s_parameter = 0.75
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
    print(overlap)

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
Q = 0.6
k = 4
# endregion

n, d = k, len(rho_list[0])
initial_params = np.zeros(2 * n * d)  # 임의의 초기값
initial_params = np.random.normal(0, 0.1, 7)

res = minimize(
    objective_function,
    initial_params,
    args=(prepared_state_set, prior_probability, Q, k, d, 1.0),
    method='SLSQP',
    callback=callback,
    options={'maxiter': 200, 'disp': True}
)

plt.figure(figsize=(8, 5))
plt.plot(history, label='Success Term Evolution', color='royalblue', lw=2)
plt.plot(fail_history, label='Penalty Term Evolution', color='firebrick', lw=2)
plt.xlabel('Iteration')
plt.ylabel('Success Probability')
plt.title(f'Variational QSD Optimization (Q={Q}), overlap={overlap}')
plt.grid(True, alpha=0.3)
plt.legend()

povms = unitary_matrix(res.x, 4)


matrix = np.zeros(shape=(len(prepared_state_set), len(povms)))
for state_idx, (rho, prob) in enumerate(zip(prepared_state_set, prior_probability)):
    for measure_idx, measure in enumerate(povms):
        matrix[state_idx, measure_idx] = prob*np.real(np.vdot(rho, measure))

plt.figure()
plt.imshow(matrix)

plt.show()
