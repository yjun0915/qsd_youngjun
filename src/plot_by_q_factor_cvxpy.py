from tqdm import tqdm
from qiskit import QuantumCircuit
import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
from pprint import pprint


activate = {
    'toy_example_1': False,
    'toy_example_2': False,
    'toy_example_3': True
}
save_data = False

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

# endregion

else:
    print("no example was selected")
    quit()

# region calculating rho and sigma
rho_list = [np.outer(s, s) for s in prepared_state_set]
sigma = sum(p * r for p, r in zip(prior_probability, rho_list))
# endregion

Q_list = np.linspace(0.01, 0.99, 100)
# region probabilities
P_Success = []
P_Error = []
P_Fail = []
# endregion

end_arg = 0
for qdx, Q in enumerate(tqdm(Q_list)):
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
    # print('lambda:', opt_lambda)
    # print('a:', opt_a)
    # print('result:', result)

    final_measurements = {}

    for con_idx, con in enumerate(cons_rho):
        if con.dual_value is not None:
            final_measurements[f"M{con_idx+1}"] = con.dual_value * 2.0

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
    if qdx == 0:
        print('\n')
        pprint(final_measurements)

    if P_success >= 1-overlap:
        P_Success.append(P_success)
        P_Error.append(P_error)
        P_Fail.append(P_fail)

    else:
        for _ in range(len(Q_list)-qdx):
            P_Success.append(None)
            P_Error.append(None)
            P_Fail.append(None)
            end_arg = qdx - 1

        print('\n')
        pprint(final_measurements)
        break

print(1-overlap)

P_Success_theory = []
for idx in range(np.abs(Q_list - overlap).argmin()):
    Q = Q_list[idx]
    Q_hat = 1 - Q
    value = 0.5 * (Q_hat + np.sqrt((Q_hat**2) - ((2 * np.sqrt(prior_probability[0]*prior_probability[1]) * np.abs(np.vdot(prepared_state_set[0], prepared_state_set[1])) - Q)**2)))
    P_Success_theory.append(value)
    idx += 1

for _ in range(len(Q_list) - idx):
    P_Success_theory.append(None)

plt.plot(Q_list, np.array(P_Success).real, label='Success')
plt.plot(Q_list, np.array(P_Error).real, label='Error')
plt.plot(Q_list, np.array(P_Fail).real, label='Fail')
# plt.plot(Q_list, np.array(P_Success_theory).real, label='Success_theory', color='red', linestyle='--', linewidth=1.5)
plt.legend()
plt.xlim([0,1])
plt.ylim([-0.1,1.1])
plt.hlines(0, Q_list[0], Q_list[-1], linestyles='--', color='k')
plt.hlines(1-overlap, Q_list[0], Q_list[-1], linestyles='--', color='k')
plt.vlines(Q_list[end_arg], -10, 10, linestyles='--', color='k')
text_ud = plt.text(overlap-0.02, 0.5, "UD")    # type: ignore
text_ud.set_bbox(dict(facecolor='white', edgecolor='white'))
text_mesd = plt.text(-0.035, 0.5, "MESD")
text_mesd.set_bbox(dict(facecolor='white', edgecolor='white'))
text_psud = plt.text(0.8, 1-overlap-0.015, r"$P_s \ at \ UD$")
text_psud.set_bbox(dict(facecolor='white', edgecolor='white'))

plt.title(r"$\langle \psi_1 | \psi_2 \rangle = {0:0.2f}$".format(overlap))
plt.xlabel('Q (fixed rate)')
plt.ylabel('Probability')

plt.tight_layout()
if save_data: plt.savefig('./data/[EX3]overlap={0:0.2f}.png'.format(overlap))
plt.savefig('./data/plot_viewer.png')
# plt.show()
