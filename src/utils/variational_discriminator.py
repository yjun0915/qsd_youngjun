import cvxpy as cp
import numpy as np

from .quantum_states import get_rho_list


def povm(fixed_rate, states):
    rho_list = get_rho_list(states)
    return 0


def lagrangian():
    return 0


def construct_projector():
    projector = np.zeros(10)
    return 0