import numpy as np

#################################################################
''' -----------------  Unitary 구현 함수  ------------------- '''
#################################################################
if True:
    def T_mn(m, th, phi):
        n = m + 1
        T = np.identity(d, complex)
        T[m][m] = np.exp(1j * phi) * np.cos(th * thetas_coeffi)
        T[m][n] = np.sin(-th * thetas_coeffi)
        T[n][m] = np.exp(1j * phi) * np.sin(th * thetas_coeffi)
        T[n][n] = np.cos(th * thetas_coeffi)

        return T


    def D_Chis(Chis):
        D = np.identity(d, complex)
        for i, Chi in zip(range(1, d), Chis):
            D[i][i] = np.exp(1j * Chi)
        return D


    D_range = range(d - 1)
    RAW_DATA.D_range = D_range


    def D_Chis_ver4(Chis):
        D = np.identity(d, complex)
        for i, Chi in zip(D_range, Chis):
            D[i][i] = np.exp(1j * Chi)
        return D


    def get_initial_angles_for_U():
        global N_chi, N_theta, N_phi

        Chis = (np.random.random(N_chi)) * Iinitial_CHI_max
        thetas = (np.random.random(N_theta)) * Iinitial_THETA_max
        phis = (np.random.random(N_phi)) * Iinitial_PHI_max

        angles = np.concatenate((Chis, thetas))
        angles = np.concatenate((angles, phis))

        return angles


    def extend_arrays(Xa, Xb, A, B, C):
        '''
        파이썬에서 Xa, Xb, A, B, C의 배열이 있어.

        Xa, Xb에는 각각 실수값들이 담겨있고, A, B엔 Xa, Xb의 각 실수값에 대응되는 어떤 정수값이 담겨있어 (Xa와 A의 길이가 같고, Xb와 B의 길이가 같어. A와 B의 길이는 다를 수 있어.)

        C는 A와 B의 합집합이야.
        C의 길이만큼 Xa, Xb의 배열을 확장하고 싶어.
        확장된 배열을 각각 Ya, Yb라고 하자.

        구체적으로는 만약에 A의 원소가 C에 있으면 Ya에는 기존 Xa값을 그대로 넣고, 아닌 경우는 0의 실수를  대입하게끔
        Yb도 마찬가지로

        Ya,Yb의 배열 내 순서는 C의 순서를 따라야해
        '''
        # Ya, Yb를 C의 길이에 맞게 0으로 초기화
        Ya = np.zeros(len(C))
        Yb = np.zeros(len(C))

        try:
            A = A.tolist()
            B = B.tolist()
        except:
            pass

        for i, c in enumerate(C):
            if c in A:
                Ya[i] = Xa[A.index(c)]
            if c in B:
                Yb[i] = Xb[B.index(c)]

        return Ya, Yb


    if U_mode == 'dec':
        def U_dd_ver4(x):

            global N_theta, N_phi, m_key, s_key, THETAS_key, PHIS_key

            Chis = x[0:N_chi]
            Thetas = x[N_chi:N_chi + N_theta]
            Phis = x[N_chi + N_theta:]

            D_Chis_matrix = D_Chis_ver4(Chis)

            Thetas, Phis = extend_arrays(Thetas, Phis, THETAS_key, PHIS_key, s_key)

            U = np.matrix(D_Chis_matrix)
            for th, phi, s in zip(Thetas, Phis, s_key):
                m = m_key[s]
                T = T_mn(m - 1, th, phi)
                U *= np.matrix(T)

            return U[:, ::-1]
    else:
        def U_dd_ver4(x):

            global N_theta, N_phi, m_key, s_key, THETAS_key, PHIS_key

            Chis = x[0:N_chi]
            Thetas = x[N_chi:N_chi + N_theta]
            Phis = x[N_chi + N_theta:]

            D_Chis_matrix = D_Chis_ver4(Chis)

            Thetas, Phis = extend_arrays(Thetas, Phis, THETAS_key, PHIS_key, s_key)

            U = np.matrix(D_Chis_matrix)
            for th, phi, s in zip(Thetas, Phis, s_key):
                m = m_key[s]
                T = T_mn(m - 1, th, phi)
                U *= np.matrix(T)

            return U


    def get_m_key_arr(d: int):

        # 5 이상 홀수 차원
        if d % 2:
            m_d_m = get_m_key_arr(d - 1)  # 이전 차원의 m_key (recurrunce)

            m_key_T = np.append(m_d_m[0] + 1, range(1, d))  # T의 m 요소들에 전부 1 더하고, 뒤에 1,2,3,...,d-1 추가하기
            m_key_T_inv = m_d_m[1]  # T^-1의 요소들은 그대로

            return np.array([m_key_T, m_key_T_inv], object)

        # 4차원
        elif d == 4:
            return np.array([np.array([2, 3]), np.array([1, 2, 3, 1])], dtype=object)

        # 6이상 짝수 차원
        else:

            m_d_m = get_m_key_arr(d - 1)  # 이전 차원의 m_key (recurrunce)

            m_key_T = m_d_m[0] + 1  # T의 m 요소들은 전부 1 더하기
            m_key_T_inv = np.append(range(1, d), m_d_m[1])  # T^-1의 요소들 앞에 1,2,3,...,d-1 추가하기

            return np.array([m_key_T, m_key_T_inv], object)


    def get_m_key(d: int):
        m_key_2d_arr = get_m_key_arr(d)
        return np.append(m_key_2d_arr[0], m_key_2d_arr[1])


    def T_mn_symbolic(m, idx):
        n = m + 1
        T = sp.eye(d)
        symbol_varphi = sp.symbols(r'\phi_%i' % idx)
        symbol_theta_p = sp.symbols(r'\theta_%i' % idx)
        T[m, m] = sp.exp(sp.I * symbol_varphi) * sp.cos(symbol_theta_p)
        T[m, n] = sp.cos(-symbol_theta_p)
        T[n, m] = sp.exp(sp.I * symbol_varphi) * sp.sin(symbol_theta_p)
        T[n, n] = sp.cos(symbol_theta_p)

        return T


    def D_Chis_symbolic(d):
        D = sp.eye(d)
        for i in range(1, d):
            symbol_chis = sp.symbols(r'\chi_%i' % i)
            D[i, i] = sp.exp(symbol_chis)
        return D


    def U_dd_symbolic():
        global d, m_key

        U = D_Chis_symbolic(d)
        for m, i in zip(m_key, range(len(m_key))):
            T = T_mn_symbolic(m - 1, i)
            U *= T

        return U


    m_key = get_m_key(d)

    U_symb = U_dd_symbolic()
    variables_in_columns = set()

    N_x_i = np.zeros((N_E_eff), int)
    PHIS_i = np.zeros((N_E_eff), object)
    THETAS_i = np.zeros((N_E_eff), object)
    T_indices_i = np.zeros((N_E_eff), object)

    for i in range(N_E_eff):
        if U_mode == 'inc':
            key = i
        else:
            key = d - 1 - i

        for el in U_symb[:, key]:
            variables_in_columns.update(el.free_symbols)
        N_x = len(variables_in_columns)
        N_x_i[i] = N_x

        # phi와 theta를 분리하고 정렬
        phi_values = sorted(
            [int(symbol.split('_')[1]) for symbol in np.array(list(variables_in_columns), str) if 'phi' in str(symbol)])
        theta_values = sorted([int(symbol.split('_')[1]) for symbol in np.array(list(variables_in_columns), str) if
                               'theta' in str(symbol)])

        # numpy 배열로 변환
        PHIS_idx = np.array(phi_values)
        THETAS_idx = np.array(theta_values)

        PHIS_idx = np.unique(PHIS_idx)
        THETAS_idx = np.unique(THETAS_idx)

        T_indices = np.hstack((PHIS_idx, THETAS_idx))
        T_indices = np.unique(T_indices)

        PHIS_i[i] = PHIS_idx
        THETAS_i[i] = THETAS_idx
        T_indices_i[i] = T_indices

    U_symb = None
    variables_in_columns = None

    s_key = T_indices_i[-1]
    N_chi = d - 1
    N_theta = len(THETAS_i[-1])
    N_phi = len(PHIS_i[-1])
    N_angle = N_chi + N_theta + N_phi
    RAW_DATA.N_chi = N_chi
    RAW_DATA.N_phi = N_phi
    RAW_DATA.N_theta = N_theta
    RAW_DATA.N_angle = N_angle

    RAW_DATA.thetas_coeffi = thetas_coeffi
    THETAS_key = THETAS_i[-1]
    PHIS_key = PHIS_i[-1]

