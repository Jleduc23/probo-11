import numpy as np
from scipy.optimize import minimize

# --- Fonction MDH modifiée (Craig) ---
def mdh(a, alpha, d, theta):
    ca = np.cos(alpha)
    sa = np.sin(alpha)
    ct = np.cos(theta)
    st = np.sin(theta)

    T = np.array([
        [ct, -st, 0, a],
        [st*ca, ct*ca, -sa, -sa*d],
        [st*sa, ct*sa, ca, ca*d],
        [0,0,0,1]
    ])
    return T

# --- Paramètres DH modifiés du Franka Panda ---
a =     [0, 0, 0, 0.0825, -0.0825, 0, 0.088]
alpha = [0, -np.pi/2, np.pi/2, np.pi/2, -np.pi/2, np.pi/2, np.pi/2]
d =     [0.333, 0, 0.316, 0, 0.384, 0, 0]

# --- Fonction pour calculer le MGD jusqu'à l'outil ---
def T0_EE(q, ramp_y=0.0):
    """
    q : liste de 7 angles articulaires [rad]
    ramp_x : translation de la base sur X (m)
    """
    # Translation de la rampe sur X
    T_ramp = np.eye(4)
    T_ramp[1,3] = ramp_y

    # Cinématique du bras
    T = np.eye(4)
    for i in range(7):
        T = T @ mdh(a[i], alpha[i], d[i], q[i])

    # Transformation fixe du flange (rotation + translation TCP)
    c = np.cos(np.pi/4)
    s = np.sin(np.pi/4)
    T_EE = np.array([
        [c, -s, 0, 0],
        [s,  c, 0, 0],
        [0,  0, 1, 0.107],
        [0,  0, 0, 1]
    ])

    # MGD final : rampe → bras → flange
    return T_ramp @ T @ T_EE

# --- Fonction coût : position + orientation pondérée ---
def ik_cost(q, target_pos, target_R, ramp_y=0.0, w_pos=1.0, w_rot=0.1, joints_fixed={}):
    q_full = np.array(q, dtype=float)
    # intégrer les joints fixés
    for idx, val in joints_fixed.items():
        q_full[idx] = val

    T = T0_EE(q_full, ramp_y)
    pos = T[:3,3]
    R   = T[:3,:3]

    e_pos = np.linalg.norm(pos - target_pos)
    e_rot = np.linalg.norm(R - target_R, ord='fro')  # norme Frobenius
    return w_pos*e_pos + w_rot*e_rot

# --- Optimisation MGI ---
def inverse_kinematics(target_pos, target_R, ramp_y=0.0, q0=None, w_pos=1.0, w_rot=0.2, joints_fixed={}):
    if q0 is None:
        q0 = np.zeros(7)

    # joints libres
    free_joints = [i for i in range(7) if i not in joints_fixed]
    q0_free = [q0[i] for i in free_joints]

    # fonction coût pour optimiser uniquement les joints libres
    def cost_free(q_free):
        q_full = np.zeros(7)
        for idx, val in joints_fixed.items():
            q_full[idx] = val
        for i, idx in enumerate(free_joints):
            q_full[idx] = q_free[i]
        T = T0_EE(q_full, ramp_y)
        pos = T[:3,3]
        R   = T[:3,:3]
        e_pos = np.linalg.norm(pos - target_pos)
        e_rot = np.linalg.norm(R - target_R, ord='fro')
        return w_pos*e_pos + w_rot*e_rot

    res = minimize(cost_free, q0_free, method='L-BFGS-B', bounds=[(-np.pi, np.pi)]*len(free_joints),
                   options={'ftol':1e-8, 'maxiter':1000})

    # reconstruire q complet
    q_sol = np.zeros(7)
    for idx, val in joints_fixed.items():
        q_sol[idx] = val
    for i, idx in enumerate(free_joints):
        q_sol[idx] = res.x[i]

    return q_sol

# --- Exemple d'utilisation ---
q_zero = [0]*7
T_tcp = T0_EE(q_zero, ramp_y=0.3)
target_pos = np.array([2.0, 0.0, 0.5])  # devant le robot, hauteur moyenne
target_R = np.eye(3)

# Fixons q1 et q3 pour guider le bras
joints_fixed = {}

q_sol = inverse_kinematics(target_pos, target_R, ramp_y=0.3, joints_fixed=joints_fixed)
print("Solution MGI :", q_sol)

# Vérification
T_sol = T0_EE(q_sol, ramp_y=0.3)
print("Position obtenue :", T_sol[:3,3])

target_pos = np.array([2.0, 0.0, 0.5])  # devant le robot, hauteur moyenne
target_R = np.eye(3)                     # orientation identique à la base
