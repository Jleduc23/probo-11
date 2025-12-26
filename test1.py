import numpy as np
from scipy.optimize import minimize
import time


# --- Paramètres Franka Panda ---
a     = [0, 0, 0, 0, 0.0825, -0.0825, 0, 0.088]
alpha = [0, 0, -np.pi/2, np.pi/2, np.pi/2, -np.pi/2, np.pi/2, np.pi/2]
d     = [0, 0.333, 0, 0.316, 0, 0.384, 0, 0]

def mdh(a, alpha, d, theta):
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st, 0, a],
        [st*ca, ct*ca, -sa, -sa*d],
        [st*sa, ct*sa, ca, ca*d],
        [0,0,0,1]
    ])

def T0_EE(q, ramp_y=0.0):
    T_ramp = np.eye(4)
    T_ramp[1,3] = ramp_y
    T = np.eye(4)
    for i in range(7):
        T = T @ mdh(a[i], alpha[i], d[i], q[i])
    c, s = np.cos(np.pi/4), np.sin(np.pi/4)
    T_EE = np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0.107],[0,0,0,1]])
    return T_ramp @ T @ T_EE

def inverse_kinematics(target_pos, target_R, ramp_y=0.0, q0=None, joints_fixed={0:0}):
    if q0 is None:
        q0 = np.zeros(7)
    free_joints = [i for i in range(7) if i not in joints_fixed]
    q0_free = [q0[i] for i in free_joints]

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
        return e_pos + 0.1*e_rot  # poids rotation plus petit

    res = minimize(cost_free, q0_free, method='L-BFGS-B', bounds=[(-np.pi,np.pi)]*len(free_joints))
    q_sol = np.zeros(7)
    for idx, val in joints_fixed.items():
        q_sol[idx] = val
    for i, idx in enumerate(free_joints):
        q_sol[idx] = res.x[i]
    return q_sol

# --------------------------
# Voxel unique
voxel = np.array([0.3, 0.2, 0.45])
# Orientations discrétisées
phi_vals   = np.deg2rad([0, 90, 180, 270])
theta_vals = np.deg2rad([0, 90, 180, 270])
psi_vals   = np.deg2rad([0, 90, 180, 270])

position_threshold = 0.02
results = []

start_time = time.time()

for phi in phi_vals:
    for theta in theta_vals:
        for psi in psi_vals:
            # Matrice rotation cible
            Rx = np.array([[1,0,0],[0,np.cos(phi),-np.sin(phi)],[0,np.sin(phi),np.cos(phi)]])
            Ry = np.array([[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]])
            Rz = np.array([[np.cos(psi),-np.sin(psi),0],[np.sin(psi),np.cos(psi),0],[0,0,1]])
            R_target = Rz @ Ry @ Rx

            q_sol = inverse_kinematics(voxel, R_target, ramp_y=0.0, joints_fixed={})
            pos_obt = T0_EE(q_sol)[:3,3]
            reachable = np.linalg.norm(pos_obt - voxel) < position_threshold
            results.append((np.rad2deg([phi,theta,psi]), reachable))

# Affichage
end_time = time.time()
print(f"Temps total de calcul pour un voxel : {end_time - start_time:.2f} secondes\n")

#for angles, reachable in results:
 #   print(f"Angles Euler (deg) : {angles}, Atteignable ? {reachable}")
