import numpy as np
from scipy.optimize import minimize
from tqdm import tqdm
import pickle
import time


a     = [0, 0, 0, 0, 0.0825, -0.0825, 0, 0.088]
alpha = [0, 0, -np.pi/2, np.pi/2, np.pi/2, -np.pi/2, np.pi/2, np.pi/2]
d     = [0, 0.333, 0, 0.316, 0, 0.384, 0, 0]

def mdh(a_val, alpha_val, d_val, theta):
    ca, sa = np.cos(alpha_val), np.sin(alpha_val)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st, 0, a_val],
        [st*ca, ct*ca, -sa, -sa*d_val],
        [st*sa, ct*sa, ca, ca*d_val],
        [0,0,0,1]
    ])



T_tool = np.array([
    [np.cos(np.pi/4), -np.sin(np.pi/4), 0, 0],
    [np.sin(np.pi/4),  np.cos(np.pi/4), 0, 0],
    [0,0,1,0.107],
    [0,0,0,1]
])

def T0_and_intermediates(q, ramp_y=0.0):
    T_ramp = np.eye(4)
    T_ramp[1,3] = ramp_y  
    Ts = [np.eye(4)]
    T = np.eye(4)
    for i in range(7):
        T = T @ mdh(a[i], alpha[i], d[i], q[i])
        Ts.append(T.copy())
    return T_ramp, Ts

def T0_EE(q, ramp_y=0.0):
    T_ramp, Ts = T0_and_intermediates(q, ramp_y)
    T7 = Ts[-1]
    return T_ramp @ T7 @ T_tool

def jacobian(q, ramp_y=0.0):
    T_ramp, Ts = T0_and_intermediates(q, ramp_y)
    T7 = Ts[-1]
    T_EE = T_ramp @ T7 @ T_tool
    p_EE = T_EE[:3,3]

    J = np.zeros((6,8))  
    for i in range(7):
        T_i = T_ramp @ Ts[i]
        z_i = T_i[:3,2]
        p_i = T_i[:3,3]
        J[:3,i] = np.cross(z_i, p_EE - p_i)
        J[3:,i] = z_i
   
    J[:3,7] = np.array([0,1,0])  
    J[3:,7] = np.array([0,0,0])
    return J

def manipulability(J):
    JJt = J @ J.T
    det_val = np.linalg.det(JJt)
    if det_val <= 0 or not np.isfinite(det_val):
        return 0.0
    return float(np.sqrt(det_val))


def inverse_kinematics(target_pos, target_R, q0=None, joints_fixed={}):
    if q0 is None:
        q0 = np.zeros(7)
    free_joints = [i for i in range(7) if i not in joints_fixed]
    q0_free = [q0[i] for i in free_joints]
    ramp0 = 0.5  # initial guess

    def cost_all(x):
        q_free = x[:-1]
        ramp_y = x[-1]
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
        return e_pos + 0.1*e_rot

    x0 = np.hstack([q0_free, ramp0])
    bounds = [(-np.pi,np.pi)]*len(q0_free) + [(0.0,1.0)]
    res = minimize(cost_all, x0, method='L-BFGS-B', bounds=bounds,
                   options={'ftol':1e-8, 'maxiter':500})
    q_sol = np.zeros(7)
    for idx, val in joints_fixed.items():
        q_sol[idx] = val
    for i, idx in enumerate(free_joints):
        q_sol[idx] = res.x[i]
    ramp_sol = res.x[-1]
    return q_sol, ramp_sol


length = 0.4
width = 0.6
height = 0.5  
dx = dy = dz = 0.05           
x_vals = np.arange(0+dx/2, length, dx)
y_vals = np.arange(0+dy/2, width, dy)
z_vals = np.arange(0+dz/2, height, dz)

# Orientations discrétisées
phi_vals = np.deg2rad([0,90,180,270])
theta_vals = np.deg2rad([0,90,180,270])
psi_vals = np.deg2rad([0,90,180,270])
position_threshold = 0.02

# Tableau résultat
num_x, num_y, num_z = len(x_vals), len(y_vals), len(z_vals)
accessibility = np.zeros((num_x,num_y,num_z))
manip_avg = np.zeros((num_x,num_y,num_z))

start_time = time.time()

# Boucle principale avec barre de progression
for ix, x in enumerate(tqdm(x_vals, desc="X voxels")):
    for iy, y in enumerate(y_vals):
        for iz, z in enumerate(z_vals):
            voxel = np.array([x,y,z])
            reachable_count = 0
            manipulabilities = []
            for phi in phi_vals:
                for theta in theta_vals:
                    for psi in psi_vals:
                        Rx = np.array([[1,0,0],[0,np.cos(phi),-np.sin(phi)],[0,np.sin(phi),np.cos(phi)]])
                        Ry = np.array([[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]])
                        Rz = np.array([[np.cos(psi),-np.sin(psi),0],[np.sin(psi),np.cos(psi),0],[0,0,1]])
                        R_target = Rz @ Ry @ Rx
                        q_sol, ramp_sol = inverse_kinematics(voxel, R_target, joints_fixed={0:0})
                        pos_obt = T0_EE(q_sol, ramp_sol)[:3,3]
                        reachable = np.linalg.norm(pos_obt-voxel)<position_threshold
                        if reachable:
                            reachable_count += 1
                            J = jacobian(q_sol,ramp_sol)
                            manipulabilities.append(manipulability(J))
            total_orient = len(phi_vals)*len(theta_vals)*len(psi_vals)
            accessibility[ix,iy,iz] = 100*reachable_count/total_orient
            manip_avg[ix,iy,iz] = np.mean(manipulabilities) if manipulabilities else 0.0

end_time = time.time()
print(f"\nTemps total de calcul : {end_time - start_time:.2f} secondes")


with open("voxel_results.pkl","wb") as f:
    pickle.dump({"accessibility":accessibility, "manip_avg":manip_avg,
                 "x_vals":x_vals, "y_vals":y_vals, "z_vals":z_vals}, f)

print("Résultats enregistrés dans voxel_results.pkl")
