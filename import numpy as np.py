import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# --------------------------
# Paramètres du robot Franka Panda
# --------------------------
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

def inverse_kinematics(target_pos, target_R, ramp_y=0.0, q0=None, w_pos=1.0, w_rot=0.1, joints_fixed={0:0}):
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
        return w_pos*e_pos + w_rot*e_rot

    res = minimize(cost_free, q0_free, method='L-BFGS-B', bounds=[(-np.pi, np.pi)]*len(free_joints),
                   options={'ftol':1e-8, 'maxiter':500})
    q_sol = np.zeros(7)
    for idx, val in joints_fixed.items():
        q_sol[idx] = val
    for i, idx in enumerate(free_joints):
        q_sol[idx] = res.x[i]
    return q_sol

# --------------------------
# Définition du volume (voxels)
# --------------------------
length = 1.0; width = 0.5; height = 0.855
dx = dy = dz = 0.05
x_start = -length/2; y_start=0; z_start=0
x_vals = np.arange(x_start + dx/2, x_start + length, dx)
y_vals = np.arange(y_start + dy/2, y_start + width, dy)
z_vals = np.arange(z_start + dz/2, z_start + height, dz)
X,Y,Z = np.meshgrid(x_vals, y_vals, z_vals, indexing='ij')
voxels = np.vstack([X.ravel(), Y.ravel(), Z.ravel()]).T
n_voxels = voxels.shape[0]

# --------------------------
# Orientation discrétisée
# --------------------------
phi_vals   = np.deg2rad([0, 90, 180, 270])
theta_vals = np.deg2rad([0, 90, 180, 270])
psi_vals   = np.deg2rad([0, 90, 180, 270])

# Seuil pour considérer la position atteignable
position_threshold = 0.02  # 2 cm

# Stockage du pourcentage atteignable
reachability = np.zeros(n_voxels)

# --------------------------
# Boucle sur tous les voxels
# --------------------------
for i, voxel in enumerate(voxels):
    x, y, z = voxel
    count_reachable = 0
    total_orientations = len(phi_vals)*len(theta_vals)*len(psi_vals)
    for phi in phi_vals:
        for theta in theta_vals:
            for psi in psi_vals:
                # Matrice de rotation ZYX
                Rz = np.array([[np.cos(psi), -np.sin(psi),0],
                               [np.sin(psi), np.cos(psi),0],
                               [0,0,1]])
                Ry = np.array([[np.cos(theta),0,np.sin(theta)],
                               [0,1,0],
                               [-np.sin(theta),0,np.cos(theta)]])
                Rx = np.array([[1,0,0],
                               [0,np.cos(phi),-np.sin(phi)],
                               [0,np.sin(phi), np.cos(phi)]])
                R_target = Rz @ Ry @ Rx

                q_sol = inverse_kinematics(np.array([x,y,z]), R_target, ramp_y=0.0, joints_fixed={0:0})
                pos_obt = T0_EE(q_sol)[:3,3]
                if np.linalg.norm(pos_obt - np.array([x,y,z])) < position_threshold:
                    count_reachable += 1
    reachability[i] = count_reachable / total_orientations  # pourcentage atteignable

# --------------------------

# Visualisation 3D avec matplotlib
# --------------------------
fig = plt.figure(figsize=(10,6))
ax = fig.add_subplot(111, projection='3d')
colors = plt.cm.jet(reachability)  # dégradé bleu->rouge

ax.scatter(voxels[:,0], voxels[:,1], voxels[:,2], c=colors, marker='s', s=50)
ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
plt.title('Pourcentage atteignable par voxel')
plt.show()



