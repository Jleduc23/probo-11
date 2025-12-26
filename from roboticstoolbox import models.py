import numpy as np
from roboticstoolbox import models
from spatialmath import SE3
from spatialmath.base import rpy2r
from spatialmath.base import tr2rpy
from spatialmath.base import rotz, roty, rotx
from spatialmath.base import transl
from spatialmath.base import angvec2r
from roboticstoolbox import Robot
from spatialmath.base import tr2jac
import pickle
from tqdm import tqdm

# --- Initialisation robot Panda ---
robot: Robot = models.Panda()

# --- Discrétisation du volume ---
dx = dy = dz = 0.05  # 5 cm
x_vals = np.arange(0, 0.5 + dx, dx)  # X : 0 à 0.5 m
y_vals = np.arange(-robot.reach, robot.reach + dy, dy)  # Y : -reach à reach
z_vals = np.arange(0, 0.5 + dz, dz)  # Z : 0 à 0.5 m

# --- Discrétisation des rotations ---
phi_vals   = np.deg2rad(np.arange(0, 360, 30))   # rotation autour X
theta_vals = np.deg2rad(np.arange(0, 360, 30))   # rotation autour Y
psi_vals   = np.deg2rad(np.arange(0, 360, 30))   # rotation autour Z
# rotation propre de l'objet
obj_rot_vals = np.deg2rad(np.arange(0, 360, 90))

# Fonction pour générer toutes les orientations discrétisées
def generate_orientations():
    orientations = []
    for phi in phi_vals:
        for theta in theta_vals:
            for psi in psi_vals:
                R_base = rpy2r([phi, theta, psi])
                for obj_rot in obj_rot_vals:
                    R = R_base @ rotz(obj_rot)
                    orientations.append(R)
    return orientations

orientations = generate_orientations()

# --- Résultats ---
results = np.zeros((len(x_vals), len(y_vals), len(z_vals), 2))  # [%, manipulabilité]

# --- Boucle principale ---
for ix, x in enumerate(tqdm(x_vals, desc="X-axis")):
    for iy, y in enumerate(y_vals):
        for iz, z in enumerate(z_vals):
            accessible_count = 0
            manipulabilities = []

            for R in orientations:
                target_SE3 = SE3(x, y, z) * SE3.Rt(R)
                sol = robot.ikine_LM(target_SE3, q0=np.zeros(robot.n), mask=[1,1,1,1,1,1])
                if sol.success:
                    accessible_count += 1
                    J = robot.jacobe(sol.q)
                    m = np.sqrt(np.linalg.det(J @ J.T))
                    manipulabilities.append(m)

            total_orientations = len(orientations)
            if accessible_count > 0:
                results[ix, iy, iz, 0] = accessible_count / total_orientations
                results[ix, iy, iz, 1] = np.mean(manipulabilities)
            else:
                results[ix, iy, iz, 0] = 0
                results[ix, iy, iz, 1] = 0

# --- Enregistrement ---
with open("voxel_results.pkl", "wb") as f:
    pickle.dump({
        "x_vals": x_vals,
        "y_vals": y_vals,
        "z_vals": z_vals,
        "results": results
    }, f)

print("Calcul terminé et résultats enregistrés dans voxel_results.pkl")

