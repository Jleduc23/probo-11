import numpy as np
from roboticstoolbox import Panda
from spatialmath import SE3
import pickle
from tqdm import tqdm

# --- Paramètres du robot ---
robot = Panda()  # Robot Franka Emika

# --------------------------
# Volume à analyser
# Dimensions : X = 0 à 0.5 m, Y = 0 à 0.5 m, Z = 0 à 0.5 m
dx = dy = dz = 0.05  # voxel de 5 cm
x_vals = np.arange(0, 0.5+dx, dx)
y_vals = np.arange(0, 0.5+dy, dy)
z_vals = np.arange(0, 0.5+dz, dz)

# Génération des voxels
voxels = np.array([[x,y,z] for x in x_vals for y in y_vals for z in z_vals])

# --------------------------
# Fonction pour générer toutes les orientations
def generate_orientations():
    orientations = []
    angles_global = np.deg2rad(np.arange(0, 360, 30))  # rotation globale X,Y,Z
    angles_local  = np.deg2rad([0, 90, 180, 270])      # rotation propre objet
    for alpha in angles_global:
        for beta in angles_global:
            for gamma in angles_global:
                Rx = np.array([[1,0,0],[0,np.cos(alpha),-np.sin(alpha)],[0,np.sin(alpha),np.cos(alpha)]])
                Ry = np.array([[np.cos(beta),0,np.sin(beta)],[0,1,0],[-np.sin(beta),0,np.cos(beta)]])
                Rz = np.array([[np.cos(gamma),-np.sin(gamma),0],[np.sin(gamma),np.cos(gamma),0],[0,0,1]])
                R_global = Rz @ Ry @ Rx
                for theta in angles_local:
                    R_local = np.array([[1,0,0],[0,np.cos(theta),-np.sin(theta)],[0,np.sin(theta),np.cos(theta)]])
                    R_final = R_global @ R_local
                    orientations.append(SE3(R=R_final))
    return orientations

orientations = generate_orientations()

# --------------------------
# Fonction pour calculer la manipulabilité
def manipulability(J):
    JJt = J @ J.T
    det_val = np.linalg.det(JJt)
    if det_val <= 0 or not np.isfinite(det_val):
        return 0.0
    return float(np.sqrt(det_val))

# --------------------------
# Résultats
results = []

for voxel in tqdm(voxels, desc="Calcul des voxels"):
    reachable_count = 0
    manipulabilities = []
    for R in orientations:
        try:
            sol = robot.ikine_LM(T=SE3(voxel) * R, q0=np.zeros(7), mask=[1,1,1,0,0,0])
            if sol.success:
                reachable_count += 1
                J = robot.jacob0(sol.q)
                m = manipulability(J)
                manipulabilities.append(m)
        except:
            continue
    total_orientations = len(orientations)
    if total_orientations > 0:
        percent_reachable = reachable_count / total_orientations
        avg_manipulability = np.mean(manipulabilities) if manipulabilities else 0.0
    else:
        percent_reachable = 0.0
        avg_manipulability = 0.0
    results.append({
        'voxel': voxel,
        'percent_reachable': percent_reachable,
        'avg_manipulability': avg_manipulability
    })

# --------------------------
# Sauvegarde des résultats
with open("voxel_results.pkl", "wb") as f:
    pickle.dump(results, f)

print("Calcul terminé et résultats sauvegardés dans voxel_results.pkl")


