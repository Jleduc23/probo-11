import numpy as np
import time
from roboticstoolbox import models
from spatialmath import SE3

# --- Robot Franka Emika Panda ---
robot = models.DH.Panda()  # modèle DH
robot.qr  # configuration de repos

# --- Voxel unique ---
voxel = np.array([0.3, 0.2, 0.45])

# --- Orientations discrétisées ---
# Rotation propre de l'objet : de 0 à 360 par pas de 90°
# Rotation globale : de 0 à 360 par pas de 30°
phi_vals   = np.deg2rad([0, 90, 180, 270])
theta_vals = np.deg2rad([0, 90, 180, 270])
psi_vals   = np.deg2rad([0, 90, 180, 270])
rotation_obj_vals = np.deg2rad([0, 90, 180, 270])

results = []

start_time = time.time()

for phi in phi_vals:
    for theta in theta_vals:
        for psi in psi_vals:
            for rot_obj in rotation_obj_vals:
                # Matrice rotation cible
                Rx = SE3.Rx(phi)
                Ry = SE3.Ry(theta)
                Rz = SE3.Rz(psi)
                R_obj = SE3.Rz(rot_obj)  # rotation propre de l'objet
                target_SE3 = SE3(voxel[0], voxel[1], voxel[2]) * Rz * Ry * Rx * R_obj

                # --- Inverse Kinematics ---
                sol = robot.ikine_LM(
    target_SE3,
    q0=robot.qr,
    tol=1e-3,   # tolérance sur la position (m),  # tolérance sur l'orientation (rad)
    ilimit=100  # nombre max d'itérations
)

                if sol.success:
                    q_sol = sol.q
                    # --- Jacobienne et manipulabilité ---
                    J = robot.jacobe(q_sol)
                    manipulability = np.sqrt(np.linalg.det(J[:3,:] @ J[:3,:].T))
                    # Dextérité normalisée (max manipulabilité théorique estimée)
                    manipulability_max = 0.2  # à ajuster selon le robot
                    dexterity = manipulability / manipulability_max
                    reachable = True
                else:
                    q_sol = None
                    manipulability = 0.0
                    dexterity = 0.0
                    reachable = False

                results.append({
                    "angles": (np.rad2deg([phi,theta,psi]), np.rad2deg(rot_obj)),
                    "reachable": reachable,
                    "manipulability": manipulability,
                    "dexterity": dexterity,
                    "q_sol": q_sol
                })

end_time = time.time()
print(f"Temps total de calcul pour un voxel : {end_time - start_time:.2f} secondes\n")


