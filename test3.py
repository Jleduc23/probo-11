import pickle
import numpy as np
import matplotlib.pyplot as plt

# Charger les résultats
with open("voxel_results.pkl", "rb") as f:
    voxel_results = pickle.load(f)

accessibility = voxel_results["accessibility"]  # % atteignable 0-1
manipulability = voxel_results["manip_avg"]  # moyenne manipulabilité

nx, ny, nz = accessibility.shape
dx = dy = dz = 0.05  # taille voxel

# Coordonnées centrales des voxels
x_coords = np.arange(nx) * dx
y_coords = np.arange(ny) * dy
z_coords = np.arange(nz) * dz
X, Y, Z = np.meshgrid(x_coords, y_coords, z_coords, indexing='ij')

# Aplatir les matrices
X_flat = X.ravel()
Y_flat = Y.ravel()
Z_flat = Z.ravel()
colors = accessibility.ravel()  # couleur = % accessibilité

# Taille = manipulabilité remappée pour accentuer les différences
m_flat = manipulability.ravel()
s_min, s_max = 50, 2000
# Remap manipulabilité pour que min->s_min et max->s_max
if m_flat.max() - m_flat.min() > 1e-6:
    sizes = s_min + (m_flat - m_flat.min()) / (m_flat.max() - m_flat.min()) * (s_max - s_min)
else:
    sizes = np.full_like(m_flat, s_min)

# Plot 3D
fig = plt.figure(figsize=(12,10))
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter(X_flat, Y_flat, Z_flat, c=colors, s=sizes, cmap='jet', alpha=0.8)

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_title("Accessibilité et manipulabilité des voxels")
plt.colorbar(sc, label="% Accessibilité")
plt.show()
