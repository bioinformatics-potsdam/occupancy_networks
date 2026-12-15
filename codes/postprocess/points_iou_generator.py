import trimesh
import numpy as np

mesh = trimesh.load("model.obj")

# Sample random points in bounding box
num_points = 100000
points = np.random.uniform(low=-0.5, high=0.5, size=(num_points, 3))

# Check occupancy: 1 if inside, 0 if outside
occupancies = mesh.contains(points).astype(np.float32)

# Save
np.savez("points_iou.npz", points=points, occupancies=occupancies)
