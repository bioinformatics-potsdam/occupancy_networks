import os
import numpy as np
from binvox_rw import read_as_3d_array
from skimage import measure
import trimesh

def binvox_to_off(binvox_path, off_path):
    with open(binvox_path, 'rb') as f:
        voxel_model = read_as_3d_array(f)
    
    voxels = voxel_model.data.astype(np.uint8)
    
    # Use marching cubes to convert voxels to mesh
    verts, faces, _, _ = measure.marching_cubes_lewiner(voxels, level=0.5)

    # Normalize vertices to [0, 1]
    verts = verts / np.array(voxels.shape)

    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    mesh.export(off_path)
    print(f"Saved mesh to {off_path}")


#######################################################################

path = '/home/hosein/Apps/ONet/data/DIRECTION/air/'

samples = [f for f in os.listdir(path) if os.path.isdir(os.path.join(path, f))]

for sample in samples:
    binvox_path = path+sample+'/'+'model.binvox'
    off_path = path+sample+'/'+'model.off'
    binvox_to_off(binvox_path, off_path)

    print(sample)
