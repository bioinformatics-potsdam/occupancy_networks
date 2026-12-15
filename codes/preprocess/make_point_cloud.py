import os
import sys
from tqdm import tqdm
import numpy as np
from scipy import ndimage
import binvox_rw


def sort_key(s):
    parts = list(map(int, re.findall(r'\d+', s)))
    g = parts[0]
    r = parts[1]
    i = parts[-2]
    j = parts[-1]
    return (g, r, i, j)

##########################################################################


def uniform_point_sampling(voxels, num_points=100000):
    """
    Sample points from a binary 3D voxel grid uniformly.

    Args:
        voxels (np.ndarray): binary 3D array (1=inside, 0=outside)
        num_points (int): total number of points to sample

    Returns:
        points (np.ndarray): sampled points coordinates, shape (num_points, 3)
        occupancies (np.ndarray): occupancy labels for each point (0 or 1)
    """

    dims = voxels.shape

    # Normalize coordinates to [-0.5, 0.5]
    points = np.random.rand(num_points, 3)
    points = points * (np.array(dims) / np.max(dims)) - 0.5

    # Convert world coords to voxel indices
    voxel_indices = ((points + 0.5) * dims).astype(np.int32)
    voxel_indices = np.clip(voxel_indices, 0, np.array(dims) - 1)

    occupancies = voxels[
        voxel_indices[:, 0],
        voxel_indices[:, 1],
        voxel_indices[:, 2]
    ]

    # Compress occupancies to uint8 (bit packing)
    occupancies = np.packbits(occupancies.astype(np.uint8))

    return points.astype(np.float32), occupancies


##########################################################################


def surface_point_sampling(voxels, num_points=100000):
    """
    Sample points from a binary 3D voxel grid with ratio:
    50% surface (occ=1), 25% inside (occ=1), 25% outside (occ=0).

    Args:
        voxels (np.ndarray): binary 3D array (1=inside, 0=outside)
        num_points (int): total number of points to sample

    Returns:
        points (np.ndarray): sampled points coordinates, shape (num_points, 3)
        occupancies (np.ndarray): occupancy labels for each point (0 or 1)
    """

    # Voxel grid shape
    dims = voxels.shape
    
    # Compute surface voxels by finding boundary voxels (occupied voxels adjacent to empty)
    structure = np.ones((3,3,3), dtype=bool)
    dilated = ndimage.binary_dilation(voxels, structure=structure)
    surface_mask = dilated & (~voxels)  # voxels adjacent to empty space

    # Surface voxels: occupied voxels with empty neighbor(s)
    surface_voxels = np.logical_and(voxels, ndimage.binary_erosion(voxels, structure=structure) == False)
    
    # Inside voxels: occupied voxels excluding surface
    inside_voxels = voxels & (~surface_voxels)
    
    # Outside voxels: empty voxels excluding surface boundary voxels
    outside_voxels = (~voxels) & (~surface_mask)
    
    # Get voxel coordinates of each category
    surface_coords = np.argwhere(surface_voxels)
    inside_coords = np.argwhere(inside_voxels)
    outside_coords = np.argwhere(outside_voxels)
    
    # Number of points per category
    n_surface = num_points // 2
    n_inside = num_points // 4
    n_outside = num_points - n_surface - n_inside  # in case num_points not divisible
    
    # Sample indices with replacement if not enough voxels in category
    def sample_indices(coords, n):
        if len(coords) == 0:
            return np.empty((0,3), dtype=int)
        replace = len(coords) < n
        idx = np.random.choice(len(coords), n, replace=replace)
        return coords[idx]
    
    surface_samples = sample_indices(surface_coords, n_surface)
    inside_samples = sample_indices(inside_coords, n_inside)
    outside_samples = sample_indices(outside_coords, n_outside)
    
    # Combine all samples
    all_samples = np.vstack([surface_samples, inside_samples, outside_samples])
    
    # Normalize to [-0.5, 0.5]^3 cube (voxel centers)
    points = (all_samples + 0.5) / np.array(dims)  # from voxel indices to [0,1]
    points = points - 0.5  # shift to [-0.5, 0.5]
    
    # Occupancies (1 for inside and surface, 0 for outside)
    occupancies = np.hstack([
        np.ones(len(surface_samples) + len(inside_samples), dtype=np.uint8),
        np.zeros(len(outside_samples), dtype=np.uint8)
    ])

    # Compress occupancies to uint8 (bit packing)
    occupancies = np.packbits(occupancies.astype(np.uint8))
    
    return points, occupancies


##########################################################################


def sample_near_surface(voxels, n_points, surface_width=1):
    """
    Sample points near surface: 50% inside (occ=1), 50% outside (occ=0).
    
    voxels: a binary 3D numpy array
    n_points: total points to sample (half inside, half outside)
    surface_width: max distance from surface (in voxel units)
    """

    assert voxels.ndim == 3

    # Compute distance fields
    dist_inside = ndimage.distance_transform_edt(voxels)
    dist_outside = ndimage.distance_transform_edt(1 - voxels)

    # Surface is where inside and outside are both close to zero
    surface_mask = (dist_inside <= surface_width) & (dist_outside <= surface_width)

    # Points near surface but inside
    inside_mask = (voxels == 1) & surface_mask
    inside_indices = np.array(np.where(inside_mask)).T
    n_inside = n_points // 2
    idx_inside = inside_indices[np.random.choice(len(inside_indices), n_inside, replace=True)]

    # Points near surface but outside
    outside_mask = (voxels == 0) & surface_mask
    outside_indices = np.array(np.where(outside_mask)).T
    n_outside = n_points - n_inside
    idx_outside = outside_indices[np.random.choice(len(outside_indices), n_outside, replace=True)]

    # Add jitter inside each voxel
    jitter = np.random.uniform(0, 1, size=(n_points, 3))
    all_indices = np.vstack([idx_inside, idx_outside])
    points = (all_indices + jitter) / np.array(voxels.shape) - 0.5  # scale to [-0.5, 0.5]^3

    occupancies = np.concatenate([
        np.ones(n_inside, dtype=np.uint8),
        np.zeros(n_outside, dtype=np.uint8)
    ])

    return points, occupancies


def equal_near_surface_point_sampling(voxels, num_points=100000, surface_width=1):
    """
    Sample points from a binary 3D voxel grid with ratio:
    25% near-surface inside (occ=1), 25% near-surface outside (occ=0) using funtion sample_near_surface(), 25% inside (occ=1), 25% outside (occ=0).
    
    Args:
        voxels (np.ndarray): binary 3D array (1=inside, 0=outside)
        num_points (int): total number of points to sample

    Returns:
        points (np.ndarray): sampled points coordinates, shape (num_points, 3)
        occupancies (np.ndarray): occupancy labels for each point (0 or 1)
    """

    n_surface = num_points // 2
    n_inside = num_points // 4
    n_outside = num_points - n_surface - n_inside  # handle rounding

    # --- Near-surface sampling ---
    surface_points, surface_occs = sample_near_surface(
        voxels, n_points=n_surface, surface_width=surface_width
    )

    # --- Random inside points ---
    inside_indices = np.array(np.where(voxels == 1)).T
    idx_inside = inside_indices[np.random.choice(len(inside_indices), n_inside)]
    jitter = np.random.uniform(0, 1, size=(n_inside, 3))
    inside_points = (idx_inside + jitter) / np.array(voxels.shape) - 0.5
    inside_occs = np.ones(n_inside, dtype=np.uint8)

    # --- Random outside points ---
    outside_indices = np.array(np.where(voxels == 0)).T
    idx_outside = outside_indices[np.random.choice(len(outside_indices), n_outside)]
    jitter = np.random.uniform(0, 1, size=(n_outside, 3))
    outside_points = (idx_outside + jitter) / np.array(voxels.shape) - 0.5
    outside_occs = np.zeros(n_outside, dtype=np.uint8)

    # --- Combine ---
    points = np.vstack([surface_points, inside_points, outside_points])
    occupancies = np.concatenate([surface_occs, inside_occs, outside_occs])

    # Compress occupancies to uint8 (bit packing)
    occupancies = np.packbits(occupancies.astype(np.uint8))

    return points, occupancies


##########################################################################


def uniform_near_surface_point_sampling(voxels, num_points=100000, surface_width=1):
    """
    Sample points from a binary 3D voxel grid with ratio:
    25% near-surface inside (occ=1), 25% near-surface outside (occ=0), 50% unfiform from bounding box (occ=0/1).

    Args:
        voxels (np.ndarray): binary 3D array (1=inside, 0=outside)
        num_points (int): total number of points to sample

    Returns:
        points (np.ndarray): sampled points coordinates, shape (num_points, 3)
        occupancies (np.ndarray): occupancy labels for each point (0 or 1)
    """

    shape = np.array(voxels.shape)
    
    n_surface_inside = num_points // 4
    n_surface_outside = num_points // 4
    n_uniform = num_points - n_surface_inside - n_surface_outside

    # --- Compute distance fields ---
    dist_inside = ndimage.distance_transform_edt(voxels)       # solid to surface
    dist_outside = ndimage.distance_transform_edt(1 - voxels)  # air to surface

    # Get near-surface voxels
    surface_inside_mask = (voxels == 1) & (dist_inside <= surface_width)
    surface_outside_mask = (voxels == 0) & (dist_outside <= surface_width)

    # Sample near-surface inside
    inside_idx = np.argwhere(surface_inside_mask)
    idx_in = inside_idx[np.random.choice(len(inside_idx), n_surface_inside)]
    jitter_in = np.random.uniform(0, 1, size=(n_surface_inside, 3))
    points_in = (idx_in + jitter_in) / shape - 0.5
    occs_in = np.ones(n_surface_inside, dtype=np.uint8)

    # Sample near-surface outside
    outside_idx = np.argwhere(surface_outside_mask)
    idx_out = outside_idx[np.random.choice(len(outside_idx), n_surface_outside)]
    jitter_out = np.random.uniform(0, 1, size=(n_surface_outside, 3))
    points_out = (idx_out + jitter_out) / shape - 0.5
    occs_out = np.zeros(n_surface_outside, dtype=np.uint8)

    # Sample uniformly from bounding box
    points_uniform = np.random.uniform(0, 1, size=(n_uniform, 3)) - 0.5
    idx_uniform = np.clip(((points_uniform + 0.5) * shape).astype(int), 0, shape - 1)
    occs_uniform = voxels[idx_uniform[:, 0], idx_uniform[:, 1], idx_uniform[:, 2]].astype(np.uint8)

    # --- Combine all ---
    points = np.vstack([points_in, points_out, points_uniform])
    occupancies = np.concatenate([occs_in, occs_out, occs_uniform])

    # Compress occupancies to uint8 (bit packing)
    occupancies = np.packbits(occupancies.astype(np.uint8))

    return points, occupancies



##############################################################################
##############################################################################
##############################################################################


sampling_method = 'uniform' #'uniform', 'surface', 'equal_near_surface', 'uniform_near_surface'

input_path = '/work/masoomy/Apps/occupancy_networks/data/DIRECTION/air'
output_path = '/work/masoomy/Apps/occupancy_networks/data/DIRECTION/air'

file_names = [f for f in os.listdir(input_path) if os.path.isdir(os.path.join(input_path, f))]
file_names = sorted(file_names, key=sort_key)


for file_name in tqdm(file_names):

    with open(input_path+'/'+file_name+'/model.binvox', 'rb') as f:
        model = binvox_rw.read_as_3d_array(f)

    data = model.data

    input_length = data.shape[0]

    loc = [0.0, 0.0, 0.0]
    scale = 1.0

    if sampling_method == 'uniform':

        points, occupancies = uniform_point_sampling(data, num_points=100000 * int(input_length/32)*int(input_length/32)*int(input_length/32))

    elif sampling_method == 'surface':

        points, occupancies = surface_point_sampling(data, num_points=100000 * int(input_length/32)*int(input_length/32)*int(input_length/32))

    elif sampling_method == 'equal_near_surface':

        points, occupancies = equal_near_surface_point_sampling(data, num_points=100000 * int(input_length/32)*int(input_length/32)*int(input_length/32))

    elif sampling_method == 'uniform_near_surface':

        points, occupancies = uniform_near_surface_point_sampling(data, num_points=100000 * int(input_length/32)*int(input_length/32)*int(input_length/32))


    np.savez_compressed(os.path.join(output_path+'/'+file_name, 'points.npz'),
                        points=points,
                        occupancies=occupancies,
                        loc=loc,
                        scale=scale)
    
print('done.')
