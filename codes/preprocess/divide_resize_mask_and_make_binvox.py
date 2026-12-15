import os
import sys
from tqdm import tqdm
import numpy as np
from skimage.transform import resize
import binvox_rw


def sort_key(s):
    parts = list(map(int, re.findall(r'\d+', s)))
    g = parts[0]
    r = parts[1]
    return (g, r)

##################################################################
##################################################################

### path to preprocessed (segmented, rotated, cropped) volume data
input_path = '/work/masoomy/Memory/projects/DIRECTION/cnn3d/data/grayscale_volume-1024_-_1024'
output_path = '/work/masoomy/Apps/occupancy_networks/data/DIRECTION/air'

n_div = 4
resize_size = (64, 64, 64)
mask_type = 'air' # 'air' , 'cell'

file_names = [f.split('.')[0] for f in os.listdir(input_path) if f.endswith('.npy')]
file_names = sorted(file_names, key=sort_key)
print('n_files:', len(file_names))

for file_name in tqdm(file_names):

    data = np.load(input_path+'/'+file_name+'.npy')
    N_z, N_y, N_x = data.shape

    l_div = int(N_z/n_div)

    for i in range(n_div):
        for j in range(n_div):

            ### divide
            sub = data[i*l_div:(i+1)*l_div, :, j*l_div:(j+1)*l_div]

            ### resize
            sub = resize(sub, resize_size, order=0, preserve_range=True, anti_aliasing=True)

            ### mask
            if mask_type == 'air':
                sub = (sub==0).astype('int')
            if mask_type == 'cell':
                sub = (sub>0).astype('int')

            loc = [0.0, 0.0, 0.0]
            scale = 1.0
            
            os.makedirs(os.path.join(output_path, file_name+'_'+str(i)+'_'+str(j)), exist_ok=True)
            
            with open(os.path.join(output_path+'/'+file_name+'_'+str(i)+'_'+str(j), 'model.binvox'), 'wb') as f:
                model = binvox_rw.Voxels(data, dims=data.shape, translate=loc, scale=scale, axis_order='xzy')
                model.write(f)


print('done.')
