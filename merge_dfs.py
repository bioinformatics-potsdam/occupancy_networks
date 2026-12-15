import os
import sys
from tqdm import tqdm
import numpy as np
import pandas as pd
from collections import defaultdict
import matplotlib.pyplot as plt
import re

def sort_key(s):
    parts = list(map(int, re.findall(r'\d+', s)))
    return (parts[0], parts[1], parts[-2], parts[-1])

##############################################################


output_path = '/work/masoomy/Memory/projects/DIRECTION/ml_tasks/feature_vectors/FVs/'

split_onet = ['train', 'val', 'test']
split_cnn = ['selected', 'remained']

for seed in range(1):

    ### onet
    dfs = []
    for split in split_onet:
        df = pd.read_csv('/work/masoomy/Apps/occupancy_networks/out/'+str(seed)+'_air-method-onet-input_type-voxels-dim-3-input_length-64-points_subsample-1024-decoder-cbatchnorm2-encoder-coordvoxel_simple-encoder_latent-simple-c_dim-512-z_dim-0-batch_size-64-n_epochs-200-threshold-0.4/eval/'+split+'_FV.csv')
        dfs.append(df)
    df_onet = pd.concat(dfs, axis=0, ignore_index=True)


    ### cnn
    dfs = []
    for split in split_cnn:
        df = pd.read_csv('/work/masoomy/Memory/projects/DIRECTION/cnn3d/codes/cnn3d/models/'+str(seed)+'-input_shape-64_64_64-layer_dims-1_64_128_256_512_1024-latent_dim-512-loss_func-mse-beta-0.01-optim-adam-lr-0.001-thring-False-thr-0.5-epochs-200/eval/'+split+'_FV.csv')
        dfs.append(df)
    df_cnn = pd.concat(dfs, axis=0, ignore_index=True)


    df_onet.to_csv(os.path.join(output_path, str(seed)+'_onet_FV.csv'), index=False)
    df_cnn.to_csv(os.path.join(output_path, str(seed)+'_cnn_FV.csv'), index=False)


print('done.')
