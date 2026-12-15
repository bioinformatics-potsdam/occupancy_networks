import argparse
import os
import sys
import pandas as pd
import torch
import numpy as np
from tqdm import tqdm
from im2mesh import config, data
from im2mesh.checkpoints import CheckpointIO
import binvox_rw
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(
    description='Evaluate mesh algorithms.'
)
parser.add_argument('config', type=str, help='Path to config file.')
parser.add_argument('--no-cuda', action='store_true', help='Do not use cuda.')

# Get configuration and basic arguments
args = parser.parse_args()
cfg = config.load_config(args.config, '/work/masoomy/Apps/occupancy_networks/configs/default.yaml')
is_cuda = (torch.cuda.is_available() and not args.no_cuda)
device = torch.device("cuda" if is_cuda else "cpu")

# Shorthands
out_dir = cfg['training']['out_dir']
os.makedirs(out_dir+'/eval_vec', exist_ok=True)

dataset = config.get_dataset('test', cfg, return_idx=True)
model = config.get_model(cfg, device=device, dataset=dataset)

checkpoint_io = CheckpointIO(out_dir, model=model)
try:
    checkpoint_io.load(cfg['test']['model_file'])
except FileExistsError:
    print('Model file does not exist. Exiting.')
    exit()

# Print model
nparameters = sum(p.numel() for p in model.parameters())
print(model)
print('Total number of parameters: %d' % nparameters)

# Decoder
decoder = model.decoder
decoder.eval()

input_length = cfg['data']['input_length']
z_dim = cfg['model']['z_dim']
c_dim = cfg['model']['c_dim']
threshold = cfg['test']['threshold']

grid_range = np.linspace(-0.5, 0.5, input_length)
x_coords, y_coords, z_coords = np.meshgrid(grid_range, grid_range, grid_range, indexing='ij')

points = np.stack([x_coords.ravel(), y_coords.ravel(), z_coords.ravel()], axis=-1)
p = torch.tensor(points, dtype=torch.float32).cuda() # Shape: [262144, 3]
p = p.unsqueeze(0)  # Shape: [1, 262144, 3]

batch_size = 1

########

split = cfg['data']['test_split']

seed = split.split('_')[0]

print(seed)

model_name = 'pls' # 'ols', 'pls', 'rf', 'xgb', 'svr', 'mlp', 'ridge'

path = '/work/masoomy/Memory/projects/DIRECTION/ml_tasks/prediction/hsr_latent_vector/models/model_'+model_name+'/'+str(seed)+'_onet'
input_path = path+'/traits'

dir_names = [d for d in os.listdir(input_path) if os.path.isdir(os.path.join(input_path, d))]
dir_names = sorted(dir_names, key=lambda x: int(x[1:]))

df = None

for dir_name in dir_names:

    df_train = pd.read_csv(f'{input_path}/{dir_name}/metrics/train_results_hsr_FV.csv')
    df_train = df_train.rename(columns={'y_true': f'{dir_name}_true'})
    df_train = df_train.rename(columns={'y_pred': f'{dir_name}_pred'})

    df_test = pd.read_csv(f'{input_path}/{dir_name}/metrics/test_results_hsr_FV.csv')
    df_test = df_test.rename(columns={'y_true': f'{dir_name}_true'})
    df_test = df_test.rename(columns={'y_pred': f'{dir_name}_pred'})

    df_ = pd.concat([df_train, df_test], ignore_index=True)

    if df is None:
        df = df_
    else:
        df = df.merge(df_, on='genotype', how='left')

df_pred = df.loc[:, (df.columns == 'genotype') | df.columns.str.endswith('_pred')].copy()
df_pred.columns = df_pred.columns.str.replace('_pred$', '', regex=True)

df_true = df.loc[:, (df.columns == 'genotype') | df.columns.str.endswith('_true')].copy()
df_true.columns = df_pred.columns.str.replace('_true$', '', regex=True)

vec_status = 'pred' #'ture', 'pred'

if vec_status == 'true':
    df = df_true
elif vec_status == 'pred':
    df = df_pred

#print(df)
#output_path = '/work/masoomy/Memory/projects/DIRECTION/ml_tasks/prediction/hsr_latent_vector/models/model_pls/'+str(seed)+'_onet'
#df.to_csv(f'{output_path}/df_pred.csv', index=False)
#sys.exit()

########

#df = pd.read_csv('/work/masoomy/Memory/projects/DIRECTION/ml_tasks/feature_vectors/4David/lmm_vectors/onet_MegaLMM_predictions_iteration_10_fold_1.csv')

for i in range(df.shape[0]):
    
    id = df.iloc[i]['genotype']
    c = df.iloc[i].drop(['genotype']).values

    plt.plot(c, alpha=0.7)

plt.tight_layout()
plt.savefig(os.path.join(out_dir+'/eval_vec', 'vecs_'+vec_status+'.jpg'))
plt.close()

z = torch.empty(batch_size, z_dim).cuda()

output_path = '/work/masoomy/Memory/projects/DIRECTION/ml_tasks/prediction/hsr_latent_vector/models/model_pls/'+str(seed)+'_onet/recon'
os.makedirs(output_path, exist_ok=True)
    
for i in range(df.shape[0]):
    
    id = df.iloc[i]['genotype']
    c = df.iloc[i].drop(['genotype']).values
    c = torch.from_numpy(c).float()
    c = c.unsqueeze(0).cuda()

    with torch.no_grad():
        logits = decoder(p, z, c)
    
    probs = torch.sigmoid(logits)

    volume = probs.squeeze().reshape(input_length, input_length, input_length).cpu().numpy()
    volume = (volume >= threshold).astype(np.int32)  

    np.save(f'{output_path}/{id}.npy', volume)

    if False:

        z_ind, y_ind, x_ind = np.where(volume == 1)
        mask = np.random.rand(len(x_ind)) < 0.1
        z_ind, y_ind, x_ind = z_ind[mask], y_ind[mask], x_ind[mask]

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(x_ind, z_ind, y_ind, s=3, color='black', alpha=0.3)

        ax.set_box_aspect((volume.shape[2], volume.shape[0], volume.shape[1]))
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir+'/eval_vec', str(id)+'_'+vec_status+'.jpg'))
        plt.close()


print('done.')
