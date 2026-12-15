import os
import sys
import yaml
import numpy as np
import subprocess


def nearest_power_of_two(arr):
    arr = np.asarray(arr)
    exp = np.rint(np.log2(arr))
    return 2 ** exp.astype(int)

######################################

seed = 9

cfg = {
    'method': 'onet',

    'data': {
        'input_type': 'voxels',
        'path': '/work/masoomy/Apps/occupancy_networks/data/DIRECTION',
        'dim': 3,
        'input_length': 64,
        'points_subsample': 1024,
        'train_split': str(seed)+'_train',
        'val_split': str(seed)+'_val',
        'test_split': str(seed)+'_test',
    },

    'model': {
        'decoder': 'cbatchnorm2',
        'encoder': 'coordvoxel_simple',
        'encoder_latent': 'simple',
        'decoder_kwargs': {},
        'encoder_kwargs': {},
        'encoder_latent_kwargs': {},
        #'c_dim': 128,
        'z_dim': 0,
    },

    'training': {
        'batch_size': 64,
        'model_selection_metric': 'iou',
        'model_selection_mode': 'maximize',
        'n_epochs': 200,
        'print_every': 1,
        'visualize_every': 10,
        'validate_every': 10,
        'checkpoint_every': 1000,
        'backup_every': 1000,
    },

    'test': {
        'threshold': 0.4,
        'eval_mesh': True,
        'eval_pointcloud': False,
    },

    'generation': {
        'batch_size': 100000,
        'refine': False,
        'n_x': 128,
        'n_z': 1,
    }
}

c_dim = 2*int(nearest_power_of_two(cfg['data']['dim'] * cfg['data']['input_length']))
cfg['model']['c_dim'] = c_dim

out_dir = (
    f"/work/masoomy/Apps/occupancy_networks/out/"
    f"{seed}_air-method-{cfg['method']}"
    f"-input_type-{cfg['data']['input_type']}"
    f"-dim-{cfg['data']['dim']}"
    f"-input_length-{cfg['data']['input_length']}"
    f"-points_subsample-{cfg['data']['points_subsample']}"
    f"-decoder-{cfg['model']['decoder']}"
    f"-encoder-{cfg['model']['encoder']}"
    f"-encoder_latent-{cfg['model']['encoder_latent']}"
    f"-c_dim-{cfg['model']['c_dim']}"
    f"-z_dim-{cfg['model']['z_dim']}"
    f"-batch_size-{cfg['training']['batch_size']}"
    f"-n_epochs-{cfg['training']['n_epochs']}"
    f"-threshold-{cfg['test']['threshold']}"
)
cfg['training']['out_dir'] = out_dir

os.makedirs(out_dir, exist_ok=True)

with open(os.path.join(out_dir, "config_train.yaml"), "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

#sys.exit()

job_file = "/work/masoomy/Apps/occupancy_networks/train.job"
config = out_dir+"/"+"config_train.yaml"

subprocess.run(["sbatch", job_file, config])

print('seed:', seed)


print('done.')
