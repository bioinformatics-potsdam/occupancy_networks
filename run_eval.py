import os
from pathlib import Path
import sys
import yaml
import numpy as np
import subprocess

REPO_ROOT_DIR = Path(__file__).parent

seed = 9

### model path
out_dir = Path(REPO_ROOT_DIR, 'out', f"{seed}_air-method-onet-input_type-voxels-dim-3-input_length-64-points_subsample-1024-decoder-cbatchnorm2-encoder-coordvoxel_simple-encoder_latent-simple-c_dim-512-z_dim-0-batch_size-64-n_epochs-200-threshold-0.4")


split = 'test' # 'train', 'val', 'test'

with open(Path(out_dir, "config_train.yaml"), "r") as f:
    cfg = yaml.safe_load(f)

#cfg['data']['test_split'] = split
cfg['data']['test_split'] = str(seed)+'_'+split
cfg['data']['path'] = str(Path(REPO_ROOT_DIR, 'data', 'DIRECTION'))
cfg['training']['out_dir'] = str(out_dir)
cfg['test']['model_file'] = 'model_best.pt'

with open(Path(out_dir, "config_eval.yaml"), "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

job_file = Path(REPO_ROOT_DIR, 'eval.job')
config = Path(out_dir, "config_eval.yaml")

subprocess.run(["sbatch", job_file, config])


print('done.')
