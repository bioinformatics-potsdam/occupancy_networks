import os
import sys
import yaml
import numpy as np
import subprocess


seed = 9

### model path
out_dir = '/work/masoomy/Apps/occupancy_networks/out/'+str(seed)+'_air-method-onet-input_type-voxels-dim-3-input_length-64-points_subsample-1024-decoder-cbatchnorm2-encoder-coordvoxel_simple-encoder_latent-simple-c_dim-512-z_dim-0-batch_size-64-n_epochs-200-threshold-0.4'

split = 'test' # 'train', 'val', 'test'

with open(os.path.join(out_dir, "config_train.yaml"), "r") as f:
    cfg = yaml.safe_load(f)

#cfg['data']['test_split'] = split
cfg['data']['test_split'] = str(seed)+'_'+split
cfg['test']['model_file'] = 'model_best.pt'

with open(os.path.join(out_dir, "config_eval.yaml"), "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

job_file = "/work/masoomy/Apps/occupancy_networks/eval.job"
config = out_dir+"/"+"config_eval.yaml"

subprocess.run(["sbatch", job_file, config])


print('done.')
