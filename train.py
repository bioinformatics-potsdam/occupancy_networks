import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.optim as optim
from tensorboardX import SummaryWriter
import numpy as np

import argparse
import time
import matplotlib; matplotlib.use('Agg')
from im2mesh import config, data
from im2mesh.checkpoints import CheckpointIO
import matplotlib.pyplot as plt

# Arguments
parser = argparse.ArgumentParser(
    description='Train a 3D reconstruction model.'
)
parser.add_argument('config', type=str, help='Path to config file.')
parser.add_argument('--no-cuda', action='store_true', help='Do not use cuda.')
parser.add_argument('--exit-after', type=int, default=-1,
                    help='Checkpoint and exit after specified number of seconds'
                         'with exit code 2.')

args = parser.parse_args()
cfg = config.load_config(args.config, '/work/masoomy/Apps/occupancy_networks/configs/default.yaml')
is_cuda = (torch.cuda.is_available() and not args.no_cuda)
device = torch.device("cuda" if is_cuda else "cpu")

# Set t0
t0 = time.time()

# Shorthands
out_dir = cfg['training']['out_dir']
batch_size = cfg['training']['batch_size']
input_length = cfg['data']['input_length']
n_epochs = cfg['training']['n_epochs']
threshold = cfg['test']['threshold']
backup_every = cfg['training']['backup_every']
exit_after = args.exit_after

model_selection_metric = cfg['training']['model_selection_metric']
if cfg['training']['model_selection_mode'] == 'maximize':
    model_selection_sign = 1
elif cfg['training']['model_selection_mode'] == 'minimize':
    model_selection_sign = -1
else:
    raise ValueError('model_selection_mode must be '
                     'either maximize or minimize.')

# Output directory
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

# Dataset
train_dataset = config.get_dataset('train', cfg)
val_dataset = config.get_dataset('val', cfg)

train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=batch_size, num_workers=4, shuffle=True,
    collate_fn=data.collate_remove_none,
    worker_init_fn=data.worker_init_fn)

val_loader = torch.utils.data.DataLoader(
    val_dataset, batch_size=10, num_workers=4, shuffle=False,
    collate_fn=data.collate_remove_none,
    worker_init_fn=data.worker_init_fn)


# For visualizations
vis_loader = torch.utils.data.DataLoader(
    val_dataset, batch_size=10, shuffle=True,
    collate_fn=data.collate_remove_none,
    worker_init_fn=data.worker_init_fn)
data_vis = next(iter(vis_loader))

# Model
model = config.get_model(cfg, device=device, dataset=train_dataset)

# Intialize training
npoints = 1000
optimizer = optim.Adam(model.parameters(), lr=1e-4)
# optimizer = optim.SGD(model.parameters(), lr=1e-4, momentum=0.9)
trainer = config.get_trainer(model, optimizer, cfg, device=device)

checkpoint_io = CheckpointIO(out_dir, model=model, optimizer=optimizer)
try:
    load_dict = checkpoint_io.load('model.pt')
except FileExistsError:
    load_dict = dict()
epoch_it = load_dict.get('epoch_it', -1)
it = load_dict.get('it', -1)
metric_val_best = load_dict.get(
    'loss_val_best', -model_selection_sign * np.inf)

# Hack because of previous bug in code
# TODO: remove, because shouldn't be necessary
if metric_val_best == np.inf or metric_val_best == -np.inf:
    metric_val_best = -model_selection_sign * np.inf

# TODO: remove this switch
# metric_val_best = -model_selection_sign * np.inf

print('Current best validation metric (%s): %.8f'
      % (model_selection_metric, metric_val_best))

# TODO: reintroduce or remove scheduler?
# scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=4000,
#                                       gamma=0.1, last_epoch=epoch_it)
logger = SummaryWriter(os.path.join(out_dir, 'logs'))

# Shorthands
print_every = cfg['training']['print_every']
checkpoint_every = cfg['training']['checkpoint_every']
validate_every = cfg['training']['validate_every']
visualize_every = cfg['training']['visualize_every']

# Print model
nparameters = sum(p.numel() for p in model.parameters())
print(model)
print('Total number of parameters: %d' % nparameters)

train_loss_epoch = []
val_loss_epoch = []

val_iou_voxels_epoch = []

for epoch_it in range(n_epochs):
    #epoch_it += 1
#     scheduler.step()
    losss = []
    for batch in train_loader:
        it += 1
        loss = trainer.train_step(batch)
        logger.add_scalar('train/loss', loss, it)
        losss.append(loss)
    losss = np.array(losss)
    loss_mean = np.mean(losss)
    train_loss_epoch.append([epoch_it, loss_mean])

    # Print output
    if print_every > 0 and (epoch_it % print_every) == 0:
        print('[Epoch %02d] it=%03d, loss=%.4f'
                % (epoch_it, it, loss))
        print(f"Allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"Reserved : {torch.cuda.memory_reserved() / 1024**3:.2f} GB")

    # Visualize output
    if visualize_every > 0 and (epoch_it % visualize_every) == 0:
        print('Visualizing')
        trainer.epoch_it = epoch_it
        trainer.visualize(data_vis)

    # Save checkpoint
    #if (checkpoint_every > 0 and (epoch_it % checkpoint_every) == 0):
    #    print('Saving checkpoint')
    #    checkpoint_io.save('model.pt', epoch_it=epoch_it, it=it,
    #                        loss_val_best=metric_val_best)

    # Backup if necessary
    #if (backup_every > 0 and (epoch_it % backup_every) == 0):
    #    print('Backup checkpoint')
    #    checkpoint_io.save('model_%d.pt' % it, epoch_it=epoch_it, it=it,
    #                        loss_val_best=metric_val_best)
    
    # Exit if necessary
    #if exit_after > 0 and (time.time() - t0) >= exit_after:
    #    print('Time limit reached. Exiting.')
    #    checkpoint_io.save('model.pt', epoch_it=epoch_it, it=it,
    #                        loss_val_best=metric_val_best)
    #    exit(3)
    
    # Run validation
    if validate_every > 0 and (epoch_it % validate_every) == 0:
        eval_dict = trainer.evaluate(val_loader)
        metric_val = eval_dict[model_selection_metric]
        #print('Validation metric (%s): %.4f'
        #      % (model_selection_metric, metric_val))
        val_loss_epoch.append([epoch_it, eval_dict['loss']])
        val_iou_voxels_epoch.append([epoch_it, eval_dict['iou_voxels']])
        for eval_metric in eval_dict:
            print(eval_metric, eval_dict[eval_metric])

        for k, v in eval_dict.items():
            logger.add_scalar('val/%s' % k, v, it)

        if model_selection_sign * (metric_val - metric_val_best) > 0:
            metric_val_best = metric_val
            print('New best model (loss %.4f)' % metric_val_best)
            checkpoint_io.save('model_best.pt', epoch_it=epoch_it, it=it,
                                loss_val_best=metric_val_best)


os.makedirs(out_dir+'/stat', exist_ok=True)

np.savetxt(out_dir+'/stat'+'/'+'train_loss_epoch.txt', train_loss_epoch)
np.savetxt(out_dir+'/stat'+'/'+'val_loss_epoch.txt', val_loss_epoch)
np.savetxt(out_dir+'/stat'+'/'+'val_iou_voxels_epoch.txt', val_iou_voxels_epoch)


### stat vis

train_loss_epoch = np.array(train_loss_epoch)
val_loss_epoch = np.array(val_loss_epoch)
val_iou_voxels_epoch = np.array(val_iou_voxels_epoch)

fig, (ax1, ax2) = plt.subplots(2, 1)  # (rows, cols)

ax1.semilogy(train_loss_epoch[:,0], train_loss_epoch[:,1], label='train')
ax1.semilogy(val_loss_epoch[:,0], val_loss_epoch[:,1], label='val')
ax1.set_title('loss')
ax1.set_xlabel('epoch')
ax1.legend()

ax2.plot(val_iou_voxels_epoch[:,0], val_iou_voxels_epoch[:,1], label='val')
ax2.set_title('iou')
ax2.set_xlabel('epoch')
ax2.legend()

plt.tight_layout()
plt.savefig(os.path.join(out_dir+'/stat', 'stat.jpg'))
plt.close()
# plt.show()


print('done.')
