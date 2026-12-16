import os
import sys
from tqdm import trange
import torch
from torch.nn import functional as F
from torch import distributions as dist
from im2mesh.common import (
    compute_iou, make_3d_grid
)
from im2mesh.utils import visualize as vis
from im2mesh.training import BaseTrainer
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


class Trainer(BaseTrainer):
    ''' Trainer object for the Occupancy Network.

    Args:
        model (nn.Module): Occupancy Network model
        optimizer (optimizer): pytorch optimizer object
        device (device): pytorch device
        input_type (str): input type
        vis_dir (str): visualization directory
        threshold (float): threshold value
        eval_sample (bool): whether to evaluate samples

    '''

    def __init__(self, model, optimizer, device=None, input_type='img',
                 vis_dir=None, threshold=None, eval_sample=False, out_dir=None, epoch_it=None):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.input_type = input_type
        self.vis_dir = vis_dir
        self.threshold = threshold
        self.eval_sample = eval_sample
        self.out_dir = out_dir
        self.epoch_it = epoch_it

        if vis_dir is not None and not os.path.exists(vis_dir):
            os.makedirs(vis_dir)

    def train_step(self, data):
        ''' Performs a training step.

        Args:
            data (dict): data dictionary
        '''
        self.model.train()
        self.optimizer.zero_grad()
        loss = self.compute_loss(data)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def eval_step(self, data):
        ''' Performs an evaluation step.

        Args:
            data (dict): data dictionary
        '''
        self.model.eval()

        device = self.device
        threshold = self.threshold
        eval_dict = {}

        # Compute elbo
        points = data.get('points').to(device)
        occ = data.get('points.occ').to(device)

        inputs = data.get('inputs', torch.empty(points.size(0), 0)).to(device)
        voxels_occ = data.get('voxels')

        points_iou = data.get('points_iou').to(device)
        occ_iou = data.get('points_iou.occ').to(device)

        kwargs = {}

        with torch.no_grad():
            elbo, rec_error, kl = self.model.compute_elbo(
                points, occ, inputs, **kwargs)

        eval_dict['loss'] = -elbo.mean().item()
        eval_dict['rec_error'] = rec_error.mean().item()
        eval_dict['kl'] = kl.mean().item()

        # Compute iou
        batch_size = points.size(0)

        #with torch.no_grad():
        #    p_out = self.model(points_iou, inputs,
        #                       sample=self.eval_sample, **kwargs)
        
        with torch.no_grad():
            c = self.model.encode_inputs(inputs)   # ← FEATURE VECTOR
            z = self.model.get_z_from_prior((inputs.size(0),), sample=self.eval_sample)

            p_r = self.model.decode(points_iou, z, c)
            p_out = p_r

        occ_iou_np = (occ_iou >= 0.5).cpu().numpy()
        occ_iou_hat_np = (p_out.probs >= threshold).cpu().numpy()
        iou = compute_iou(occ_iou_np, occ_iou_hat_np).mean()
        eval_dict['iou'] = iou

        # Estimate voxel iou
        occ_hat_np = None
        if voxels_occ is not None:
            voxels_occ = voxels_occ.to(device)
            input_length = 64
            points_voxels = make_3d_grid(
                (-0.5 + 1/(2*input_length),) * 3, (0.5 - 1/(2*input_length),) * 3, (input_length,) * 3)
            points_voxels = points_voxels.expand(
                batch_size, *points_voxels.size())
            points_voxels = points_voxels.to(device)
            with torch.no_grad():
                p_out = self.model(points_voxels, inputs,
                                   sample=self.eval_sample, **kwargs)

            voxels_occ_np = (voxels_occ >= 0.5).cpu().numpy()
            occ_hat_np = (p_out.probs >= threshold).cpu().numpy()
            iou_voxels = compute_iou(voxels_occ_np, occ_hat_np).mean()

            eval_dict['iou_voxels'] = iou_voxels
            eval_dict['c'] = c.detach().cpu().numpy()[0]

        return eval_dict, occ_hat_np.reshape(batch_size, input_length, input_length, input_length)

    def visualize(self, data):
        ''' Performs a visualization step for the data.

        Args:
            data (dict): data dictionary
        '''
        device = self.device
        threshold = self.threshold

        batch_size = data['points'].size(0)
        inputs = data.get('inputs', torch.empty(batch_size, 0)).to(device)

        input_length = 64
        shape = (input_length, input_length, input_length)
        p = make_3d_grid([-0.5] * 3, [0.5] * 3, shape).to(device)
        p = p.expand(batch_size, *p.size())

        kwargs = {}
        with torch.no_grad():
            p_r = self.model(p, inputs, sample=self.eval_sample, **kwargs)

        occ_hat = p_r.probs.view(batch_size, *shape)
        voxels_out = (occ_hat >= self.threshold).cpu().numpy().astype(np.int32)

        inputs = inputs.detach().cpu().numpy()
        occ_hat = occ_hat.detach().cpu().numpy()

        lst = list(range(batch_size))
        lst = [np.random.choice(lst)]

        for i in lst:

            fig = plt.figure(figsize=(10, 8))
            gs = gridspec.GridSpec(2, 2, height_ratios=[1, 1])

            ax1 = fig.add_subplot(gs[0, 0], projection='3d')
            ax2 = fig.add_subplot(gs[0, 1], projection='3d')
            ax3 = fig.add_subplot(gs[1, :])

            ax3.hist(inputs[i].flatten(),
                bins=30, label='original', density=True, alpha=1)

            ax3.hist(occ_hat[i].flatten(),
                    bins=30, label='reconstructed', density=True, alpha=0.75)

            ax3.hist(voxels_out[i].flatten(),
                    bins=30, label='thresholded', density=True, alpha=0.5)

            ax3.plot([threshold, threshold], [0, 1], color='black')
            ax3.set_xlim(-0.05, 1.05)
            ax3.set_xlabel('occupancy')
            ax3.set_ylabel('frequency')
            ax3.legend()

            # -------------------------
            # 3D visualization - original
            # -------------------------
            orig_np = inputs[i]

            z, y, x = np.where(orig_np == 1)
            mask = np.random.rand(len(x)) < 0.1
            z, y, x = z[mask], y[mask], x[mask]

            ax1.scatter(x, z, y, s=3, c='black', alpha=0.3)
            ax1.set_box_aspect((orig_np.shape[2], orig_np.shape[0], orig_np.shape[1]))
            ax1.set_title('original')

            # -------------------------
            # 3D visualization - reconstruction
            # -------------------------
            recon_np = voxels_out[i]

            z, y, x = np.where(recon_np == 1)
            mask = np.random.rand(len(x)) < 0.1
            z, y, x = z[mask], y[mask], x[mask]

            ax2.scatter(x, z, y, s=3, c='black', alpha=0.3)
            ax2.set_box_aspect((recon_np.shape[2], recon_np.shape[0], recon_np.shape[1]))
            ax2.set_title('reconstructed')

            # -------------------------
            # title
            # -------------------------
            iou_voxels = compute_iou(inputs[i], voxels_out[i]).mean()
            supertitle = f"iou = {iou_voxels:.4f}"
            plt.suptitle(supertitle)

            plt.tight_layout()
            plt.savefig(os.path.join(self.out_dir, 'vis/vis_'+str(self.epoch_it)+'.jpg'))
            plt.close()
    """    
    def visualize(self, data):
        ''' Performs a visualization step for the data.

        Args:
            data (dict): data dictionary
        '''
        device = self.device

        batch_size = data['points'].size(0)
        inputs = data.get('inputs', torch.empty(batch_size, 0)).to(device)

        input_length = 64
        shape = (input_length, input_length, input_length)
        p = make_3d_grid([-0.5] * 3, [0.5] * 3, shape).to(device)
        p = p.expand(batch_size, *p.size())

        kwargs = {}
        with torch.no_grad():
            p_r = self.model(p, inputs, sample=self.eval_sample, **kwargs)

        occ_hat = p_r.probs.view(batch_size, *shape)
        voxels_out = (occ_hat >= self.threshold).cpu().numpy()

        for i in trange(batch_size):
            input_img_path = os.path.join(self.vis_dir, '%03d_in.png' % i)
            vis.visualize_data(
                inputs[i].cpu(), self.input_type, input_img_path)
            vis.visualize_voxels(
                voxels_out[i], os.path.join(self.vis_dir, '%03d.png' % i))
    """
    def compute_loss(self, data):
        ''' Computes the loss.

        Args:
            data (dict): data dictionary
        '''
        device = self.device
        p = data.get('points').to(device)
        occ = data.get('points.occ').to(device)
        inputs = data.get('inputs', torch.empty(p.size(0), 0)).to(device)

        kwargs = {}

        c = self.model.encode_inputs(inputs)
        q_z = self.model.infer_z(p, occ, c, **kwargs)
        z = q_z.rsample()

        # KL-divergence
        kl = dist.kl_divergence(q_z, self.model.p0_z).sum(dim=-1)
        loss = kl.mean()

        # General points
        logits = self.model.decode(p, z, c, **kwargs).logits
        loss_i = F.binary_cross_entropy_with_logits(
            logits, occ, reduction='none')
        loss = loss + loss_i.sum(-1).mean()

        return loss
