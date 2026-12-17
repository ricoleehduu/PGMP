
import os
import sys
sys.path.append("..")
import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data.distributed
import torch.distributed as dist
from torch.utils.data import DataLoader
from utilities.metrics import compute_rec_metrics
from utilities.logger import LongziliLogger
from trainers.basic_mar_trainer import BasicMARTrainer
from datasets.risemar_dataset import RiseMARDataset
from networks.cnnmar import CNNMARNet
from utilities.geometry import build_gemotry
import odl
from odl.contrib import torch as odl_torch
from sklearn.cluster import KMeans
from scipy.ndimage import binary_dilation
from configs import (
    PAIRED_META1, PAIRED_META2, PAIRED_META3,
    UNPAIRED_META1, UNPAIRED_META2, UNPAIRED_META3,
    SEED
)

class CNNMARTrainer(BasicMARTrainer):
    def __init__(self, opt, net, **kwargs):
        super().__init__(opt=opt)
        self.opt = opt
        self.net = net
        # 检查是否为单GPU训练模式
        self.single_gpu = kwargs.get('single_gpu', True) or not torch.cuda.is_available() or torch.cuda.device_count() <= 1
        self.prepare_dataset()
        self.prepare_methods()
        
        # Initialize ODL for trainer (data generation and projection replacement)
        try:
            self.ray_trafo = build_gemotry()
            self.FP = odl_torch.OperatorModule(self.ray_trafo)
            self.FBP_op = odl.tomo.fbp_op(self.ray_trafo, filter_type='Ram-Lak', frequency_scaling=1.0)
            self.FBP = odl_torch.OperatorModule(self.FBP_op)
        except Exception as e:
            print(f"Warning: ODL initialization failed in trainer: {e}")
            self.FP = None
            self.FBP = None
        
    def prepare_dataset(self):
        opt = self.opt
        dataset_name = opt.dataset_name.lower()
        common_kwargs = dict(
            seed=SEED, min_hu=opt.min_hu, max_hu=opt.max_hu, 
            num_train=opt.num_train, num_val=opt.num_val)
        train_kwargs = dict(flip_prob=opt.flip_prob, rot_prob=opt.rot_prob, mode='train')
        
        if dataset_name in ['deepl', 'deepl-deepl']:
            self.train_dataset = RiseMARDataset(
                deepl_json=PAIRED_META1, unpaired_json1=UNPAIRED_META1, **train_kwargs, **common_kwargs)
            self.val_dataset = RiseMARDataset(deepl_json=PAIRED_META1, mode='val', **common_kwargs)
            self.val_dataset2 = RiseMARDataset(deepl_json=PAIRED_META3, mode='val', **common_kwargs)
        elif dataset_name in ['dental', 'dental-dental']:
            self.train_dataset = RiseMARDataset(
                dental_json=PAIRED_META2, unpaired_json2=UNPAIRED_META2, **train_kwargs, **common_kwargs)
            self.val_dataset = RiseMARDataset(
                dental_json=PAIRED_META2, unpaired_json2=None, mode='val', **common_kwargs)
            self.val_dataset2 = None
        elif dataset_name in ['deepl', 'deepl-pelvic']:
            self.train_dataset = RiseMARDataset(
                deepl_json=PAIRED_META1, unpaired_json1=UNPAIRED_META3, **train_kwargs, **common_kwargs)
            self.val_dataset = RiseMARDataset(deepl_json=PAIRED_META1, mode='val', **common_kwargs)
            self.val_dataset2 = RiseMARDataset(deepl_json=PAIRED_META3, mode='val', **common_kwargs)
        else:
            raise NotImplementedError(f"Unsupported dataset: {opt.dataset_name}")
    
    def prepare_methods(self):
        self.mu2hu = self.train_dataset.cttool.mu2hu
        self.hu2mu = self.train_dataset.cttool.hu2mu
        self.normalize_hu = self.train_dataset.cttool.normalize_hu
        self.denormalize_hu = self.train_dataset.cttool.denormalize_hu
        
    def prepare_logger(self):
        opt = self.opt
        self.logger = LongziliLogger(
            log_name = str(opt.tensorboard_dir),
            project_name = opt.wandb_project,
            config_opt = opt,
            checkpoint_root_path = opt.checkpoint_root,
            tensorboard_root_path = opt.tensorboard_root,
            wandb_root_path = opt.wandb_root,
            use_wandb = opt.use_wandb,
            log_interval = opt.log_interval,)
    
    def prepare_dataloader(self):
        opt = self.opt
        if self.single_gpu:
            # 单GPU训练使用普通采样器
            self.train_loader = DataLoader(
                self.train_dataset, batch_size=opt.batch_size, num_workers=opt.num_workers,
                shuffle=True, drop_last=True, pin_memory=True,)
            self.val_loader = DataLoader(self.val_dataset, batch_size=1, num_workers=opt.num_workers, shuffle=False)
            if self.val_dataset2 is not None:
                self.val_loader2 = DataLoader(self.val_dataset2, batch_size=1, num_workers=opt.num_workers, shuffle=False)
        else:
            # 多GPU训练使用分布式采样器
            train_sampler = torch.utils.data.distributed.DistributedSampler(self.train_dataset)
            self.train_loader = DataLoader(
                self.train_dataset, batch_size=opt.batch_size, num_workers=opt.num_workers,
                sampler=train_sampler, drop_last=True, pin_memory=True,)
            val_sampler = torch.utils.data.distributed.DistributedSampler(self.val_dataset, shuffle=False)
            self.val_loader = DataLoader(self.val_dataset, batch_size=1, num_workers=opt.num_workers, sampler=val_sampler,)
            if self.val_dataset2 is not None:
                val_sampler2 = torch.utils.data.distributed.DistributedSampler(self.val_dataset2, shuffle=False)
                self.val_loader2 = DataLoader(self.val_dataset2, batch_size=1, num_workers=opt.num_workers, sampler=val_sampler2,)
        
    def prepare_optimizer(self):
        self.optimizer = self.get_optimizer(self.net.parameters(), 'adam', lr=self.opt.lr, betas=(0.5, 0.999))
        self.scheduler = self.get_scheduler(self.optimizer, 'step', step_size=self.opt.step_size, gamma=self.opt.step_gamma)

    def fit(self):
        opt = self.opt
        self.net = self.sync_network_batchnorm(self.net)
        
        if not self.single_gpu:
            # 多GPU训练初始化
            torch.cuda.set_device(opt.local_rank)
            dist.init_process_group(backend='nccl')
        
        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.net = self.move_network_to_cuda(self.net)
        
        if self.FP is not None:
            self.FP = self.FP.to(self.device)
            self.FBP = self.FBP.to(self.device)
        
        if self.opt.load_net:
            self.resume(mode='net', strict=False)
        
        self.prepare_logger()
        self.prepare_dataloader()
        self.prepare_optimizer()

        self.criterion = nn.MSELoss() # CNN-MAR uses L2 loss
        
        start_epoch = self.epoch
        for self.epoch in range(start_epoch, opt.epochs):
            if not self.single_gpu:
                self.train_loader.sampler.set_epoch(self.epoch)
            self.train()
            self.scheduler.step()
            
            if (self.epoch % self.opt.save_epochs == 0):
                self.save_net(self.net)
                
            info_dict = {
                'epoch': self.epoch,
                'lr': self.optimizer.state_dict()['param_groups'][0]['lr']}
            self.logger.log_info_dict(info_dict)
            
            self.val()
    
    def get_batched_data(self, data):
        ma_img, gt_img, li_img, mask = self.move_data_to_device([data[k] for k in ('ma_img', 'gt_img', 'li_img', 'mask')])
        return ma_img, gt_img, li_img, mask
    
    def train(self):
        self.net.train()
        pbar = tqdm.tqdm(self.train_loader, ncols=120, disable=not self.single_gpu and self.opt.local_rank!=0)
        for i, data in enumerate(pbar):
            ma_img, gt_img, li_img, mask = self.get_batched_data(data)
            
            # Prepare input: Stack(MA, BHC, LI)
            # Approximating BHC with MA for now
            im_input = torch.cat([ma_img, ma_img, li_img], dim=1)
            
            # Forward
            im_cnn = self.net(im_input)
            
            # Loss: CNN output vs GT
            loss = self.criterion(im_cnn, gt_img)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            psnr, ssim = self.compute_metrics(im_cnn.clip(0,1), gt_img, 1-mask)
            
            pbar.set_postfix({'loss': '%.2f' % (loss.item()), 'psnr': '%.2f' % psnr})
            pbar.update(1)
            
            self.logger.tick()
            iter_log = {'loss': loss, 'psnr': psnr, 'ssim': ssim}
            self.logger.log_scalar_dict(iter_log, training_stage='train')

        self.logger.log_scalar(force=True, log_type='epoch', training_stage='train')

    def cnn_prior(self, im_cnn, metal_mask, miu_water=0.19):
        # im_cnn: (B, 1, H, W) tensor, normalized [0, 1]
        # metal_mask: (B, 1, H, W) tensor
        # Returns: im_prior (B, 1, H, W) tensor
        
        # This function implements the tissue segmentation logic from cnnPrior.m
        # Since K-Means is non-differentiable and slow on GPU for batches, 
        # we might simplify or run it on CPU per image.
        
        im_prior_batch = []
        batch_size = im_cnn.shape[0]
        
        im_cnn_np = im_cnn.detach().cpu().numpy()
        mask_np = metal_mask.detach().cpu().numpy()
        
        for i in range(batch_size):
            img = im_cnn_np[i, 0]
            mask = mask_np[i, 0] > 0.5
            
            # Convert to HU for thresholding logic (approximate)
            # Assuming input is normalized [0, 1] -> [-1000, 3000] HU approx?
            # Or use the logic from MATLAB: (im - miuWater)/miuWater * 1000
            # We need to denormalize first.
            # Let's assume im_cnn is in linear attenuation (1/cm) space if we followed MATLAB exactly.
            # But our network outputs normalized values.
            # Let's just use simple thresholding on normalized values for speed.
            
            # Simplified logic:
            # 1. Segment into Air, Tissue, Bone using thresholds
            # 2. Replace metal region with Tissue/Water value or nearest neighbors
            
            # For now, let's just fill metal region with mean of surrounding (simple inpainting)
            # or just return im_cnn as is (skip complex prior generation for v1)
            
            # Implementing a very basic version of "fill metal with water"
            # Water value in normalized space?
            # If [-1000, 3000], water (0 HU) is around 0.25
            water_val = 0.25 
            
            prior = img.copy()
            prior[mask] = water_val 
            
            im_prior_batch.append(prior)
            
        im_prior = torch.tensor(np.stack(im_prior_batch), dtype=torch.float32).unsqueeze(1).to(self.device)
        return im_prior

    def prior2corr(self, im_prior, ma_img, metal_mask):
        # Projection replacement
        # 1. Project im_prior -> Sino_prior
        # 2. Project ma_img -> Sino_ma
        # 3. Project metal_mask -> Sino_mask (Metal Trace)
        # 4. Replace Sino_ma[Sino_mask] with Sino_prior[Sino_mask]
        # 5. FBP -> im_corr
        
        if self.FP is None or self.FBP is None:
            return im_prior # Fallback
            
        sino_prior = self.FP(im_prior)
        sino_ma = self.FP(ma_img)
        
        # Metal trace
        sino_mask = self.FP(metal_mask)
        metal_trace = (sino_mask > 0).float()
        
        # Replace
        sino_corr = sino_ma * (1 - metal_trace) + sino_prior * metal_trace
        
        # Reconstruct
        im_corr = self.FBP(sino_corr)
        
        # Fuse: use im_corr in metal region, ma_img (or im_prior?) outside?
        # Usually MAR replaces the whole image or just the metal trace affected rays.
        # FBP of corrected sinogram gives the final image.
        
        return im_corr

    @torch.no_grad()
    def val(self):
        self.net.eval()
        pbar = tqdm.tqdm(self.val_loader, ncols=120, disable=self.opt.local_rank != 0)
        for i, data in enumerate(pbar):
            ma_img, gt_img, li_img, mask = self.get_batched_data(data)
            
            im_input = torch.cat([ma_img, ma_img, li_img], dim=1)
            
            # 1. CNN Prediction
            im_cnn = self.net(im_input)
            
            # 2. Prior Generation (Simplified)
            im_prior = self.cnn_prior(im_cnn, mask)
            
            # 3. Projection Replacement
            im_final = self.prior2corr(im_prior, ma_img, mask)
            
            # Clip and Compute Metrics
            pr_img = im_final.clip(0, 1)
            loss = F.mse_loss(pr_img, gt_img)
            
            psnr, ssim = self.compute_metrics(pr_img, gt_img, 1-mask)
            pbar.set_postfix({'loss': '%.2f' % (loss.item()), 'psnr': '%.2f' % psnr})
            pbar.update(1)
            
    def compute_metrics(self, pr_img, gt_img, valid_mask=None, data_range=1):
        valid_mask = 1.0 if valid_mask is None else valid_mask
        rmse, psnr, ssim = compute_rec_metrics(pr_img * valid_mask, gt_img * valid_mask, data_range=data_range)
        return psnr, ssim
    
    def move_network_to_cuda(self, net):
        net = net.to(self.device)
        if not self.single_gpu:
            # 只有多GPU训练才使用DistributedDataParallel
            net = torch.nn.parallel.DistributedDataParallel(
                net, device_ids=[self.opt.local_rank], 
                output_device=self.opt.local_rank, 
                broadcast_buffers=False)
        return net
