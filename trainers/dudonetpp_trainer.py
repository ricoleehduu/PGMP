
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
from networks.dudonetpp import DuDoNetpp
from utilities.geometry import build_gemotry
import odl
from odl.contrib import torch as odl_torch
from configs import (
    PAIRED_META1, PAIRED_META2, PAIRED_META3,
    UNPAIRED_META1, UNPAIRED_META2, UNPAIRED_META3,
    SEED
)

class DuDoNetppTrainer(BasicMARTrainer):
    def __init__(self, opt, net, **kwargs):
        super().__init__(opt=opt)
        self.opt = opt
        self.net = net
        self.prepare_dataset()
        self.prepare_methods()
        
        # Initialize ODL for trainer (data generation)
        try:
            geo = build_gemotry()
            if geo is not None:
                self.FP = odl_torch.OperatorModule(geo)
            else:
                self.FP = None
                print("Warning: ODL initialization failed, using fallback method")
        except Exception as e:
            print(f"Warning: ODL initialization failed in trainer: {e}")
            self.FP = None
        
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

    def move_network_to_cuda(self, net):
        net = net.to(self.device)
        if not self.single_gpu:
            # 只有多GPU训练才使用DistributedDataParallel
            net = torch.nn.parallel.DistributedDataParallel(
                net, device_ids=[self.opt.local_rank], 
                output_device=self.opt.local_rank, 
                broadcast_buffers=False)
        return net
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
        
        # 修复点：直接将已经封装好的 FP 模块移动到设备，不要重复封装
        if self.FP is not None:
            self.FP = self.FP.to(self.device)
        
        if self.opt.load_net:
            self.resume(mode='net', strict=False)
        
        self.prepare_logger()
        self.prepare_dataloader()
        self.prepare_optimizer()

        self.criterion = nn.L1Loss()
        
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

    def val(self):
        self.net.eval()
        
        pbar = tqdm.tqdm(self.val_loader, ncols=120, disable=not self.single_gpu and self.opt.local_rank != 0)
        for i, data in enumerate(pbar):
            ma_img, gt_img, li_img, mask = self.get_batched_data(data)
            
            # 如果ODL不可用，使用简单前向传播
            if self.FP is None:
                # 注意：这里我们需要调整参数顺序以匹配模型期望的参数
                # 根据DuDoNet++的forward方法，它期望 (Sma, Mp, Xma, mask)
                # 我们将 ma_img 作为 Sma, li_img 作为 Mp, ma_img 作为 Xma, mask 作为 mask
                result = self.net(ma_img, li_img, ma_img, mask)
                # DuDoNet++ 返回的是一个三元组 (Sino, sino2im, ImgCorr)
                # 我们只需要最后一个元素作为最终的重建图像
                if isinstance(result, tuple):
                    pr_img = result[-1]
                else:
                    pr_img = result
            else:
                # 原始处理流程
                Sma = self.FP(ma_img)
                Mp = self.FP(li_img)
                
                # 伪极坐标变换
                # 输入形状为 (Batch, Channel, Views, Detectors) -> (N, C, H, W)
                # 我们需要交换 H 和 W 维度
                Sma = Sma.permute(0, 1, 3, 2)
                Mp = Mp.permute(0, 1, 3, 2)
                
                result = self.net(Sma, Mp, ma_img, mask)
                # DuDoNet++ 返回的是一个三元组 (Sino, sino2im, ImgCorr)
                # 我们只需要最后一个元素作为最终的重建图像
                if isinstance(result, tuple):
                    pr_img = result[-1]
                else:
                    pr_img = result
                    
            psnr, ssim = self.compute_metrics(pr_img.clip(0,1), gt_img)
            
            pbar.set_postfix({
                'psnr': '%.2f' % psnr
            })
            pbar.update(1)
            
            val_log = {
                'psnr': psnr, 'ssim': ssim
            }
            self.logger.log_scalar_dict(val_log, training_stage='val')
        
        self.logger.log_scalar(force=True, log_type='epoch', training_stage='val')

    def compute_metrics(self, pr_img, gt_img, valid_mask=None, data_range=1):
        valid_mask = 1.0 if valid_mask is None else valid_mask
        rmse, psnr, ssim = compute_rec_metrics(pr_img * valid_mask, gt_img * valid_mask, data_range=data_range)
        return psnr, ssim

    def get_batched_data(self, data):
        ma_img, gt_img, li_img, mask = self.move_data_to_device([data[k] for k in ('ma_img', 'gt_img', 'li_img', 'mask')])
        return ma_img, gt_img, li_img, mask
    
    def train(self):
        self.net.train()
        pbar = tqdm.tqdm(self.train_loader, ncols=120, disable=self.opt.local_rank!=0)
        for i, data in enumerate(pbar):
            ma_img, gt_img, li_img, mask = self.get_batched_data(data)
            
            # 如果ODL不可用，使用简单前向传播
            if self.FP is None:
                # 注意：这里我们需要调整参数顺序以匹配模型期望的参数
                # 根据DuDoNet++的forward方法，它期望 (Sma, Mp, Xma, mask)
                # 我们将 ma_img 作为 Sma, li_img 作为 Mp, ma_img 作为 Xma, mask 作为 mask
                result = self.net(ma_img, li_img, ma_img, mask)
                # DuDoNet++ 返回的是一个三元组 (Sino, sino2im, ImgCorr)
                # 我们只需要最后一个元素作为最终的重建图像
                if isinstance(result, tuple):
                    pr_img = result[-1]
                else:
                    pr_img = result
            else:
                # 原始处理流程
                Sma = self.FP(ma_img)
                Mp = self.FP(li_img)
                
                # 伪极坐标变换
                # 输入形状为 (Batch, Channel, Views, Detectors) -> (N, C, H, W)
                # 我们需要交换 H 和 W 维度
                Sma = Sma.permute(0, 1, 3, 2)
                Mp = Mp.permute(0, 1, 3, 2)
                
                result = self.net(Sma, Mp, ma_img, mask)
                # DuDoNet++ 返回的是一个三元组 (Sino, sino2im, ImgCorr)
                # 我们只需要最后一个元素作为最终的重建图像
                if isinstance(result, tuple):
                    pr_img = result[-1]
                else:
                    pr_img = result
                
            loss = self.criterion(pr_img, gt_img)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            psnr, ssim = self.compute_metrics(pr_img.clip(0,1), gt_img)
            
            pbar.set_postfix({'loss': '%.2f' % (loss.item()), 'psnr': '%.2f' % psnr})
            pbar.update(1)
            
            self.logger.tick()
            iter_log = {'loss': loss, 'psnr': psnr, 'ssim': ssim}
            self.logger.log_scalar_dict(iter_log, training_stage='train')

        self.logger.log_scalar(force=True, log_type='epoch', training_stage='train')
