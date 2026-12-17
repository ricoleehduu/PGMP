import torch
import torch.nn as nn
import tqdm
import math
import os
import logging
import numpy as np
from datetime import datetime
import torch.distributed as dist
from .basic_mar_trainer import BasicMARTrainer
from networks.jit_mar import JiT_B_16_MAR, JiT_L_16_MAR
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio as psnr_func
from skimage.metrics import structural_similarity as ssim_func

class JiTMAR_Trainer(BasicMARTrainer):
    def __init__(self, opt, net):
        super().__init__(opt)  # 这行会设置 self.device 等基础属性
        self.net = net
        
        # 确保 device 属性存在
        if not hasattr(self, 'device'):
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Diffusion hyperparameters
        self.P_mean = getattr(opt, 'P_mean', -0.8)
        self.P_std = getattr(opt, 'P_std', 0.8)
        self.noise_scale = getattr(opt, 'noise_scale', 1.0)
        self.t_eps = getattr(opt, 't_eps', 5e-2)
        
        # Loss weights
        self.lambda_seg = getattr(opt, 'lambda_seg', 0.0)
        self.lambda_lpips = getattr(opt, 'lambda_lpips', 0.0)
        self.lambda_edge = getattr(opt, 'lambda_edge', 0.1)
        self.lambda_repa = getattr(opt, 'lambda_repa', 0.2)
        
        # Initialize LPIPS
        self.lpips_loss = None
        # try:
        #     import lpips
        #     self.lpips_loss = lpips.LPIPS(net='vgg').to(self.device)
        #     for param in self.lpips_loss.parameters():
        #         param.requires_grad = False
        #     print("LPIPS (VGG) initialized successfully.")
        # except ImportError:
        #     print("Warning: lpips library not installed. LPIPS loss will be skipped.")
        # except Exception as e:
        #     print(f"Warning: LPIPS initialization failed: {e}")

        # Initialize DINOv2 for REPA
        self.dino_encoder = None
        if self.lambda_repa > 0:
            self.init_dino_encoder()

        # 预定义 Sobel Kernel 以提高效率
        self.register_sobel_kernels()

        # 准备数据和日志
        self.prepare_dataset()
        # [优化] 将 prepare_logger 移到 init 中确保尽早初始化，或者在 fit 中调用均可
        # 这里保持 fit 中调用的逻辑不变
        
    def register_sobel_kernels(self):
        self.sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
    def init_dino_encoder(self):
        print("Initializing MedDINOv3 encoder for REPA (via ModelScope)...")
        try:
            # 1. 导入所需库
            from networks.vision_transformer import vit_base
            from modelscope import snapshot_download  # ModelScope下载工具
            import torch

            # 2. 通过 ModelScope 自动下载模型文件
            # 假设模型ID为 'lizhii/MedDINOv3-ViTB-16-CT-3M'
            model_id = 'lizhii/MedDINOv3-ViTB-16-CT-3M'
            print(f"Downloading model from ModelScope: {model_id}")
            
            # snapshot_download 会下载模型并返回本地缓存路径[citation:2][citation:4][citation:6]
            # revision 可以指定版本，例如 'master' 或 'v1.0.0'[citation:7]
            model_cache_dir = snapshot_download(model_id, revision='master')
            print(f"Model downloaded to cache: {model_cache_dir}")
            
            # 3. 构建checkpoint文件路径
            # 假设权重文件在缓存目录中，名称为 'model.pth'
            chkpt_path = f"{model_cache_dir}/model.pth"
            if not os.path.exists(chkpt_path):
                # 如果文件名不是 model.pth，可以尝试查找.pth文件
                pth_files = [f for f in os.listdir(model_cache_dir) if f.endswith('.pth')]
                if pth_files:
                    chkpt_path = f"{model_cache_dir}/{pth_files[0]}"
                else:
                    raise FileNotFoundError(f"No .pth file found in {model_cache_dir}")

            # 4. 初始化模型结构 (与之前代码一致，确保参数匹配)
            self.dino_encoder = vit_base(
                drop_path_rate=0.0, 
                layerscale_init=1.0e-05, 
                n_storage_tokens=4,
                qkv_bias=False, 
                mask_k_bias=True
            )

            # 5. 加载权重（权重处理逻辑保持不变）
            print(f"Loading checkpoint from {chkpt_path} ...")
            chkpt = torch.load(chkpt_path, map_location='cpu')
            
            if 'teacher' in chkpt:
                print("Found 'teacher' key in checkpoint.")
                state_dict = chkpt['teacher']
            else:
                print("Warning: 'teacher' key not found, assuming raw state_dict.")
                state_dict = chkpt

            new_state_dict = {}
            for k, v in state_dict.items():
                if 'ibot' in k or 'dino_head' in k:
                    continue
                new_k = k.replace('backbone.', '')
                new_state_dict[new_k] = v
            
            missing, unexpected = self.dino_encoder.load_state_dict(new_state_dict, strict=True)
            print(f"Weights loaded successfully. Missing: {len(missing)}, Unexpected: {len(unexpected)}")
            
            # 6. 设备与优化设置 (保持不变)
            self.dino_encoder.to(self.device)
            self.dino_encoder.eval()
            
            if self.device.type == 'cuda':
                self.dino_encoder = self.dino_encoder.to(memory_format=torch.channels_last)
            
            for param in self.dino_encoder.parameters():
                param.requires_grad = False
            
            print("MedDINOv3 encoder initialized and frozen via ModelScope.")
            
        except Exception as e:
            print(f"Warning: Failed to initialize MedDINOv3 via ModelScope: {e}")
            print("Traceback:")
            import traceback
            traceback.print_exc()
            self.dino_encoder = None

        

    def prepare_dataset(self):
        opt = self.opt
        from datasets.risemar_dataset import RiseMARDataset
        from configs import (PAIRED_META1, PAIRED_META2, PAIRED_META3,
                             UNPAIRED_META1, UNPAIRED_META2, UNPAIRED_META3, SEED)
        
        dataset_name = opt.dataset_name.lower()
        common_kwargs = dict(seed=SEED, min_hu=opt.min_hu, max_hu=opt.max_hu, 
                             num_train=opt.num_train, num_val=opt.num_val)
        train_kwargs = dict(flip_prob=opt.flip_prob, rot_prob=opt.rot_prob, mode='train')
        
        if dataset_name in ['dental', 'dental-dental']:
             self.train_dataset = RiseMARDataset(
                dental_json=PAIRED_META2, unpaired_json2=UNPAIRED_META2, **train_kwargs, **common_kwargs)
             self.val_dataset = RiseMARDataset(
                dental_json=PAIRED_META2, unpaired_json2=None, mode='val', **common_kwargs)
        else:
             pass

    def prepare_dataloader(self):
        opt = self.opt
        from torch.utils.data import DataLoader
        import torch.utils.data.distributed
        
        if self.single_gpu:
            self.train_loader = DataLoader(
                self.train_dataset, batch_size=opt.batch_size, num_workers=opt.num_workers,
                shuffle=True, drop_last=True, pin_memory=True)
            self.val_loader = DataLoader(self.val_dataset, batch_size=1, num_workers=opt.num_workers, shuffle=False)
        else:
            train_sampler = torch.utils.data.distributed.DistributedSampler(self.train_dataset)
            self.train_loader = DataLoader(
                self.train_dataset, batch_size=opt.batch_size, num_workers=opt.num_workers,
                sampler=train_sampler, drop_last=True, pin_memory=True)
            val_sampler = torch.utils.data.distributed.DistributedSampler(self.val_dataset, shuffle=False)
            self.val_loader = DataLoader(self.val_dataset, batch_size=1, num_workers=opt.num_workers, sampler=val_sampler)

    def prepare_logger(self):
        """
        初始化 Tensorboard/WandB 以及 本地文本日志(Text Logger)
        """
        opt = self.opt
        from utilities.logger import LongziliLogger
        
        # 1. 原有的 Tensorboard/WandB Logger
        self.logger = LongziliLogger(
            log_name = str(opt.tensorboard_dir),
            project_name = opt.wandb_project,
            config_opt = opt,
            checkpoint_root_path = opt.checkpoint_root,
            tensorboard_root_path = opt.tensorboard_root,
            wandb_root_path = opt.wandb_root,
            use_wandb = opt.use_wandb,
            log_interval = opt.log_interval)

        # 2. [新增] 本地文本日志配置 (logging to file)
        # 只有 rank 0 进程负责写日志，避免多进程写入冲突
        if self.single_gpu or (hasattr(opt, 'local_rank') and opt.local_rank == 0):
            # 创建日志目录
            log_dir = os.path.join(opt.checkpoint_root, opt.checkpoint_dir)
            os.makedirs(log_dir, exist_ok=True)
            
            # 使用时间戳防止覆盖
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.log_txt_path = os.path.join(log_dir, f'train_log_{timestamp}.txt')
            
            # 配置 Python logger
            self.txt_logger = logging.getLogger("JiT_Trainer")
            self.txt_logger.setLevel(logging.INFO)
            self.txt_logger.handlers = [] # 清空原有handler防止重复
            
            # File Handler
            fh = logging.FileHandler(self.log_txt_path, mode='w')
            fh.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
            self.txt_logger.addHandler(fh)
            
            print(f"[Info] Local log file created at: {self.log_txt_path}")
        else:
            self.txt_logger = None

    def prepare_model(self):
        print(f"Debug: self.single_gpu={self.single_gpu}, self.multigpu={self.multigpu}")
        self.net.to(self.device)
        
        if self.multigpu and torch.cuda.device_count() > 1:
            print("Debug: Using DistributedDataParallel")
            self.net = nn.parallel.DistributedDataParallel(
                self.net, 
                device_ids=[self.opt.local_rank],
                output_device=self.opt.local_rank,
                find_unused_parameters=False 
            )
        else:
            print("Debug: Not using DistributedDataParallel")
            
        self.optimizer = self.get_optimizer(self.net.parameters(), 'adamw', lr=self.opt.lr, weight_decay=0.0)
        
        if hasattr(self.opt, 'resume') and self.opt.resume:
            self.resume()
            
    def get_batched_data(self, data):
        ma_img = data['ma_img'].to(self.device)
        gt_img = data['gt_img'].to(self.device)
        
        if 'tooth_mask' in data:
            tooth_mask = data['tooth_mask'].to(self.device)
            # 强制二值化
            tooth_mask = (tooth_mask > 0).float()
            if tooth_mask.dim() == 3:
                tooth_mask = tooth_mask.unsqueeze(1)
        else:
            tooth_mask = None
            
        return ma_img, gt_img, tooth_mask

    def sample_t(self, n, device):
        z = torch.randn(n, device=device) * self.P_std + self.P_mean
        return torch.sigmoid(z)

    def fit(self):
        opt = self.opt
        
        self.prepare_model()
        self.prepare_dataloader()
        self.prepare_logger()

        if opt.load_net: self.load_net()
        if opt.load_opt: self.load_opt()
            
        for epoch in range(self.epoch, opt.epochs):
            self.epoch = epoch
            self.train_one_epoch()
            
            if (epoch + 1) % opt.save_epochs == 0:
                self.validate()
                self.save_net(name=f'e{epoch}')
                self.save_opt(name=f'e{epoch}')
                
        print("Training completed.")
        
    def train_one_epoch(self):
        opt = self.opt
        self.net.train()
        
        if not self.single_gpu:
            self.train_loader.sampler.set_epoch(self.epoch)
            
        # 仅在 rank 0 打印开始信息
        if self.single_gpu or opt.local_rank == 0:
            start_msg = f"Starting epoch {self.epoch} with {len(self.train_loader)} batches"
            print(start_msg)
            if self.txt_logger: self.txt_logger.info(start_msg)
        
        # 定义进度条
        pbar = tqdm.tqdm(self.train_loader, disable=not opt.use_tqdm, 
                         desc=f'Epoch {self.epoch}/{opt.epochs}')
                        
        for i, data in enumerate(pbar):
            ma_img, gt_img, tooth_mask = self.get_batched_data(data)
            loss, loss_dict = self.compute_loss(ma_img, gt_img, tooth_mask)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            if i % opt.log_interval == 0:
                # 1. 记录到 Tensorboard/WandB
                log_dict = {
                    'loss': loss.item(),
                    'lr': self.optimizer.param_groups[0]['lr']
                }
                log_dict.update(loss_dict)
                self.logger.log_scalar_dict(log_dict, training_stage='train')
                
                # 2. 构建详细的 Log 字符串
                msg_items = [f"[{self.epoch}/{opt.epochs}][{i}/{len(self.train_loader)}]"]
                msg_items.append(f"Total: {loss.item():.5f}")
                
                if 'flow_loss' in loss_dict: msg_items.append(f"Flow: {loss_dict['flow_loss']:.5f}")
                if 'seg_loss' in loss_dict: msg_items.append(f"Seg: {loss_dict['seg_loss']:.5f}")
                if 'edge_loss' in loss_dict and loss_dict['edge_loss'] > 0: 
                    msg_items.append(f"Edge: {loss_dict['edge_loss']:.5f}")
                if 'repa_loss' in loss_dict:
                    msg_items.append(f"REPA: {loss_dict['repa_loss']:.5f}")
                if 'lpips_loss' in loss_dict and loss_dict['lpips_loss'] > 0:
                    msg_items.append(f"LPIPS: {loss_dict['lpips_loss']:.5f}")
                
                full_msg = " | ".join(msg_items)
                
                # 3. 使用 pbar.write 打印到控制台
                pbar.write(full_msg)
                
                # 4. 写入本地日志文件
                if self.txt_logger:
                    self.txt_logger.info(full_msg)
                
                # 5. 更新进度条
                pbar.set_description(f"Ep {self.epoch} | Loss {loss.item():.4f}")
                
        if self.single_gpu or opt.local_rank == 0:
            end_msg = f"Completed epoch {self.epoch}"
            print(end_msg)
            if self.txt_logger: self.txt_logger.info(end_msg)
        
    def compute_loss(self, ma_img, gt_img, tooth_mask=None):
        t = self.sample_t(ma_img.shape[0], ma_img.device)
        if t.dim() == 0: t = t.unsqueeze(0)
        t_expand = t.view(-1, 1, 1, 1)
        
        epsilon = torch.randn_like(gt_img)
        z_t = t_expand * gt_img + (1 - t_expand) * epsilon
        t_input = t.view(-1)

        # Forward
        repa_idx = 6 if (self.lambda_repa > 0 and self.dino_encoder is not None) else None
        
        # 强制开启 return_seg 以便计算 loss
        return_seg = True 
        ret = self.net(z_t, t_input, ma_img, return_seg=return_seg, repa_layer_idx=repa_idx)
        
        x_pred = ret
        mask_logits = None
        jit_features = None
        
        # 解析返回值
        if isinstance(ret, tuple):
            x_pred = ret[0]
            current_idx = 1
            if return_seg:
                mask_logits = ret[current_idx]
                current_idx += 1
            if repa_idx is not None: # 如果启用了 REPA，才会有 features 返回
                jit_features = ret[current_idx]

        # Flow Loss
        v_target = gt_img - epsilon
        denom = torch.clamp(1 - t_expand, min=0.05)
        v_pred = (x_pred - z_t) / denom
        flow_loss = F.mse_loss(v_pred, v_target)
        
        total_loss = flow_loss
        loss_dict = {'flow_loss': flow_loss.item()}

        # Seg Loss
        if mask_logits is not None and tooth_mask is not None:
            bce_loss = F.binary_cross_entropy_with_logits(mask_logits, tooth_mask)
            pred_prob = torch.sigmoid(mask_logits)
            intersection = (pred_prob * tooth_mask).sum(dim=(1, 2, 3))
            union = pred_prob.sum(dim=(1, 2, 3)) + tooth_mask.sum(dim=(1, 2, 3))
            dice_loss = 1 - (2. * intersection + 1e-5) / (union + 1e-5)
            dice_loss = dice_loss.mean()
            
            seg_loss = bce_loss + dice_loss
            total_loss += self.lambda_seg * seg_loss
            loss_dict['seg_loss'] = seg_loss.item()

        # ROI Edge Loss (Structure Preserving)
        if self.lambda_edge > 0 and tooth_mask is not None:
            # 这里的 tooth_mask 现在是边缘图 (Edge Map)
            edge_loss = self.calculate_roi_edge_loss(x_pred, gt_img, tooth_mask)
            total_loss += self.lambda_edge * edge_loss
            loss_dict['edge_loss'] = edge_loss.item()

        # LPIPS Loss
        if self.lpips_loss is not None and self.lambda_lpips > 0:
            x_pred_norm = torch.clamp(x_pred, 0, 1) * 2 - 1
            gt_img_norm = torch.clamp(gt_img, 0, 1) * 2 - 1
            if x_pred_norm.shape[1] == 1:
                x_pred_norm = x_pred_norm.repeat(1, 3, 1, 1)
                gt_img_norm = gt_img_norm.repeat(1, 3, 1, 1)
            
            lpips_val = self.lpips_loss(x_pred_norm, gt_img_norm).mean()
            total_loss += self.lambda_lpips * lpips_val
            loss_dict['lpips_loss'] = lpips_val.item()
            
        # REPA Loss
        if repa_idx is not None and jit_features is not None:
            repa_loss = self.calculate_repa_loss(gt_img, jit_features)
            total_loss += self.lambda_repa * repa_loss
            loss_dict['repa_loss'] = repa_loss.item()
        
        return total_loss, loss_dict

    # def calculate_repa_loss(self, gt_img, jit_features):
    #     """
    #     Compute REPA loss between DINO features and JiT features.
    #     Adapted for HuggingFace/ModelScope DINOv2 API.
    #     """
    #     # 1. Preprocess gt_img for DINO
    #     img_dino = gt_img.repeat(1, 3, 1, 1) # [B, 3, H, W]

    #     # 确保输入在 [0, 1] 之间
    #     if img_dino.min() < 0:
    #         img_dino = (img_dino + 1) * 0.5
        
    #     # Normalize (ImageNet mean/std)
    #     mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
    #     std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
    #     img_dino = (img_dino - mean) / std
        
    #     # 2. Get DINO features (修复部分)
    #     with torch.no_grad():
    #         # [Fix] Use forward_features for local MedDINOv3 and extract patch tokens directly
    #         outputs = self.dino_encoder.forward_features(img_dino)
            
    #         # Local implementation returns a dict with 'x_norm_patchtokens'
    #         # This already excludes CLS token, so we use it directly as z_dino
    #         z_dino = outputs["x_norm_patchtokens"]
            
    #         # full_tokens = outputs.last_hidden_state
    #         # z_dino = full_tokens[:, 1:, :] 
            
    #     # 3. Get JiT features
    #     z_jit = jit_features 
        
    #     # 4. Align dimensions (Interpolation)
    #     B, N_dino, D_dino = z_dino.shape
    #     B, N_jit, D_jit = z_jit.shape
        
    #     # 动态计算 DINO 的空间维度 (因为输入 512 可能不能被 14 整除)
    #     H_dino = int(N_dino ** 0.5)
    #     W_dino = H_dino
        
    #     # 简单的完整性检查
    #     if H_dino * W_dino != N_dino:
    #         # 如果不是正方形 (例如输入长宽不等)，这里可能需要更复杂的逻辑
    #         # 但既然我们输入是 512x512，应该是正方形。
    #         # DINOv2 Base Patch=14, 512//14 = 36, 36*36=1296 tokens
    #         # 如果这里报错，说明 tokens 数量不对
    #         print(f"[Warning] DINO tokens {N_dino} is not a perfect square. Reshaping might fail.")
        
    #     # 计算 JiT 的空间维度 (通常是 32x32 = 1024)
    #     H_jit = W_jit = int(N_jit ** 0.5)
        
    #     # Reshape DINO features
    #     z_dino = z_dino.permute(0, 2, 1).reshape(B, D_dino, H_dino, W_dino)
    #     z_jit = z_jit.permute(0, 2, 1).reshape(B, D_jit, H_jit, W_jit)
        
    #     # Interpolate DINO to match JiT spatial size
    #     # 因为 DINO Patch=14 (36x36), JiT Patch=16 (32x32)，尺寸不一致，必须插值
    #     z_dino_interp = F.interpolate(z_dino, size=(H_jit, W_jit), mode='bicubic', align_corners=False)
        
    #     # 5. Compute Projection Loss (Negative Cosine Similarity)
    #     z_dino_flat = z_dino_interp.flatten(2).transpose(1, 2) # [B, N_jit, D]
    #     z_jit_flat = z_jit.flatten(2).transpose(1, 2) # [B, N_jit, D]
        
    #     z_dino_norm = F.normalize(z_dino_flat, dim=-1)
    #     z_jit_norm = F.normalize(z_jit_flat, dim=-1)
        
    #     # Loss = 1 - Cosine Similarity (范围 0~2，目标 0)
    #     # 你的代码里如果是 -sum mean，那就是范围 -1~0，也可以。这里保持你之前的逻辑或改为 1-cos
    #     # 建议使用 1 - cos 以保证 loss > 0，便于打印日志
    #     cosine_sim = (z_dino_norm * z_jit_norm).sum(dim=-1).mean()
    #     proj_loss = 1 - cosine_sim
        
    #     return proj_loss
    
    def calculate_repa_loss(self, gt_img, jit_features):
        """
        Compute iREPA loss: 
        1. Extract DINOv2 features.
        2. Apply Spatial Normalization (Key improvement from iREPA).
        3. Interpolate to match JiT resolution.
        4. Compute Cosine Distance Loss.
        """
        # ================================
        # 1. 图像预处理 (Pixel Level)
        # ================================
        # gt_img: [B, 1, H, W] -> [B, 3, H, W]
        img_dino = gt_img.repeat(1, 3, 1, 1)

        # 确保范围 [0, 1]
        if img_dino.min() < 0:
            img_dino = (img_dino + 1) * 0.5
        
        # ImageNet 归一化
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        img_dino = (img_dino - mean) / std
        
        # ================================
        # 2. 提取 DINO 特征
        # ================================
        with torch.no_grad():
            # 使用 forward_features 提取 patch tokens
            outputs = self.dino_encoder.forward_features(img_dino)
            
            # z_dino shape: [B, N_dino, D_dino]
            # 例如: [16, 1369, 768] (如果输入是 518x518, patch=14)
            z_dino = outputs["x_norm_patchtokens"]

        # ================================
        # 3. [iREPA 核心] 空间归一化 (Feature Level)
        # ================================
        # 论文指出：去除特征中的全局均值，增强局部空间对比度
        # 计算空间维度 (dim=1) 的均值和方差
        gamma = 0.6  # 论文推荐 gamma 在 0.6 到 0.8 之间
        eps = 1e-6
        
        feat_mean = z_dino.mean(dim=1, keepdim=True)
        feat_std = z_dino.std(dim=1, keepdim=True)
        
        # 应用归一化
        z_dino = (z_dino - gamma * feat_mean) / (feat_std + eps)

        # ================================
        # 4. 获取 JiT 特征 (Student)
        # ================================
        z_jit = jit_features 
        
        # ================================
        # 5. 维度对齐 (Interpolation)
        # ================================
        B, N_dino, D_dino = z_dino.shape
        B, N_jit, D_jit = z_jit.shape
        
        # 计算 DINO 的 H, W
        # 注意：DINOv2 patch_size=14。
        # 如果输入 512x512, 512/14=36.57 (非整数)。
        # 为了安全，通常建议输入 resize 到 518 (37*14) 或者接受非正方形
        H_dino = int(N_dino ** 0.5)
        W_dino = N_dino // H_dino 
        
        if H_dino * W_dino != N_dino:
             # 兜底逻辑：如果无法完美 Reshape，尝试强制正方形(可能报错)
             H_dino = W_dino = int(N_dino ** 0.5)

        # 计算 JiT 的 H, W (通常 512/16 = 32)
        H_jit = int(N_jit ** 0.5)
        W_jit = N_jit // H_jit

        # Reshape 为图片格式 [B, D, H, W] 以便插值
        z_dino = z_dino.permute(0, 2, 1).reshape(B, D_dino, H_dino, W_dino)
        
        # [Conv Projector 注意] 
        # 如果你在 jit_mar.py 用了 ConvProjector，z_jit 已经是 [B, L, D]
        # 如果你这里需要把 z_jit 也 reshape (为了对称性检查)，可以做，但计算 Loss 不需要 reshape z_jit
        # 我们只需要把 z_dino 插值成 z_jit 的形状即可
        
        # 插值 DINO 特征图到 JiT 的分辨率 (例如 37x37 -> 32x32)
        z_dino_interp = F.interpolate(z_dino, size=(H_jit, W_jit), mode='bicubic', align_corners=False)
        
        # ================================
        # 6. 计算 Loss (Cosine Distance)
        # ================================
        # 展平回 Sequence: [B, D, H, W] -> [B, L, D]
        z_dino_flat = z_dino_interp.flatten(2).transpose(1, 2) 
        
        # L2 Normalize
        z_dino_norm = F.normalize(z_dino_flat, dim=-1)
        z_jit_norm = F.normalize(z_jit, dim=-1)
        
        # Compute Loss: 1 - CosineSimilarity
        # 范围 [0, 2], 越接近 0 越好
        cosine_sim = (z_dino_norm * z_jit_norm).sum(dim=-1).mean()
        proj_loss = 1.0 - cosine_sim
        
        return proj_loss
    
    def calculate_roi_edge_loss(self, pred, target, roi_mask):
        # 1. 下采样 (加速计算)
        scale = 0.5
        pred_small = F.interpolate(pred, scale_factor=scale, mode='bilinear', align_corners=False)
        target_small = F.interpolate(target, scale_factor=scale, mode='bilinear', align_corners=False)
        mask_small = F.interpolate(roi_mask, scale_factor=scale, mode='nearest')
        
        # 2. 对 Mask 进行稍微的膨胀 (Dilation)
        dilated_mask = F.max_pool2d(mask_small, kernel_size=3, stride=1, padding=1)
        
        # 3. 计算 Sobel 梯度
        if self.sobel_x.device != pred.device:
            self.sobel_x = self.sobel_x.to(pred.device)
            self.sobel_y = self.sobel_y.to(pred.device)

        pred_gx = F.conv2d(pred_small, self.sobel_x, padding=1)
        pred_gy = F.conv2d(pred_small, self.sobel_y, padding=1)
        target_gx = F.conv2d(target_small, self.sobel_x, padding=1)
        target_gy = F.conv2d(target_small, self.sobel_y, padding=1)
        
        pred_grad = torch.sqrt(pred_gx**2 + pred_gy**2 + 1e-6)
        target_grad = torch.sqrt(target_gx**2 + target_gy**2 + 1e-6)
        
        # 4. [关键] Masked L1 Loss
        diff = torch.abs(pred_grad - target_grad)
        loss = (diff * dilated_mask).sum() / (dilated_mask.sum() + 1e-6)
        
        return loss
        
    def calculate_metrics(self, pred, target):
        """
        计算 PSNR 和 SSIM
        pred, target: (B, C, H, W) Tensor, range [0, 1]
        """
        # 转为 numpy
        pred_np = pred.detach().cpu().numpy()
        target_np = target.detach().cpu().numpy()
        
        # 确保 range [0, 1]
        pred_np = np.clip(pred_np, 0, 1)
        target_np = np.clip(target_np, 0, 1)
        
        psnr_vals = []
        ssim_vals = []
        
        for i in range(pred_np.shape[0]):
            # 假设单通道 (H, W)
            p = pred_np[i, 0]
            t = target_np[i, 0]
            
            psnr = psnr_func(t, p, data_range=1.0)
            ssim = ssim_func(t, p, data_range=1.0)
            
            psnr_vals.append(psnr)
            ssim_vals.append(ssim)
            
        return np.mean(psnr_vals), np.mean(ssim_vals)

    def validate(self):
        self.net.eval()
        val_losses = []
        psnr_list = []
        ssim_list = []
        
        # Rank 0 负责打印日志
        if self.single_gpu or self.opt.local_rank == 0:
            print("Starting validation...")
        
        with torch.no_grad():
            for i, data in enumerate(self.val_loader):
                ma_img, gt_img, tooth_mask = self.get_batched_data(data)
                
                # 计算验证 Loss (包含所有子 loss)
                loss, _ = self.compute_loss(ma_img, gt_img, tooth_mask=tooth_mask)
                val_losses.append(loss.item())
                
                # 生成图像并计算指标 (为了速度，可能只在部分 batch 上做，或者全做)
                # 这里我们对每个 batch 都做生成，然后算指标
                # 注意：生成过程比较慢 (50步 ODE)，如果验证集很大，建议抽样验证
                # 比如只验证前 50 个 batch
                if i < 50: 
                    # 生成预测图 (denoised)
                    pred_img = self.generate(ma_img)
                    
                    # 计算指标
                    psnr, ssim = self.calculate_metrics(pred_img, gt_img)
                    psnr_list.append(psnr)
                    ssim_list.append(ssim)
                
        avg_loss = sum(val_losses) / len(val_losses)
        avg_psnr = sum(psnr_list) / len(psnr_list) if psnr_list else 0.0
        avg_ssim = sum(ssim_list) / len(ssim_list) if ssim_list else 0.0
        
        if self.single_gpu or self.opt.local_rank == 0:
            msg = f"Validation - Epoch {self.epoch}: Loss={avg_loss:.4f} | PSNR={avg_psnr:.2f} | SSIM={avg_ssim:.4f}"
            print(msg)
            if self.txt_logger: self.txt_logger.info(msg)
            
            # Log to Tensorboard
            self.logger.log_scalar('val/loss', avg_loss, training_stage='val')
            self.logger.log_scalar('val/psnr', avg_psnr, training_stage='val')
            self.logger.log_scalar('val/ssim', avg_ssim, training_stage='val')
        
    def generate(self, ma_img):
        self.net.eval()
        with torch.no_grad():
            B = ma_img.shape[0]
            device = ma_img.device
            
            # 1. 初始化: 从纯噪声开始 (t=0)
            z = torch.randn_like(ma_img)
            
            # 2. 定义时间步
            num_steps = 50
            dt = 1.0 / num_steps
            
            # 3. ODE 求解 (Euler Method)
            for i in range(num_steps):
                t_val = i / num_steps
                t_tensor = torch.full((B,), t_val, device=device)
                
                # 注意：推理时我们不需要 Segmentation，所以 return_seg=False (默认)
                # REPA feature 也不需要
                x_pred = self.net(z, t_tensor, ma_img)
                
                denom = max(1 - t_val, 1e-5)
                v_pred = (x_pred - z) / denom
                
                z = z + v_pred * dt
                
            return z