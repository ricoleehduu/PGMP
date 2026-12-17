from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from utilities.logger import LongziliLogger
from datetime import datetime
import os
import logging
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr_func
from skimage.metrics import structural_similarity as ssim_func
from utilities.utils import *
def init_dino_encoder(self, model_type="dinov3"):
    print("Initializing DINOv2 encoder for REPA...")
    try:
        from modelscope import AutoModel # Import inside the function to handle cases where modelscope is not installed

        # Load the model from ModelScope
        # The model name 'facebook/dinov2-base' should correspond to the correct DINOv2 base model
        # Verify this name against ModelScope documentation if needed
        self.dino_encoder = AutoModel.from_pretrained('facebook/dinov2-base') #.encoder
        
        self.dino_encoder.to(self.device)
        self.dino_encoder.eval()
        
        # 内存格式优化 (Channels Last)
        if self.device.type == 'cuda':
            self.dino_encoder = self.dino_encoder.to(memory_format=torch.channels_last)
        
        for param in self.dino_encoder.parameters():
            param.requires_grad = False
        
        print("DINOv2 encoder initialized successfully from local weights.")
        
    except Exception as e:
        print(f"Warning: Failed to initialize DINOv2: {e}")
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
    