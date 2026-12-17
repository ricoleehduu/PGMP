import argparse
import torch
import torch.distributed as dist
import os
import sys

from utilities.misc import fix_seed

# --- Networks ---
from networks.mar import RiseMARNet
from networks.cqa import CQA, CQACLIP, CQAVGG
from networks.acdnet import ACDNet
from networks.semimar import ADN as SemiMARNet
from networks.dudonetpp import DuDoNetpp
from networks.ududonet import UDuDoNet
from networks.cnnmar import CNNMARNet
from networks.jit_mar import JiT_B_16_MAR, JiT_L_16_MAR
from networks.jit_mar_dit import JiT_B_16_MAR_Dit, JiT_L_16_MAR_Dit
# [新增] DuDo-JiT
from networks.dudo_jit import DuDoJiT_B_16, DuDoJiT_L_16
from networks.oscnet import OSCNet


# --- Trainers ---
from trainers.cqa_trainer import CQATrainer
from trainers.risemar_trainer import RiseMARTrainer
from trainers.supervised_trainer import SupervisedMARTrainer
from trainers.acdnet_trainer import ACDNetTrainer
from trainers.semimar_trainer import SemiMARTrainer
from trainers.dudonetpp_trainer import DuDoNetppTrainer
from trainers.ududonet_trainer import UDuDoNetTrainer
from trainers.cnnmar_trainer import CNNMARTrainer
from trainers.jit_trainer import JiTMAR_Trainer
from trainers.jit_trainer_dit import JiTMAR_Trainer_Dit
# [新增] DuDo-JiT Trainer
from trainers.dudo_jit_trainer import DuDoJiT_Trainer
from trainers.oscnet_trainer import OSCNetTrainer
from networks.dudodp_mar import DuDoDpMAR
from trainers.dudodp_mar_trainer import DuDoDpMARTrainer



# [新增] JiT I2I
from networks.jit_i2i import JiT_I2I_B_16, JiT_I2I_L_16
from trainers.jit_i2i_trainer import JiT_I2I_Trainer

WANDB_KEY = ''
SEED = 42

def get_parser():
    parser = argparse.ArgumentParser(description='MAIN FUNCTION PARSER')
    # logging interval by iter
    parser.add_argument('--log_interval', type=int, default=500, help='logging interval by iteration')
    # tensorboard
    parser.add_argument('--use_tensorboard', action='store_true', default=False,)
    parser.add_argument('--tensorboard_root', type=str, default='', help='root path of tensorboard, project path')
    parser.add_argument('--tensorboard_dir', type=str, default='', help='detail folder of tensorboard')
    # wandb config
    parser.add_argument('--use_wandb', action='store_true', default=False)
    parser.add_argument('--wandb_key', default=WANDB_KEY, type=str)
    parser.add_argument('--wandb_project', type=str, default='RISEMAR')
    parser.add_argument('--wandb_root', type=str, default='')
    parser.add_argument('--wandb_dir', type=str, default='')
    # tqdm config
    parser.add_argument('--use_tqdm', action='store_true', default=False)

    # DDP
    parser.add_argument('--local-rank', type=int, default=-1, help='node rank for torch distributed training')
    parser.add_argument('--local_rank', type=int, default=-1, help='node rank for torch distributed training')
    
    # data_path
    parser.add_argument('--img_size', default=512, nargs='+', type=int, help='combined image size')
    parser.add_argument('--crop_size', default=128, nargs='+', type=int, help='crop size for medical volume cropping.')
    parser.add_argument('--patch_size', default=16, nargs='+', type=int, help='patch size for patchfied training.')

    # dataset
    parser.add_argument('--dataset_name', default='deepl', type=str, help='name of the dataset')
    parser.add_argument('--num_train', default=10000, type=float, help='number/ratio of training examples')
    parser.add_argument('--num_val', default=1000, type=float, help='number/ratio of validation examples')

    # dataloader
    parser.add_argument('--batch_size', default=4, type=int, help='batch size')
    parser.add_argument('--num_workers', default=4, type=int, help='dataloader num_workers')
    parser.add_argument('--drop_last', default=False, action='store_true', help='dataloader droplast')
    
    # optimizer
    parser.add_argument('--accum_steps', default=1, type=int)
    parser.add_argument('--optimizer', default='adam', type=str, help='name of the optimizer')
    parser.add_argument('--lr', default=1e-3, type=float, help='initial learning rate')     
    parser.add_argument('--beta1', default=0.5, type=float, help='Adam beta1')     
    parser.add_argument('--beta2', default=0.999, type=float, help='Adam beta2')
    parser.add_argument('--momentum', default=0.9, type=float, help='momentum for SGD optimizer')
    parser.add_argument('--weight_decay', default=1e-4, type=float, help='weight decay for optimizer')
    parser.add_argument('--epochs', default=60, type=int, help='number of training epochs')
    parser.add_argument('--warmup_steps', default=10, type=int, help='number of epochs for warmup')
    parser.add_argument('--clip_grad', default=-1, type=float, help='clipped value of gradient.')
    
    # scheduler
    parser.add_argument('--scheduler', default='', type=str, help='name of the scheduler')
    parser.add_argument('--step_size', default=10, type=int, help='step size for StepLR')
    parser.add_argument('--milestones', nargs='+', type=int, help='milestones for MultiStepLR')
    parser.add_argument('--step_gamma', default=0.5, type=float, help='learning rate reduction factor')
    parser.add_argument('--min_lr', default=0., type=float)
    
    # checkpath && resume training
    parser.add_argument('--checkpoint_root', type=str, default='', help='where to save the checkpoint')
    parser.add_argument('--checkpoint_dir', type=str, default='test', help='detail folder of checkpoint')
    parser.add_argument('--save_epochs', default=1, type=int, help='interval of epochs for saving checkpoints')
    parser.add_argument('--save_net_only', default=False, type=bool, help='only save the network param')
    parser.add_argument('--load_net', default=False, action='store_true', help='load network param or not')
    parser.add_argument('--load_opt', default=False, action='store_true', help='load optimizer and scheduler or not')
    parser.add_argument('--net_checkpath', default='', type=str, help='checkpoint path for network param')
    parser.add_argument('--opt_checkpath', default='', type=str, help='checkpoint path for optimizer and scheduler param')
    parser.add_argument('--log_images', default=False, action='store_true')
    parser.add_argument('--resume', default=False, action='store_true', help='resume training from checkpoints')

    # network hyper args
    parser.add_argument('--spatial_dims', default=3, type=int, help='spatial dimension of input data (2D/3D)')
    parser.add_argument('--loss_type_list', nargs='+', default='', type=str, help='loss functions list')
    parser.add_argument('--net_name', default='', type=str, help='name of the network') 
    parser.add_argument('--net_dict', default="{}", type=str, help='dictionary specifying network architecture.')
    
    # EMA
    parser.add_argument('--ema_momentum', default=0.999, type=float)
    
    # CT setting
    parser.add_argument('--min_hu', default=-1024, type=int)
    parser.add_argument('--max_hu', default=3072, type=int)
    parser.add_argument('--flip_prob', default=0, type=float, help='probability of random flip')
    parser.add_argument('--rot_prob', default=0, type=float, help='probability of random rotation')

    # SemiMAR
    parser.add_argument('--loss_factor2', default=0, type=float, help='')
    parser.add_argument('--qua_thres', default=7, type=float, help='')
    parser.add_argument('--qua_thres2', default=10, type=float, help='')

    # [新增] DuDo-JiT Specific Args
    parser.add_argument('--lambda_aux', default=0.5, type=float, help='DuDoNet auxiliary loss weight')
    parser.add_argument('--lambda_repa', default=0.2, type=float, help='REPA loss weight')
    
    # [保留] JiT-Seg Specific Args (如果需要兼容)
    parser.add_argument('--lambda_seg', default=0.0, type=float, help='Segmentation loss weight')
    parser.add_argument('--lambda_edge', default=0.0, type=float, help='Edge loss weight')
    parser.add_argument('--lambda_lpips', default=0.0, type=float, help='Segmentation loss weight')
    parser.add_argument('--lambda_freq', default=0.0, type=float, help='Edge loss weight')
    
    # [新增] OSCNet Specific Args
    parser.add_argument('--Xl2', default=1.0, type=float, help='OSCNet L2 weight for image')
    parser.add_argument('--Xl1', default=5e-4, type=float, help='OSCNet L1 weight for image')
    parser.add_argument('--Al1', default=5e-4, type=float, help='OSCNet L1 weight for artifact')
    
    return parser

def main(opt):
    net_name = opt.net_name
    
    # === 分布式环境初始化 ===
    if opt.local_rank != -1:
        dist.init_process_group(backend='nccl', init_method='env://')
        torch.cuda.set_device(opt.local_rank)
        if opt.local_rank == 0:
            print(f"[Init] DDP initialized. World size: {dist.get_world_size()}")
    # ===============================

    print('torch.__version__: ', torch.__version__)
    print('Network name: ', net_name)
    print('Random seed: ', SEED)

    # Fix random seed 
    fix_seed(SEED)
    
    # Select networks
    if net_name in ['supervised', 'risemar']:
        net_dict = dict(in_channels=1, out_channels=1, base_channels=64, norm_type='INSTANCE', act_type='RELU')
        net_dict.update(eval(opt.net_dict))
        net = RiseMARNet(**net_dict)
    elif net_name == 'cqa':
        net_dict = dict(
            in_channels=1, out_channels=10, drop_path_rates=0.1, prompt_dim=-1, 
            use_rope=True, block_kwargs={'norm_type':'INSTANCE'})
        net_dict.update(eval(opt.net_dict))
        net = CQA(**net_dict)
    elif net_name == 'cqaclip':
        net_dict = dict(out_channels=10)
        net_dict.update(eval(opt.net_dict))
        net = CQACLIP(**net_dict)
    elif net_name == 'cqavgg':
        net_dict = dict(out_channels=10)
        net_dict.update(eval(opt.net_dict))
        net = CQAVGG(**net_dict)
    elif net_name == 'acdnet':
        net_dict = dict(in_channels=1, out_channels=1, base_channels=32)
        net_dict.update(eval(opt.net_dict))
        net = ACDNet(**net_dict)
    elif net_name == 'semimar':
        net_dict = dict(in_channels=1, out_channels=1)
        net_dict.update(eval(opt.net_dict))
        net = SemiMARNet(**net_dict)
    elif net_name == 'dudonetpp':
        net_dict = dict(in_channels=1, out_channels=1)
        net_dict.update(eval(opt.net_dict))
        net = DuDoNetpp(**net_dict)
    elif net_name == 'ududonet':
        net_dict = dict(in_channels=1, out_channels=1)
        net_dict.update(eval(opt.net_dict))
        net = UDuDoNet(**net_dict)
    elif net_name == 'cnnmar':
        net_dict = dict(in_channels=1, out_channels=1)
        net_dict.update(eval(opt.net_dict))
        net = CNNMARNet(**net_dict)
    elif net_name == 'oscnet':
        net_dict = dict()
        net_dict.update(eval(opt.net_dict))
        net = OSCNet(**net_dict)
    elif net_name == 'dudodp_mar':
        net_dict = dict(in_channels=1, input_size=512)
        net_dict.update(eval(opt.net_dict))
        net = DuDoDpMAR(**net_dict)
        
    # --- JiT Family ---
    elif net_name in ['jit_b_16', 'jit_l_16']:
        net_dict = dict(in_channels=1, input_size=512)
        user_net_dict = eval(opt.net_dict)
        if 'patch_size' in user_net_dict: user_net_dict.pop('patch_size')
        if 'in_chans' in user_net_dict: user_net_dict['in_channels'] = user_net_dict.pop('in_chans')
        net_dict.update(user_net_dict)
        if net_name == 'jit_b_16':
            net = JiT_B_16_MAR(**net_dict)
        else:
            net = JiT_L_16_MAR(**net_dict)
            
    # --- [新增] DuDo-JiT Family ---
    elif net_name in ['dudo_jit_b_16', 'dudo_jit_l_16']:
        # 默认输入尺寸设为 512 以匹配 DuDoNet 物理配置
        net_dict = dict(in_channels=1, input_size=512) 
        user_net_dict = eval(opt.net_dict)
        # 清理不兼容参数
        if 'patch_size' in user_net_dict: user_net_dict.pop('patch_size')
        if 'in_chans' in user_net_dict: user_net_dict['in_channels'] = user_net_dict.pop('in_chans')
        net_dict.update(user_net_dict)
        
        if net_name == 'dudo_jit_b_16':
            net = DuDoJiT_B_16(**net_dict)
        else:
            net = DuDoJiT_L_16(**net_dict)
            
    # --- [新增] JiT I2I Family (supporting jit_2i2 typo) ---
    elif net_name in ['jit_i2i_b_16', 'jit_i2i_l_16', 'jit_2i2_b_16', 'jit_2i2_l_16']:
        # JiT I2I 输入通道设为1 (不再需2倍Input)
        net_dict = dict(in_channels=1, input_size=512)
        user_net_dict = eval(opt.net_dict)
        if 'patch_size' in user_net_dict: user_net_dict.pop('patch_size')
        if 'in_chans' in user_net_dict: user_net_dict['in_channels'] = user_net_dict.pop('in_chans')
        net_dict.update(user_net_dict)
        
        if 'b_16' in net_name:
            net = JiT_I2I_B_16(**net_dict)
        else:
            net = JiT_I2I_L_16(**net_dict)
        # --- JiT Family ---
    elif net_name in ['jit_b_16_dit', 'jit_l_16_dit']:
        net_dict = dict(in_channels=1, input_size=512)
        user_net_dict = eval(opt.net_dict)
        if 'patch_size' in user_net_dict: user_net_dict.pop('patch_size')
        if 'in_chans' in user_net_dict: user_net_dict['in_channels'] = user_net_dict.pop('in_chans')
        net_dict.update(user_net_dict)
        if net_name == 'jit_b_16_dit':
            net = JiT_B_16_MAR_Dit(**net_dict)
        else:
            net = JiT_L_16_MAR_Dit(**net_dict)

    else:
        print(f'Unsupported network: {net_name}')     
        net = None

    # Select trainers
    if net_name in ['cqa', 'cqaclip', 'cqavgg']:
        trainer = CQATrainer(opt, net)
    elif net_name in ['risemar',]:
        trainer = RiseMARTrainer(opt, net)
    elif net_name in ['acdnet', 'semimar', 'dudonetpp', 'ududonet', 'cnnmar']:
        trainer = SupervisedMARTrainer(opt, net)
    elif net_name in ['jit_b_16', 'jit_l_16']:
        trainer = JiTMAR_Trainer(opt, net)
        
    # --- [新增] DuDo-JiT Trainer ---
    elif net_name in ['dudo_jit_b_16', 'dudo_jit_l_16']:
        trainer = DuDoJiT_Trainer(opt, net)
    # --- [新增] JiT I2I Trainer ---
    elif net_name in ['jit_i2i_b_16', 'jit_i2i_l_16', 'jit_2i2_b_16', 'jit_2i2_l_16']:
        trainer = JiT_I2I_Trainer(opt, net)
    elif net_name in ['jit_b_16_dit', 'jit_l_16_dit']:
        trainer = JiTMAR_Trainer_Dit(opt, net)
    elif net_name == 'oscnet':
        trainer = OSCNetTrainer(opt, net)
    elif net_name == 'dudodp_mar':
        trainer = DuDoDpMARTrainer(opt, net)

        
    else:  # common supervised trainer
        trainer = SupervisedMARTrainer(opt, net)

    trainer.fit()

if __name__ == '__main__':
    parser = get_parser()
    opt = parser.parse_args()
    main(opt)