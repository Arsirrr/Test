import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import os
import random
import numpy as np
import argparse
from datetime import datetime
from tensorboardX import SummaryWriter
from tqdm import tqdm

# --- 基础工具库 ---
from utils.data_processing_seg import DataProcessor
from utils.evaluate import Evaluator_seg
from utils.logger import setup_logger
from utils.schedule_seg import build_scheduler 
from utils.losses import Mask_DC_and_BCE_loss

# --- 导入 DS2F 模型 ---
# 请确保 model 目录下有 cc_usfm.py 且代码是我们刚才定好的版本
from model.ds2f_usfm import USFM_DS2F

# ==========================================
# 0. SSIM Loss (直接集成，消除对 utils.ssim 的依赖)
# ==========================================
# 尝试导入 pytorch_msssim，如果不存在则使用 MSE 降级方案
try:
    from pytorch_msssim import SSIM
    HAS_SSIM_LIB = True
except ImportError:
    print("Warning: 'pytorch_msssim' library not found. Installing via 'pip install pytorch-msssim' is recommended.")
    print("Fallback: Using MSELoss instead of SSIM for Proxy SR task.")
    HAS_SSIM_LIB = False

class SSIMLoss(nn.Module):
    def __init__(self,
                 data_range=1.0, # 注意：PyTorch Tensor 通常是 0-1，所以默认值改为 1.0
                 size_average=True,
                 win_size=11,
                 win_sigma=1.5,
                 channel=3,
                 spatial_dims=2,
                 K=(0.01, 0.03),
                 nonnegative_ssim=False):
        super(SSIMLoss, self).__init__()
        
        if HAS_SSIM_LIB:
            self.ssim = SSIM(data_range=data_range, win_size=win_size, size_average=size_average,
                             win_sigma=win_sigma, channel=channel, spatial_dims=spatial_dims, K=K,
                             nonnegative_ssim=nonnegative_ssim)
        else:
            self.ssim = None
            self.mse = nn.MSELoss()

    def forward(self, sr, hr):
        if self.ssim is not None:
            ssim_val = self.ssim(sr, hr)
            loss = 1 - ssim_val
            return loss
        else:
            # 降级方案：如果没有安装库，回退到 MSE 避免报错
            return self.mse(sr, hr)

# ==========================================
# 1. 模型包装器 (用于适配 Evaluator)
# ==========================================
class SegModelWrapper(nn.Module):
    """
    验证阶段专用：
    1. 只暴露分割输出
    2. 将 LR 预测结果上采样回 HR，匹配 Ground Truth 尺寸
    """
    def __init__(self, model, upscale_rate=2):
        super().__init__()
        self.model = model
        self.upscale_rate = upscale_rate
    
    def forward(self, x):
        # 获取 LR 输出 (Seg, SR, Proxy_Seg, Proxy_SR)
        pred_seg = self.model(x)[0]
        
        # 强制上采样到 HR 尺度
        if self.upscale_rate > 1:
            pred_seg = F.interpolate(
                pred_seg, 
                scale_factor=self.upscale_rate, 
                mode='bilinear', 
                align_corners=False
            )
        return pred_seg

# ==========================================
# 2. DataLoader 包装器
# ==========================================
class DataLoaderWrapper:
    """
    确保 Evaluator 拿到的输入是 LR 图像
    """
    def __init__(self, loader, upscale_rate=2, device='cuda'):
        self.loader = loader
        self.dataset = loader.dataset
        self.upscale_rate = upscale_rate
        self.device = device
        
    def __len__(self):
        return len(self.loader)
        
    def __iter__(self):
        for batch in self.loader:
            # 兼容处理 Batch
            if len(batch) >= 2:
                img_hr = batch[0].to(self.device)
                mask = batch[1].to(self.device)
            else:
                raise ValueError("DataLoader error: Batch too small")
            
            # 在线生成 LR 输入
            img_lr = F.interpolate(img_hr, scale_factor=1.0/self.upscale_rate, mode='bilinear', align_corners=False)
            
            yield img_lr, mask

# ==========================================
# 3. 参数解析
# ==========================================
def parse_args():
    parser = argparse.ArgumentParser(description='DS2F-USFM Training')
    parser.add_argument('--model_name', type=str, default='USFM_DS2F')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_epochs', type=int, default=600)
    parser.add_argument('--num_workers', type=int, default=8)
    # img_size: 这里指的是你期望的 *低分辨率* 输入尺寸
    # 如果目标 HR 是 640，upscale=2，则这里填 320
    parser.add_argument('--img_size', type=int, default=320, help="Low Resolution Input Size")
    parser.add_argument('--upscale_rate', type=int, default=2, help="Super Resolution upscale factor")
    parser.add_argument('--data_dir', type=str, default='./data/Seg/mnrDCS')
    
    parser.add_argument('--usfm_pretrained', type=str, default='./checkpoints/usfm_base.pth')
    parser.add_argument('--checkpoint', type=str, default=None)
    
    parser.add_argument('--optim', type=str, default='AdamW')
    parser.add_argument('--wd', type=float, default=1e-4)
    parser.add_argument('--lr_decay', type=str, default='Poly')
    parser.add_argument('--num_classes', type=int, default=2) 
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--task_type', type=str, default='organ')
    parser.add_argument('--ls_name', type=str, required=True, help='Log folder name')
    parser.add_argument('--val_freq', type=int, default=1)
    
    args = parser.parse_args()
    return args

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False  

# ==========================================
# 4. 训练主函数
# ==========================================
def train_model(args):
    # --- Logging ---
    dataset_name = os.path.basename(args.data_dir.rstrip('/'))
    base_log_dir = f"./logs/seg/{args.ls_name}/{dataset_name}/{args.model_name}"
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = os.path.join(base_log_dir, timestamp)
    os.makedirs(log_dir, exist_ok=True)
    models_dir = os.path.join(log_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    logger = setup_logger(log_dir)
    logger.info(f"--- Training DS2F-USFM (Dual Stream) ---")
    logger.info(f"HR Target Size (Approx): {args.img_size * args.upscale_rate}")
    logger.info(f"LR Input Size: {args.img_size}")
    logger.info(f"Upscale Rate: {args.upscale_rate}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    # --- Data Loading (Trick for HR output) ---
    # 临时放大 img_size 参数，骗过 DataProcessor 让其输出 HR 图片
    original_img_size = args.img_size
    args.img_size = args.img_size * args.upscale_rate 
    
    train_loader, val_loader, test_loader = DataProcessor.get_data_loaders(args)
    
    args.img_size = original_img_size # 恢复正常 LR 尺寸用于模型初始化

    # --- Model Init ---
    model = USFM_DS2F(
        img_size=args.img_size, # ViT 接收 LR 尺寸
        num_classes=args.num_classes,
        upscale_rate=args.upscale_rate,
        pretrained_checkpoint=args.usfm_pretrained if args.checkpoint is None else None
    ).to(device)

    # 断点续训
    if args.checkpoint and os.path.exists(args.checkpoint):
        logger.info(f"Resuming from checkpoint: {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location=device)
        state_dict = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))
        model.load_state_dict(state_dict, strict=False)

    # --- Loss Functions ---
    # 1. Segmentation Loss
    if args.num_classes == 2:
        criterion_seg = Mask_DC_and_BCE_loss(dice_weight=0.5)
    else:
        criterion_seg = nn.CrossEntropyLoss()
        
    # 2. SR Loss
    criterion_sr_main = nn.MSELoss()
    # 代理 SR 任务使用 SSIM Loss (数据范围设为 1.0)
    criterion_sr_proxy = SSIMLoss(data_range=1.0, channel=3).to(device)

    # --- Optimizer ---
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.wd)
    scheduler = build_scheduler(optimizer, args)
    
    writer = SummaryWriter(os.path.join(log_dir, "tensorboard"))
    best_dice = 0.0
    evaluator = Evaluator_seg()

    # --- Training Loop ---
    for epoch in range(args.num_epochs):
        model.train()
        epoch_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.num_epochs}")
        
        for batch in pbar:
            # 1. 准备 HR 数据
            img_hr = batch[0].to(device)
            if args.num_classes == 2:
                mask = batch[1].to(device).float()
                if mask.ndim == 3: mask = mask.unsqueeze(1)
            else:
                mask = batch[1].to(device).long()
                
            # 2. 在线生成 LR 输入
            img_lr = F.interpolate(img_hr, scale_factor=1.0/args.upscale_rate, mode='bilinear', align_corners=False)
            
            optimizer.zero_grad()
            
            # 3. 前向传播
            pred_seg, pred_sr, proxy_seg, proxy_sr = model(img_lr)
            
            # 4. 尺寸对齐 (Force Alignment)
            if pred_seg.shape[-2:] != mask.shape[-2:]:
                pred_seg = F.interpolate(pred_seg, size=mask.shape[-2:], mode='bilinear')
            if proxy_seg.shape[-2:] != mask.shape[-2:]:
                proxy_seg = F.interpolate(proxy_seg, size=mask.shape[-2:], mode='bilinear')
                
            if pred_sr.shape[-2:] != img_hr.shape[-2:]:
                pred_sr = F.interpolate(pred_sr, size=img_hr.shape[-2:], mode='bilinear')
            if proxy_sr.shape[-2:] != img_hr.shape[-2:]:
                proxy_sr = F.interpolate(proxy_sr, size=img_hr.shape[-2:], mode='bilinear')

            # 5. 计算 Loss (Multi-Task)
            l_seg_main = criterion_seg(pred_seg, mask)
            l_seg_proxy = criterion_seg(proxy_seg, mask)
            l_sr_main = criterion_sr_main(pred_sr, img_hr)
            l_sr_proxy = criterion_sr_proxy(proxy_sr, img_hr)
            
            # 总 Loss: 重点在分割，SR 作为辅助
            loss = l_seg_main + 0.5 * l_seg_proxy + 0.1 * l_sr_main + 0.1 * l_sr_proxy
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': loss.item(), 'seg': l_seg_main.item()})

        # Scheduler
        if epoch >= args.warmup_epochs:
            try: scheduler.step(epoch)
            except: scheduler.step()
        
        writer.add_scalar('Loss/total', epoch_loss / len(train_loader), epoch + 1)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch + 1)

        # --- Validation ---
        if (epoch + 1) % args.val_freq == 0:
            val_loss = 0.0
            model.eval()
            
            with torch.no_grad():
                for batch in val_loader:
                    img_hr = batch[0].to(device)
                    mask = batch[1].to(device)
                    img_lr = F.interpolate(img_hr, scale_factor=1.0/args.upscale_rate, mode='bilinear')
                    
                    p_seg, _, _, _ = model(img_lr)
                    
                    if p_seg.shape[-2:] != mask.shape[-2:]:
                        p_seg = F.interpolate(p_seg, size=mask.shape[-2:], mode='bilinear')
                        
                    if args.num_classes==2: mask=mask.float().unsqueeze(1) if mask.ndim==3 else mask.float()
                    else: mask=mask.long()
                        
                    val_loss += criterion_seg(p_seg, mask).item()
            
            # 2. 计算指标 (使用 Evaluator + Wrapper)
            # 【关键修改】：在这里传入 upscale_rate
            wrapped_model = SegModelWrapper(model, upscale_rate=args.upscale_rate)
            
            wrapped_loader = DataLoaderWrapper(val_loader, upscale_rate=args.upscale_rate, device=device)
            
            metrics = evaluator.evaluate_model(wrapped_model, wrapped_loader, device, args.num_classes)
            
            logger.info(f"Epoch {epoch+1} | Val Loss: {val_loss/len(val_loader):.4f} | Dice: {metrics['Dice']:.4f}")
            writer.add_scalar('Dice/val', metrics['Dice'], epoch + 1)
            
            if metrics['Dice'] > best_dice:
                best_dice = metrics['Dice']
                torch.save(model.state_dict(), os.path.join(models_dir, f"best_ds2f_ep{epoch+1}.pth"))

    writer.close()

if __name__ == '__main__':
    set_seed()
    args = parse_args()
    train_model(args)
'''
python ds2f_train.py \
  --ls_name "DS2F_Experiment_Resume" \
  --data_dir "./data/Seg/countdataset2" \
  --checkpoint "./logs/seg/DS2F_Experiment_Resume/countdataset2/USFM_DS2F/20251204_130817/models/best_ds2f_ep198.pth" \
  --img_size 320 \
  --upscale_rate 2 \
  --batch_size 8
'''