import torch
import torch.nn.functional as F
from unet import UNet
from ddpm_scheduler import DDPMScheduler

@torch.no_grad()
def extract_dense_features(model, scheduler, img, t_values=[20, 50, 80], num_samples=3):
    """
    img: (1, 3, H, W) 归一化后的图像张量
    返回: (H, W, C_feat) 密集特征图
    """
    model.eval()
    device = img.device
    features_list = []

    for t_val in t_values:
        t_batch = torch.full((1,), t_val, device=device).long()
        for _ in range(num_samples):
            noise = torch.randn_like(img)
            x_t = scheduler.add_noise(img, noise, t_batch)
            _, up_feats = model(x_t, t_batch, return_features=True)
            # up_feats 是 [8x8, 16x16, 32x32] 特征图（顺序由UNet上采样结构决定）
            feats = []
            for f in up_feats:
                f_up = F.interpolate(f, size=img.shape[2:], mode='bilinear', align_corners=False)
                feats.append(f_up.squeeze(0))
            multi_feat = torch.cat(feats, dim=0)  # (C_sum, H, W)
            features_list.append(multi_feat)

    avg_feat = torch.stack(features_list, dim=0).mean(0)  # 平均增强鲁棒性
    return avg_feat.permute(1, 2, 0).cpu()  # (H, W, C)