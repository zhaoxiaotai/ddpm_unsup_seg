import torch
import torch.nn.functional as F
import math

class DDPMScheduler:
    """
    DDPM 噪声调度器，支持线性和余弦两种 beta 调度。

    参数:
        num_timesteps (int): 扩散总步数 T。
        beta_start (float): 线性调度起始值（仅用于 linear）。
        beta_end (float): 线性调度终止值（仅用于 linear）。
        scheduler_type (str): 'cosine' 或 'linear'，默认 'cosine'。
        device (str): 存储张量的设备。
    """

    def __init__(
        self,
        num_timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        scheduler_type='cosine',
        device='cpu'
    ):
        self.num_timesteps = num_timesteps
        self.device = device
        self.scheduler_type = scheduler_type

        if scheduler_type == 'cosine':
            # 余弦调度 (Improved DDPM, Nichol & Dhariwal 2021)
            # 设计使 alpha_bar 按余弦函数从 1 衰减到 0
            betas = self._cosine_beta_schedule(num_timesteps)
        elif scheduler_type == 'linear':
            # 原始线性调度 (Ho et al. 2020)
            betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)
        else:
            raise ValueError(f"Unknown scheduler_type: {scheduler_type}")

        betas = betas.to(device)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        # 前向加噪公式: x_t = sqrt(alpha_cumprod) * x0 + sqrt(1 - alpha_cumprod) * noise
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)

        # 逆向采样辅助量
        self.posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / alphas)

        # 保留原始数组（部分高级采样可能会用到）
        self.betas = betas
        self.alphas_cumprod = alphas_cumprod

        # 转移到目标设备
        self.to(device)

    def _cosine_beta_schedule(self, timesteps, s=0.008):
        """
        余弦调度，s 是控制末端噪声的小偏移量，防止 beta 在最后一步过大。
        返回 betas，形状 (timesteps,)
        """
        steps = timesteps + 1
        t = torch.linspace(0, timesteps, steps, device=self.device)
        alphas_cumprod = torch.cos((t / timesteps + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]  # 使第一个值为1
        betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
        betas = torch.clamp(betas, max=0.999)  # 数值稳定
        return betas

    def add_noise(self, x0, noise, t):
        """
        根据时间步 t 加噪，返回 x_t。
        x0: (B, C, H, W)
        noise: (B, C, H, W)
        t: (B,) 长整型时间步
        """
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        return sqrt_alpha * x0 + sqrt_one_minus_alpha * noise

    def to(self, device):
        """将所有缓冲区转移到指定设备"""
        self.device = device
        for attr in ['sqrt_alphas_cumprod', 'sqrt_one_minus_alphas_cumprod',
                     'posterior_variance', 'sqrt_recip_alphas', 'betas', 'alphas_cumprod']:
            if hasattr(self, attr):
                setattr(self, attr, getattr(self, attr).to(device))
        return self