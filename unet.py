import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = np.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim, groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.res_conv = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        h = h + self.time_mlp(F.silu(t_emb))[:, :, None, None]
        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)
        return h + self.res_conv(x)


class SelfAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(1, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(B, 3, C, H * W).permute(1, 0, 3, 2)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.softmax(q @ k.transpose(-2, -1) * (C ** -0.5), dim=-1)
        h = attn @ v
        h = h.permute(0, 2, 1).reshape(B, C, H, W)
        return x + self.proj(h)


class UNet(nn.Module):
    def __init__(self, in_channels=3, base_channels=64, time_emb_dim=256,
                 out_channels=3, num_res_blocks=2):
        super().__init__()
        self.base_channels = base_channels
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )
        self.init_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # ========== 下采样 ==========
        self.downs = nn.ModuleList()
        ch = base_channels
        for level in range(3):                     # 分辨率: 32 -> 16 -> 8
            out_ch = ch * 2 if level > 0 else ch   # 第一层通道不变, 后面逐层翻倍
            for _ in range(num_res_blocks):
                self.downs.append(ResBlock(ch, out_ch, time_emb_dim))
                ch = out_ch
                if level == 2:                     # 最低分辨率加自注意力
                    self.downs.append(SelfAttention(ch))
            if level < 2:
                self.downs.append(nn.Conv2d(ch, ch, 4, stride=2, padding=1))

        # ========== 中间层 ==========
        self.mid_res1 = ResBlock(ch, ch, time_emb_dim)
        self.mid_attn = SelfAttention(ch)
        self.mid_res2 = ResBlock(ch, ch, time_emb_dim)

        # ========== 上采样 ==========
        self.ups = nn.ModuleList()
        # 预计算跳跃连接的通道数（每个 ResBlock 的输出）
        # 顺序（从高分辨率到低分辨率）：2个base, 2个base*2, 2个base*4
        skip_channels = (
            [base_channels] * num_res_blocks +
            [base_channels * 2] * num_res_blocks +
            [base_channels * 4] * num_res_blocks
        )
        x_ch = base_channels * 4  # 中间层输出通道

        for i in range(3):   # 三个上采样阶段（从低分辨率到高分辨率）
            for j in range(num_res_blocks):
                # 倒序取跳跃连接：从低分辨率开始对应最深的 skip
                skip_ch = skip_channels[-(i * num_res_blocks + j + 1)]
                in_ch = x_ch + skip_ch
                out_ch = skip_ch
                self.ups.append(ResBlock(in_ch, out_ch, time_emb_dim))
                x_ch = out_ch
                if i == 0:   # 最高分辨率阶段（最后一阶段）可加入自注意力
                    self.ups.append(SelfAttention(x_ch))
            if i < 2:
                self.ups.append(nn.ConvTranspose2d(x_ch, x_ch, 4, stride=2, padding=1))

        self.final_norm = nn.GroupNorm(8, x_ch)
        self.final_conv = nn.Conv2d(x_ch, out_channels, 3, padding=1)

    def forward(self, x, t, return_features=False):
        t_emb = self.time_mlp(t)
        x = self.init_conv(x)

        # 下采样，只收集 ResBlock 的输出作为跳跃连接
        skips = []
        for layer in self.downs:
            if isinstance(layer, ResBlock):
                x = layer(x, t_emb)
                skips.append(x)
            elif isinstance(layer, SelfAttention):
                x = layer(x)
            else:   # 下采样卷积
                x = layer(x)

        # 中间层
        x = self.mid_res1(x, t_emb)
        x = self.mid_attn(x)
        x = self.mid_res2(x, t_emb)

        # 上采样并收集多尺度特征
        up_feats = []
        for layer in self.ups:
            if isinstance(layer, ResBlock):
                skip = skips.pop()
                x = torch.cat([x, skip], dim=1)
                x = layer(x, t_emb)
            elif isinstance(layer, SelfAttention):
                x = layer(x)
            else:   # 上采样转置卷积
                x = layer(x)
                up_feats.append(x)   # 保存上采样后的特征图

        x = self.final_norm(x)
        x = F.silu(x)
        pred_noise = self.final_conv(x)

        if return_features:
            return pred_noise, up_feats
        return pred_noise