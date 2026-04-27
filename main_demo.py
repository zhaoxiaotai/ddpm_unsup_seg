import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from ddpm_scheduler import DDPMScheduler
from unet import UNet
from features import extract_dense_features
from segment import cluster_features, show_segmentation

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scheduler = DDPMScheduler(num_timesteps=1000, device='cuda', scheduler_type='cosine')
    model = UNet(in_channels=3, base_channels=64, time_emb_dim=256, out_channels=3).to(device)
    model.load_state_dict(torch.load("ddpm_cifar10.pth", map_location=device))
    model.eval()

    # 取一张测试图
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    dataset = datasets.CIFAR10(".", train=False, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=1, shuffle=True)
    img, _ = next(iter(loader))
    img = img.to(device)

    # 提取密集特征
    feat_map = extract_dense_features(model, scheduler, img, t_values=[30, 60, 90], num_samples=5)
    print(f"Extracted feature map shape: {feat_map.shape}")

    # 聚类 + 可视化
    seg = cluster_features(feat_map, n_clusters=5, pca_dim=20)
    show_segmentation(img, seg, title="DDPM Feature Clustering")

if __name__ == "__main__":
    main()