import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from ddpm_scheduler import DDPMScheduler
from unet import UNet

def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scheduler = DDPMScheduler(num_timesteps=1000, device=device)
    model = UNet(in_channels=3, base_channels=64, time_emb_dim=256, out_channels=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    batch_size = 128
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    dataset = datasets.CIFAR10(".", train=True, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    model.train()
    epochs = 50  # 可按需调整
    for epoch in range(epochs):
        for img, _ in loader:
            img = img.to(device)
            noise = torch.randn_like(img)
            t = torch.randint(0, scheduler.num_timesteps, (img.shape[0],), device=device).long()

            x_t = scheduler.add_noise(img, noise, t)
            pred_noise = model(x_t, t)
            loss = F.mse_loss(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}/{epochs} | Loss: {loss.item():.4f}")

    # 保存模型
    torch.save(model.state_dict(), "ddpm_cifar10.pth")
    print("Model saved to ddpm_cifar10.pth")
    return model, scheduler

if __name__ == "__main__":
    train()