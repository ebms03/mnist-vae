from matplotlib import pyplot as plt
import numpy as np

from models import *

from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor
from torchvision.utils import save_image
from torchvision import datasets

torch.manual_seed(42)

epochs = 50
batch_size = 128
weight_decay = 1e-4
lr = 1e-3
beta = 4

lr_ramp_epochs = 1
lr_falloff_epochs = 40

latent_dim = 8
ngf, ndf = 16, 16


transform = ToTensor()
train_dataset = datasets.MNIST(
    "data",
    train=True,
    transform=transform,
    download=True,
)
val_dataset = datasets.MNIST(
    "data",
    train=False,
    transform=transform,
    download=True,
)

train_loader = DataLoader(train_dataset, batch_size, True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size, False, num_workers=4)

if torch.cuda.is_available():
    device = torch.device("cuda")
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
else:
    device = torch.device("cpu")

model = VAE(ngf, ndf, latent_dim).to(device)
model = torch.compile(model)

optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

lerp = lambda a, b, t: a * (1 - t) + b * t
unlerp = lambda a, b, x: (x - a) / (b - a)
remap = lambda a, b, c, d, x: lerp(c, d, unlerp(a, b, x))
cos_lerp = lambda t: 0.5 - 0.5 * np.cos(np.pi * t)

lr_ramp_steps = lr_ramp_epochs * len(train_loader)
lr_falloff_steps = lr_falloff_epochs * len(train_loader)
total_steps = epochs * len(train_loader)


def lr_schedule(s):
    if s < lr_ramp_steps:
        return remap(0, lr_ramp_steps, 0, 1, s)
    if s > total_steps - lr_falloff_steps:
        t = unlerp(total_steps - lr_falloff_steps, total_steps, s)
        return lerp(1, 0, cos_lerp(t))
    return 1


scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)
z_fixed = torch.randn((10, latent_dim), device=device).repeat((10, 1))
label_fixed = torch.arange(10, device=device).repeat_interleave(10)

for epoch in range(epochs):
    model.train()
    for step, (img, label) in enumerate(train_loader):
        epoch_with_frac = epoch + step / len(train_loader)

        img, label = img.to(device), label.to(device)
        x, mu, lv = model(img, label)
        recon = F.binary_cross_entropy(x, img, reduction="sum")
        kl = (-0.5 * (1 + lv - mu.pow(2) - lv.exp())).sum()
        loss = recon + beta * kl
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

    print(f"EPOCH: {epoch+1:>3}/{epochs}")
    print(f"last train batch recon mean: {recon/x.shape[0]}")

    model.eval()
    total_val_recon = 0
    val_kl = 0
    val_n = 0
    with torch.inference_mode():
        for img, label in val_loader:
            img, label = img.to(device), label.to(device)
            x, mu, lv = model(img, label)
            recon = F.binary_cross_entropy(x, img, reduction="sum")
            total_val_recon = total_val_recon + recon
            val_kl = val_kl + -0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum(0)
            val_n += x.shape[0]
        print(f"val recon:    {total_val_recon/val_n}")
        print(f"val kl:       {'   |   '.join(f"{i:0.3f}" for i in val_kl/val_n)}")
        if (epoch + 1) % 10 == 0:
            conditioned_samples = model.decoder(z_fixed, label_fixed)
            save_image(conditioned_samples, f"_output{epoch+1:03d}.png", nrow=10)
