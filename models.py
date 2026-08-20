import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE(nn.Module):
    def __init__(self, ngf, ndf, latent_dim, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.encoder = Encoder(ngf, latent_dim)
        self.decoder = Decoder(ndf, latent_dim)
        self.latent_dim = latent_dim

    def forward(self, x, label):
        mu, lv = self.encoder(x)
        z = mu + (lv * 0.5).exp() * torch.randn_like(mu)
        x = self.decoder(z, label)
        return x, mu, lv


class Encoder(nn.Module):
    def __init__(self, ngf, latent_dim, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.from_img = nn.Conv2d(1, ngf, 1)

        self.conv_stack = nn.ModuleList(
            [
                EncoderBlock(ngf * 1, ngf * 1, False),
                EncoderBlock(ngf * 1, ngf * 2, True),
                EncoderBlock(ngf * 2, ngf * 2, False),
                EncoderBlock(ngf * 2, ngf * 4, True),
            ]
        )

        self.mu = nn.Sequential(
            nn.Flatten(),
            nn.Linear((ngf * 4) * 7 * 7, latent_dim),
        )
        self.lv = nn.Sequential(
            nn.Flatten(),
            nn.Linear((ngf * 4) * 7 * 7, latent_dim),
        )

    def forward(self, img):
        x = self.from_img(img)
        for conv in self.conv_stack:
            x = conv(x)
        return self.mu(x), self.lv(x)


class Decoder(nn.Module):
    def __init__(self, ndf, latent_dim, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, (ndf * 4) * 7 * 7),
            nn.Unflatten(1, (ndf * 4, 7, 7)),
        )
        self.conv_stack = nn.ModuleList(
            [
                DecoderBlock(ndf * 4, ndf * 4, False),
                DecoderBlock(ndf * 4, ndf * 2, True),
                DecoderBlock(ndf * 2, ndf * 2, False),
                DecoderBlock(ndf * 2, ndf * 1, True),
            ]
        )

        self.to_img = nn.Conv2d(ndf, 1, 1)

    def forward(self, z, label):
        x = self.from_latent(z)
        y = F.one_hot(label, 10).float()
        for conv in self.conv_stack:
            x = conv(x, y)
        return F.sigmoid(self.to_img(x))


class EncoderBlock(nn.Module):
    def __init__(self, cin, cout, downsample, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.conv = nn.Conv2d(
            cin, cout, 3, padding=1, stride=2 if downsample else 1, bias=False
        )

    def forward(self, x):
        x = self.conv(x)
        return F.silu(x)


class DecoderBlock(nn.Module):
    def __init__(self, cin, cout, upsample, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.conv = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.upsample = nn.Upsample(scale_factor=2) if upsample else nn.Identity()
        self.film = nn.Linear(10, cout * 2)

    def forward(self, x, y):
        x = self.upsample(x)
        x = self.conv(x)
        gamma, beta = self.film(y).chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return F.silu(x * (1 + gamma) + beta)
