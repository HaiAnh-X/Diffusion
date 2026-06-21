import math
import os
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import matplotlib.pyplot as plt
from tqdm import tqdm

device = 'cuda'

@dataclass
class DataConfig:
    dataset: Literal['mnist','cifar10'] = 'mnist'
    image_size: int = 32
    batch_size: int = 64
    num_workers: int = 2

@dataclass
class TrainConfig:
    epochs: int = 3
    lr: float = 1e-3
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    timesteps: int = 1000

@dataclass
class ModelConfig:
    base_channels: int = 32
    channel_mults: tuple[int, ...] = (1,2,4)
    time_emb_dim: int = 64

data_cfg = DataConfig()
train_cfg = TrainConfig()
model_cfg = ModelConfig()


def get_dataloader(cfg: DataConfig):
    transform = transforms.Compose([
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
    ])
    if cfg.dataset == 'mnist':
        dataset = datasets.MNIST(
                root='data',
                train=True, 
                download = True,
                transform = transform
                )
        in_channels = 1
    else:
        dataset = datasets.CIFAR10(
                root='data',
                train=True,
                download=True,
                transform=transform
                )
        in_channels = 3

    loader = DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle = True,
            num_workers=cfg.num_workers,
            pin_memory = True
            )
    return loader, in_channels

dataloader, in_channels = get_dataloader(data_cfg)

print(f"Loaded {data_cfg.dataset.upper()} with {len(dataloader.dataset):,} samples")


#################################  Tiny U-NET with Time Embeddings ##############

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim:int):
        super().__init__()
        self.dim = dim
    def forward(self, t:torch.Tensor) -> torch.Tensor:
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(torch.arange(half, device=device) * -(math.log(10000) / (half -1)))
        args = t[:, None].float() + freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim =-1)
        return emb

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size = 3, padding = 1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size = 3, padding = 1)
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_ch)
        )
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(torch.relu(self.norm1(x)))
        t = self.time_mlp(t_emb)[:, :, None, None]
        h = h+t
        h = self.conv2(torch.relu(self.norm2(h)))
        return h + self.shortcut(x)

class TinyUNet(nn.Module):
    def __init__(self, in_ch, base_ch, channel_mults, time_dim):
        super().__init__()
        self.in_conv = nn.Conv2d(in_ch, base_ch, kernel_size = 3, padding = 1)
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim *4, time_dim)
        )

        downs = []
        ch = base_ch
        for mult in channel_mults:
            out_ch = base_ch * mult
            downs.append(nn.ModuleList([
                ResidualBlock(ch, out_ch, time_dim),
                ResidualBlock(out_ch, out_ch, time_dim),
                nn.Conv2d(out_ch, out_ch, kernel_size = 4, stride = 2, padding = 1)
            ]))
            ch = out_ch

        ups = []

        skip_chans = []
        temp_ch = base_ch
        for mult in channel_mults:
            out_ch = base_ch * mult
            skip_chans.append(out_ch)
            temp_ch = out_ch

        up_input_ch = ch
        
        for i, mult in enumerate(reversed(channel_mults)):
            out_ch = base_ch * mult
            skip_idx = len(skip_chans) - 1 - i
            skip_ch = skip_chans[skip_idx]
            ups.append(nn.ModuleList([
                ResidualBlock(out_ch + skip_ch, out_ch, time_dim),
                ResidualBlock(out_ch, out_ch, time_dim),
                nn.ConvTranspose2d(up_input_ch, out_ch, 4, stride = 2, padding = 1)
                ]))
            up_input_ch = out_ch

        self.downs = nn.ModuleList(downs)
        self.ups = nn.ModuleList(ups)
        self.mid = ResidualBlock(ch, ch, time_dim)

        final_up_ch = base_ch * channel_mults[0] if channel_mults else base_ch
        self.out_conv = nn.Sequential(
                nn.GroupNorm(8, final_up_ch),
                nn.SiLU(),
                nn.Conv2d(final_up_ch, in_ch, 3, padding = 1)
        )
    def forward(self, x, t):
        t_emb = self.time_emb(t)
        h = self.in_conv(x)
        skips = []
        for block1, block2, downsample in self.downs:
            h = block1(h, t_emb)
            h = block2(h, t_emb)
            skips.append(h)
            h = downsample(h)

        h = self.mid(h, t_emb)

        for (block1, block2, upsample) in self.ups:
            h = upsample(h)
            skip = skips.pop()
            h = torch.cat([h, skip], dim = 1)
            h = block1(h, t_emb)
            h = block2(h, t_emb)

        return self.out_conv(h)


model = TinyUNet(
    in_ch = in_channels,
    base_ch = model_cfg.base_channels,
    channel_mults = model_cfg.channel_mults,
    time_dim = model_cfg.time_emb_dim
    ).to(device)

print(f"TinyUNet params: {sum(p.numel() for p in model.parameters()):,}")

def make_beta_schedule(timesteps, start, end, kind='linear'):
    if kind == 'linear':
        return torch.linspace(start, end, timesteps)
    if kind == 'cosine':
        steps = timesteps + 1
        x = torch.linspace(0, timesteps,steps)
        alphas_cumprod = torch.cos(((x/timesteps)+0.008)/1.008 * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    raise ValueError(f"Unknown schedule: {kind}")

def extract(a, t, x_shape):
    if a.device != t.device:
        t = t.to(a.device)
    batch = t.shape[0]
    return a.gather(-1, t).reshape(batch, *((1,) *(len(x_shape) - 1)))

class Diffusion:
    def __init__(self, model, timesteps, beta_start, beta_end, schedule='linear'):
        self.model = model
        self.timesteps = timesteps
        betas = make_beta_schedule(timesteps, beta_start, beta_end, schedule).to(device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim = 0)
        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1-alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / alphas)

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha = extract(self.sqrt_alphas_cumprod, t, x0.shape)
        sqrt_one_munus = extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape)
        return sqrt_alpha * x0 + sqrt_one_minus * noise

    def loss(self, x0):
        b = x0.shape[0]
        t = torch.randint(0, self.timesteps, (b,), device = x0.device, dtype=torch.long)
        noise = torch.randn_like(x0)
        noisy = self.q_sample(x0, t, noise)
        pred = self.model(noisy, t)
        return F.mse_loss(pred, noise)

diffusion = Diffusion(
        model = model,
        timesteps = train_cfg.timesteps,
        beta_start = train_cfg.beta_start,
        beta_end = train_cfg.beta_end
    )


def train(model, diffusion, dataloader, cfg: TrainConfig):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    losses = []
    for epoch in range(cfg.epochs):
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{cfg.epochs}")
        for batch in pbar:
            images, _ = batch
            images = images.to(DEVICE)
            loss = diffusion.loss(images)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}")
    return losses

history = train(model, diffusion, dataloader, train_cfg)

@torch.no_grad()
def karras_sigmas(n, sigma_min=0.01, sigma_max = 1.0, rho = 7.0, device = device):
    ramp = torch.linspace(0, 1, n, device = device)
    sigmas = (sigma_max **  (1/rho) +ramp*(sigma_min ** (1/rho) - sigma_max**(1/rho))) **rho
    return sigmas


