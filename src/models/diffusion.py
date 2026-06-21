import torch
import torch.nn.functional as F
from .unet import UNet
from ..utils.scheduler import get_noise_schedule, extract

class DiffusionModel:
    def __init__(self, model, timesteps = 1000, schedule_type='linear', device = 'cuda'):
        self.model = model.to(device)
        self.timesteps = timesteps
        self.device = device

        betas, alphas, alphas_cumprod, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod = get_noise_schedule(timesteps, schedule_type)
        self.betas = betas.to(device)
        self.alphas = alphas.to(device)
        self.alphas_cumprod = alphas_cumprod.to(device)
        self.sqrt_alphas_cumprod = sqrt_alphas_cumprod.to(device)
        self.sqrt_one_minus_alphas_cumprod = sqrt_one_minus_alphas_cumprod.to(device)

        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.posterior_variance = self.betas * (1. - self.alphas_cumprod) / (1. - self.alphas_cumprod)

    def q_sample(self, x_start, t, noise = None):
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def p_sample(self, x, t, t_index):
        betas_t = extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, x.shape)
        model_mean = sqrt_recip_alphas_t * (x - betas_t * self.model(x, t) / sqrt_one_minus_alphas_cumprod_t)

        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    def sample(self, image_size, batch_size = 16, channels = 3):
        self.model.eval()
        shape = (batch_size, channels, image_size, image_size)

        img = torch.randn(shape, device = self.device)

        from tqdm import tqdm
        for i in tqdm(reversed(range(0,self.timesteps)), desc = 'Sampling'):
            t = torch.full((batch_size, ), i, device = self.device, dtype = torch.long)
            img = self.p_sample(img,t, i)

        img = (img + 1) / 2
        img = torch.clamp(img, 0, 1)

        return img

    def compute_loss(self, x_start, t, noise = None):
        if noise is None:
            noise = torch.randn_like(x_start)

        x_noisy = self.q_sample(x_start, t, noise)

        noise_pred = self.model(x_noisy, t)

        loss = F.mse_loss(noise_pred, noise)

        return loss
