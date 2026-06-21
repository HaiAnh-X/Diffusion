import torch
import matplotlib.pyplot as plt
import numpy as np
import sys
import os
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path

from src.models.unet import UNet
from src.models.diffusion import DiffusionModel
from src.utils.visualization import save_samples, plot_training_curves

from torch.utils.data import DataLoader
from src.data.dataset import ImageDataset
from src.training.trainer import Trainer

checkpoint_dir = 'output/checkpoints'
checkpoint =[]

if os.path.exists(checkpoint_dir):
    checkpoints = sorted([f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')])

device = 'cuda'

TRAIN_CONFIG = {
    'data_dir': 'data/processed',
    'image_size': 64,
    'batch_size': 32,
    'num_epochs': 50,
    'learning_rate': 1e-4,
    'output_dir': 'output',
    'num_workers': 0,
}
MODEL_CONFIG_SMALL = {
    'in_channels': 3,
    'out_channels': 3,
    'time_emb_dim': 64,
    'model_channels': 64,
    'channel_mult': (1,2,4),
    'attention_resolutions': (16,),
    'dropout':0.1,
}

DIFFUSION_CONFIG = {
    'timesteps': 1000,
    'schedule_type': 'linear',
}

dataset = ImageDataset(
	root_dir = TRAIN_CONFIG['data_dir'],
	image_size = TRAIN_CONFIG['image_size']
)

dataloader = DataLoader(
    dataset,
    batch_size=TRAIN_CONFIG['batch_size'],
    shuffle = True,
    num_workers = TRAIN_CONFIG['num_workers'],
    pin_memory = False
)

print(f"Dataset Size: {len(dataset):,} images")


print("\n Creating Model...")

unet = UNet(**MODEL_CONFIG_SMALL)
total_params = sum(p.numel() for p in unet.parameters())
print(f'Total Params: {total_params:,}')

diffusion_model = DiffusionModel(
        model = unet,
        timesteps = DIFFUSION_CONFIG['timesteps'],
        schedule_type = DIFFUSION_CONFIG['schedule_type'],
        device = device
)

trainer = Trainer(
        model = diffusion_model,
        dataloader = dataloader,
        num_epochs = TRAIN_CONFIG['num_epochs'],
        lr = TRAIN_CONFIG['learning_rate'],
        device = device,
        output_dir = TRAIN_CONFIG['output_dir']
)

# trainer.train()

#print(f"\nCheckpoints saved to: {TRAIN_CONFIG['output_dir']}/checkpoints")

if checkpoints:
    checkpoint_path = os.path.join(checkpoint_dir, checkpoints[-1])

    model = UNet(
            in_channels = 3,
            out_channels = 3,
            time_emb_dim = 64,
            model_channels = 64,
            channel_mult=(1,2,4),
            attention_resolutions = (16,),
            dropout = 0.1
            )
    checkpoint = torch.load(checkpoint_path, map_location = device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)


if 'model' in locals():
    diffusion_model = DiffusionModel(
            model = model,
            timesteps = 1000, 
            schedule_type = 'linear',
            device =device
            )
    samples = diffusion_model.sample(
            image_size = 64,
            batch_size = 4, 
            channels = 3
            )
    fig, axes = plt.subplots(2, 4, figsize=(12,6))
    for i, ax in enumerate(axes.flat):
        if i < samples.shape[0]:
            img = samples[i].permute(1,2,0).cpu().numpy()
            ax.imshow(img)
            ax.axis('off')
    plt.tight_layout()
    plt.suptitle('Generated Samples from Trained Model', y = 1.02)
    
    os.makedir('generate/samples', exist_ok = True)
    save_samples(samples, 'generate/samples/generated_sample.png', nrow = 4)

