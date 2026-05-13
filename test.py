import argparse
import os
import numpy as np
import torch

from networks import Gen
from utils import load_in_images, batch, generate_images

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

parser = argparse.ArgumentParser(description='CycleGAN DEM — inference script')
parser.add_argument('--data', required=True, help='Path to input satellite image or folder of images')
parser.add_argument('--load', type=int, default=0, help='Epoch checkpoint to load (0 = load last.pth)')
parser.add_argument('--model_path', type=str, default='./DEM/', help='Directory containing the checkpoints/ folder')
parser.add_argument('--save_path', type=str, default='./DEM', help='Directory to save inference results')
params = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# Load input images
images, meta, filenames = load_in_images(params.data)
print(f'Loaded {len(images)} image(s), shape: {images[0].shape}')

save_path = os.path.join(params.save_path, 'testing')
os.makedirs(save_path, exist_ok=True)

# Build model
netG_A2B = Gen(input_nc=3, output_nc=1).to(device)

# Load checkpoint
try:
    if params.load != 0:
        ckpt_path = os.path.join(params.model_path, 'checkpoints', f'epoch_{params.load}.pth')
    else:
        ckpt_path = os.path.join(params.model_path, 'checkpoints', 'last.pth')

    cp = torch.load(ckpt_path, map_location=device)
    netG_A2B.load_state_dict(cp['netG_A2B'])
    epoch = cp.get('epoch', params.load)
    print(f'Checkpoint loaded from: {ckpt_path}  (epoch {epoch})')
except Exception as e:
    print(f'WARNING: Could not load checkpoint — {e}')

netG_A2B.eval()

# Create per-image output subdirectories
for name in filenames:
    base = os.path.splitext(os.path.basename(name))[0]
    os.makedirs(os.path.join(save_path, base), exist_ok=True)

# Run inference
for tot, x in enumerate(batch(images, 1)):
    generate_images(netG_A2B, x, tot, save_path,
                    original_w=None, original_h=None,
                    names=filenames, meta=meta, device=device)

print(f'Done. {tot + 1} image(s) processed. Results saved to: {save_path}')
