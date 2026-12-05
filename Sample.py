import matplotlib.pyplot as plt
from data import *
import torch
from torchvision.utils import make_grid
from PIL import Image
from model import *

#torch.manual_seed(0)
gpu = torch.cuda.is_available()
device = torch.device('cuda:0' if gpu else 'cpu')

def build_sigma_schedule(steps, rho=7, sigma_min=2e-3, sigma_max=80):
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    sigmas = (max_inv_rho + torch.linspace(0, 1, steps) * (min_inv_rho - max_inv_rho)) ** rho
    return sigmas




checkpoint = torch.load("checkpoint_dbl_condNorm.pth")
s_data = checkpoint['s_data']

c_in = lambda s : 1/torch.sqrt(s_data * s_data + s*s)
c_out = lambda s : s*s_data/torch.sqrt(s_data * s_data + s*s)
c_skip = lambda s : s_data*s_data/(s_data * s_data + s*s)
c_noise = lambda s : torch.log(s)/4

model = Model(checkpoint['image_channels'], 50, 10, 64).to(device)
model.load_state_dict(checkpoint['model_state'])

model.eval()
n_images = 32

sigmas = build_sigma_schedule(steps=50, rho=7)  # Sequence of decreasing sigmas
#print(sigmas.shape)
x = torch.randn(n_images, 1, 32, 32) * sigmas[0]  # Initialize with pure gaussian noise ~ N(0, sigmas[0])
#sigmas = sigmas.to(device)
x = x.to(device)

_x = x.clamp(-1, 1).add(1).div(2)

grid = make_grid(_x, nrow=n_images)

plt.figure(figsize=(15, 5))
plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
plt.axis('off')
plt.show()

for i, sigma in enumerate(sigmas):
    #print(sigma.shape)
    sigma = torch.tensor([sigma]).to(device)
    with torch.no_grad():
        x_denoised = c_skip(sigma) * x + c_out(sigma) * model(c_in(sigma) * x, c_noise(sigma))
    
    sigma_next = sigmas[i + 1] if i < len(sigmas) - 1 else 0
    d = (x - x_denoised) / sigma
    
    x = x + d * (sigma_next - sigma)  # Perform one step of Euler's method


_x = x.clamp(-1, 1).add(1).div(2)

grid = make_grid(_x, nrow=5)

plt.figure(figsize=(15, 5))
plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
plt.axis('off')
plt.show()


dl, info = load_dataset_and_make_dataloaders(
    dataset_name='FashionMNIST',
    root_dir='data', # choose the directory to store the data 
    batch_size=32,
    num_workers=6,   # you can use more workers if you see the GPU is waiting for the batches
    pin_memory=gpu,  # use pin memory if you're planning to move the data to GPU
)


for x , l in iter(dl.train):
    _x = x.clamp(-1, 1).add(1).div(2)

    grid = make_grid(_x, nrow=5)

    plt.figure(figsize=(15, 5))
    plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
    plt.axis('off')
    plt.show()
    print(l)
    break
