import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(
        self,
        image_channels: int,
        nb_channels: int,
        num_blocks: int,
        cond_channels: int,
    ) -> None:
        super().__init__()
        self.noise_emb = NoiseEmbedding(cond_channels)
        self.conv_in = nn.Conv2d(image_channels, nb_channels, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([ResidualBlock(nb_channels, cond_channels) for _ in range(num_blocks)])
        self.conv_out = nn.Conv2d(nb_channels, image_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
    
    def forward(self, noisy_input: torch.Tensor, c_noise: torch.Tensor) -> torch.Tensor:
        cond = self.noise_emb(c_noise)
        x = self.conv_in(noisy_input)
        for block in self.blocks:
            x = block(x, cond) # x = block(x)
        return self.conv_out(x)


class NoiseEmbedding(nn.Module):
    def __init__(self, cond_channels: int) -> None:
        super().__init__()
        assert cond_channels % 2 == 0
        self.register_buffer('weight', torch.randn(1, cond_channels // 2))
    
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        assert input.ndim == 1
        f = 2 * torch.pi * input.unsqueeze(1) @ self.weight # shape : (batch_size, nb_cond_channels // 2)
        return torch.cat([f.cos(), f.sin()], dim=-1)        # shape : (batch_size, nb_cond_channels)


class ResidualBlock(nn.Module):
    def __init__(self, nb_channels: int, cond_channels: int) -> None: # ajout de cond_channels
        super().__init__()
        self.lin1  = nn.Linear(cond_channels, 2*nb_channels) # ajout
        self.lin2  = nn.Linear(cond_channels, 2*nb_channels) # ajout
        self.norm1 = nn.BatchNorm2d(nb_channels, affine=False) # ajout de affine=False => alpha et beta non entrainé
        self.conv1 = nn.Conv2d(nb_channels, nb_channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = nn.BatchNorm2d(nb_channels, affine=False)
        self.conv2 = nn.Conv2d(nb_channels, nb_channels, kernel_size=3, stride=1, padding=1) 

        nn.init.zeros_(self.conv2.weight)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor: # ajout de cond (Nx64)
        b1_gamma, b1_beta = self.lin1(cond).chunk(2, dim=1) # separate into 2 chunks along dim 1 => (N,100) -> 2x(N,50)
        b2_gamma, b2_beta = self.lin2(cond).chunk(2, dim=1)
        y = self.norm1(x)
        y = y * (b1_gamma[:, :, None, None] + 1) + b1_beta[:, :, None, None] #.view(-1, -1, 1, 1)
        y = self.conv1(F.relu(y))

        y = self.norm2(y)
        y = y* (b2_gamma[:, :, None, None] + 1) + b2_beta[:, :, None, None]
        y = self.conv2(F.relu(y))
        return x + y
