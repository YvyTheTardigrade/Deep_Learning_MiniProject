from data import load_dataset_and_make_dataloaders
import math
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision.utils import make_grid
from torchmetrics.image.fid import FrechetInceptionDistance
from model import *
from Sample import sample_images
import tqdm
import os 

def sample_sigma(n, loc=-1.2, scale=1.2, sigma_min=2e-3, sigma_max=80):
    return (torch.randn(n) * scale + loc).exp().clip(sigma_min, sigma_max)


gpu = torch.cuda.is_available()
device = torch.device('cuda:0' if gpu else 'cpu')
if not gpu :
    proceed = input("USER WARNING : no gpu available, do you want to continue (y/n) ?")
    if proceed == "n" :
        exit()


def train(dl, info, nb_epochs, lr, use_scheduler, saving_step=1):

    s_data = info.sigma_data
    c_in = lambda s : 1/torch.sqrt(s_data * s_data + s*s)
    c_out = lambda s : s*s_data/torch.sqrt(s_data * s_data + s*s)
    c_skip = lambda s : s_data*s_data/(s_data * s_data + s*s)
    c_noise = lambda s : torch.log(s)/4

    model = Model(info.image_channels, 50, 10, 64).to(device) 
    optimizer = torch.optim.Adam(model.parameters(), lr = lr)

    criterion = nn.MSELoss().to(device) 
    fid = FrechetInceptionDistance(
             feature=2048,
             reset_real_features=False,
             normalize=True,  # Expects float tensors in [0, 1]
          ).to(device)

    model.train()
    
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=nb_epochs * len(dl.train), # changing the lr for each batch
        pct_start=0.02, cycle_momentum=False,
    ) if use_scheduler else None

    losses = []
    FID_s = []
    fid_epochs = []
    epochs = []
    os.makedirs("images", exist_ok=True)

    print("feeding FID with real images")
    for real_images, _ in iter(dl.valid):
        real_images = real_images.to(device).clamp(-1, 1).add(1).div(2)
        if real_images.shape[1] == 1:
            real_images = real_images.repeat(1, 3, 1, 1)
        fid.update(real_images, real=True)

    print("training...")
    for e in tqdm.tqdm(range(nb_epochs)):
        epoch_loss = 0.0
        for input, _ in iter(dl.train):
            input = input.to(device)
            batch_size = input.shape[0]
            sigmas = sample_sigma(batch_size).to(device) #.unsqueeze(0)  # batch of sigmas
            sigmas = sigmas.view(-1, 1, 1, 1) #sigmas[:, None, None, None]
            eps = torch.randn_like(input) #(batch_size, 1, 32, 32).to(device)

            x = input + eps * sigmas

            x_out = model(c_in(sigmas) * x, c_noise(sigmas.squeeze(1, 2, 3))) 
            target = (input - c_skip(sigmas) * x) / c_out(sigmas)
            loss = criterion(x_out, target)

            model.zero_grad()
            loss.backward()
            optimizer.step()
            if scheduler is not None : scheduler.step()
            epoch_loss += loss.item()

        epoch_loss /= len(dl.train)
        losses.append(epoch_loss)
        epochs.append(e)
        tqdm.tqdm.write(f"epoch {e+1}: loss = {epoch_loss:.4f}, lr = {lr if not use_scheduler else scheduler.get_last_lr()[0]:.2e}")

        checkpoint = {
                'image_channels' : info.image_channels,
                's_data' : s_data,
                'nb_epochs_finished':e+1,
                'model_state':model.state_dict(),
                'optimizer_state':optimizer.state_dict()
        }
        
        model_name = "checkpoint"
        model_name = model_name + "_scheduler.pth" if use_scheduler else model_name + ".pth"
        torch.save(checkpoint, model_name)

        if e % saving_step == 0 or e == nb_epochs-1:
            sample_images(model_name=model_name, display_images=False, sample_identifier=f"epoch-{e}", seed=0)
            artificial_images = sample_images(model_name=model_name, n_images=2000, display_images=False, save_images=False, seed=0)
            with torch.no_grad():
                for batch in artificial_images.split(32):
                    batch = batch.to(device)
                    if batch.shape[1] == 1:
                        batch = batch.repeat(1, 3, 1, 1)
                    fid.update(batch, real=False)     

                score = fid.compute().item()
                fid.reset()
                FID_s.append(score)
                fid_epochs.append(e)


        plt.figure()
        plt.plot(epochs, losses)
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.yscale("log")
        plt.savefig(f"images/loss_{model_name[:-4]}.png", bbox_inches='tight')
        plt.close()

        plt.figure()
        plt.plot(fid_epochs, FID_s)
        plt.xlabel("epoch")
        plt.ylabel("FID")
        plt.yscale("log")
        plt.savefig(f"images/FID_{model_name[:-4]}.png", bbox_inches='tight')
        plt.close()



if __name__ == "__main__":

    dl, info = load_dataset_and_make_dataloaders(
        dataset_name='FashionMNIST',
        root_dir='data',
        batch_size=32,
        num_workers=6,
        pin_memory=gpu,
    )

    print(info)

    for x, y in dl.train:
        print(x.shape)
        print(y.shape)
        break

    train(dl, info, nb_epochs=80, lr=2e-4, use_scheduler=False, saving_step=10)
    train(dl, info, nb_epochs=200, lr=1e-3, use_scheduler=True, saving_step=20)
