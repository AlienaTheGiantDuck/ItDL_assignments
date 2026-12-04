# %% [markdown]
# # Introduction to Deep Learning, Assignment 2, Task 1
# 
# **Group 67:** Angelos, Aladin, Aliena
# 
# <img src="https://lilianweng.github.io/lil-log/assets/images/three-generative-models.png" width="500">
# 
# We will cover two generative models for generating novel images    
# and a non-generative model as a simplified example using **PyTorch**:
# 
# 1. Variational Autoencoders (**VAEs**)
# 2. Generative Adversarial Networks (**GANs**)
# 3. Convolutional Autoencoder Example (**CAE**)

# %%
import os
import json # for saving the training histories of the experiments
import random # for setting seed
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import glob # used for finding the data path
from PIL import Image # used for scaling the Image Dataset from 512x512 -> 64x64
import kagglehub # used to load the dataset

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Set device (use GPU if available, otherwise CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

def set_seed(seed=67):
    """Make runs reproducible: fix every random number generator we use."""
    random.seed(seed)                    # Python's built-in random
    np.random.seed(seed)                 # NumPy (e.g. sample_indices, rng choices)
    torch.manual_seed(seed)              # PyTorch on CPU: weight init, randn, shuffling
    torch.cuda.manual_seed_all(seed)     # PyTorch on GPU

set_seed(67)#group number

# %%
path = kagglehub.dataset_download("andrewmvd/animal-faces")

print("Path to dataset files:", path)

# %% [markdown]
# ### Dataset
# 
# We use the **Animal Faces-HQ (AFHQ)** dataset ([Kaggle](https://www.kaggle.com/datasets/andrewmvd/animal-faces)), introduced in the StarGAN v2 paper (Choi et al., 2020).
# 
# - High-quality, aligned animal face images, originally 512×512×3 (JPEG).
# - Three classes: **cat**, **dog** and **wild** (lions, tigers, foxes, wolves, etc.).
# - We use only the **train split**: 14,630 images (cat 5,153 · dog 4,739 · wild 4,738), so the classes are nearly balanced.
# - The images are resized to **64×64×3** (LANCZOS resampling) and cached as `afhq_64x64.npy`. The class labels are kept in `afhq_64x64_labels.npy`. They are not used for training, only for the latent space analysis.
# 

# %%
root = os.path.join(path, 'afhq')      # 'path' comes from kagglehub above
classes = ['cat', 'dog', 'wild']       # label index = position in this list: 0=cat, 1=dog, 2=wild

# Only do the slow resizing if the cached .npy files don't exist yet
if not (os.path.exists('afhq_64x64.npy') and os.path.exists('afhq_64x64_labels.npy')):
    images, labels = [], []
    for c, name in enumerate(classes):
        files = sorted(glob.glob(os.path.join(root, 'train', name, '*.jpg')))  # only .jpg files, in a fixed order
        assert len(files) > 0, f"No images found in train/{name}, check `root`"  # fail loudly if the folder is wrong
        for f in tqdm(files, desc=f'train/{name}'):                # tqdm is used to show us a progress bar for every loop
            img = Image.open(f).convert('RGB')                     # make sure every image has 3 channels
            img = img.resize((64, 64), Image.LANCZOS)              # 512 -> 64, LANCZOS anti-aliases when downscaling
            images.append(np.asarray(img, dtype=np.uint8))         # PIL image -> numpy array (64, 64, 3)
            labels.append(c)                                       # species label, only used later for analysis
    np.save('afhq_64x64.npy', np.stack(images))             # (N, 64, 64, 3) uint8, same format as the tutorial's .npy
    np.save('afhq_64x64_labels.npy', np.array(labels))      # (N,) with 0=cat, 1=dog, 2=wild

# Load the cached dataset 
X = np.load('afhq_64x64.npy')
y = np.load('afhq_64x64_labels.npy')
vis_idx = np.concatenate([np.where(y == c)[0][:3] for c in range(3)])  # 3 cats, 3 dogs, 3 wild: the fixed images used in all reconstruction plots

print(X.shape, X.dtype, np.bincount(y))       # (14630, 64, 64, 3) uint8 [5153 4739 4738]

# %% [markdown]
# Defining the functions:  
# - `load_real_samples` loads real samples and converts them to tensors. If `scale=True` scales them to [-1,1] for GANs Tanh activation.  
# - `grid_plot` plots the generated (and real) images. If `save=True` the images are also saved to `results/`. If `scale=True` we rescale them to [0,1] in the case of GANs.  
# - `plot_history` plots the average loss (y-axis) per epoch (x-axis). If an `ax` is given it draws on that subplot, so several curves can be placed side by side in one figure.  
# 
# Helpers for the experiments:  
# - `save_history` / `load_history` store a run's history as `results/<run_name>_history.json`, so the comparisons still work after a kernel restart without retraining.  
# - `compare_histories` overlays one history key (e.g. `'kl'`) for several runs, `runs = {run_name: history}`.  
# - `summary_table` prints the mean ± std over the last 10 epochs per run. The std measures how stable the end of training is.  
# - `compare_grids` shows several image sets as rows of one figure (one row per run), for side-by-side comparisons.

# %%
# Loading real samples and converting to PyTorch tensors (N, C, H, W)
def load_real_samples(scale=False, path='afhq_64x64.npy'):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run the AFHQ conversion cell first.")
    X = np.load(path)

    # Convert from uint8 [0, 255] (N, H, W, C) to float32 [0, 1] or [-1, 1] (N, C, H, W)
    X = X.astype(np.float32)
    if scale:
        # Scale to [-1, 1] for GANs (matching Tanh activation output)
        X = (X - 127.5) / 127.5
    else:
        # Scale to [0, 1] for CAE and VAE (matching Sigmoid activation output)
        X = X / 255.0

    # Permute dimensions to PyTorch format: (N, C, H, W)
    X = np.transpose(X, (0, 3, 1, 2))
    return torch.tensor(X, dtype=torch.float32)

# We will use this function to display the output of our models throughout this notebook
def grid_plot(images, epoch='', name='', n=3, save=False, scale=False):
    if isinstance(images, torch.Tensor):
        images = images.detach().cpu().numpy()

    # Transpose back from (N, C, H, W) to (N, H, W, C) for matplotlib
    if images.ndim == 4 and images.shape[1] in [1, 3]:
        images = np.transpose(images, (0, 2, 3, 1))

    if scale:
        # Rescale from [-1, 1] to [0, 1] for plotting
        images = (images + 1.0) / 2.0
    images = np.clip(images, 0.0, 1.0)

    fig, axes = plt.subplots(n, n, figsize=(6, 6))
    for index, ax in enumerate(axes.flat):
        if index < len(images):
            ax.imshow(images[index])
        ax.axis('off')
    fig.suptitle(f"{name} {epoch}", fontsize=14)
    plt.tight_layout()
    if save:
        os.makedirs('results', exist_ok=True)
        tag = name.replace(' ', '_') or 'plot'                         # the plot's name goes into the filename
        suffix = f"_e{epoch:03d}" if isinstance(epoch, int) else ""    # add the epoch only if one was given
        plt.savefig(f"results/{tag}{suffix}.png", dpi=100)             # save BEFORE showing
    plt.show()                                                         # display in the notebook

def plot_history(history, title='', keys=None, ylabel='Loss', ax=None):
    """Plot the per-epoch curves stored in a history dict. `keys` picks which curves (default: all).
    If `ax` is given, draw on that subplot (the caller creates, saves and shows the figure);
    otherwise create and show a figure of its own."""
    keys = keys or list(history.keys())
    standalone = ax is None                       # no ax given -> make and show our own figure
    if standalone:
        fig, ax = plt.subplots(figsize=(6, 3.5))
    for k in keys:
        ax.plot(range(1, len(history[k]) + 1), history[k], label=k)
    ax.set_xlabel('Epoch')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    if standalone:
        plt.tight_layout()
        plt.show()

# ---------- Helpers for the experiments ----------

def save_history(history, run_name):
    """Store a run's history as results/<run_name>_history.json (survives kernel restarts)."""
    os.makedirs('results', exist_ok=True)
    with open(f'results/{run_name}_history.json', 'w') as f:
        json.dump(history, f)

def load_history(run_name):
    """Load a history saved with save_history."""
    with open(f'results/{run_name}_history.json') as f:
        return json.load(f)

def compare_histories(runs, key, title='', ylabel=None, ax=None):
    """Overlay one history key (e.g. 'kl') for several runs. `runs` = {run_name: history}."""
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(6, 3.5))
    for name, h in runs.items():
        ax.plot(range(1, len(h[key]) + 1), h[key], label=name)
    ax.set_xlabel('Epoch')
    ax.set_ylabel(ylabel or key)
    ax.set_title(title or key)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    if standalone:
        plt.tight_layout()
        plt.show()

def summary_table(runs, keys, last_n=10):
    """Print mean ± std of each key over the last `last_n` epochs per run (std = how stable the end of training is)."""
    header = f"{'run':<18}" + ''.join(f"{k:>24}" for k in keys)
    print(f"Mean ± std over the last {last_n} epochs")
    print(header)
    print('-' * len(header))
    for name, h in runs.items():
        cells = ''
        for k in keys:
            values = np.array(h[k][-last_n:])
            cells += f"{values.mean():>14.3f} ± {values.std():<7.3f}"
        print(f"{name:<18}{cells}")

def compare_grids(rows, title='', scale=False, save_path=None):
    """rows = {label: images (n, C, H, W)}: one strip of images per label, all in one figure."""
    fig, axes = plt.subplots(len(rows), 1, figsize=(12, 1.4 * len(rows)))
    for ax, (label, imgs) in zip(np.atleast_1d(axes), rows.items()):
        strip = torch.cat(list(imgs.detach().cpu()), dim=2)    # n images side by side: (C, H, n*W)
        if scale:
            strip = (strip + 1) / 2                            # GAN outputs: [-1, 1] -> [0, 1]
        ax.imshow(strip.permute(1, 2, 0).clamp(0, 1))          # (C, H, W) -> (H, W, C) for matplotlib
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, ha='right', va='center')
    fig.suptitle(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')   # save before show
    plt.show()
    
dataset = load_real_samples()
sample_indices = np.random.randint(0, len(dataset), min(9, len(dataset)))
grid_plot(dataset[sample_indices], name='AFHQ dataset (64x64x3)', n=3)


# %% [markdown]
# ## 2.1 Building The Convolutional Encoder and Decoder
# 
# The generative models that we are going to cover both have the following components:
# 
# 1. A downsampling architecture (encoder in case of VAE, and discriminator in case of GAN) to either extract features from the data or model its distribution.
# 2. An upsampling architecture (decoder for VAE, generator for GAN) that will use some kind of latent vector to generate new samples that resemble the data that it was trained on.
# 
# Since we are going to be dealing with images, we are going to use convolutional networks for upsampling and downsampling.

# %%
class ConvEncoder(nn.Module):
    """
    Build a basic downsampling convolutional network in PyTorch
    """
    def __init__(self, in_channels=3, out_dim=512, filters=128, n_downsampling_layers=4, out_activation='sigmoid'):
        super().__init__()
        layers = []
        c_in = in_channels                      # 1st conv sees the 3 RGB channels
        for _ in range(n_downsampling_layers):  # each pass builds a new, independent layer
            layers.append(nn.Conv2d(c_in, filters, kernel_size=3, stride=2, padding=1))  # stride 2 halves H and W: 64 -> 32 -> 16 -> 8 -> 4
            layers.append(nn.ReLU(inplace=True))
            c_in = filters                      # later convs see the 128 feature maps of the previous layer
        self.conv_net = nn.Sequential(*layers)  # chain the layers in order (* unpacks the list)
        self.flatten = nn.Flatten()             # (N, 128, 4, 4) -> (N, 2048)

        # 64x64 after 4 downsamplings (stride 2) becomes 4x4 spatial resolution
        self.fc = nn.Linear(filters * 4 * 4, out_dim)  # fully connected: combines all 2048 features into the 512-number code
        self.out_activation = out_activation           # a setting (string), applied in forward()

    # NOTE padding=1 adds a border of zeros so edge pixels are used and the size halves exactly.
    #      The hardcoded 4*4 only works for 64x64 inputs with 4 downsampling layers.

    def forward(self, x):                # x: (N, 3, 64, 64)
        h = self.conv_net(x)             # -> (N, 128, 4, 4)
        h = self.flatten(h)              # -> (N, 2048)
        out = self.fc(h)                 # -> (N, 512)
        if self.out_activation == 'sigmoid':
            return torch.sigmoid(out)    # squash to (0, 1)
        elif self.out_activation == 'tanh':
            return torch.tanh(out)       # squash to (-1, 1)
        return out                       # raw values (any real number)


class ConvDecoder(nn.Module):
    """
    Build a deconvolutional network for decoding/upscaling latent vectors in PyTorch

    When building the deconvolutional architecture, usually it is best to use the same layer sizes that
    were used in the downsampling network and ConvTranspose2d layers are used instead of Conv2d layers.
    Using matching layers and hyperparameters ensures that the dimensionality of our output matches the
    shape of our input images (64x64x3).
    """
    def __init__(self, latent_dim=512, out_channels=3, filters=128, n_upsampling_layers=4, activation_out='sigmoid', batchnorm=False):
        super().__init__()
        self.filters = filters                               # stored because forward() needs it for the reshape
        self.fc = nn.Linear(latent_dim, filters * 4 * 4)     # reverse of the encoder's fc: 512 -> 2048
        layers = []
        for _ in range(n_upsampling_layers):
            layers.append(nn.ConvTranspose2d(filters, filters, kernel_size=3, stride=2, padding=1, output_padding=1))  # doubles H and W: 4 -> 8 -> 16 -> 32 -> 64
            if batchnorm:
                layers.append(nn.BatchNorm2d(filters))       # optional (off by default): normalise each feature map over the batch, DCGAN-style
            layers.append(nn.ReLU(inplace=True))
        self.deconv_net = nn.Sequential(*layers)
        self.conv_out = nn.Conv2d(filters, out_channels, kernel_size=3, stride=1, padding=1)  # stride 1 keeps 64x64; 128 feature maps -> 3 RGB channels
        self.activation_out = activation_out

    # NOTE output_padding=1: going down, both 7 and 8 become 4, so going up the size is ambiguous.
    #      output_padding picks 8 (exact doubling). Without it you would get 7.

    def forward(self, z):                    # z: (N, 512)
        h = F.relu(self.fc(z))               # -> (N, 2048)
        h = h.view(-1, self.filters, 4, 4)   # reverse of Flatten -> (N, 128, 4, 4); -1 = work out the batch size
        h = self.deconv_net(h)               # -> (N, 128, 64, 64)
        out = self.conv_out(h)               # -> (N, 3, 64, 64)
        if self.activation_out == 'sigmoid':
            return torch.sigmoid(out)        # pixels in (0, 1), matching data scaled to [0, 1] (CAE/VAE)
        elif self.activation_out == 'tanh':
            return torch.tanh(out)           # pixels in (-1, 1), matching data scaled to [-1, 1] (GAN)
        return out


# %% [markdown]
# ### Convolutional Autoencoder
# 
# Using these two basic building blocks we can now build a Convolutional Autoencoder (CAE).
# 
# Even though it's not a generative model, CAE is a great way to illustrate how these two components (convolutional and deconvolutional networks) can be used together to reconstruct images.
# 
# You can view such model as a compression/dimensionality reduction method as each image gets compressed to a vector of numbers by the encoder and gets decompressed back into an image using the decoder network.
# 

# %% [markdown]
# We build the class `CAE` that uses both Encoder and Decoder to initialize our model

# %%
class CAE(nn.Module):
    def __init__(self, in_channels=3, latent_dim=512, filters=128):
        super().__init__()
        self.encoder = ConvEncoder(in_channels=in_channels, out_dim=latent_dim, filters=filters, out_activation='sigmoid')
        self.decoder = ConvDecoder(latent_dim=latent_dim, out_channels=in_channels, filters=filters, activation_out='sigmoid')

    def forward(self, x):
        z = self.encoder(x)          # image -> latent code z
        return self.decoder(z)       # latent code z -> reconstructed image

# %% [markdown]
# We define `train_cae`, the training function for the CAE, with parameters:
# - `model`: the CAE to train (already moved to `device`)
# - `dataset`: image tensor (N, 3, 64, 64) scaled to [0, 1]
# - `epochs`: number of full passes over the dataset
# - `batch_size`: images per weight update
# - `lr`: learning rate for Adam
# - `show_every`: plot reconstructions every this many epochs (and after the last one)
# - `save`: if `True`, the plots are also saved to `results/`
# - `run_name`: label used in plot titles and filenames, to tell experiments apart
# 
# It returns a `history` dict with the average loss per epoch, which we plot with `plot_history`.

# %%
def train_cae(model, dataset, epochs=50, batch_size=64, lr=1e-3, show_every=10, save=False, run_name='CAE'):
    """Train a CAE and return its loss history: {'loss': [average loss per epoch]}."""
    optimizer = optim.Adam(model.parameters(), lr=lr)  # created here, so it always belongs to *this* model
    criterion = nn.BCELoss()

    # Load the data in batches of 64 so we don't flood the GPU memory; shuffle gives a new random order every epoch
    dataloader = DataLoader(TensorDataset(dataset), batch_size=batch_size, shuffle=True)
    history = {'loss': []}                             # one value appended per epoch

    samples = dataset[vis_idx].to(device)              # 3 cats, 3 dogs, 3 wild: the same images at every check
    grid_plot(samples, name=f'{run_name} originals', n=3, save=save)  # the originals never change, so show them once

    for epoch in range(epochs):                        # outer: one epoch = one full pass over the dataset
        model.train()
        total_loss = 0.0
        for (batch_x,) in dataloader:                  # inner: one batch = one weight update
            batch_x = batch_x.to(device)               # move the batch to the GPU (the model is there too)
            optimizer.zero_grad()                      # clear old gradients
            recon = model(batch_x)                     # forward: image -> z -> reconstruction
            loss = criterion(recon, batch_x)           # BCE between reconstruction and original
            loss.backward()                            # compute gradients for all weights
            optimizer.step()                           # Adam updates the weights
            total_loss += loss.item() * len(batch_x)   # loss.item() is the average loss of the batch

        # NOTE len(batch_x): BCELoss returns the mean over all pixel values in the batch (N x 3 x 64 x 64).
        #      The last batch is smaller (14,630 = 228 x 64 + 38), so weighting by batch size and dividing
        #      by the dataset size gives a correct average BCE per pixel value over the whole epoch.


        avg_loss = total_loss / len(dataset)
        history['loss'].append(avg_loss)               # keep the loss for plotting, instead of only printing it
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")

        # Qualitative check every `show_every` epochs (and after the last one)
        if (epoch + 1) % show_every == 0 or epoch + 1 == epochs:
            model.eval()                               # eval mode for layers like Dropout/BatchNorm 
            with torch.no_grad():                      # no gradients needed, we only look
                reconstructed = model(samples)         # reconstruct the same 9 images with the model under training
                grid_plot(reconstructed, epoch + 1, name=f'{run_name} reconstructed', n=3, save=save)

    return history

# %%
# Model dimensions and building the CAE
latent_dim = 512
num_filters = 128

set_seed(67)                                                                          # same starting weights every run
cae = CAE(in_channels=3, latent_dim=latent_dim, filters=num_filters).to(device)       # randomly initialize our CAE
cae_history = train_cae(cae, dataset, epochs=50, save=True, run_name="CAE")          # train it and keep the loss curve
plot_history(cae_history, title='CAE training loss (BCE)')
torch.save(cae.state_dict(), 'cae.pt')     # state_dict = all learned weights, as a dict of tensors
save_history(cae_history, 'CAE')           # keep the loss curve on disk too

# %% [markdown]
# ---
# ---
# 
# ## 2.2 Variational Autoencoders (VAEs)
# 
# #### Encoder network
# This defines the approximate posterior distribution $q(z|x)$, which takes as input an observation and outputs parameters for the conditional distribution of the latent representation (mean $\mu$ and log-variance $\log \sigma^2$). We output log-variance instead of variance directly for numerical stability.
# 
# #### Decoder network
# This defines the conditional distribution $p(x|z)$, taking latent sample $z$ as input and reconstructing the observation. We model the latent prior as a standard unit Gaussian $\mathcal{N}(0, I)$.
# 
# #### Reparameterization trick
# To sample $z$ differentiably during training, we apply the reparameterization trick:
# $$z = \mu + \sigma \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$
# where $\sigma = \exp(0.5 \cdot \log \sigma^2)$.
# 
# #### Loss Function
# The VAE loss consists of two parts:
# 1. **Reconstruction loss:** Binary cross entropy (or MSE) between reconstructed image and original image.
# 2. **KL Divergence:** Analytical KL divergence between $\mathcal{N}(\mu, \sigma^2)$ and $\mathcal{N}(0, I)$:
# $$\mathcal{L}_{\text{KL}} = -\frac{1}{2} \sum_{j} \left( 1 + \log \sigma_j^2 - \mu_j^2 - \sigma_j^2 \right)$$
# 

# %%
class VAE(nn.Module):
    def __init__(self, in_channels=3, latent_dim=64, filters=64, n_downsampling_layers=4):
        super().__init__()
        self.latent_dim = latent_dim
        self.filters = filters
        
        # Downsampling conv encoder backbone, rebuilt here because the VAE needs two output heads (mu, logvar).
        layers = []
        c_in = in_channels
        for _ in range(n_downsampling_layers):
            layers.append(nn.Conv2d(c_in, filters, kernel_size=3, stride=2, padding=1)) 
            layers.append(nn.ReLU(inplace=True))
            c_in = filters
        self.encoder_backbone = nn.Sequential(*layers)
        self.flatten = nn.Flatten()
        
        # Linear projection heads for mean and log-variance
        self.fc_mu = nn.Linear(filters * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(filters * 4 * 4, latent_dim)
        
        # Deconvolutional decoder, we use the predefined class
        self.decoder = ConvDecoder(latent_dim=latent_dim, out_channels=in_channels, filters=filters, activation_out='sigmoid')

    def encode(self, x):
        h = self.flatten(self.encoder_backbone(x))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar): # Reparameterization trick: z = mu + sigma * eps, so the noise sits in eps and gradients flow through mu, logvar.
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std # this is z, our latent vector.

    def forward(self, x):
        mu, logvar = self.encode(x)          # image -> parameters of q(z|x)
        z = self.reparameterize(mu, logvar)  # sample z ~ N(mu, sigma^2) differentiably
        recon = self.decoder(z)              # z -> reconstructed image
        return recon, mu, logvar

def vae_loss_function(recon_x, x, mu, logvar, beta=1.0):
    """Return (total, reconstruction, KL), each averaged per image. beta=1 is the standard VAE."""
    # Binary cross entropy reconstruction loss, summed over all pixels
    bce = F.binary_cross_entropy(recon_x, x, reduction='sum') / x.size(0)
    # Analytical KL divergence between N(mu, sigma^2) and N(0, I), summed over latent dims
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    # Dividing by x.size(0) (the batch size) gives the loss per image
    return bce + beta * kl, bce, kl


# %% [markdown]
# We define `train_vae`, built like `train_cae`, with parameters:
# - `model`, `dataset`, `epochs`, `batch_size`, `lr`, `show_every`, `save`, `run_name`: as in `train_cae`
# - `beta`: weight of the KL term, loss = recon + β·KL. β = 1 is the standard VAE; other values (β-VAE) trade reconstruction quality against a more regular latent space.
# 
# Differences from the CAE:
# - The history keeps the **reconstruction** and **KL** terms separately, because their balance shows how the VAE trains.
# - At every check we show **reconstructions** of the same 9 real images (decoded from μ, without sampling noise) and **new samples** decoded from 9 fixed random codes z ~ N(0, I), so we can watch the same codes improve over the epochs.

# %%
def train_vae(model, dataset, epochs=50, batch_size=64, lr=1e-3, beta=1.0, show_every=10, save=False, run_name='VAE'):
    """Train a VAE and return its history: {'loss', 'recon', 'kl'}, each a list with the per-image average per epoch."""
    optimizer = optim.Adam(model.parameters(), lr=lr)  # created here, so it always belongs to *this* model

    dataloader = DataLoader(TensorDataset(dataset), batch_size=batch_size, shuffle=True)
    history = {'loss': [], 'recon': [], 'kl': []}      # track both loss terms: their balance is the VAE's training dynamics

    samples = dataset[vis_idx].to(device)              # 3 cats, 3 dogs, 3 wild: the same images at every check
    fixed_z = torch.randn(9, model.latent_dim, device=device)  # the same 9 random codes at every check, to watch them evolve
    grid_plot(samples, name=f'{run_name} originals', n=3, save=save)

    for epoch in range(epochs):
        model.train()
        total_loss = total_recon = total_kl = 0.0
        for (batch_x,) in dataloader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            recon, mu, logvar = model(batch_x)                                        # forward: image -> (mu, logvar) -> z -> reconstruction
            loss, recon_loss, kl = vae_loss_function(recon, batch_x, mu, logvar, beta)
            loss.backward()
            optimizer.step()
            n = len(batch_x)                                                          # weight by batch size (last batch is smaller)
            total_loss += loss.item() * n
            total_recon += recon_loss.item() * n
            total_kl += kl.item() * n

        history['loss'].append(total_loss / len(dataset))
        history['recon'].append(total_recon / len(dataset))
        history['kl'].append(total_kl / len(dataset))
        print(f"Epoch {epoch+1}/{epochs} - Loss: {history['loss'][-1]:.1f} "
              f"(recon {history['recon'][-1]:.1f}, KL {history['kl'][-1]:.1f})")

        # Qualitative check every `show_every` epochs (and after the last one)
        if (epoch + 1) % show_every == 0 or epoch + 1 == epochs:
            model.eval()
            with torch.no_grad():
                mu, _ = model.encode(samples)                  # use the mean code (no sampling noise) for a clean reconstruction
                grid_plot(model.decoder(mu), epoch + 1, name=f'{run_name} reconstructed', n=3, save=save)
                grid_plot(model.decoder(fixed_z), epoch + 1, name=f'{run_name} sampled', n=3, save=save)  # new images from the prior

    return history

# %%
# Baseline VAE:(latent 64, filters 64)
latent_dim = 64
num_filters = 64

set_seed(67)                                                                          # same starting weights every run
vae = VAE(in_channels=3, latent_dim=latent_dim, filters=num_filters).to(device)
vae_history = train_vae(vae, dataset, epochs=50, batch_size=64, beta=1.0, save=True, run_name='VAE')

# Total loss and its two terms side by side, each on its own y-axis (KL is smaller in scale than recon)
fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
plot_history(vae_history, keys=['loss'], title='Total loss (per image)', ax=axes[0])
plot_history(vae_history, keys=['recon'], title='Reconstruction (BCE per image)', ax=axes[1])
plot_history(vae_history, keys=['kl'], title='KL divergence (per image)', ylabel='KL', ax=axes[2])
plt.tight_layout()
os.makedirs('results', exist_ok=True)
plt.savefig('results/VAE_losses.png', dpi=100)    # save before show
plt.show()

torch.save(vae.state_dict(), 'VAE.pt')     # weights and history under the run name, so the experiments below can load the baseline
save_history(vae_history, 'VAE')

# %% [markdown]
# ### VAE experiments
# 
# Following the assignment's suggestion, we vary the latent dimensionality, the conv architecture (number of filters) and the batch size, plus one β-VAE run. Each run changes **one** setting of the baseline (latent 64, filters 64, batch 64, β = 1) and trains for 50 epochs from `set_seed(67)`:
# 
# | Run | Change | Why |
# |---|---|---|
# | `VAE` | baseline | reference |
# | `VAE_latent32` | latent_dim 64 → 32 | a tighter bottleneck: less information per image, so blurrier reconstructions, but a more compact latent space |
# | `VAE_latent128` | latent_dim 64 → 128 | more room in the bottleneck: sharper reconstructions? Or does the KL term leave the extra dimensions unused? |
# | `VAE_filters128` | filters 64 → 128 | wider conv layers in the encoder and decoder: more capacity at the same latent size |
# | `VAE_batch128` | batch 64 → 128 | less noisy gradient estimates, but only 115 instead of 229 weight updates per epoch, so this run changes two things at once |
# | `VAE_beta4` | β 1 → 4 | a stronger pull of q(z\|x) towards N(0, I): a more regular latent space (better samples and interpolations?) at the cost of reconstruction detail |
# 
# Notes for comparing:
# - The KL is summed over the latent dimensions, so runs with a different latent size don't have directly comparable KL values.
# - `VAE_beta4`'s total loss contains 4·KL, so compare its reconstruction and KL terms, not its total loss.
# - Each run cell saves its weights (`<run>.pt`) and history (`results/<run>_history.json`). The comparison cell reads the histories from disk, so the curves survive a kernel restart.

# %%
# VAE_latent32: latent_dim 64 -> 32 (everything else as the baseline)
set_seed(67)
vae_latent32 = VAE(in_channels=3, latent_dim=32, filters=64).to(device)
hist_latent32 = train_vae(vae_latent32, dataset, epochs=50, batch_size=64, beta=1.0, save=True, run_name='VAE_latent32')
torch.save(vae_latent32.state_dict(), 'VAE_latent32.pt')
save_history(hist_latent32, 'VAE_latent32')

# %%
# VAE_latent128: latent_dim 64 -> 128 (everything else as the baseline)
set_seed(67)
vae_latent128 = VAE(in_channels=3, latent_dim=128, filters=64).to(device)
hist_latent128 = train_vae(vae_latent128, dataset, epochs=50, batch_size=64, beta=1.0, save=True, run_name='VAE_latent128')
torch.save(vae_latent128.state_dict(), 'VAE_latent128.pt')
save_history(hist_latent128, 'VAE_latent128')

# %%
# VAE_filters128: filters 64 -> 128 in the encoder and decoder (everything else as the baseline)
set_seed(67)
vae_filters128 = VAE(in_channels=3, latent_dim=64, filters=128).to(device)
hist_filters128 = train_vae(vae_filters128, dataset, epochs=50, batch_size=64, beta=1.0, save=True, run_name='VAE_filters128')
torch.save(vae_filters128.state_dict(), 'VAE_filters128.pt')
save_history(hist_filters128, 'VAE_filters128')

# %%
# VAE_batch128: batch size 64 -> 128 (everything else as the baseline)
set_seed(67)
vae_batch128 = VAE(in_channels=3, latent_dim=64, filters=64).to(device)
hist_batch128 = train_vae(vae_batch128, dataset, epochs=50, batch_size=128, beta=1.0, save=True, run_name='VAE_batch128')
torch.save(vae_batch128.state_dict(), 'VAE_batch128.pt')
save_history(hist_batch128, 'VAE_batch128')

# %%
# VAE_beta4: beta 1 -> 4, a stronger KL term (everything else as the baseline)
set_seed(67)
vae_beta4 = VAE(in_channels=3, latent_dim=64, filters=64).to(device)
hist_beta4 = train_vae(vae_beta4, dataset, epochs=50, batch_size=64, beta=4.0, save=True, run_name='VAE_beta4')
torch.save(vae_beta4.state_dict(), 'VAE_beta4.pt')
save_history(hist_beta4, 'VAE_beta4')

# %%
# Collect the runs: histories from disk (works after a kernel restart too), models from the cells above
vae_names = ['VAE', 'VAE_latent32', 'VAE_latent128', 'VAE_filters128', 'VAE_batch128', 'VAE_beta4']
vae_runs = {name: load_history(name) for name in vae_names}
vae_models = {'VAE': vae, 'VAE_latent32': vae_latent32, 'VAE_latent128': vae_latent128,
              'VAE_filters128': vae_filters128, 'VAE_batch128': vae_batch128, 'VAE_beta4': vae_beta4}

# 1) Training curves of all runs on top of each other
fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
compare_histories(vae_runs, 'loss', title='Total loss (per image)', ylabel='Loss', ax=axes[0])
compare_histories(vae_runs, 'recon', title='Reconstruction (BCE per image)', ylabel='BCE', ax=axes[1])
compare_histories(vae_runs, 'kl', title='KL divergence (per image)', ylabel='KL', ax=axes[2])
plt.tight_layout()
plt.savefig('results/VAE_comparison_curves.png', dpi=100)        # save before show
plt.show()

# 2) Mean ± std over the last 10 epochs (std = how stable the end of training is)
summary_table(vae_runs, ['loss', 'recon', 'kl'])

# 3) Reconstructions of the same 9 real images by every run (decoded from mu, without sampling noise)
real_images = dataset[vis_idx].to(device)
with torch.no_grad():
    recons = {'original': real_images}
    for name, model in vae_models.items():
        model.eval()
        mu, _ = model.encode(real_images)
        recons[name] = model.decoder(mu)
compare_grids(recons, title='VAE reconstructions per run', save_path='results/VAE_comparison_recon.png')

# 4) 9 new samples from the prior N(0, I) per run
with torch.no_grad():
    samples = {}
    for name, model in vae_models.items():
        set_seed(0)                                              # makes this figure reproducible
        samples[name] = model.decoder(torch.randn(9, model.latent_dim, device=device))
compare_grids(samples, title='VAE samples from N(0, I) per run', save_path='results/VAE_comparison_samples.png')

# %% [markdown]
# ---
# 
# ## 2.3 Generative Adversarial Networks (GANs)
# 
# ### GAN architecture
# Generative adversarial networks consist of two models: a generative model and a discriminative model.
# 
# **The discriminator** model is a classifier that determines whether a given image looks like a real image from the dataset or like an artificially created image. This is a binary classifier implemented as a convolutional neural network (CNN).
# 
# **The generator** model takes random input vectors (noise) and transforms them into images through a deconvolutional neural network.
# 
# Over the course of training iterations, the weights in the discriminator and the generator are updated through backpropagation. The discriminator learns to distinguish real images from generated ones, while the generator learns to produce convincing images that deceive the discriminator.
# 

# %%
class Discriminator(nn.Module):
    """Discriminator: 4 stride-2 convs (3x3, LeakyReLU 0.2), 3x64x64 -> filters x 4 x 4, then linear + sigmoid = probability that the image is real."""
    def __init__(self, in_channels=3, filters=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, filters, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(filters * 4 * 4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


class Generator(nn.Module):
    """
    Generator deconvolutional network with Tanh output activation in [-1, 1]
    """
    def __init__(self, latent_dim=256, out_channels=3, filters=128, batchnorm=False):
        super().__init__()
        # batchnorm=True adds BatchNorm2d after each ConvTranspose2d (stabilization experiment, off by default)
        self.decoder = ConvDecoder(latent_dim=latent_dim, out_channels=out_channels, filters=filters, activation_out='tanh', batchnorm=batchnorm)

    def forward(self, z):
        return self.decoder(z)


# %% [markdown]
# ### Defining the GAN training function
# 
# We define `train_gan` with parameters:
# - `generator`, `discriminator`: the two networks to train (already moved to `device`)
# - `dataset_scaled`: image tensor (N, 3, 64, 64) scaled to [-1, 1], matching the generator's Tanh output
# - `latent_dim`: size of the noise vector z fed to the generator
# - `epochs`, `batch_size`, `show_every`, `save`, `run_name`: as in `train_cae` / `train_vae`
# - `lr`, `beta_1`: Adam settings for both networks (DCGAN defaults: 0.0002 and 0.5)
# - `real_label`: the discriminator's target for real images. 1.0 is the standard GAN; 0.9 gives one-sided label smoothing (stabilization experiment). The generator always aims for 1.
# 
# Differences from the VAE:
# - There is no encoder, so there are no reconstructions. At every check we only show **samples** decoded from 9 fixed noise vectors, so we can watch the same codes improve over the epochs.
# - The history keeps four values per epoch: the two losses `d_loss`, `g_loss` and the discriminator's average outputs `d_real` = D(x) on real images and `d_fake` = D(G(z)) on generated images. GAN losses don't fall steadily like the VAE loss, because the two networks compete, so D(x) and D(G(z)) are the clearer signal of whether training is balanced.

# %%
def train_gan(generator, discriminator, dataset_scaled, latent_dim, epochs=50, batch_size=64,
              lr=0.0002, beta_1=0.5, real_label=1.0, show_every=10, save=False, run_name='GAN'):
    """Train a GAN and return its history: {'d_loss', 'g_loss', 'd_real', 'd_fake'}, each a list with the average per epoch."""
    # lr=0.0002 and beta_1=0.5 are the DCGAN settings, standard practice for GANs. beta_1=0.5 (instead of Adam's default 0.9)
    # gives less momentum, so each network reacts faster to its changing opponent, which makes training more stable.
    optimizer_d = optim.Adam(discriminator.parameters(), lr=lr, betas=(beta_1, 0.999))
    optimizer_g = optim.Adam(generator.parameters(), lr=lr, betas=(beta_1, 0.999))
    criterion = nn.BCELoss()

    # NOTE With 14,630 images and batches of 64, we get 228 full batches plus one leftover batch of 38 images, drop_last=True skips it.
    dataloader = DataLoader(TensorDataset(dataset_scaled), batch_size=batch_size, shuffle=True, drop_last=True)
    history = {'d_loss': [], 'g_loss': [], 'd_real': [], 'd_fake': []}

    fixed_z = torch.randn(9, latent_dim, device=device)   # the same 9 noise vectors at every check, to watch them evolve

    for epoch in range(epochs):
        generator.train()
        discriminator.train()
        sums = {k: 0.0 for k in history}                  # running sums over the batches of this epoch
        for (real_images,) in dataloader:
            current_batch_size = real_images.size(0)
            real_images = real_images.to(device)

            real_labels = torch.full((current_batch_size, 1), real_label, device=device)  # D's target for real images (0.9 = one-sided label smoothing)
            fake_labels = torch.zeros(current_batch_size, 1, device=device)

            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_d.zero_grad()

            # Loss on real images
            outputs_real = discriminator(real_images)
            d_loss_real = criterion(outputs_real, real_labels)

            # Loss on fake images
            z = torch.randn(current_batch_size, latent_dim, device=device) # A vector of random noise
            fake_images = generator(z)
            outputs_fake = discriminator(fake_images.detach()) # detach: cut the link to the generator so this loss only updates the discriminator
            d_loss_fake = criterion(outputs_fake, fake_labels)

            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            optimizer_d.step()

            # -----------------
            #  Train Generator
            # -----------------
            optimizer_g.zero_grad()
            outputs = discriminator(fake_images)
            g_loss = criterion(outputs, torch.ones_like(outputs)) # Generator wants discriminator to output 1 (real); smoothing only applies to D
            g_loss.backward()
            optimizer_g.step()

            # Keep track of the losses and of D's average outputs (all batches have the same size thanks to drop_last)
            sums['d_loss'] += d_loss.item()
            sums['g_loss'] += g_loss.item()
            sums['d_real'] += outputs_real.mean().item()   # D(x): how "real" the Discriminator finds the real images
            sums['d_fake'] += outputs_fake.mean().item()   # D(G(z)): how "real" the Discriminator finds the fakes (before its update)

        for k in history:
            history[k].append(sums[k] / len(dataloader))   # average over the batches of this epoch
        print(f"Epoch {epoch+1}/{epochs} - D loss: {history['d_loss'][-1]:.3f}, G loss: {history['g_loss'][-1]:.3f}, "
              f"D(x): {history['d_real'][-1]:.2f}, D(G(z)): {history['d_fake'][-1]:.2f}")

        # Qualitative check every `show_every` epochs (and after the last one)
        if (epoch + 1) % show_every == 0 or epoch + 1 == epochs:
            generator.eval()
            with torch.no_grad():
                grid_plot(generator(fixed_z), epoch + 1, name=f'{run_name} sampled', n=3, save=save, scale=True)  # scale: [-1, 1] -> [0, 1]

    return history

# %%
# Baseline GAN: the tutorial architecture (latent 256, filters 128), data scaled to [-1, 1]
latent_dim = 256
num_filters = 128
dataset_scaled = load_real_samples(scale=True)

set_seed(67)                                                                          # same starting weights every run
generator = Generator(latent_dim=latent_dim, out_channels=3, filters=num_filters).to(device)
discriminator = Discriminator(in_channels=3, filters=num_filters).to(device)
gan_history = train_gan(generator, discriminator, dataset_scaled, latent_dim=latent_dim, epochs=50, batch_size=64, save=True, run_name='GAN')

# Losses and D's outputs side by side: the losses alone don't show the balance between the two networks
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
plot_history(gan_history, keys=['d_loss', 'g_loss'], title='GAN losses (BCE)', ax=axes[0])
plot_history(gan_history, keys=['d_real', 'd_fake'], title='Discriminator outputs: D(x) and D(G(z))', ylabel='Average D output', ax=axes[1])
axes[1].set_ylim(0, 1)                              # D outputs are probabilities
plt.tight_layout()
os.makedirs('results', exist_ok=True)
plt.savefig('results/GAN_losses.png', dpi=100)      # save before show
plt.show()

torch.save(generator.state_dict(), 'GAN_G.pt')      # weights and history under the run name, so the experiments below can load the baseline
torch.save(discriminator.state_dict(), 'GAN_D.pt')
save_history(gan_history, 'GAN')

# %% [markdown]
# *Note: the samples generated by small GANs are more diverse when compared to VAEs, however some samples might look strange and do not resemble the data the model was trained on.*
# 

# %% [markdown]
# ### GAN stabilization experiments
# 
# The baseline GAN was unstable in the first epochs (1-8), and later the discriminator slowly gained the upper hand (D(x) rising, D(G(z)) falling), which leaves the generator with weaker gradients. We try two standard stabilization techniques, one per run, keeping everything else as in the baseline (latent 256, filters 128, batch 64, 50 epochs, `set_seed(67)`):
# 
# | Run | Change | Why |
# |---|---|---|
# | `GAN` | baseline | reference |
# | `GAN_batchnorm` | `BatchNorm2d` after every `ConvTranspose2d` in the generator | normalises each feature map over the batch, keeping activations and gradients well-scaled, which should smooth the unstable start (DCGAN) |
# | `GAN_smooth09` | real targets 0.9 instead of 1 for the discriminator (one-sided label smoothing) | stops D from becoming over-confident on real images, so G keeps receiving useful gradients later in training |
# 
# Notes for comparing:
# - With label smoothing D is trained towards 0.9, so its D(x) levels off lower and its D loss can't reach 0 **by design**. This is not a sign that D got worse.
# - With BatchNorm, sampling uses `generator.eval()`, so BN uses its running statistics instead of the batch statistics.
# - Each run cell saves its weights (`<run>_G.pt`, `<run>_D.pt`) and history (`results/<run>_history.json`). The comparison cell reads the histories from disk, so the curves survive a kernel restart.

# %%
# GAN_batchnorm: BatchNorm2d after each ConvTranspose2d in the generator (everything else as the baseline)
set_seed(67)
gen_batchnorm = Generator(latent_dim=256, out_channels=3, filters=128, batchnorm=True).to(device)
disc_batchnorm = Discriminator(in_channels=3, filters=128).to(device)
hist_batchnorm = train_gan(gen_batchnorm, disc_batchnorm, dataset_scaled, latent_dim=256, epochs=50, batch_size=64,
                           save=True, run_name='GAN_batchnorm')
torch.save(gen_batchnorm.state_dict(), 'GAN_batchnorm_G.pt')
torch.save(disc_batchnorm.state_dict(), 'GAN_batchnorm_D.pt')
save_history(hist_batchnorm, 'GAN_batchnorm')

# %%
# GAN_smooth09: one-sided label smoothing, D's targets for real images are 0.9 instead of 1 (everything else as the baseline)
set_seed(67)
gen_smooth09 = Generator(latent_dim=256, out_channels=3, filters=128).to(device)
disc_smooth09 = Discriminator(in_channels=3, filters=128).to(device)
hist_smooth09 = train_gan(gen_smooth09, disc_smooth09, dataset_scaled, latent_dim=256, epochs=50, batch_size=64,
                          real_label=0.9, save=True, run_name='GAN_smooth09')
torch.save(gen_smooth09.state_dict(), 'GAN_smooth09_G.pt')
torch.save(disc_smooth09.state_dict(), 'GAN_smooth09_D.pt')
save_history(hist_smooth09, 'GAN_smooth09')

# %%
# Collect the runs: histories from disk (works after a kernel restart too), generators from the cells above
gan_names = ['GAN', 'GAN_batchnorm', 'GAN_smooth09']
gan_runs = {name: load_history(name) for name in gan_names}
gan_models = {'GAN': generator, 'GAN_batchnorm': gen_batchnorm, 'GAN_smooth09': gen_smooth09}

# 1) D's outputs and the two losses for all runs, on top of each other
fig, axes = plt.subplots(2, 2, figsize=(13, 7))
compare_histories(gan_runs, 'd_real', title='D(x) on real images', ylabel='Average D output', ax=axes[0, 0])
compare_histories(gan_runs, 'd_fake', title='D(G(z)) on generated images', ylabel='Average D output', ax=axes[0, 1])
for ax in axes[0]:
    ax.axhline(0.5, color='grey', linestyle='--', linewidth=1)   # 0.5 = D can't tell real from fake
    ax.set_ylim(0, 1)                                            # D outputs are probabilities
compare_histories(gan_runs, 'd_loss', title='Discriminator loss', ylabel='BCE', ax=axes[1, 0])
compare_histories(gan_runs, 'g_loss', title='Generator loss', ylabel='BCE', ax=axes[1, 1])
plt.tight_layout()
plt.savefig('results/GAN_comparison_curves.png', dpi=100)        # save before show
plt.show()

# 2) Mean ± std over the last 10 epochs (std = how stable the end of training is)
summary_table(gan_runs, ['d_loss', 'g_loss', 'd_real', 'd_fake'])

# 3) Final samples per run from the same 12 noise vectors (all runs have latent 256): look for artifacts and mode collapse
set_seed(0)                                                      # makes this figure reproducible
z = torch.randn(12, 256, device=device)
with torch.no_grad():
    samples = {}
    for name, G in gan_models.items():
        G.eval()                                                 # BatchNorm uses its running statistics when sampling
        samples[name] = G(z)
compare_grids(samples, title='GAN samples per run (same z for every run)', scale=True,
              save_path='results/GAN_comparison_samples.png')

# %% [markdown]
# ---
# 
# ## 2.4 Latent space exploration
# 
# We explore how points in the latent space map to generated images:
# 
# 1. **Random sampling**: z ~ N(0, I) → decoder / generator. Does the prior produce plausible new animals?
# 2. **Interpolation between random points**: z(α) = (1 − α)·z₁ + α·z₂ for α ∈ [0, 1], for both models. Smooth transitions mean the latent space is continuous, without "holes" that decode to garbage.
# 3. **Interpolation between real images (VAE)**: the encoder lets us start and end at real animals (cat → dog, dog → wild, wild → cat), using their encoded means μ.
# 4. **Manifold visualisation (VAE)**: encode every image to μ and project to 2D with PCA, coloured by species. The labels are only used here, so this shows whether the VAE organises the latent space by species without being told.
# 5. **Active dimensions (all VAE runs)**: how many latent dimensions each run actually uses. A dimension whose μ barely changes across images carries no information: the KL term has pushed it back to the prior. This links back to the latent-size and β experiments.
# 
# The GAN has no encoder, so parts 3–5 are VAE-only.

# %%
# Final models for the latent space analysis
final_vae, final_vae_name = vae_filters128, 'VAE_filters128'
final_gen, final_gan_name = gen_batchnorm, 'GAN_batchnorm'
final_vae.eval()
final_gen.eval()
gan_latent = final_gen.decoder.fc.in_features      # the generator's latent size (256), read from its first layer

def interpolate(z1, z2, steps=10):
    """Points on the straight line z(alpha) = (1 - alpha) * z1 + alpha * z2, alpha from 0 to 1. Returns (steps, latent_dim)."""
    alphas = torch.linspace(0, 1, steps, device=z1.device).unsqueeze(1)   # (steps, 1): broadcasts over the latent dims
    return (1 - alphas) * z1 + alphas * z2

def encode_all(model, data, batch_size=512):
    """Encode a whole dataset with a VAE and return the means mu as a numpy array (N, latent_dim)."""
    mus = []
    with torch.no_grad():
        for i in range(0, len(data), batch_size):          # in batches, so the GPU memory isn't flooded
            mu, _ = model.encode(data[i:i + batch_size].to(device))
            mus.append(mu.cpu())
    return torch.cat(mus).numpy()

# %%
# 1) Random sampling: 25 new images from the prior N(0, I) for each final model
set_seed(0)                                                      # makes this figure reproducible
with torch.no_grad():
    grid_plot(final_vae.decoder(torch.randn(25, final_vae.latent_dim, device=device)),
              name=f'{final_vae_name} samples from the prior', n=5, save=True)
    grid_plot(final_gen(torch.randn(25, gan_latent, device=device)),
              name=f'{final_gan_name} samples from the prior', n=5, save=True, scale=True)   # scale: [-1, 1] -> [0, 1]

# %%
# 2) Interpolation between random latent points: 3 pairs (z1 -> z2, 10 steps) per model
set_seed(1)                                                      # makes this figure reproducible
with torch.no_grad():
    vae_rows, gan_rows = {}, {}
    for p in range(3):
        z1, z2 = torch.randn(2, final_vae.latent_dim, device=device)
        vae_rows[f'pair {p + 1}'] = final_vae.decoder(interpolate(z1, z2))
        z1, z2 = torch.randn(2, gan_latent, device=device)
        gan_rows[f'pair {p + 1}'] = final_gen(interpolate(z1, z2))
compare_grids(vae_rows, title=f'{final_vae_name}: interpolation from z1 (left) to z2 (right)',
              save_path='results/latent_interp_random_VAE.png')
compare_grids(gan_rows, title=f'{final_gan_name}: interpolation from z1 (left) to z2 (right)', scale=True,
              save_path='results/latent_interp_random_GAN.png')

# %%
# 3) VAE: interpolation between two REAL images, through their encoded means mu
pairs = [(0, 3, 'cat -> dog'), (3, 6, 'dog -> wild'), (6, 0, 'wild -> cat')]   # positions in vis_idx: 0-2 cats, 3-5 dogs, 6-8 wild
real_images = dataset[vis_idx].to(device)
with torch.no_grad():
    mu, _ = final_vae.encode(real_images)
    rows = {}
    for a, b, label in pairs:
        path = final_vae.decoder(interpolate(mu[a], mu[b]))                       # 10 decoded steps from image a to image b
        rows[label] = torch.cat([real_images[a:a + 1], path, real_images[b:b + 1]])  # real image | 10 steps | real image
compare_grids(rows, title=f'{final_vae_name}: interpolation between real images (first and last column are the originals)',
              save_path='results/latent_interp_real_VAE.png')

# %%
# 4) Manifold: encode all images to mu and project them to 2D with PCA, coloured by species
mu_all = encode_all(final_vae, dataset)                          # (14630, latent_dim)
mu_centered = mu_all - mu_all.mean(axis=0)
U, S, Vt = np.linalg.svd(mu_centered, full_matrices=False)       # PCA via SVD: the rows of Vt are the principal directions
pcs = mu_centered @ Vt[:2].T                                     # (N, 2): coordinates on the first two components
explained = S**2 / np.sum(S**2)                                  # fraction of the variance per component

plt.figure(figsize=(6, 5))
for c, name in enumerate(classes):
    plt.scatter(pcs[y == c, 0], pcs[y == c, 1], s=3, alpha=0.3, label=name)
plt.xlabel(f'PC1 ({explained[0]:.0%} of variance)')
plt.ylabel(f'PC2 ({explained[1]:.0%} of variance)')
plt.title(f'{final_vae_name}: latent means mu, PCA projection')
plt.legend(markerscale=4)
plt.tight_layout()
plt.savefig('results/latent_pca_VAE.png', dpi=100)              # save before show
plt.show()

# 5) Active dimensions per VAE run: a dimension is "active" if its mu varies across images (variance > 0.01).
#    Inactive dimensions stay at the prior for every image, so they carry no information about the input.
for name, model in vae_models.items():
    model.eval()
    var = encode_all(model, dataset).var(axis=0)
    print(f"{name:<16} active dimensions: {(var > 0.01).sum():>3} / {len(var)}")


