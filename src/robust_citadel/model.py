"""Self-supervised component, model side: the convolutional masked autoencoder (CITADEL Sec. 3.1.3)."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS; set before CUDA starts

import numpy as np
import torch

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ConvMAE(torch.nn.Module):
    def __init__(self, size=8, ch=32, latent=16):
        super().__init__()
        nn = torch.nn
        h = size // 2
        self.enc = nn.Sequential(nn.Conv2d(1, ch, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.ReLU(),
                                 nn.Flatten(), nn.Linear(ch * h * h, latent))
        self.dec = nn.Sequential(nn.Linear(latent, ch * h * h), nn.ReLU(), nn.Unflatten(1, (ch, h, h)),
                                 nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1), nn.ReLU(),
                                 nn.Conv2d(ch, 1, 3, padding=1), nn.Sigmoid())

    def forward(self, x):
        return self.dec(self.enc(x))


def train_mae(model, imgs, feat_pix, cfg, seed):
    """Masked reconstruction (paper Eq. 2): hide MASK_RATIO of the feature pixels, MSE on the hidden ones."""
    g = torch.Generator().manual_seed(seed)
    X = torch.from_numpy(imgs)
    S = cfg["IMG_SIZE"]
    fp = feat_pix.to(DEVICE)
    n_mask = max(1, int(round(cfg["MASK_RATIO"] * len(fp))))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["MAE_LR"])
    model.train()
    last = float("nan")
    for _ in range(cfg["MAE_EPOCHS"]):
        perm = torch.randperm(len(X), generator=g)
        tot, nb = 0.0, 0
        for b in range(0, len(X), cfg["MAE_BATCH"]):
            xb = X[perm[b:b + cfg["MAE_BATCH"]]].to(DEVICE)
            B = xb.shape[0]
            pick = torch.rand(B, len(fp), device=DEVICE).argsort(1)[:, :n_mask]
            mask = torch.zeros(B, S * S, device=DEVICE).scatter_(1, fp[pick], 1.0).view(B, 1, S, S)
            rec = model(xb * (1 - mask))
            loss = ((rec - xb) ** 2 * mask).sum() / mask.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        last = tot / max(nb, 1)
    return last


@torch.no_grad()
def encode(model, imgs, bs=8192):
    model.eval()
    out = [model.enc(torch.from_numpy(imgs[i:i + bs]).to(DEVICE)).cpu() for i in range(0, len(imgs), bs)]
    return torch.cat(out).numpy()
