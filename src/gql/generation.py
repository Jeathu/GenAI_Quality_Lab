# Génération de défauts synthétiques à partir du train uniquement :
# diffusion SD-Turbo, VAE entraîné ici, et augmentation classique (témoin sans IA générative)
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.v2 as T
from PIL import Image, ImageEnhance, ImageFilter

from . import config as C
from .data import composite, foreground_mask, load_mask, load_rgb, rotate_pair, save_synth, soft_mask, synth_seed

PROMPTS = {
    "bent": "macro photo of a metal nut with a bent deformed tab, industrial inspection, dark background",
    "color": "macro photo of a metal nut with a dark color stain spot on the surface, industrial inspection",
    "flip": "macro photo of a metal nut seen from the bottom side, industrial inspection, dark background",
    "scratch": "macro photo of a metal nut with deep scratches on the surface, industrial inspection",
}
DILATE = 15  # élargissement du masque autour du défaut (pixels)


# Diffusion

def load_pipe():
    from diffusers import AutoPipelineForImage2Image

    device = C.get_device()
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    pipe = AutoPipelineForImage2Image.from_pretrained(C.SD_MODEL_ID, dtype=dtype, variant="fp16", safety_checker=None)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def effective(strength, steps):
    # diffusers n'exécute que int(steps * strength) pas : la force réelle vaut k / steps
    # ex. (0.5 ; 2 pas) et (0.75 ; 2 pas) donnent tous deux 1 pas à force 0.5
    steps = max(steps, int(np.ceil(1 / strength)))
    k = int(steps * strength)
    return steps, k, k / steps


def img2img(pipe, img, defect, strength, steps, seed):
    # l'image est bruitée jusqu'au niveau strength puis débruitée (guidance 0 pour SD-Turbo)
    g = torch.Generator("cpu").manual_seed(seed)
    with torch.inference_mode():
        return pipe(prompt=PROMPTS[defect], image=img, strength=strength,
                    num_inference_steps=effective(strength, steps)[0], guidance_scale=0.0, generator=g).images[0]


def variation(pipe, row, strength, steps, seed):
    rng = np.random.default_rng(seed)
    img, mask = rotate_pair(load_rgb(row.path, C.SD_RES), load_mask(row.mask_path, C.SD_RES), rng.uniform(0, 360))
    gen = img2img(pipe, img, row.defect, strength, steps, seed)
    # on ne garde le résultat que dans le masque : le reste de la pièce reste réel
    return composite(img, gen, soft_mask(mask, DILATE)), mask


def transplant(pipe, row, goods, strength, steps, seed):
    # le défaut réel est collé sur un écrou sain puis la diffusion harmonise la jonction
    rng = np.random.default_rng(seed + 1000)
    src, src_mask = load_rgb(row.path, C.SD_RES), load_mask(row.mask_path, C.SD_RES)
    for _ in range(30):
        img, mask = rotate_pair(src, src_mask, rng.uniform(0, 360))
        target = load_rgb(goods.iloc[int(rng.integers(len(goods)))].path, C.SD_RES)
        # au moins 95 % du défaut doit tomber sur la pièce
        if mask.sum() == 0 or (foreground_mask(target) * mask).sum() / mask.sum() < 0.95:
            continue
        pasted = composite(target, img, soft_mask(mask, dilate=3, feather=2))
        gen = img2img(pipe, pasted, row.defect, strength, steps, seed)
        return composite(pasted, gen, soft_mask(mask, DILATE)), mask
    return None


def generate_diffusion(pipe, train, strength, steps, seed, out_dir, tag):
    goods = train[train.label == 0]
    _, eff_steps, eff_strength = effective(strength, steps)
    rows = []
    for _, r in train[train.label == 1].iterrows():
        for k in range(C.SYNTH_PER_REAL):
            s = synth_seed(r.path, k, seed)
            t0 = time.time()
            # une copie sur deux des défauts locaux (color, scratch) est une transplantation
            res, mode = None, "variation"
            if r.defect in ("color", "scratch") and k % 2 == 1:
                res, mode = transplant(pipe, r, goods, strength, steps, s), "transplant"
            if res is None:
                res, mode = variation(pipe, r, strength, steps, s), "variation"
            rows.append({"path": save_synth(*res, out_dir, tag, r, k), "defect": r.defect, "label": 1,
                         "source": r.path, "mode": mode, "family": "diffusion", "strength": strength, "steps": steps,
                         "eff_steps": eff_steps, "eff_strength": eff_strength, "seed": s,
                         "gen_time_s": time.time() - t0, "config": tag})
    return rows


# VAE

def conv_block(cin, cout, down=True):
    conv = nn.Conv2d(cin, cout, 4, 2, 1) if down else nn.ConvTranspose2d(cin, cout, 4, 2, 1)
    return nn.Sequential(conv, nn.BatchNorm2d(cout), nn.LeakyReLU(0.2, inplace=True))


class ConvVAE(nn.Module):
    # encodeur 128 -> 4 px, espace latent de dimension 64, décodeur 4 -> 128 px
    def __init__(self, latent=C.VAE_LATENT):
        super().__init__()
        ch = [3, 32, 64, 128, 256, 256]
        self.enc = nn.Sequential(*[conv_block(ch[i], ch[i + 1]) for i in range(5)])
        self.mu = nn.Linear(256 * 4 * 4, latent)
        self.logvar = nn.Linear(256 * 4 * 4, latent)
        self.fc = nn.Linear(latent, 256 * 4 * 4)
        dch = [256, 256, 128, 64, 32]
        self.dec = nn.Sequential(*[conv_block(dch[i], dch[i + 1], down=False) for i in range(4)],
                                 nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())

    def encode(self, x):
        h = self.enc(x).flatten(1)
        return self.mu(h), self.logvar(h).clamp(-10, 10)

    def decode(self, z):
        return self.dec(self.fc(z).view(-1, 256, 4, 4))

    def forward(self, x):
        mu, logvar = self.encode(x)
        # réparamétrisation : z = mu + sigma * eps, le hasard est dans eps
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return self.decode(z), mu, logvar


def train_vae(paths, seed=0, epochs=C.VAE_EPOCHS, beta=0.5):
    device = C.get_device()
    C.seed_everything(seed)
    imgs = [load_rgb(p, C.VAE_RES) for p in paths]
    tf = T.Compose([T.ToImage(), T.RandomRotation(180, fill=[20, 20, 25]), T.ToDtype(torch.float32, scale=True)])
    model = ConvVAE().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    rng = np.random.default_rng(seed)
    history, t0 = [], time.time()
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(imgs))
        tot_rec = tot_kl = 0.0
        for i in range(0, len(order), 32):
            x = torch.stack([tf(imgs[j]) for j in order[i:i + 32]]).to(device)
            rec, mu, logvar = model(x)
            # perte = reconstruction + beta * KL : c'est l'opposé de l'ELBO
            loss_rec = F.mse_loss(rec, x, reduction="sum") / len(x)
            loss_kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)).mean()
            loss = loss_rec + beta * loss_kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_rec += loss_rec.item() * len(x)
            tot_kl += loss_kl.item() * len(x)
        sched.step()
        history.append({"epoch": ep + 1, "rec": tot_rec / len(imgs), "kl": tot_kl / len(imgs)})
        if (ep + 1) % 50 == 0:
            print(f"VAE epoch {ep + 1}/{epochs} rec={history[-1]['rec']:.1f} kl={history[-1]['kl']:.1f}")
    model.eval()
    return model, {"train_time_s": time.time() - t0, "history": history, "beta": beta, "epochs": epochs}


@torch.no_grad()
def vae_sample(model, img, temperature, seed):
    # variante d'une image réelle : z = mu(x) + T * sigma(x) * eps
    device = next(model.parameters()).device
    x = T.functional.to_dtype(T.functional.to_image(img.resize((C.VAE_RES, C.VAE_RES), Image.BICUBIC)),
                              torch.float32, scale=True)[None].to(device)
    mu, logvar = model.encode(x)
    eps = torch.randn(mu.shape, generator=torch.Generator().manual_seed(seed)).to(device)
    out = model.decode(mu + temperature * eps * (0.5 * logvar).exp())[0]
    return Image.fromarray((out.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8))


def generate_vae(model, train, temperature, out_dir, tag, seed=0):
    rows = []
    for _, r in train[train.label == 1].iterrows():
        for k in range(C.SYNTH_PER_REAL):
            s = synth_seed(r.path, k, seed)
            t0 = time.time()
            rng = np.random.default_rng(s)
            img, mask = rotate_pair(load_rgb(r.path, C.SD_RES), load_mask(r.mask_path, C.SD_RES), rng.uniform(0, 360))
            gen = vae_sample(model, img, temperature, s).resize(img.size, Image.BICUBIC)
            path = save_synth(composite(img, gen, soft_mask(mask, DILATE)), mask, out_dir, tag, r, k)
            rows.append({"path": path, "defect": r.defect, "label": 1, "source": r.path, "mode": "variation",
                         "family": "vae", "strength": temperature, "steps": 1, "seed": s,
                         "gen_time_s": time.time() - t0, "config": tag})
    return rows


# Augmentation classique (pas de miroir : il fabriquerait un faux défaut « flip »)

def augment(img, rng):
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.8, 1.2))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.8, 1.2))
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    a = np.asarray(img, dtype=np.float32) + rng.normal(0, rng.uniform(2, 8), (img.size[1], img.size[0], 3))
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def generate_classic(train, out_dir, tag="classic", seed=0):
    rows = []
    for _, r in train[train.label == 1].iterrows():
        for k in range(C.SYNTH_PER_REAL):
            s = synth_seed(r.path, k, seed)
            rng = np.random.default_rng(s)
            img, _ = rotate_pair(load_rgb(r.path, C.SD_RES), load_mask(r.mask_path, C.SD_RES), rng.uniform(0, 360))
            rows.append({"path": save_synth(augment(img, rng), None, out_dir, tag, r, k), "defect": r.defect,
                         "label": 1, "source": r.path, "mode": "classic", "family": "classic", "strength": 0,
                         "steps": 0, "seed": s, "gen_time_s": 0.0, "config": tag})
    return rows
