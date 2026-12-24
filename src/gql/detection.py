# Détection : PatchCore (sans défaut), classifieur ResNet18, et analyse d'une image pour l'application
import json
import time
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms.v2 as T
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader

from . import config as C
from .data import load_rgb

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


# PatchCore : chaque patch est comparé à une banque de patchs sains, le plus éloigné donne le score

def to_tensor(imgs, size):
    arr = np.stack([np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC)) for im in imgs])
    t = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    return (t - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)


class PatchCore:
    def __init__(self, size=C.PATCHCORE_SIZE):
        self.device = C.get_device()
        self.size = size
        self.backbone = torchvision.models.wide_resnet50_2(weights="IMAGENET1K_V1").eval().to(self.device)
        self.memory = None

    @torch.no_grad()
    def features(self, x):
        # caractéristiques locales layer2 + layer3 du WideResNet50 (1536 x 28 x 28)
        m = self.backbone
        x = m.maxpool(m.relu(m.bn1(m.conv1(x.to(self.device)))))
        l2 = m.layer2(m.layer1(x))
        l3 = m.layer3(l2)
        l2 = F.avg_pool2d(l2, 3, 1, 1)
        l3 = F.interpolate(F.avg_pool2d(l3, 3, 1, 1), size=l2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([l2, l3], 1)

    @torch.no_grad()
    def fit(self, imgs, seed=0):
        feats = []
        for i in range(0, len(imgs), 16):
            f = self.features(to_tensor(imgs[i:i + 16], self.size))
            feats.append(f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]).cpu())
        self.memory = self.coreset(torch.cat(feats), C.PATCHCORE_CORESET, seed).to(self.device)
        return self

    @staticmethod
    def coreset(bank, ratio, seed):
        # k-center glouton : on garde 10 % des patchs, bien répartis
        g = torch.Generator().manual_seed(seed)
        z = bank @ (torch.randn(bank.shape[1], 128, generator=g) / 128**0.5)  # projection pour aller plus vite
        sel = [int(torch.randint(len(z), (1,), generator=g))]
        dmin = torch.cdist(z, z[sel]).squeeze(1)
        for _ in range(int(len(bank) * ratio) - 1):
            i = int(torch.argmax(dmin))
            sel.append(i)
            dmin = torch.minimum(dmin, torch.cdist(z, z[i:i + 1]).squeeze(1))
        return bank[sel]

    @torch.no_grad()
    def predict(self, imgs):
        scores, maps = [], []
        for i in range(0, len(imgs), 8):
            f = self.features(to_tensor(imgs[i:i + 8], self.size))
            b, c, h, w = f.shape
            # distance de chaque patch au patch sain le plus proche
            d = torch.cdist(f.permute(0, 2, 3, 1).reshape(-1, c), self.memory).min(1).values.view(b, 1, h, w)
            amap = F.interpolate(d, size=(self.size, self.size), mode="bilinear", align_corners=False)
            maps.append(torchvision.transforms.functional.gaussian_blur(amap, 33, 4.0)[:, 0].cpu().numpy())
            scores.append(d.view(b, -1).max(1).values.cpu().numpy())
        return np.concatenate(scores), np.concatenate(maps)

    @torch.no_grad()
    def embedding(self, imgs):
        # un vecteur par image, moyenné sur 4 rotations (sert à l'analyse de qualité)
        x = to_tensor(imgs, self.size)
        fs = [self.features(torch.rot90(x, k, (2, 3))).mean((2, 3)) for k in range(4)]
        return F.normalize(torch.stack(fs).mean(0), dim=1).cpu()

    def save(self, path):
        torch.save({"memory": self.memory.cpu(), "size": self.size}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, map_location="cpu")
        pc = cls(size=ck["size"])
        pc.memory = ck["memory"].to(pc.device)
        return pc


# Classifieur supervisé : même code et mêmes graines pour tous les scénarios

def build_model():
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


def train_classifier(paths, labels, seed):
    device = C.get_device()
    C.seed_everything(seed)
    # rotations quelconques mais jamais de miroir (un écrou retourné imite le défaut « flip »)
    tf = T.Compose([T.ToImage(), T.Resize((C.IMG_SIZE, C.IMG_SIZE), antialias=True),
                    T.RandomRotation(180, fill=[20, 20, 25]), T.ColorJitter(brightness=0.1, contrast=0.1),
                    T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])
    imgs = [load_rgb(p, C.IMG_SIZE) for p in paths]
    data = [(i, torch.tensor(y, dtype=torch.float32)) for i, y in zip(imgs, labels)]
    dl = DataLoader(data, batch_size=C.CLF_BATCH, shuffle=True, generator=torch.Generator().manual_seed(seed),
                    collate_fn=lambda b: (torch.stack([tf(i) for i, _ in b]), torch.stack([y for _, y in b])))
    model = build_model().to(device)
    y = np.asarray(labels)
    # les défauts sont rares : on augmente leur poids dans la perte
    pos_weight = torch.tensor([(y == 0).sum() / max(1, (y == 1).sum())], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=C.CLF_LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=C.CLF_EPOCHS * len(dl))
    t0 = time.time()
    model.train()
    for _ in range(C.CLF_EPOCHS):
        for xb, yb in dl:
            loss = loss_fn(model(xb.to(device)).squeeze(1), yb.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model, {"train_time_s": time.time() - t0, "n_train": len(data), "n_pos": int((y == 1).sum())}


@torch.no_grad()
def predict_proba(model, imgs):
    device = next(model.parameters()).device
    tf = T.Compose([T.ToImage(), T.Resize((C.IMG_SIZE, C.IMG_SIZE), antialias=True),
                    T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])
    x = torch.stack([tf(im.convert("RGB")) for im in imgs]).to(device)
    # moyenne sur 4 rotations de 90° : l'écrou n'a pas de sens
    probs = [torch.sigmoid(model(torch.rot90(x, k, dims=(2, 3))).squeeze(1)) for k in range(4)]
    return torch.stack(probs).mean(0).cpu().numpy()


# Analyse d'une image envoyée dans l'application

class InputError(ValueError):
    pass


def check_image(path):
    if path is None:
        raise InputError("Aucune image fournie.")
    if Path(path).stat().st_size > 20 * 1024 * 1024:
        raise InputError("Fichier trop volumineux (> 20 Mo).")
    try:
        img = Image.open(path)
        img.load()  # c'est ici qu'un fichier corrompu est détecté
    except (UnidentifiedImageError, OSError) as e:
        raise InputError(f"Image illisible ou corrompue ({type(e).__name__}).")
    w, h = img.size
    if min(w, h) < 64:
        raise InputError(f"Image trop petite ({w}x{h}) : minimum 64px.")
    if max(w, h) / min(w, h) > 2:
        raise InputError("Format trop allongé : le modèle attend une vue de dessus à peu près carrée.")
    return img.convert("RGB")


@lru_cache
def load_models():
    # chargés une seule fois au premier appel
    if not (C.MODELS_DIR / "patchcore.pt").exists():
        raise RuntimeError("Modèles absents : lancer les scripts s03 et s05")
    pc = PatchCore.load(C.MODELS_DIR / "patchcore.pt")
    pc_thr = json.loads((C.METRICS_DIR / "patchcore.json").read_text())["threshold"]
    clfs = {}
    for name in ("S0_reel", "S2_reel+diffusion"):
        m = build_model()
        m.load_state_dict(torch.load(C.MODELS_DIR / f"clf_{name}.pt", map_location="cpu"))
        thr = json.loads((C.MODELS_DIR / f"clf_{name}.json").read_text())["threshold"]
        clfs[name] = (m.to(C.get_device()).eval(), thr)
    return pc, pc_thr, clfs


def heatmap(img, amap, vmax):
    base = np.asarray(img.resize((amap.shape[1], amap.shape[0])), dtype=np.float32)
    colored = matplotlib.colormaps["jet"](np.clip(amap / vmax, 0, 1))[..., :3] * 255
    return Image.fromarray((0.55 * base + 0.45 * colored).astype(np.uint8))


def analyze(path):
    img = check_image(path)
    pc, pc_thr, clfs = load_models()
    score, amap = pc.predict([img])
    out = {"patchcore": {"score": float(score[0]), "threshold": pc_thr,
                         "decision": "DÉFAUT" if score[0] >= pc_thr else "conforme"}}
    for name, (model, thr) in clfs.items():
        p = float(predict_proba(model, [img])[0])
        out[name] = {"score": p, "threshold": thr, "decision": "DÉFAUT" if p >= thr else "conforme"}
    return img, heatmap(img, amap[0], 1.5 * pc_thr), out
