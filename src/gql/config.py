# Configuration du projet : chemins, graines et hyperparamètres
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[2]
CATEGORY = "metal_nut"
DATA_DIR = ROOT / "data" / CATEGORY

RESULTS = ROOT / "results"
SPLIT_CSV = RESULTS / "split.csv"
SYNTH_DIR = RESULTS / "synthetic"
MODELS_DIR = RESULTS / "models"
METRICS_DIR = RESULTS / "metrics"
for d in (SYNTH_DIR, MODELS_DIR, METRICS_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEFECT_TYPES = ["bent", "color", "flip", "scratch"]

# découpage (figé avant toute génération)
SPLIT_SEED = 42
DEFECT_FRACTIONS = (0.4, 0.2, 0.4)      # train / val / test pour chaque type de défaut
GOOD_COUNTS = {"train": 180, "val": 25}  # images saines, le reste va au test

# détection
IMG_SIZE = 256
CLF_EPOCHS = 12
CLF_LR = 3e-4
CLF_BATCH = 32
CLF_SEEDS = [0, 1, 2, 3, 4]
PATCHCORE_SIZE = 224
PATCHCORE_CORESET = 0.1

# génération
SD_MODEL_ID = "stabilityai/sd-turbo"
SD_RES = 512
SYNTH_PER_REAL = 4  # images synthétiques par défaut réel
VAE_RES = 128
VAE_EPOCHS = 400
VAE_LATENT = 64


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def log_step(name, t0):
    # durée, RAM du processus et mémoire GPU d'une étape -> metrics/ressources_mesurees.json
    path = METRICS_DIR / "ressources_mesurees.json"
    res = json.loads(path.read_text()) if path.exists() else {"steps": {}}
    res.setdefault("hardware", {"cpu": platform.processor() or platform.machine(), "platform": platform.platform(),
                                "ram_total_gb": round(psutil.virtual_memory().total / 1024**3, 1),
                                "torch": torch.__version__, "device": get_device()})
    gpu = 0
    if torch.cuda.is_available():
        gpu = torch.cuda.max_memory_allocated()
    elif torch.backends.mps.is_available():
        gpu = torch.mps.driver_allocated_memory()
    res["steps"][name] = {"duration_s": round(time.time() - t0, 1),
                          "ram_process_gb": round(psutil.Process().memory_info().rss / 1024**3, 2),
                          "gpu_mem_gb": round(gpu / 1024**3, 2)}
    path.write_text(json.dumps(res, indent=2, ensure_ascii=False))
