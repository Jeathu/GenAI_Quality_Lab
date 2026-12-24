# découpage figé, puis génération des images synthétiques à partir du train uniquement
import gc
import json
import time

import pandas as pd
import torch

from gql import config as C
from gql import generation as G
from gql.data import load_split, train_only

# (force, pas, graine) ; (0.5, 8) et (1.0, 4) couvrent 4 pas effectifs et la force maximale
DIFF_GRID = [(s, n, 0) for s in (0.3, 0.5, 0.75) for n in (2, 4)] + [(0.5, 4, 1), (0.5, 4, 2), (0.5, 8, 0), (1.0, 4, 0)]
VAE_TEMPS = (0.5, 1.0, 1.5)


def run_diffusion(train):
    pipe = G.load_pipe()
    rows = []
    for strength, steps, seed in DIFF_GRID:
        tag = f"diff_s{strength}_n{steps}_g{seed}"
        t0 = time.time()
        rows += G.generate_diffusion(pipe, train, strength, steps, seed, C.SYNTH_DIR / tag, tag)
        C.log_step(f"gen_{tag}", t0)
    # on libère la mémoire avant d'entraîner le VAE
    del pipe
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return rows


def run_vae(train):
    t0 = time.time()
    vae, info = G.train_vae(train.path.tolist())
    C.log_step("train_vae", t0)
    torch.save(vae.state_dict(), C.MODELS_DIR / "vae.pt")
    (C.METRICS_DIR / "vae_training.json").write_text(json.dumps(info, indent=2))
    rows = []
    for temp in VAE_TEMPS:
        t0 = time.time()
        rows += G.generate_vae(vae, train, temp, C.SYNTH_DIR / f"vae_t{temp}", f"vae_t{temp}")
        C.log_step(f"gen_vae_t{temp}", t0)
    return rows


if __name__ == "__main__":
    df = load_split()  # créé et enregistré au premier appel, avant toute génération
    print(df.groupby(["defect", "split"]).size().unstack(fill_value=0)[["train", "val", "test"]])
    train = train_only(df)
    rows = run_diffusion(train) + run_vae(train) + G.generate_classic(train, C.SYNTH_DIR / "classic")
    index = pd.DataFrame(rows)
    index.to_csv(C.SYNTH_DIR / "index.csv", index=False)
    print(index.groupby("config").size())
