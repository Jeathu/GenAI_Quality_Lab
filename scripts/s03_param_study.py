# choix des paramètres de génération sur la VALIDATION (le test n'est pas lu)
# régime 2 défauts réels par type ; critère : AP moyenne sur 3 graines, puis log-loss en cas d'égalité
import json

import numpy as np
import pandas as pd

from gql import config as C
from gql.data import load_split, train_only
from gql.evaluation import EvalSet, keep_k_defects, run_scenario, summarize, synth_index

SEEDS = [0, 1, 2]
K_REAL = 2


def study(cfg, train, val, synth):
    s = None if cfg == "baseline" else synth[synth.config == cfg]
    runs = [run_scenario(train, s, seed, val) for seed in SEEDS]
    summ = summarize(runs, "val")
    row = {"config": cfg, "n_synthetic": runs[0]["n_synthetic"],
           "train_time_s": float(np.mean([r["train_time_s"] for r in runs]))}
    for k in ("auroc", "ap", "f1", "recall", "precision", "logloss"):
        row[f"val_{k}"], row[f"val_{k}_std"] = summ[k]["mean"], summ[k]["std"]
    if s is not None:
        row.update(s.iloc[0][["family", "strength", "steps"]].to_dict())
        if row["family"] == "diffusion":
            row.update(s.iloc[0][["eff_strength", "eff_steps"]].to_dict())
    print(f"{cfg:22s} AP={row['val_ap']:.3f} logloss={row['val_logloss']:.3f}")
    return row


def best(tab, prefix):
    t = tab[tab.config.str.startswith(prefix)]
    return t.assign(neg_ll=-t.val_logloss).sort_values(["val_ap", "neg_ll"], ascending=False).config.iloc[0]


if __name__ == "__main__":
    df = load_split()
    train = keep_k_defects(train_only(df), K_REAL)
    val = EvalSet(df[df.split == "val"])
    synth = synth_index()
    tab = pd.DataFrame([study(cfg, train, val, synth) for cfg in ["baseline"] + sorted(synth.config.unique())])
    tab.to_csv(C.METRICS_DIR / "param_study_val.csv", index=False)
    choice = {"diffusion": best(tab, "diff_"), "vae": best(tab, "vae_"), "classic": "classic",
              "criterion": "AP moyenne de validation (3 graines, régime 2 défauts réels/type), départage par log-loss",
              "selection_regime_k": K_REAL}
    (C.METRICS_DIR / "selected_configs.json").write_text(json.dumps(choice, indent=2))
    print(choice)
