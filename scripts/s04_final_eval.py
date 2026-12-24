# comparaison finale sur le TEST réel (lu ici pour la première fois)
# 4 scénarios x 5 graines x 3 régimes de rareté, mêmes hyperparamètres partout, seuil choisi sur la validation
import json
import time

import numpy as np
import torch

from gql import config as C
from gql.data import load_split, train_only
from gql.evaluation import EvalSet, bootstrap_auroc_diff, detection_metrics, keep_k_defects, run_scenario, summarize, synth_index

REGIMES = {"tous_defauts": None, "k2_defauts_par_type": 2, "k1_defaut_par_type": 1}


def save_for_app(name, run):
    # modèles de la graine 0 (régime tous défauts) utilisés par l'application
    torch.save(run["model"].state_dict(), C.MODELS_DIR / f"clf_{name}.pt")
    (C.MODELS_DIR / f"clf_{name}.json").write_text(json.dumps({"threshold": run["test"]["threshold"]}))


def eval_regime(regime, train, scenarios, val, test):
    R = {"n_real_defects_train": int(train.label.sum()), "scenarios": {}}
    mean_scores = {}
    for name, s in scenarios.items():
        t0 = time.time()
        runs = [run_scenario(train, s, seed, val, test) for seed in C.CLF_SEEDS]
        C.log_step(f"{regime}_{name}", t0)
        if regime == "tous_defauts" and name in ("S0_reel", "S2_reel+diffusion"):
            save_for_app(name, runs[0])
        # score moyen des 5 graines, utilisé pour le bootstrap
        ens = np.mean([r["test_scores"] for r in runs], 0)
        ens_thr = float(np.mean([r["test"]["threshold"] for r in runs]))
        mean_scores[name] = ens
        R["scenarios"][name] = {
            "n_synthetic": runs[0]["n_synthetic"], "n_train": runs[0]["n_train"],
            "train_time_s_mean": float(np.mean([r["train_time_s"] for r in runs])),
            "test": summarize(runs, "test"), "val": summarize(runs, "val"),
            "test_per_seed": [r["test"] for r in runs],
            "test_seed_ensemble": detection_metrics(test.y, ens, ens_thr, test.defects)}
        t = R["scenarios"][name]["test"]
        print(f"{regime:20s} {name:20s} AUROC={t['auroc']['mean']:.3f}±{t['auroc']['std']:.3f}")
    R["comparisons_vs_S0"] = {name: bootstrap_auroc_diff(test.y, mean_scores["S0_reel"], mean_scores[name])
                              for name in scenarios if name != "S0_reel"}
    return R


if __name__ == "__main__":
    df = load_split()
    val, test = EvalSet(df[df.split == "val"]), EvalSet(df[df.split == "test"])
    synth = synth_index()
    sel = json.loads((C.METRICS_DIR / "selected_configs.json").read_text())
    scenarios = {"S0_reel": None, "S1_reel+classique": synth[synth.config == "classic"],
                 "S2_reel+diffusion": synth[synth.config == sel["diffusion"]],
                 "S3_reel+vae": synth[synth.config == sel["vae"]]}
    results = {"selected_configs": sel, "seeds": C.CLF_SEEDS,
               "test_composition": df[df.split == "test"].defect.value_counts().to_dict(),
               "regimes": {r: eval_regime(r, keep_k_defects(train_only(df), k), scenarios, val, test)
                           for r, k in REGIMES.items()},
               "patchcore_reference": json.loads((C.METRICS_DIR / "patchcore.json").read_text())}
    (C.METRICS_DIR / "final_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
