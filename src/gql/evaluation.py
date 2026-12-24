# Évaluation : métriques, seuil, bootstrap, scénarios S0 à S3 et qualité des synthétiques
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .data import load_rgb
from .detection import predict_proba, train_classifier


def best_threshold(y, s):
    # seuil qui maximise le F1, calculé sur la validation uniquement
    best, thr = -1.0, float(np.median(s))
    for t in np.unique(s):
        f = f1_score(y, s >= t, zero_division=0)
        if f > best:
            best, thr = f, float(t)
    return thr


def detection_metrics(y, s, thr, defects=None):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    pred = (s >= thr).astype(int)
    out = {
        "auroc": float(roc_auc_score(y, s)),
        "ap": float(average_precision_score(y, s)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "fpr": float(((pred == 1) & (y == 0)).sum() / max(1, (y == 0).sum())),
        "threshold": float(thr),
    }
    # la log-loss n'a de sens que pour des probabilités (pas pour les distances de PatchCore)
    if s.min() >= 0 and s.max() <= 1:
        out["logloss"] = float(log_loss(y, np.clip(s, 1e-6, 1 - 1e-6), labels=[0, 1]))
    if defects is not None:
        defects = np.asarray(defects)
        for d in sorted(set(defects) - {"good"}):
            out[f"recall_{d}"] = float(pred[defects == d].mean())
    return out


def bootstrap_auroc_diff(y, s_a, s_b, n=2000, seed=0):
    # intervalle de confiance à 95 % de AUROC(b) - AUROC(a), mêmes images tirées pour les deux modèles
    rng = np.random.default_rng(seed)
    y, s_a, s_b = map(np.asarray, (y, s_a, s_b))
    diffs = []
    while len(diffs) < n:
        idx = rng.choice(np.arange(len(y)), len(y), replace=True)
        if len(np.unique(y[idx])) == 2:
            diffs.append(roc_auc_score(y[idx], s_b[idx]) - roc_auc_score(y[idx], s_a[idx]))
    return {"diff": float(roc_auc_score(y, s_b) - roc_auc_score(y, s_a)),
            "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5)),
            "p_b_better": float((np.asarray(diffs) > 0).mean())}


def synth_index():
    return pd.read_csv(C.SYNTH_DIR / "index.csv")


def keep_k_defects(train, k, seed=0):
    # simule la rareté : k défauts réels par type (None = tous)
    if k is None:
        return train
    keep = [g.sample(n=min(k, len(g)), random_state=seed) for _, g in train[train.label == 1].groupby("defect")]
    return pd.concat([train[train.label == 0], *keep])


class EvalSet:
    # images de validation ou de test chargées une seule fois
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
        self.imgs = [load_rgb(p, C.IMG_SIZE) for p in self.df.path]
        self.y = self.df.label.to_numpy()
        self.defects = self.df.defect.to_numpy()


def run_scenario(train, synth, seed, val, test=None):
    paths, labels = train.path.tolist(), train.label.tolist()
    n_synth = 0
    if synth is not None:
        # seulement les synthétiques issus des défauts réels gardés dans ce train
        s = synth[synth.source.isin(train.path)]
        paths += s.path.tolist()
        labels += [1] * len(s)
        n_synth = len(s)
    model, info = train_classifier(paths, labels, seed)
    s_val = predict_proba(model, val.imgs)
    thr = best_threshold(val.y, s_val)  # seuil choisi sur la validation puis appliqué au test
    out = {"seed": seed, **info, "n_synthetic": n_synth, "model": model,
           "val": detection_metrics(val.y, s_val, thr, val.defects)}
    if test is not None:
        out["test_scores"] = predict_proba(model, test.imgs)
        out["test"] = detection_metrics(test.y, out["test_scores"], thr, test.defects)
    return out


def summarize(runs, part):
    # moyenne et écart-type sur les graines
    return {k: {"mean": float(np.mean([r[part][k] for r in runs])), "std": float(np.std([r[part][k] for r in runs]))}
            for k in runs[0][part] if k != "threshold"}


# qualité des synthétiques, mesurée avec les vecteurs WideResNet50 de PatchCore

def embed(pc, paths):
    return np.concatenate([pc.embedding([load_rgb(p) for p in paths[i:i + 16]]).numpy()
                           for i in range(0, len(paths), 16)])


def diversity(E):
    # distance cosinus moyenne entre les images d'un groupe
    return float((1 - E @ E.T)[~np.eye(len(E), dtype=bool)].mean()) if len(E) > 1 else float("nan")


def c2st(E_real, E_syn):
    # un classifieur essaie de distinguer réel et synthétique : 0.5 = indiscernable, 1.0 = facile
    X = np.concatenate([E_real, E_syn])
    y = np.r_[np.zeros(len(E_real)), np.ones(len(E_syn))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def synthetic_quality(pc, synth, real_def, pc_thr):
    E_real, E_syn = embed(pc, real_def.path.tolist()), embed(pc, synth.path.tolist())
    pos = {p: i for i, p in enumerate(real_def.path)}
    div_real = np.nanmean([diversity(E_real[(real_def.defect == d).to_numpy()]) for d in C.DEFECT_TYPES])
    rows = []
    for cfg, g in synth.groupby("config"):
        Es = E_syn[g.index.to_numpy()]
        d_src = 1 - (Es * E_real[[pos[s] for s in g.source]]).sum(1)  # distance au défaut réel d'origine
        rows.append({
            "config": cfg, "family": g.family.iloc[0], "n": len(g),
            "dist_to_source_mean": float(d_src.mean()), "near_copy_rate": float((d_src < 0.01).mean()),
            "diversity_synth": float(np.nanmean([diversity(Es[(g.defect == d).to_numpy()]) for d in C.DEFECT_TYPES])),
            "diversity_real": float(div_real), "c2st_auroc": c2st(E_real, Es),
            "patchcore_anomalous_rate": float((g.patchcore_score >= pc_thr).mean()),
            "gen_time_s_per_img": float(g.gen_time_s.mean()),
            "transplant_share": float((g["mode"] == "transplant").mean())})
    return pd.DataFrame(rows).sort_values("config")
