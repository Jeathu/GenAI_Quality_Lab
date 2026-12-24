# PatchCore (écrous sains du train, aucun défaut) et qualité des images synthétiques
import json
import time

import pandas as pd

from gql import config as C
from gql.data import load_rgb, load_split, train_only
from gql.detection import PatchCore
from gql.evaluation import best_threshold, detection_metrics, synth_index, synthetic_quality


def fit_patchcore(train):
    t0 = time.time()
    pc = PatchCore().fit([load_rgb(p) for p in train[train.label == 0].path])
    C.log_step("patchcore_fit", t0)
    pc.save(C.MODELS_DIR / "patchcore.pt")
    return pc


def evaluate(pc, df):
    parts = {}
    for split in ("val", "test"):
        part = df[df.split == split].reset_index(drop=True)
        parts[split] = part.assign(score=pc.predict([load_rgb(p) for p in part.path])[0])
    pd.concat(parts.values()).to_csv(C.METRICS_DIR / "patchcore_scores.csv", index=False)
    # seuil choisi sur la validation, puis appliqué une seule fois au test
    thr = best_threshold(parts["val"].label.to_numpy(), parts["val"].score.to_numpy())
    metrics = {sp: detection_metrics(p.label, p.score, thr, p.defect) for sp, p in parts.items()}
    (C.METRICS_DIR / "patchcore.json").write_text(json.dumps({"threshold": thr, **metrics}, indent=2))
    print(json.dumps(metrics["test"], indent=2))
    return thr


if __name__ == "__main__":
    df = load_split()
    train = train_only(df)
    pc = fit_patchcore(train)
    thr = evaluate(pc, df)
    synth = synth_index()
    synth["patchcore_score"] = pc.predict([load_rgb(p) for p in synth.path])[0]
    synth.to_csv(C.METRICS_DIR / "synthetic_patchcore_scores.csv", index=False)
    quality = synthetic_quality(pc, synth, train[train.label == 1].reset_index(drop=True), thr)
    quality.to_csv(C.METRICS_DIR / "synthetic_quality.csv", index=False)
    print(quality.round(3).to_string(index=False))
