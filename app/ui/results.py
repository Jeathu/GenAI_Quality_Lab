import gradio as gr
import pandas as pd

from gql import assistant
from gql import config as C

COMPARED = {"S1_reel+classique": "classique", "S2_reel+diffusion": "diffusion", "S3_reel+vae": "VAE"}


def verdict(res):
    # une ligne de conclusion + écart d'AUROC avec S0 (↑/↓ = significatif : l'IC 95 % ne contient pas 0)
    rows, gains, losses = [], {}, {}
    for R in res["regimes"].values():
        n, cells = R["n_real_defects_train"], []
        for sc, name in COMPARED.items():
            c = R["comparisons_vs_S0"][sc]
            mark = " ↑" if c["ci_low"] > 0 else " ↓" if c["ci_high"] < 0 else ""
            if mark:
                (gains if mark == " ↑" else losses).setdefault(name, []).append(str(n))
            cells.append(f"**{c['diff']:+.3f}{mark}**" if mark else f"{c['diff']:+.3f}")
        rows.append(f"| {n} | " + " | ".join(cells) + " |")
    line = " ".join(f"Gain significatif avec {k} ({' et '.join(v)} défauts réels)." for k, v in gains.items())
    line = line or "Aucun gain significatif des données synthétiques."
    line += "".join(f" Le {k} dégrade significativement la détection ({' et '.join(v)} défauts réels)."
                    for k, v in losses.items())
    header = "| Défauts réels | " + " | ".join(f"+ {k}" for k in COMPARED.values()) + " |\n|---|---|---|---|\n"
    return (f"### {line}\n\nÉcart d'AUROC avec S0 (réel seul) sur le test ; ↑ / ↓ = différence significative "
            "(IC 95 % par bootstrap).\n\n" + header + "\n".join(rows))


def results_tab():
    try:
        res = assistant.load_results()
    except FileNotFoundError as e:
        return "", pd.DataFrame({"info": [str(e)]}), pd.DataFrame()
    rows = []
    for R in res["regimes"].values():
        for sc, S in R["scenarios"].items():
            t = S["test"]
            rows.append([R["n_real_defects_train"], assistant.SCEN_LABEL[sc], f"{t['auroc']['mean']:.3f}",
                         f"{t['f1']['mean']:.3f}", f"{t['recall']['mean']:.3f}", f"{t['fpr']['mean']:.3f}"])
    pc = res["patchcore_reference"]["test"]
    rows.append([0, "PatchCore (aucun défaut)", f"{pc['auroc']:.3f}", f"{pc['f1']:.3f}", f"{pc['recall']:.3f}",
                 f"{pc['fpr']:.3f}"])
    table = pd.DataFrame(rows, columns=["Défauts réels", "Scénario", "AUROC", "F1", "Rappel", "Faux rejets"])
    q = pd.read_csv(C.METRICS_DIR / "synthetic_quality.csv")
    quality = pd.DataFrame({"Jeu": q.config, "Diversité": q.diversity_synth.round(3), "C2ST": q.c2st_auroc.round(3),
                            "Anormaux (PatchCore)": (100 * q.patchcore_anomalous_rate).round(1).astype(str) + " %"})
    return verdict(res), table, quality


def build(demo):
    with gr.Tab("2 · Résultats"):
        verdict_md = gr.Markdown()
        t_res = gr.Dataframe(label="Test réel (moyenne sur 5 graines)", wrap=True)
        t_q = gr.Dataframe(label="Qualité des images synthétiques (train)", wrap=True)
        demo.load(results_tab, None, [verdict_md, t_res, t_q])
