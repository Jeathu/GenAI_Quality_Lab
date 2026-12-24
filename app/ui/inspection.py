import traceback
from pathlib import Path

import gradio as gr
import pandas as pd

from gql import config as C
from gql import detection
from ui.pdf import heading, new_pdf, paragraph, save_pdf

MODEL_NAMES = {"patchcore": "PatchCore (non supervisé)", "S0_reel": "Classifieur S0 (réel seul)",
               "S2_reel+diffusion": "Classifieur S2 (réel + diffusion)"}


def analyze(path):
    try:
        return detection.analyze(path)
    except detection.InputError as e:
        raise gr.Error(str(e))
    except RuntimeError as e:
        raise gr.Error(f"Modèle indisponible : {e}")
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(f"Erreur interne ({type(e).__name__}). Voir la console.")


def scores_table(out):
    return pd.DataFrame([[MODEL_NAMES[k], f"{r['score']:.3f}", f"{r['threshold']:.3f}", r["decision"]]
                         for k, r in out.items()], columns=["Modèle", "Score", "Seuil (validation)", "Décision"])


def summary(out):
    n_def = sum(r["decision"] == "DÉFAUT" for r in out.values())
    return f"{n_def}/{len(out)} modèles signalent un défaut."


def inspect(path):
    img, heat, out = analyze(path)
    text = (f"**{summary(out)}** Les seuils ont été fixés sur la validation. La carte de chaleur (PatchCore) "
            "montre les zones les plus éloignées des écrous sains.")
    return img, heat, scores_table(out), text


def export_inspection(path):
    img, heat, out = analyze(path)
    pdf = new_pdf("Rapport d'inspection")
    pdf.set_font("dejavu", "", 10)
    paragraph(pdf, f"Image : {Path(path).name}\nRésultat : {summary(out)}")
    pdf.ln(3)
    y = pdf.get_y()
    pdf.image(img, x=18, y=y, w=84)
    pdf.image(heat, x=108, y=y, w=84)
    pdf.set_y(y + 87)
    pdf.set_font("dejavu", "", 8)
    pdf.cell(90, 5, "Image envoyée")
    pdf.cell(0, 5, "Carte d'anomalie PatchCore (rouge = zone suspecte)", new_x="LMARGIN", new_y="NEXT")
    heading(pdf, "Scores")
    pdf.set_font("dejavu", "", 9)
    table = scores_table(out)
    with pdf.table(col_widths=(70, 30, 40, 34), text_align=("LEFT", "RIGHT", "RIGHT", "LEFT")) as t:
        for row in [list(table.columns)] + table.values.tolist():
            t.row(row)
    pdf.ln(3)
    pdf.set_font("dejavu", "", 8)
    paragraph(pdf, "Une image est jugée défectueuse quand son score dépasse le seuil choisi sur la validation. "
                   "Prototype pédagogique : une décision réelle demande une vérification humaine.", h=4)
    return save_pdf(pdf, f"inspection_{Path(path).stem}.pdf")


def examples():
    # une image de validation par type ; vide si data/ n'a pas été téléchargé
    split = pd.read_csv(C.SPLIT_CSV, keep_default_na=False)
    val = split[split.split == "val"]
    paths = [C.ROOT / val[val.defect == d].path.iloc[0] for d in ["good", "bent", "color", "flip", "scratch"]]
    return [[str(p)] for p in paths if p.exists()]


def build():
    with gr.Tab("1 · Inspection"):
        with gr.Row():
            with gr.Column():
                inp = gr.File(type="filepath", file_types=["image"], label="Image à inspecter (PNG/JPG, vue de dessus)")
                preview = gr.Image(label="Image envoyée", interactive=False)
                btn = gr.Button("Analyser", variant="primary")
                ex = examples()
                if ex:
                    gr.Examples(ex, inputs=inp, label="Exemples (validation)")
            with gr.Column():
                heat = gr.Image(label="Carte d'anomalie PatchCore")
                text = gr.Markdown()
                scores = gr.Dataframe(label="Scores", wrap=True, column_widths=["44%", "16%", "20%", "20%"])
                pdf_btn = gr.Button("Exporter en PDF")
                pdf_file = gr.File(label="Rapport d'inspection")
        btn.click(inspect, inp, [preview, heat, scores, text], api_name="inspect")
        pdf_btn.click(export_inspection, inp, pdf_file)
