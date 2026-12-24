import gradio as gr
import pandas as pd

from gql import assistant
from ui.pdf import bullets, heading, new_pdf, paragraph, save_pdf

REVIEW = "J'ai relu le rapport et examiné les problèmes signalés"


def generate():
    try:
        rep = assistant.generate_report()
    except FileNotFoundError as e:
        raise gr.Error(str(e))
    v = rep["verification"]
    status = (f"Rédaction : **{rep['source']}** · {v['n_numbers']} nombres contrôlés, {v['n_problems']} problème(s) · "
              "**BROUILLON non validé**")
    problems = [c for c in v["claims"] if c["statut"] != "vérifié"]
    return rep, assistant.to_markdown(rep).split("---")[0], pd.DataFrame(problems or [{"statut": "aucun problème"}]), status


def validate(rep, reviewer, reviewed, comment):
    if not rep:
        raise gr.Error("Générer d'abord un rapport.")
    try:
        rep = assistant.validate(rep, reviewer or "", reviewed, comment or "")
    except ValueError as e:
        raise gr.Error(str(e))
    return rep, f"Validé par **{rep['reviewer']}** le {rep['validated_at']}"


def export_report(rep):
    if not rep:
        raise gr.Error("Générer d'abord un rapport.")
    validated = rep.get("validated")
    pdf = new_pdf("Rapport d'analyse" + ("" if validated else " (BROUILLON)"))
    pdf.set_font("dejavu", "", 10)
    v = rep["verification"]
    status = (f"Statut : validé par {rep['reviewer']} le {rep['validated_at']}" if validated
              else "Statut : brouillon, non validé par un humain")
    paragraph(pdf, status + f"\nRédaction : {rep['source']} · vérification : {v['n_numbers']} nombres contrôlés, "
                            f"{v['n_problems']} problème(s)")
    heading(pdf, "Verdict calculé (sans LLM)")
    bullets(pdf, [line.lstrip("- ") for line in rep["verdict"].splitlines()])
    c = rep["content"]
    heading(pdf, "Résumé")
    paragraph(pdf, c["resume"])
    heading(pdf, "Faits observés")
    bullets(pdf, [f"{x['affirmation']} [{', '.join(x['sources'])}]" for x in c["faits_observes"]])
    for key in assistant.LIST_KEYS:
        heading(pdf, assistant.SECTIONS[key])
        bullets(pdf, c[key])
    problems = [f"{x['statut']} : {x['contexte']}" for x in v["claims"] if x["statut"] != "vérifié"]
    if problems:
        heading(pdf, "Contrôles non vérifiés")
        bullets(pdf, problems)
    if validated:
        heading(pdf, "Validation humaine")
        bullets(pdf, [f"Relecteur : {rep['reviewer']}", REVIEW, f"Commentaire : {rep['comment'] or '—'}"])
    pdf.set_font("dejavu", "", 8)
    pdf.ln(2)
    paragraph(pdf, "Les identifiants [F…] renvoient aux faits mesurés de results/metrics/final_results.json.", h=4)
    return save_pdf(pdf, "rapport_valide.pdf" if validated else "rapport_BROUILLON.pdf")


def build():
    with gr.Tab("3 · Rapport"):
        state = gr.State(None)
        gen_btn = gr.Button("Générer le rapport (LLM local)", variant="primary")
        status = gr.Markdown()
        report = gr.Markdown()
        claims = gr.Dataframe(label="Contrôles à examiner", wrap=True)
        gr.Markdown("### Validation humaine")
        with gr.Row():
            reviewer = gr.Textbox(label="Relecteur (obligatoire)")
            reviewed = gr.Checkbox(label=REVIEW)
            comment = gr.Textbox(label="Commentaire")
        with gr.Row():
            val_btn = gr.Button("Valider le rapport")
            exp_btn = gr.Button("Exporter en PDF")
        report_file = gr.File(label="Rapport exporté")
        gen_btn.click(generate, None, [state, report, claims, status])
        val_btn.click(validate, [state, reviewer, reviewed, comment], [state, status])
        exp_btn.click(export_report, state, report_file)
