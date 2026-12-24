import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gradio as gr

from ui import inspection, report, results

with gr.Blocks(title="GenAI Quality Lab — metal_nut") as demo:
    gr.Markdown("# GenAI Quality Lab — inspection d'écrous métalliques (MVTec AD · metal_nut)\n"
                "Détection de défauts et rapport vérifiable sur l'apport des données synthétiques.")
    inspection.build()
    results.build(demo)
    report.build()

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=7860, show_error=True)
