import datetime as dt
import os
import tempfile
from pathlib import Path

import matplotlib
from fpdf import FPDF

FONT_DIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")  # police DejaVu livrée avec matplotlib


def new_pdf(title):
    pdf = FPDF()
    pdf.add_font("dejavu", "", os.path.join(FONT_DIR, "DejaVuSans.ttf"))
    pdf.add_font("dejavu", "B", os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf"))
    pdf.set_margins(18, 15)
    pdf.add_page()
    pdf.set_font("dejavu", "B", 16)
    pdf.multi_cell(0, 8, align="L", new_x="LMARGIN", new_y="NEXT", text=title)
    pdf.set_font("dejavu", "", 9)
    pdf.cell(0, 6, f"GenAI Quality Lab · metal_nut · {dt.datetime.now():%d/%m/%Y %H:%M}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    return pdf


def paragraph(pdf, text, h=5):
    pdf.multi_cell(0, h, align="L", new_x="LMARGIN", new_y="NEXT", text=text)


def heading(pdf, text):
    pdf.ln(2)
    pdf.set_font("dejavu", "B", 12)
    pdf.cell(0, 7, text, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("dejavu", "", 10)


def bullets(pdf, items):
    for item in items:
        paragraph(pdf, "• " + item.replace("**", ""))
        pdf.ln(1)


def save_pdf(pdf, name):
    path = Path(tempfile.mkdtemp()) / name
    pdf.output(str(path))
    return str(path)
