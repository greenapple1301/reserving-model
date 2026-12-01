"""
Shared PDF report builder.

Produces the model-documentation PDFs linked from the portfolio. Layout is
deliberately plain: a technical reader wants the assumptions, the numbers and
the limitations, in that order, with figures where they support the argument.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

INK = colors.HexColor("#101820")
TEAL = colors.HexColor("#0B6E6E")
MUTED = colors.HexColor("#5C6771")
RULE = colors.HexColor("#D2D6CF")
BANDBG = colors.HexColor("#F0F2EE")

PAGE_W, PAGE_H = A4
MARGIN = 20 * mm
CONTENT_W = PAGE_W - 2 * MARGIN


def styles():
    ss = getSampleStyleSheet()
    s = {}
    s["title"] = ParagraphStyle("t", parent=ss["Title"], fontName="Times-Bold",
                                fontSize=21, leading=25, alignment=TA_LEFT,
                                textColor=INK, spaceAfter=4)
    s["subtitle"] = ParagraphStyle("st", parent=ss["Normal"], fontName="Helvetica",
                                   fontSize=10.5, leading=14, textColor=MUTED,
                                   spaceAfter=14)
    s["h1"] = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Times-Bold",
                             fontSize=14, leading=17, textColor=INK,
                             spaceBefore=15, spaceAfter=7)
    s["h2"] = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold",
                             fontSize=10.5, leading=13, textColor=TEAL,
                             spaceBefore=11, spaceAfter=4)
    s["body"] = ParagraphStyle("b", parent=ss["Normal"], fontName="Times-Roman",
                               fontSize=10, leading=14.2, textColor=INK,
                               spaceAfter=7)
    s["bullet"] = ParagraphStyle("bu", parent=s["body"], leftIndent=11,
                                 bulletIndent=2, spaceAfter=4)
    s["caption"] = ParagraphStyle("c", parent=ss["Normal"], fontName="Helvetica",
                                  fontSize=8, leading=10.5, textColor=MUTED,
                                  spaceBefore=3, spaceAfter=12)
    s["mono"] = ParagraphStyle("m", parent=ss["Normal"], fontName="Courier",
                               fontSize=8.5, leading=11.5, textColor=INK)
    return s


def _header_footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN, PAGE_H - MARGIN + 6 * mm, PAGE_W - MARGIN, PAGE_H - MARGIN + 6 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(MARGIN, PAGE_H - MARGIN + 8 * mm, doc.running_title)
    canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - MARGIN + 8 * mm, "Nihar Padhye")
    canvas.line(MARGIN, MARGIN - 5 * mm, PAGE_W - MARGIN, MARGIN - 5 * mm)
    canvas.drawString(MARGIN, MARGIN - 9 * mm, doc.footer_note)
    canvas.drawRightString(PAGE_W - MARGIN, MARGIN - 9 * mm, f"Page {doc.page}")
    canvas.restoreState()


def data_table(rows, col_widths=None, align_right_from=1, font_size=8.5):
    t = Table(rows, colWidths=col_widths, hAlign="LEFT")
    style = [
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("TEXTCOLOR", (0, 0), (-1, 0), INK),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK),
        ("LINEBELOW", (0, 1), (-1, -2), 0.25, RULE),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, INK),
        ("ALIGN", (align_right_from, 0), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BANDBG]),
    ]
    t.setStyle(TableStyle(style))
    return t


def figure(path: str, caption: str, s, width_frac: float = 1.0):
    from PIL import Image as PILImage

    w_px, h_px = PILImage.open(path).size
    w = CONTENT_W * width_frac
    h = w * h_px / w_px
    max_h = 105 * mm
    if h > max_h:
        h = max_h
        w = h * w_px / h_px
    return [Image(path, width=w, height=h), Paragraph(caption, s["caption"])]


def build(path: str, title: str, subtitle: str, running_title: str,
          footer_note: str, story_fn) -> str:
    doc = SimpleDocTemplate(
        path, pagesize=A4,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=MARGIN + 4 * mm, bottomMargin=MARGIN + 2 * mm,
        title=title, author="Nihar Padhye",
    )
    doc.running_title = running_title
    doc.footer_note = footer_note

    s = styles()
    story = [Paragraph(title, s["title"]), Paragraph(subtitle, s["subtitle"])]
    story += story_fn(s)
    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    return path


def bullets(items, s):
    return [Paragraph(f"• {t}", s["bullet"]) for t in items]
