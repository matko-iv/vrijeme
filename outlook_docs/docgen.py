"""Generator PDF izvještaja za dugoročne najave (docs/*.pdf).

build(): format prati postojeći dokument docs/14_V_MMXXVI.pdf: A4, zaglavlje sa
paginacijom, tijelo u serifnom pismu, numerisane tabele sa potpisom.

build_plain(): jednostavan izgled bez zaglavlja i podnožja, sav tekst u
Comic Sans MS (Windows), autor ispod naslova.
"""

import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, KeepTogether, PageTemplate,
                                Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

import matplotlib

FONT_DIR = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")

for name, filename in [
    ("Body", "DejaVuSerif.ttf"),
    ("Body-Bold", "DejaVuSerif-Bold.ttf"),
    ("Body-Italic", "DejaVuSerif-Italic.ttf"),
    ("Head", "DejaVuSans.ttf"),
    ("Head-Bold", "DejaVuSans-Bold.ttf"),
]:
    pdfmetrics.registerFont(TTFont(name, os.path.join(FONT_DIR, filename)))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic")

INK = colors.HexColor("#1a1a1a")
MUTED = colors.HexColor("#5f5f5f")
RULE = colors.HexColor("#b9b9b9")
SHADE = colors.HexColor("#eeeae4")

STYLES = {
    "title": ParagraphStyle("title", fontName="Head-Bold", fontSize=17, leading=21,
                            textColor=INK, spaceAfter=4),
    "subtitle": ParagraphStyle("subtitle", fontName="Head", fontSize=11, leading=15,
                               textColor=MUTED, spaceAfter=10),
    "meta": ParagraphStyle("meta", fontName="Body", fontSize=8.4, leading=12.4,
                           textColor=MUTED, alignment=TA_JUSTIFY, spaceAfter=12),
    "h2": ParagraphStyle("h2", fontName="Head-Bold", fontSize=12.5, leading=16,
                         textColor=INK, spaceBefore=13, spaceAfter=5),
    "h3": ParagraphStyle("h3", fontName="Head-Bold", fontSize=10, leading=13,
                         textColor=INK, spaceBefore=9, spaceAfter=3),
    "p": ParagraphStyle("p", fontName="Body", fontSize=9.4, leading=13.6, textColor=INK,
                        alignment=TA_JUSTIFY, spaceAfter=6),
    "li": ParagraphStyle("li", fontName="Body", fontSize=9.4, leading=13.6, textColor=INK,
                         alignment=TA_JUSTIFY, spaceAfter=3, leftIndent=10, bulletIndent=1),
    "caption": ParagraphStyle("caption", fontName="Body-Italic", fontSize=7.8, leading=11,
                              textColor=MUTED, alignment=TA_JUSTIFY, spaceBefore=3,
                              spaceAfter=9),
    "cell": ParagraphStyle("cell", fontName="Head", fontSize=7.9, leading=10.4, textColor=INK),
    "cellhead": ParagraphStyle("cellhead", fontName="Head-Bold", fontSize=7.9, leading=10.4,
                               textColor=INK),
    "src": ParagraphStyle("src", fontName="Body", fontSize=8.2, leading=11.6, textColor=INK,
                          alignment=TA_JUSTIFY, spaceAfter=2, leftIndent=10, bulletIndent=1),
}

TABLE_LOOK = [
    ("BACKGROUND", (0, 0), (-1, 0), SHADE),
    ("GRID", (0, 0), (-1, -1), 0.4, RULE),
]

COMIC_FILES = [
    ("Comic", "comic.ttf"),
    ("Comic-Bold", "comicbd.ttf"),
    ("Comic-Italic", "comici.ttf"),
    ("Comic-BoldItalic", "comicz.ttf"),
]


def _register_comic():
    if "Comic" in pdfmetrics.getRegisteredFontNames():
        return
    font_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    for name, filename in COMIC_FILES:
        pdfmetrics.registerFont(TTFont(name, os.path.join(font_dir, filename)))
    pdfmetrics.registerFontFamily("Comic", normal="Comic", bold="Comic-Bold",
                                  italic="Comic-Italic", boldItalic="Comic-BoldItalic")


PLAIN_STYLES = {
    "title": ParagraphStyle("p-title", fontName="Comic-Bold", fontSize=18, leading=23,
                            alignment=TA_CENTER, spaceAfter=6),
    "subtitle": ParagraphStyle("p-subtitle", fontName="Comic", fontSize=11.5, leading=15.5,
                               alignment=TA_CENTER, spaceAfter=8),
    "author": ParagraphStyle("p-author", fontName="Comic", fontSize=11.5, leading=15.5,
                             alignment=TA_CENTER, spaceAfter=18),
    "meta": ParagraphStyle("p-meta", fontName="Comic", fontSize=9.5, leading=13.5,
                           spaceAfter=10),
    "h2": ParagraphStyle("p-h2", fontName="Comic-Bold", fontSize=13.5, leading=18,
                         spaceBefore=14, spaceAfter=5),
    "h3": ParagraphStyle("p-h3", fontName="Comic-Bold", fontSize=11, leading=15,
                         spaceBefore=9, spaceAfter=3),
    "p": ParagraphStyle("p-p", fontName="Comic", fontSize=10.5, leading=15, spaceAfter=7),
    "li": ParagraphStyle("p-li", fontName="Comic", fontSize=10.5, leading=15, spaceAfter=3,
                         leftIndent=12, bulletIndent=2, bulletFontName="Comic"),
    "caption": ParagraphStyle("p-caption", fontName="Comic", fontSize=9, leading=12.5,
                              spaceBefore=4, spaceAfter=10),
    "cell": ParagraphStyle("p-cell", fontName="Comic", fontSize=8.8, leading=11.5),
    "cellhead": ParagraphStyle("p-cellhead", fontName="Comic-Bold", fontSize=8.8, leading=11.5),
    "src": ParagraphStyle("p-src", fontName="Comic", fontSize=9.5, leading=13.5, spaceAfter=3,
                          leftIndent=12, bulletIndent=2, bulletFontName="Comic"),
}

PLAIN_TABLE_LOOK = [
    ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
    ("FONTNAME", (0, 0), (-1, -1), "Comic"),
]


def H2(text):
    return ("h2", text)


def H3(text):
    return ("h3", text)


def P(text):
    return ("p", text)


def BULLETS(items):
    return ("bullets", items)


def TABLE(caption, header, rows, widths=None):
    return ("table", (caption, header, rows, widths))


def SOURCES(items):
    return ("sources", items)


class _Doc(BaseDocTemplate):
    def __init__(self, path, running_head):
        super().__init__(path, pagesize=A4, leftMargin=21 * mm, rightMargin=21 * mm,
                         topMargin=22 * mm, bottomMargin=18 * mm, title=running_head,
                         author="Matija Ivanović")
        self.running_head = running_head
        self.total_pages = 0
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="body")
        self.addPageTemplates([PageTemplate(id="std", frames=[frame], onPage=self._decorate)])

    def _decorate(self, canvas, doc):
        canvas.saveState()
        canvas.setFont("Head", 7.4)
        canvas.setFillColor(MUTED)
        y = A4[1] - 15 * mm
        canvas.drawString(21 * mm, y, self.running_head)
        total = self.total_pages or "?"
        canvas.drawRightString(A4[0] - 21 * mm, y, "Strana %d od %s" % (doc.page, total))
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.4)
        canvas.line(21 * mm, y - 3, A4[0] - 21 * mm, y - 3)
        canvas.restoreState()


def _build_table(caption, header, rows, widths, avail, st=STYLES, look=TABLE_LOOK):
    cells = [[Paragraph(c, st["cellhead"]) for c in header]]
    cells += [[Paragraph(str(c), st["cell"]) for c in row] for row in rows]
    if widths:
        total = float(sum(widths))
        col_widths = [avail * w / total for w in widths]
    else:
        col_widths = [avail / len(header)] * len(header)
    table = Table(cells, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle(look + [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return [table, Paragraph(caption, st["caption"])]


def _story(title, subtitle, meta, blocks, avail, st=STYLES, look=TABLE_LOOK, author=None,
           bullet="—", src_bullet="·"):
    story = [Paragraph(title, st["title"]), Paragraph(subtitle, st["subtitle"])]
    if author:
        story.append(Paragraph(author, st["author"]))
    story.append(Paragraph(meta, st["meta"]))
    for kind, payload in blocks:
        if kind in ("h2", "h3", "p"):
            story.append(Paragraph(payload, st[kind]))
        elif kind == "bullets":
            for item in payload:
                story.append(Paragraph(item, st["li"], bulletText=bullet))
            story.append(Spacer(1, 4))
        elif kind == "sources":
            for item in payload:
                story.append(Paragraph(item, st["src"], bulletText=src_bullet))
        elif kind == "table":
            caption, header, rows, widths = payload
            flow = _build_table(caption, header, rows, widths, avail, st, look)
            if len(rows) <= 6:
                story.append(KeepTogether(flow))
            else:
                story.extend(flow)
    return story


def build(path, running_head, title, subtitle, meta, blocks):
    """Gradi PDF u dva prolaza da bi „Strana X od N” imala tačan ukupan broj."""
    import io

    probe = _Doc(io.BytesIO(), running_head)
    probe.build(_story(title, subtitle, meta, blocks, probe.width))
    total = probe.page

    doc = _Doc(path, running_head)
    doc.total_pages = total
    doc.build(_story(title, subtitle, meta, blocks, doc.width))
    return path


def build_plain(path, title, subtitle, author, meta, blocks):
    """Gradi PDF bez zaglavlja i podnožja, sav tekst u Comic Sans MS (ugrađen u PDF)."""
    _register_comic()
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=25 * mm, rightMargin=25 * mm,
                            topMargin=25 * mm, bottomMargin=25 * mm, title=title,
                            author=author, initialFontName="Comic")
    doc.build(_story(title, subtitle, meta, blocks, doc.width, PLAIN_STYLES, PLAIN_TABLE_LOOK,
                     author=author, bullet="-", src_bullet="-"))
    return path
