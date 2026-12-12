"""
CSE 163 Final Project: NBA home-court advantage.

Builds report/final_report.docx from report/final_report.md with
python-docx: Letter paper, 1-inch margins, 11 pt text with 1.15 line
spacing, a centered page number (PAGE field) in every footer, and the
figures scaled to the text width without changing their shape.

It understands the small subset of Markdown the report uses: # and ##
and ### headings, paragraphs, "- " bullets, "1. " numbered lists, pipe
tables, images on their own line (![alt](path)), two images on one
line (shown side by side), and **bold**, *italic*
and `code` inside a line. Run it from the project folder:

    python report/build_report.py

If LibreOffice (soffice) is installed it also converts the report to
report/final_report.pdf and prints its number of pages.
"""

import os
import re
import shutil
import subprocess

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image

REPORT_DIR = "report"
MD_PATH = os.path.join(REPORT_DIR, "final_report.md")
DOCX_PATH = os.path.join(REPORT_DIR, "final_report.docx")
PDF_PATH = os.path.join(REPORT_DIR, "final_report.pdf")

FONT = "Calibri"
BODY_SIZE = 11
TABLE_SIZE = 11
CAPTION_SIZE = 11
LINE_SPACING = 1.15
MARGIN_IN = 1.0
PAGE_W_IN = 8.5
TEXT_W_IN = PAGE_W_IN - 2 * MARGIN_IN
MAX_IMAGE_H_IN = 3.1
MAX_IMAGE_W_IN = 5.8
HEADING_SIZES = {0: 18, 1: 14, 2: 12}
HEADING_COLOR = RGBColor(0x1F, 0x3A, 0x5F)

IMAGE_RE = re.compile(r"^!\[(.*)\]\((.+)\)\s*$")
PAIR_RE = re.compile(r"^!\[.*?\]\((.+?)\)\s+!\[.*?\]\((.+?)\)\s*$")
PAIR_W_IN = 3.15
NUMBERED_RE = re.compile(r"^\d+\.\s+")
INLINE_RE = re.compile(r"(\*\*.+?\*\*|`.+?`|\*.+?\*)")


def set_base_style(doc):
    """
    Sets the Normal style of doc to an 11 pt font with 1.15 line spacing,
    and sets the page to US Letter with 1-inch margins.
    """
    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(BODY_SIZE)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    fmt = normal.paragraph_format
    fmt.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    fmt.line_spacing = LINE_SPACING
    fmt.space_after = Pt(4)
    for style_name in ["List Bullet", "List Number"]:
        style = doc.styles[style_name]
        style.font.size = Pt(BODY_SIZE)
        style.paragraph_format.line_spacing = LINE_SPACING
    for section in doc.sections:
        section.page_width = Inches(PAGE_W_IN)
        section.page_height = Inches(11)
        for side in ["left_margin", "right_margin", "top_margin",
                     "bottom_margin"]:
            setattr(section, side, Inches(MARGIN_IN))


def add_page_number_footer(section):
    """
    Puts a centered PAGE field (the page number) in the footer of
    section, so Word fills in the number on every page.
    """
    paragraph = section.footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    for tag, text in [("begin", None), (None, "PAGE"), ("end", None)]:
        if tag is not None:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), tag)
        else:
            element = OxmlElement("w:instrText")
            element.set(qn("xml:space"), "preserve")
            element.text = text
        run._r.append(element)
    run.font.size = Pt(BODY_SIZE)


def add_inline(paragraph, text, size=None, italic=False):
    """
    Adds text to paragraph, turning **bold**, *italic* and `code` into
    formatted runs. size (in points) and italic apply to every run.
    """
    for part in INLINE_RE.split(text):
        if not part:
            continue
        bold = part.startswith("**") and part.endswith("**")
        code = part.startswith("`") and part.endswith("`")
        emph = (not bold and part.startswith("*") and part.endswith("*")
                and len(part) > 2)
        if bold:
            part = part[2:-2].replace("`", "")
        elif code or emph:
            part = part[1:-1]
        run = paragraph.add_run(part)
        run.bold = bold or None
        run.italic = (emph or italic) or None
        if code:
            run.font.name = "Consolas"
        if size is not None:
            run.font.size = Pt(size)


def add_heading(doc, text, level):
    """
    Adds a heading at level 0 (report title), 1 (numbered section) or
    2 (subsection) in a dark blue bold font. The appendix heading starts
    a new page.
    """
    heading = doc.add_heading(level=max(level, 1))
    run = heading.add_run(text)
    run.font.size = Pt(HEADING_SIZES[level])
    run.font.color.rgb = HEADING_COLOR
    run.font.name = FONT
    heading.paragraph_format.space_before = Pt(10 if level < 2 else 8)
    heading.paragraph_format.space_after = Pt(4)
    heading.paragraph_format.keep_with_next = True
    if level == 0:
        heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if text.startswith("Appendix"):
        heading.paragraph_format.page_break_before = True


def image_width(path):
    """
    Returns the width in inches to show the image at path:
    MAX_IMAGE_W_IN, unless that would make it taller than MAX_IMAGE_H_IN. Only
    the width is set, so Word keeps the original aspect ratio.
    """
    with Image.open(path) as img:
        w, h = img.size
    return min(MAX_IMAGE_W_IN, MAX_IMAGE_H_IN * w / h)


def add_image(doc, md_path):
    """
    Adds the image at md_path (relative to the report folder) as its own
    centered paragraph that stays on the same page as its caption.
    """
    path = os.path.normpath(os.path.join(REPORT_DIR, md_path))
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.add_run().add_picture(path, width=Inches(image_width(path)))


def add_image_pair(doc, left, right):
    """
    Adds two images (paths relative to the report folder) side by side in
    a borderless two-column table, each PAIR_W_IN wide, keeping their
    aspect ratios.
    """
    table = doc.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, md_path in zip(table.rows[0].cells, [left, right]):
        path = os.path.normpath(os.path.join(REPORT_DIR, md_path))
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.keep_with_next = True
        paragraph.add_run().add_picture(path, width=Inches(PAIR_W_IN))


def add_table(doc, lines):
    """
    Adds a Markdown pipe table (a list of '| a | b |' lines whose second
    line is the |---| separator) as a Word table with a bold header row.
    """
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in lines if not re.match(r"^\|[\s:|-]+\|$", line)]
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            cell = table.cell(i, j)
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = LINE_SPACING
            add_inline(paragraph, f"**{text}**" if i == 0 else text,
                       size=TABLE_SIZE)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def is_caption(line):
    """
    Returns True if line is a figure caption: a whole line in *italics*
    that starts with 'Figure'.
    """
    return line.startswith("*Figure") and line.endswith("*")


def build(md_text):
    """
    Returns a python-docx Document built from the Markdown in md_text.
    """
    doc = Document()
    set_base_style(doc)
    add_page_number_footer(doc.sections[0])
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#")) - 1
            add_heading(doc, line.lstrip("#").strip(), level)
            i += 1
        elif line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            add_table(doc, block)
        elif PAIR_RE.match(line):
            add_image_pair(doc, *PAIR_RE.match(line).groups())
            i += 1
        elif IMAGE_RE.match(line):
            add_image(doc, IMAGE_RE.match(line).group(2))
            i += 1
        elif is_caption(line):
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_after = Pt(8)
            add_inline(paragraph, line[1:-1], size=CAPTION_SIZE,
                       italic=True)
            i += 1
        elif line.startswith("- "):
            add_inline(doc.add_paragraph(style="List Bullet"), line[2:])
            i += 1
        elif NUMBERED_RE.match(line):
            add_inline(doc.add_paragraph(style="List Number"),
                       NUMBERED_RE.sub("", line))
            i += 1
        else:
            add_inline(doc.add_paragraph(), line)
            i += 1
    return doc


def convert_to_pdf():
    """
    Converts the .docx to PDF with LibreOffice if it is installed and
    prints the page count. Does nothing otherwise.
    """
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice is None:
        print("LibreOffice not found, so no PDF was made.")
        return
    subprocess.run([soffice, "--headless", "--convert-to", "pdf",
                    "--outdir", REPORT_DIR, DOCX_PATH], check=True,
                   capture_output=True)
    with open(PDF_PATH, "rb") as f:
        pages = len(re.findall(rb"/Type\s*/Page[^s]", f.read()))
    print(f"Saved {PDF_PATH} ({pages} pages)")


def main():
    with open(MD_PATH, encoding="utf-8") as f:
        md_text = f.read()
    doc = build(md_text)
    doc.save(DOCX_PATH)
    print(f"Saved {DOCX_PATH}")
    convert_to_pdf()


if __name__ == "__main__":
    main()
