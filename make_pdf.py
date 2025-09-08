from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.lib.enums import TA_LEFT
from reportlab.lib import colors

import os


def read_markdown(md_path: str) -> str:
    with open(md_path, 'r', encoding='utf-8') as f:
        return f.read()


def md_to_flowables(md_text: str):
    styles = getSampleStyleSheet()
    normal = styles['BodyText']
    normal.fontName = 'Helvetica'
    normal.fontSize = 10
    normal.leading = 14
    normal.alignment = TA_LEFT

    title = styles['Heading2']
    title.fontName = 'Helvetica-Bold'
    title.textColor = colors.HexColor('#0f172a')

    subtitle = styles['Heading3']
    subtitle.fontName = 'Helvetica-Bold'
    subtitle.textColor = colors.HexColor('#111827')

    flow = []
    lines = md_text.splitlines()
    for line in lines:
        if line.startswith('## '):
            flow.append(Paragraph(line[3:], title))
            flow.append(Spacer(1, 0.18*inch))
        elif line.startswith('### '):
            flow.append(Paragraph(line[4:], subtitle))
            flow.append(Spacer(1, 0.12*inch))
        elif line.strip() == '---':
            flow.append(Spacer(1, 0.2*inch))
        elif line.strip().startswith('```'):
            # Skip fenced code markers; render code blocks as normal paragraphs
            continue
        else:
            if line.strip() == '':
                flow.append(Spacer(1, 0.12*inch))
            else:
                flow.append(Paragraph(line, normal))
    return flow


def build_pdf(md_path: str, out_path: str):
    md_text = read_markdown(md_path)
    flow = md_to_flowables(md_text)

    doc = SimpleDocTemplate(
        out_path,
        pagesize=LETTER,
        leftMargin=0.75*inch,
        rightMargin=0.75*inch,
        topMargin=0.75*inch,
        bottomMargin=0.75*inch,
        title='Twitter Sentiment Analysis - Project Overview'
    )
    doc.build(flow)


if __name__ == '__main__':
    cwd = os.path.dirname(os.path.abspath(__file__))
    md = os.path.join(cwd, 'PROJECT_OVERVIEW.md')
    out = os.path.join(cwd, 'Project_Overview.pdf')
    if not os.path.exists(md):
        raise FileNotFoundError('PROJECT_OVERVIEW.md not found')
    build_pdf(md, out)
    print(f'PDF generated: {out}')


