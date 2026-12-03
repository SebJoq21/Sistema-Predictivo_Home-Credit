"""Genera PDFs, DOCX y notebook ejecutado de la Fase 5."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[2]
FASE5_DIR = ROOT / "05-evaluacion"
OUT_DIR = FASE5_DIR / "salida_fase5"
FIG_DIR = FASE5_DIR / "figuras"

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _format_inline_md(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    replacements = {
        r"\approx": "≈",
        r"\ge": "≥",
        r"\le": "≤",
        r"\times": "×",
        r"\pm": "±",
        r"\rightarrow": "→",
        r"\Delta": "Δ",
        r"\mu": "μ",
        r"\sigma": "σ",
        r"\tau": "τ",
        r"\alpha": "α",
        r"\lambda": "λ",
        r"\chi^2": "χ²",
        r"\%": "%",
        r"\mid": "|",
        r"\mathbf{x}": "x",
        r"\lvert": "|",
        r"\rvert": "|",
        r"\left(": "(",
        r"\right)": ")",
        r"\text{--}": "–",
    }
    for k, v in sorted(replacements.items(), key=lambda kv: len(kv[0]), reverse=True):
        text = text.replace(k, v)
    text = re.sub(r"\\text\{([^}]+)\}", r"\1", text)
    text = re.sub(r"\$([^$]+)\$", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    code_spans: list[str] = []

    def _save_code(match: re.Match) -> str:
        idx = len(code_spans)
        code_spans.append(f'<font name="Courier" size="8.2" color="#1e293b">{match.group(1)}</font>')
        return f"@@CODESPAN_{idx}@@"

    text = re.sub(r"`([^`]+)`", _save_code, text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)
    for idx, html_code in enumerate(code_spans):
        text = text.replace(f"@@CODESPAN_{idx}@@", html_code)
    return text


def build_pdf(md_name: str, pdf_name: str, title: str) -> None:
    docs_dir = FASE5_DIR / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    md_path = docs_dir / md_name
    pdf_path = docs_dir / pdf_name
    print(f"[build_fase5] Renderizando {md_name} -> {pdf_name}", flush=True)
    lines = md_path.read_text(encoding="utf-8").splitlines()
    styles = getSampleStyleSheet()
    style_title = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=17,
        leading=21,
        textColor=colors.HexColor("#1e3a8a"),
        spaceAfter=8,
    )
    style_h2 = ParagraphStyle(
        "DocH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12.5,
        leading=16,
        textColor=colors.HexColor("#1d4ed8"),
        spaceBefore=12,
        spaceAfter=6,
    )
    style_h3 = ParagraphStyle(
        "DocH3",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor("#1e40af"),
        spaceBefore=9,
        spaceAfter=4,
    )
    style_body = ParagraphStyle(
        "DocBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9.2,
        leading=13.2,
        textColor=colors.HexColor("#1f2937"),
        spaceAfter=5,
    )
    style_quote = ParagraphStyle(
        "DocQuote",
        parent=style_body,
        leftIndent=12,
        rightIndent=8,
        backColor=colors.HexColor("#eff6ff"),
        borderPadding=6,
        textColor=colors.HexColor("#1e3a8a"),
        spaceBefore=4,
        spaceAfter=6,
    )
    style_caption = ParagraphStyle(
        "DocCaption",
        parent=style_body,
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        leading=11,
        alignment=1,
        textColor=colors.HexColor("#4b5563"),
        spaceBefore=3,
        spaceAfter=8,
    )
    style_th = ParagraphStyle(
        "TableHead",
        parent=style_body,
        fontName="Helvetica-Bold",
        fontSize=7.8,
        leading=9.8,
        textColor=colors.HexColor("#111827"),
    )
    style_td = ParagraphStyle(
        "TableCell",
        parent=style_body,
        fontName="Helvetica",
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor("#1f2937"),
    )
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title=title,
        author="Grupo 12 — UNMSM",
    )
    usable_w = A4[0] - 3.2 * cm
    story = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line == "---":
            story.append(Spacer(1, 4))
            story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#cbd5e1")))
            story.append(Spacer(1, 6))
            i += 1
            continue
        if line.startswith("# "):
            story.append(Paragraph(_format_inline_md(line[2:].strip()), style_title))
            i += 1
            continue
        if line.startswith("## "):
            story.append(Paragraph(_format_inline_md(line[3:].strip()), style_h2))
            i += 1
            continue
        if line.startswith("### "):
            story.append(Paragraph(_format_inline_md(line[4:].strip()), style_h3))
            i += 1
            continue
        if line.startswith("!["):
            m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line)
            if m:
                caption_txt, rel_img = m.group(1), m.group(2)
                img_path = (md_path.parent / rel_img).resolve()
                if img_path.exists():
                    with PILImage.open(img_path) as im:
                        iw, ih = im.size
                    max_w, max_h = usable_w * 0.92, 8.8 * cm
                    scale = min(max_w / iw, max_h / ih)
                    flow_img = Image(str(img_path), width=iw * scale, height=ih * scale)
                    flow_img.hAlign = "CENTER"
                    story.append(
                        KeepTogether(
                            [
                                Spacer(1, 4),
                                flow_img,
                                Paragraph(_format_inline_md(caption_txt), style_caption),
                            ]
                        )
                    )
                else:
                    story.append(Paragraph(f"[Imagen no encontrada: {rel_img}]", style_caption))
            i += 1
            continue
        if line.startswith("|"):
            table_lines = []
            while i < n and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            if len(table_lines) >= 2:
                header_cells = [c.strip() for c in table_lines[0].strip("|").split("|")]
                data_rows = []
                for tl in table_lines[2:]:
                    row_cells = [c.strip() for c in tl.strip("|").split("|")]
                    if len(row_cells) < len(header_cells):
                        row_cells += [""] * (len(header_cells) - len(row_cells))
                    data_rows.append(row_cells[: len(header_cells)])
                n_cols = len(header_cells)
                col_lengths = []
                for col_idx in range(n_cols):
                    texts = [header_cells[col_idx]] + [r[col_idx] for r in data_rows]
                    max_l = max(len(re.sub(r"[`*$_]", "", t)) for t in texts)
                    col_lengths.append(max(max_l, 6))
                col_weights = [min(float(l), 38.0) ** 0.72 for l in col_lengths]
                total_w = sum(col_weights)
                col_widths = [usable_w * (w / total_w) for w in col_weights]
                formatted = [[Paragraph(_format_inline_md(c), style_th) for c in header_cells]]
                for r in data_rows:
                    formatted.append([Paragraph(_format_inline_md(c), style_td) for c in r])
                t = Table(formatted, colWidths=col_widths, repeatRows=1)
                t.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("LEFTPADDING", (0, 0), (-1, -1), 4),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                            ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                        ]
                    )
                )
                story.append(Spacer(1, 4))
                story.append(t)
                story.append(Spacer(1, 6))
            continue
        if line.startswith(">"):
            story.append(Paragraph(_format_inline_md(line.lstrip(">").strip()), style_quote))
            i += 1
            continue
        if re.match(r"^(\*|-|\d+\.)\s+", line):
            items = []
            while i < n and re.match(r"^\s*(\*|-|\d+\.)\s+", lines[i]):
                raw_item = re.sub(r"^\s*(\*|-|\d+\.)\s+", "", lines[i]).strip()
                i += 1
                while i < n and lines[i].startswith("   ") and re.match(r"^\s*(\*|-)\s+", lines[i]):
                    sub_item = re.sub(r"^\s*(\*|-)\s+", "", lines[i]).strip()
                    raw_item += f"<br/>• {sub_item}"
                    i += 1
                items.append(ListItem(Paragraph(_format_inline_md(raw_item), style_body), leftIndent=14))
            story.append(ListFlowable(items, bulletType="bullet", start="bulletchar", leftIndent=8))
            story.append(Spacer(1, 3))
            continue
        para_lines = [line]
        i += 1
        while (
            i < n
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "|", "![", "---", ">"))
            and not re.match(r"^(\*|-|\d+\.)\s+", lines[i].strip())
        ):
            para_lines.append(lines[i].strip())
            i += 1
        story.append(Paragraph(_format_inline_md(" ".join(para_lines)), style_body))
    try:
        doc.build(story)
        print(f"[build_fase5] PDF generado: {pdf_path}", flush=True)
    except PermissionError:
        fallback = pdf_path.with_name(pdf_path.stem + "_actualizado.pdf")
        doc_fb = SimpleDocTemplate(
            str(fallback), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
            topMargin=1.6 * cm, bottomMargin=1.6 * cm, title=title, author="Grupo 12 — UNMSM"
        )
        doc_fb.build(story)
        print(f"[build_fase5] PDF bloqueado; generado en {fallback}", flush=True)


def build_docx(md_name: str, docx_name: str) -> None:
    docs_dir = FASE5_DIR / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    md_path = docs_dir / md_name
    docx_path = docs_dir / docx_name
    pandoc = shutil.which("pandoc") or r"C:\Users\SEBASTIAN\AppData\Local\Pandoc\pandoc.exe"
    if not Path(pandoc).exists():
        print(f"[build_fase5] Pandoc no disponible; se omite {docx_name}", flush=True)
        return
    print(f"[build_fase5] Generando {docx_name} con pandoc...", flush=True)
    subprocess.run(
        [pandoc, str(md_path), "-o", str(docx_path), "--from", "markdown", "--to", "docx"],
        check=True,
        cwd=str(docs_dir),
    )
    print(f"[build_fase5] DOCX generado: {docx_path}", flush=True)


def build_notebook() -> None:
    print("[build_fase5] Construyendo y ejecutando notebook...", flush=True)
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(
            "# Fase 5: Evaluación (CRISP-DM) — Notebook demostrativo\n\n"
            "Este notebook lee los artefactos generados por los scripts de Fase 5 y muestra "
            "métricas, umbral, zona gris, equidad y SHAP. El entrenamiento se reproduce con los scripts."
        ),
        new_code_cell(
            "import json\nfrom pathlib import Path\nimport pandas as pd\nfrom IPython.display import Image, display\n\n"
            "OUT = Path('salida_fase5')\nFIG = Path('figuras')\n"
            "pd.set_option('display.max_columns', 30)\npd.set_option('display.width', 150)\n"
            "print('Artefactos:', OUT.resolve())"
        ),
        new_code_cell(
            "with open(OUT / 'metricas_evaluacion_final.json', encoding='utf-8') as f:\n"
            "    metrics = json.load(f)\n"
            "with open(OUT / 'politica_decision.json', encoding='utf-8') as f:\n"
            "    policy = json.load(f)\n"
            "print('Modelo:', metrics['model_name'], '| features:', metrics['n_features'])\n"
            "display(pd.DataFrame([{'ROC-AUC': metrics['val']['threshold_optimal_cost']['roc_auc'], "
            "'PR-AUC': metrics['val']['threshold_optimal_cost']['pr_auc'], "
            "'KS': metrics['val']['threshold_optimal_cost']['ks'], "
            "'MCC': metrics['val']['threshold_optimal_cost']['mcc'], "
            "'Costo S/': metrics['val']['threshold_optimal_cost']['cost_per_applicant_pen']}]))\n"
            "display(pd.DataFrame([policy['val_policy_alpha_0.5']]))"
        ),
        new_code_cell(
            "for name in ['F5_01_matriz_confusion.png','F5_02_curva_costo_umbral.png','F5_03_politica_zona_gris.png']:\n"
            "    display(Image(filename=str(FIG / name), width=760))"
        ),
        new_code_cell(
            "df_dir = pd.read_csv(OUT / 'dir_bootstrap.csv')\ndisplay(df_dir)\n"
            "for name in ['F5_04_paridad_genero.png','F5_05_paridad_educacion.png','F5_06_paridad_edad_region.png']:\n"
            "    display(Image(filename=str(FIG / name), width=760))"
        ),
        new_code_cell(
            "df_shap = pd.read_csv(OUT / 'shap_top5_por_perfil.csv')\ndisplay(df_shap)\n"
            "for name in ['F5_07_shap_summary.png','F5_08_shap_bar_top15.png']:\n"
            "    display(Image(filename=str(FIG / name), width=760))"
        ),
        new_markdown_cell(
            "## Conclusión\n\n"
            "El modelo final cumple las metas técnicas del Charter, pero no la regla de equidad en la mayoría "
            "de atributos. Se mantiene como prototipo académico, no apto para producción sin mitigación y revisión legal."
        ),
    ]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    client = NotebookClient(
        nb,
        timeout=300,
        kernel_name="python3",
        resources={"metadata": {"path": str(FASE5_DIR)}},
    )
    client.execute()
    nb_path = FASE5_DIR / "fase5_evaluacion.ipynb"
    with open(nb_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"[build_fase5] Notebook ejecutado y guardado en {nb_path}", flush=True)


def main() -> None:
    build_pdf("reporte_metricas.md", "reporte_metricas.pdf", "Fase 5 — Reporte de Métricas — Grupo 12")
    build_pdf(
        "reporte_auditoria_sesgos.md",
        "reporte_auditoria_sesgos.pdf",
        "Fase 5 — Auditoría de Sesgos — Grupo 12",
    )
    build_pdf("shap_report.md", "shap_report.pdf", "Fase 5 — Explicabilidad SHAP — Grupo 12")
    build_pdf("model_card.md", "model_card.pdf", "Model Card — Sistema Predictivo Home Credit — Grupo 12")
    build_pdf("05_informe_evaluacion.md", "05-EVALUACION.pdf", "Fase 5 — Evaluación (CRISP-DM) — Grupo 12")
    build_docx("justificacion_umbral.md", "justificacion_umbral.docx")
    build_docx("reglas_zona_gris.md", "reglas_zona_gris.docx")
    build_notebook()
    print("[build_fase5] Entregables de Fase 5 completados.", flush=True)


if __name__ == "__main__":
    main()
