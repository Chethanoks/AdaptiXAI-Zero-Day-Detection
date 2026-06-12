"""
utils/report_generator.py — Automatic PDF Report Generator

Generates a professional analysis report from detection results.
Includes: summary stats, anomaly table, SHAP plot, LIME plot, metrics.

This is a key differentiator — no reference paper provides
auto-generated downloadable reports from a web UI.
"""
import os
import io
from datetime import datetime
import numpy as np

from utils.logger import get_logger
log = get_logger(__name__)

PLOT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "app", "static", "plots"
)


def generate_pdf_report(results: dict, output_path: str = None) -> bytes:
    """
    Generate a complete PDF analysis report from detection results.

    Args:
        results    : Results dict from analyse_dataframe()
        output_path: Optional path to save PDF file

    Returns:
        PDF as bytes (for Flask send_file response)
    """
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                         Image, Table, TableStyle, HRFlowable)
        from reportlab.lib.enums import TA_CENTER, TA_LEFT
    except ImportError:
        log.error("reportlab not installed. Run: pip install reportlab")
        return None

    NAVY  = colors.HexColor("#1A4FD6")
    RED   = colors.HexColor("#DC2626")
    GREEN = colors.HexColor("#059669")
    AMBER = colors.HexColor("#D97706")
    SLATE = colors.HexColor("#374151")
    LIGHT = colors.HexColor("#EFF6FF")

    styles = getSampleStyleSheet()

    def S(name, **kw):
        return ParagraphStyle(name+"_r", parent=styles.get(name, styles["Normal"]), **kw)

    title_s   = S("Title",  fontSize=18, textColor=NAVY,  alignment=TA_CENTER, fontName="Helvetica-Bold", spaceAfter=4)
    sub_s     = S("Normal", fontSize=10, textColor=SLATE, alignment=TA_CENTER, spaceAfter=12)
    h1_s      = S("h1",     fontSize=13, textColor=NAVY,  fontName="Helvetica-Bold", spaceBefore=14, spaceAfter=4)
    body_s    = S("Normal", fontSize=10, textColor=colors.HexColor("#111827"), spaceAfter=5, leading=15)
    caption_s = S("Normal", fontSize=8.5, textColor=SLATE, alignment=TA_CENTER, fontName="Helvetica-Oblique", spaceAfter=8)
    th_s      = ParagraphStyle("th_r", fontSize=9, textColor=colors.white, fontName="Helvetica-Bold", alignment=TA_CENTER, leading=12)
    td_s      = ParagraphStyle("td_r", fontSize=9, textColor=colors.HexColor("#111827"), alignment=TA_CENTER, leading=12)

    def make_table(headers, rows, col_widths, hdr_color=None):
        hc   = hdr_color or NAVY
        data = [[Paragraph(h, th_s) for h in headers]]
        for row in rows:
            data.append([Paragraph(str(c), td_s) for c in row])
        tbl = Table(data, colWidths=col_widths)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), hc),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F0F4FF")]),
            ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
            ("TOPPADDING", (0,0), (-1,-1), 5),
            ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ]))
        return tbl

    # ── Build story ──────────────────────────────────────────────────────
    story = []
    P     = Paragraph
    ts    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Title
    story += [
        Spacer(1, 0.5*cm),
        P("Zero-Day Attack Detection Report", title_s),
        P(f"Generated: {ts}  |  System: Explainable Anomaly Detection (Isolation Forest + SHAP + LIME)", sub_s),
        HRFlowable(width="100%", thickness=2, color=NAVY, spaceAfter=12),
    ]

    # Summary stats
    n_total   = results.get("n_total", 0)
    n_anomaly = results.get("n_anomaly", 0)
    n_normal  = results.get("n_normal", 0)
    det_rate  = results.get("detection_rate", 0)
    inf_time  = results.get("inference_time_ms", 0)

    story += [
        P("1. Executive Summary", h1_s),
        P(f"""The Zero-Day XAI system analysed <b>{n_total} network connection records</b> using an
Isolation Forest model trained exclusively on normal traffic. The system identified
<b>{n_anomaly} anomalies ({det_rate}%)</b> as potential zero-day attack activity and
<b>{n_normal} records as normal traffic</b>. Total inference time: {inf_time} ms.""", body_s),
    ]

    # Stats table
    risk = "HIGH" if det_rate > 60 else "MEDIUM" if det_rate > 30 else "LOW"
    risk_color = RED if risk=="HIGH" else AMBER if risk=="MEDIUM" else GREEN
    summary_rows = [
        ["Total Records Analysed", str(n_total)],
        ["Normal Traffic", f"{n_normal} ({round(100*n_normal/max(n_total,1),1)}%)"],
        ["Anomalies Detected", f"{n_anomaly} ({det_rate}%)"],
        ["Overall Risk Level", risk],
        ["Inference Time", f"{inf_time} ms"],
        ["Model", "Isolation Forest (n_estimators=200, contamination=5%)"],
        ["XAI Methods", "SHAP KernelExplainer + LIME TabularExplainer"],
    ]
    story += [
        make_table(["Metric","Value"], summary_rows, [6*cm, 10*cm]),
        Spacer(1, 0.3*cm),
    ]

    # Explanation section
    exp = results.get("explanation")
    if exp:
        story += [
            P("2. First Anomaly — SHAP Explanation", h1_s),
            P(f"<b>Verdict:</b> {exp.get('verdict','N/A')}", body_s),
            P(f"<b>Risk Level:</b> {exp.get('risk_level','N/A')}  |  <b>Anomaly Score:</b> {exp.get('score_pct','N/A')}%", body_s),
            P("<b>Anomaly Detected Because:</b>", body_s),
        ]
        for reason in exp.get("reason_list", []):
            story.append(P(f"  • {reason}", body_s))
        story.append(Spacer(1, 0.3*cm))

    # SHAP plots
    story.append(P("3. SHAP Visualisations", h1_s))
    for plot_file, caption in [
        ("shap_bar.png",       "Figure 1: SHAP Feature Importance — Top Features Driving Zero-Day Detection"),
        ("shap_summary.png",   "Figure 2: SHAP Summary Plot — Feature Impact Distribution Across All Samples"),
        ("shap_waterfall_upload.png", "Figure 3: SHAP Waterfall — Single Prediction Breakdown"),
    ]:
        plot_path = os.path.join(PLOT_DIR, plot_file)
        if os.path.exists(plot_path):
            story += [
                Image(plot_path, width=14*cm, height=7.5*cm),
                P(caption, caption_s),
                Spacer(1, 0.2*cm),
            ]

    # LIME plots
    story.append(P("4. LIME Visualisation", h1_s))
    story.append(P("""LIME (Local Interpretable Model-Agnostic Explanations) provides a complementary
explanation by fitting a local linear model around the anomalous prediction.
Features with positive weights push the prediction toward Anomaly.""", body_s))
    for plot_file, caption in [
        ("lime_explanation.png",      "Figure 4: LIME Local Explanation — First Detected Anomaly"),
        ("shap_lime_comparison.png",  "Figure 5: SHAP vs LIME Dual XAI Comparison"),
    ]:
        plot_path = os.path.join(PLOT_DIR, plot_file)
        if os.path.exists(plot_path):
            story += [
                Image(plot_path, width=14*cm, height=7*cm),
                P(caption, caption_s),
                Spacer(1, 0.2*cm),
            ]

    # Sample predictions table
    story.append(P("5. Sample Predictions (First 20)", h1_s))
    table_rows = results.get("table_rows", [])[:20]
    if table_rows:
        pred_rows = [[str(r["index"]), r["prediction"], f"{r['score']}%", r["risk"]]
                     for r in table_rows]
        story.append(make_table(
            ["#", "Prediction", "Anomaly Score", "Risk Level"],
            pred_rows,
            [1.5*cm, 4*cm, 4*cm, 4*cm]
        ))

    # Footer
    story += [
        Spacer(1, 0.5*cm),
        HRFlowable(width="100%", thickness=1, color=NAVY, spaceAfter=6),
        P("Zero-Day XAI System | Isolation Forest + SHAP + LIME | B.Tech Final Year Project | AI/ML", sub_s),
    ]

    # ── Build PDF ────────────────────────────────────────────────────────
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4,
                             leftMargin=2*cm, rightMargin=2*cm,
                             topMargin=2*cm,  bottomMargin=2*cm)
    doc.build(story)
    pdf_bytes = buffer.getvalue()

    if output_path:
        with open(output_path, "wb") as f:
            f.write(pdf_bytes)
        log.info("PDF report saved → %s (%d KB)", output_path, len(pdf_bytes)//1024)

    return pdf_bytes
