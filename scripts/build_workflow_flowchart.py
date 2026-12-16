"""Build the editable workflow flowchart deck (English PPTX).

All modules and arrows are native PowerPoint shapes (no screenshots), so the
deck can be edited directly.  Layout: 16:9, four slides.
"""

from __future__ import annotations

import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
PPTX_PATH = REPORT_DIR / "Facial_Palsy_Agent_Workflow_Flowchart_2026-12-17.pptx"

# Palette.
INK = RGBColor(0x14, 0x30, 0x2D)
TEAL = RGBColor(0x0B, 0x4F, 0x4A)
TEAL_2 = RGBColor(0x0F, 0x62, 0x5B)
CREAM = RGBColor(0xF7, 0xF5, 0xEE)
PAPER = RGBColor(0xFF, 0xFF, 0xFF)
ORANGE = RGBColor(0xD0, 0x8A, 0x2E)
RED = RGBColor(0xA8, 0x47, 0x3B)
GREEN = RGBColor(0x2F, 0x6B, 0x4F)
MUTED = RGBColor(0x5D, 0x6D, 0x68)
LINE = RGBColor(0xD8, 0xD3, 0xC5)
PALE_TEAL = RGBColor(0xE8, 0xF1, 0xEE)
PALE_ORANGE = RGBColor(0xFB, 0xF2, 0xE3)
PALE_RED = RGBColor(0xFB, 0xF1, 0xEF)
PALE_GREEN = RGBColor(0xF1, 0xF7, 0xF1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT_HEAD = "Georgia"
FONT_BODY = "Calibri"


def _set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _tb(slide, x, y, w, h, text, *, size=14, color=INK, bold=False, font=FONT_BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False, spacing=1.0):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0)
    tf.margin_right = Inches(0)
    tf.margin_top = Inches(0)
    tf.margin_bottom = Inches(0)
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = spacing
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = font
    return box


def _rect(slide, x, y, w, h, fill, line, *, radius=True, line_width=1.0, text="", size=10, color=INK, bold=False, align=PP_ALIGN.CENTER, font=FONT_BODY):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line
    shape.line.width = Pt(line_width)
    shape.shadow.inherit = False
    if text:
        tf = shape.text_frame
        tf.clear()
        tf.word_wrap = True
        tf.margin_left = Inches(0.08)
        tf.margin_right = Inches(0.08)
        tf.margin_top = Inches(0.04)
        tf.margin_bottom = Inches(0.04)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = align
        run = p.add_run()
        run.text = text
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = font
    return shape


def _arrow(slide, x, y, w, h, *, direction="right", color=ORANGE):
    shape_type = {
        "right": MSO_SHAPE.RIGHT_ARROW,
        "left": MSO_SHAPE.LEFT_ARROW,
        "down": MSO_SHAPE.DOWN_ARROW,
        "up": MSO_SHAPE.UP_ARROW,
    }[direction]
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def _node(slide, x, y, w, h, *, title, tag, body_lines, output, kind):
    styles = {
        "local": (PALE_TEAL, TEAL, TEAL, "LOCAL"),
        "cloud": (PALE_ORANGE, ORANGE, ORANGE, "CLOUD"),
        "gate": (PALE_RED, RED, RED, "HUMAN GATE"),
        "deterministic": (PALE_GREEN, GREEN, GREEN, "DETERMINISTIC"),
        "output": (TEAL, TEAL, ORANGE, "OUTPUT"),
    }
    fill, line, tag_color, default_tag = styles[kind]
    is_dark = kind == "output"
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line
    shape.line.width = Pt(1.2)
    shape.shadow.inherit = False
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.09)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0.11)
    tf.margin_bottom = Inches(0.08)
    tf.vertical_anchor = MSO_ANCHOR.TOP

    p = tf.paragraphs[0]
    p.space_after = Pt(2)
    run = p.add_run()
    run.text = title
    run.font.size = Pt(9.6)
    run.font.bold = True
    run.font.color.rgb = WHITE if is_dark else INK
    run.font.name = FONT_BODY

    p = tf.add_paragraph()
    p.space_after = Pt(5)
    run = p.add_run()
    run.text = tag or default_tag
    run.font.size = Pt(6.8)
    run.font.bold = True
    run.font.color.rgb = ORANGE if is_dark else tag_color
    run.font.name = FONT_BODY

    for line in body_lines:
        p = tf.add_paragraph()
        p.space_after = Pt(2)
        p.line_spacing = 0.95
        run = p.add_run()
        run.text = line
        run.font.size = Pt(7.8)
        run.font.color.rgb = WHITE if is_dark else INK
        run.font.name = FONT_BODY

    p = tf.add_paragraph()
    p.space_before = Pt(5)
    p.line_spacing = 0.95
    run = p.add_run()
    run.text = output
    run.font.size = Pt(7.0)
    run.font.italic = True
    run.font.color.rgb = RGBColor(0xF1, 0xF0, 0xE8) if is_dark else MUTED
    run.font.name = FONT_BODY
    return shape


def _footer(slide, page: int) -> None:
    _tb(slide, 0.45, 7.08, 8.5, 0.25, "FACIAL PALSY AGENT  ·  WORKFLOW  ·  RESEARCH DECISION SUPPORT", size=8, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    _tb(slide, 11.9, 7.08, 1.0, 0.25, f"{page:02d} / 04", size=8, color=MUTED, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)


def _title(slide, title: str, subtitle: str = "") -> None:
    _tb(slide, 0.45, 0.32, 12.4, 0.55, title, size=25, color=TEAL, bold=True, font=FONT_HEAD)
    if subtitle:
        _tb(slide, 0.47, 0.92, 12.1, 0.34, subtitle, size=10.5, color=MUTED)


def _notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def _table(slide, x, y, w, h, rows, col_widths, font_size=10.0):
    table = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h)).table
    for index, width in enumerate(col_widths):
        table.columns[index].width = Inches(width)
    for row_index, row in enumerate(rows):
        for col_index, value in enumerate(row):
            cell = table.cell(row_index, col_index)
            cell.text = ""
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = TEAL if row_index == 0 else (PAPER if row_index % 2 == 1 else CREAM)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if col_index == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(value)
            run.font.size = Pt(font_size if row_index else font_size - 0.8)
            run.font.bold = row_index == 0
            run.font.color.rgb = WHITE if row_index == 0 else INK
            run.font.name = FONT_BODY
    return table


def build() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---------------------------------------------------------------- Slide 1
    slide = prs.slides.add_slide(blank)
    _set_bg(slide, TEAL)
    _rect(slide, 0.0, 0.0, 0.14, 7.5, ORANGE, ORANGE, radius=False, line_width=0.1)
    _tb(slide, 0.8, 0.85, 8.0, 0.35, "FACIAL NERVE  ·  AGENT", size=11, color=ORANGE, bold=True)
    _tb(slide, 0.76, 1.35, 11.8, 1.0, "Facial Palsy Agent", size=42, color=CREAM, bold=True, font=FONT_HEAD)
    _tb(slide, 0.8, 2.35, 11.5, 0.7, "Workflow Flowchart", size=30, color=CREAM, font=FONT_HEAD)
    _tb(
        slide,
        0.82,
        3.25,
        11.5,
        0.7,
        "Latest default: LLM semantic audio mapping · 2 fps clipping · 448 face-crop inputs · independent critic · deterministic scores",
        size=13.5,
        color=RGBColor(0xE8, 0xE4, 0xD4),
    )
    _rect(slide, 0.8, 4.12, 11.7, 0.012, ORANGE, ORANGE, radius=False, line_width=0.01)
    _tb(
        slide,
        0.82,
        4.35,
        11.7,
        0.5,
        "FULL VIDEO  →  CLIPS  →  HUMAN REVIEW  →  ANALYSIS  →  CRITIC  →  SCORES  →  REPORT + WEB",
        size=13,
        color=ORANGE,
        bold=True,
    )
    chips = [
        ("Human-in-the-loop", ORANGE),
        ("Auditable artifacts", RGBColor(0xE8, 0xE4, 0xD4)),
        ("Deterministic totals", RGBColor(0xE8, 0xE4, 0xD4)),
    ]
    x = 0.82
    for label, color in chips:
        _rect(slide, x, 5.25, 2.55 if label != "Auditable artifacts" else 2.5, 0.42, TEAL_2, TEAL_2, line_width=0.8, text=label, size=9.2, color=color)
        x += 2.7
    _tb(slide, 0.82, 6.55, 11.7, 0.3, "17 December 2026  ·  qwen4-35b-a3b  ·  workflow commit dcd7a44  ·  editable shapes and arrows", size=9, color=RGBColor(0xB9, 0xC9, 0xC5))
    _notes(
        slide,
        "This deck is the companion to the workflow specification (Word) and the multi-run experiment report. "
        "It shows the latest default configuration: 2 fps clipping, LLM semantic audio mapping, 448 face-crop inputs, critic/recheck and deterministic scoring. "
        "Every module and arrow on the following slides is a native, editable PowerPoint shape.",
    )

    # ---------------------------------------------------------------- Slide 2
    slide = prs.slides.add_slide(blank)
    _set_bg(slide, CREAM)
    _title(slide, "Main workflow", "Seven modules · full video to report + web · arrows are native shapes · latest default = 2 fps + LLM audio map + face crop")
    nodes = [
        ("1 · Local prep", "", ["Probe · ASR tiny.en", "MediaPipe 478 · features", "LLM audio map: aliases", "+ sequence guard"], "audio_commands.llm.json\nfeatures.json", "local"),
        ("2 · Qwen4 clipping", "", ["2 fps full video", "+ audio command windows", "segments + keyframes", "manifest pending"], "manifest.json\nclips · keyframes", "cloud"),
        ("3 · Human review", "", ["Approve · edit · reject", "pending manifest", "blocks analysis", "edit resets approval"], "approved manifest", "gate"),
        ("4 · Face crop + analysis", "", ["448 face + neck crop", "platysma full frame", "8 fps + 3 keyframes", "skills · reference · examples"], "analyses.json", "cloud"),
        ("5 · Critic / recheck", "", ["flagged clips only", "10 fps + MediaPipe", "agree · downgrade", "recheck 12 fps · insufficient"], "critic_results.json", "cloud"),
        ("6 · Consistency + scores", "", ["side consensus", "unilateral synkinesis", "HB · Sunnybrook · Sydney", "fp.scales only"], "report.json / report.md", "deterministic"),
        ("7 · Report + web", "", ["workflow.json", "report.md / report.json", "flow + review pages", "artifacts + audit"], "agent-flow.html\nagent-review.html", "output"),
    ]
    left = 0.48
    width = 1.58
    gap = 0.22
    top = 1.52
    height = 3.82
    for index, (title, _tag, body, output, kind) in enumerate(nodes):
        x = left + index * (width + gap)
        _node(slide, x, top, width, height, title=title, tag="", body_lines=body, output=output, kind=kind)
        if index < len(nodes) - 1:
            _arrow(slide, x + width + 0.015, top + height / 2 - 0.16, gap - 0.03, 0.32)

    legend = [
        ("Local", PALE_TEAL, TEAL),
        ("Cloud VLM", PALE_ORANGE, ORANGE),
        ("Human gate", PALE_RED, RED),
        ("Deterministic", PALE_GREEN, GREEN),
        ("Output", TEAL, TEAL),
    ]
    lx = 0.6
    for label, fill, line in legend:
        _rect(slide, lx, 5.68, 0.18, 0.18, fill, line, line_width=0.8, radius=False)
        _tb(slide, lx + 0.26, 5.64, 1.0, 0.25, label, size=8.5, color=MUTED)
        lx += 1.55
    _tb(slide, 8.8, 5.6, 4.0, 0.35, "Review gate is mandatory in production", size=9.2, color=TEAL, bold=True, align=PP_ALIGN.RIGHT)
    _tb(slide, 0.6, 6.12, 12.2, 0.55, "State: full video -> audio map -> clips -> approved manifest -> model inputs -> analyses -> critic -> deterministic scores. Visual movement always wins over the audio prior.", size=8.6, color=MUTED, italic=True)
    _footer(slide, 2)
    _notes(
        slide,
        "Module 1: local ASR + LLM semantic audio mapping + MediaPipe; the spoken command aliases are handled by the text LLM with a standard-order and duplicate guard. "
        "Module 2: Qwen4 watches 2 fps full video with the audio map; returns visible attempts and keyframes. "
        "Module 3: human review gate; analysis refuses a pending manifest. "
        "Module 4: face+neck 448 crop except platysma, then 8 fps per-expression analysis with skills/reference/examples. "
        "Module 5: critic only for flagged clips; 10 fps + normalised MediaPipe; one 12 fps recheck. "
        "Module 6: side consensus + unilateral synkinesis; HB/Sunnybrook/Sydney only via fp.scales. "
        "Module 7: report and web views. The main flow has no loop; loops are shown on slide 3.",
    )

    # ---------------------------------------------------------------- Slide 3
    slide = prs.slides.add_slide(blank)
    _set_bg(slide, CREAM)
    _title(slide, "Gates, loops & exception paths", "Bounded retries · visual evidence wins · no invented clips · no model-computed totals")

    # Card A: human gate.
    _rect(slide, 0.45, 1.35, 6.15, 2.65, PAPER, LINE)
    _tb(slide, 0.65, 1.46, 5.7, 0.3, "A · Human review gate", size=12.5, color=TEAL, bold=True, font=FONT_HEAD)
    _rect(slide, 0.68, 1.92, 2.1, 0.52, PALE_ORANGE, ORANGE, text="manifest pending", size=9.0, color=INK)
    _arrow(slide, 2.86, 2.07, 0.28, 0.22)
    _rect(slide, 3.22, 1.92, 2.95, 0.52, PALE_RED, RED, text="analysis blocked", size=9.0, color=RED, bold=True)
    _rect(slide, 0.68, 2.78, 1.4, 0.52, PALE_GREEN, GREEN, text="approve", size=9.0, color=GREEN, bold=True)
    _arrow(slide, 2.14, 2.93, 0.28, 0.22, color=GREEN)
    _rect(slide, 2.5, 2.78, 2.2, 0.52, PALE_GREEN, GREEN, text="analysis runs", size=9.0, color=GREEN, bold=True)
    _tb(slide, 0.68, 3.45, 5.2, 0.3, "edit / reject -> reset to pending; re-approve before analysis", size=8.2, color=MUTED, italic=True)

    # Card B: critic.
    _rect(slide, 6.75, 1.35, 6.15, 2.65, PAPER, LINE)
    _tb(slide, 6.95, 1.46, 5.7, 0.3, "B · Critic & recheck", size=12.5, color=TEAL, bold=True, font=FONT_HEAD)
    _rect(slide, 6.95, 1.92, 1.35, 0.52, PALE_ORANGE, ORANGE, text="flagged clip", size=8.8)
    _arrow(slide, 8.35, 2.07, 0.25, 0.22)
    _rect(slide, 8.67, 1.92, 2.2, 0.52, PALE_ORANGE, ORANGE, text="critic 10 fps + MediaPipe", size=8.4)
    _arrow(slide, 10.93, 2.07, 0.25, 0.22)
    _rect(slide, 11.24, 1.92, 1.45, 0.52, PALE_TEAL, TEAL_2, text="verdict", size=8.8, color=TEAL, bold=True)
    _rect(slide, 6.95, 2.78, 1.95, 0.52, PALE_GREEN, GREEN, text="agree / downgrade -> apply", size=7.9)
    _rect(slide, 8.98, 2.78, 1.7, 0.52, PALE_ORANGE, ORANGE, text="recheck -> 12 fps once", size=7.9)
    _rect(slide, 10.76, 2.78, 1.95, 0.52, PALE_RED, RED, text="insufficient -> low + human", size=7.9, color=RED)
    _tb(slide, 6.95, 3.45, 5.5, 0.3, "flags: movement < 5, asym >= 0.3, synk >= 1, non-high confidence, failed", size=8.0, color=MUTED, italic=True)

    # Card C: audio and missing action.
    _rect(slide, 0.45, 4.2, 12.45, 2.55, PAPER, LINE)
    _tb(slide, 0.65, 4.31, 8.0, 0.3, "C · Audio semantic map & missing-action guard", size=12.5, color=TEAL, bold=True, font=FONT_HEAD)
    _rect(slide, 0.68, 4.82, 2.0, 0.52, PALE_ORANGE, ORANGE, text="raw ASR segments", size=8.8)
    _arrow(slide, 2.75, 4.97, 0.25, 0.22)
    _rect(slide, 3.07, 4.82, 3.25, 0.52, PALE_ORANGE, ORANGE, text="LLM alias map + sequence guard", size=8.6)
    _arrow(slide, 6.39, 4.97, 0.25, 0.22)
    _rect(slide, 6.72, 4.82, 2.2, 0.52, PALE_GREEN, GREEN, text="expected action list", size=8.8)
    _rect(slide, 0.68, 5.65, 2.3, 0.52, PALE_ORANGE, ORANGE, text="full pass missing action", size=8.4)
    _arrow(slide, 3.05, 5.8, 0.25, 0.22)
    _rect(slide, 3.37, 5.65, 1.9, 0.52, PALE_ORANGE, ORANGE, text="targeted 8 fps pass", size=8.6)
    _arrow(slide, 5.34, 5.8, 0.25, 0.22)
    _rect(slide, 5.66, 5.65, 2.65, 0.52, PALE_GREEN, GREEN, text="merge; still absent -> missing", size=8.4)
    _tb(slide, 9.2, 4.9, 3.3, 1.0, "Aliases: screw up nose = nose_wrinkle\nshow top lip = raise_upper_lip\npurse lips = lip_pucker\nVisual evidence always wins.", size=8.2, color=MUTED, italic=True, spacing=1.05)
    _footer(slide, 3)
    _notes(
        slide,
        "Human gate: pending manifest blocks analysis; approve unlocks; edit/reject resets approval. "
        "Critic: only flagged clips; 10 fps + normalised MediaPipe; verdicts agree/downgrade/recheck/insufficient; recheck gets one 12 fps retry; before/after scores are recorded. "
        "Audio: raw ASR -> LLM alias map + sequence guard -> expected action list; if a full pass misses an action, one targeted 8 fps pass runs; if still absent it is recorded as missing, never invented. "
        "Cross-expression consistency and deterministic totals are handled in module 6 on slide 2.",
    )

    # ---------------------------------------------------------------- Slide 4
    slide = prs.slides.add_slide(blank)
    _set_bg(slide, CREAM)
    _title(slide, "Latest verified default (R8)", "2 fps · LLM audio map · alias prompt · face crop · critic · 49.3 s mock examination · single normal subject")
    kpis = [
        ("ACTION LABELS", "13 / 13", "0 missing · 0 extra · mean start error 0.28 s"),
        ("FINAL SCORES", "HB I · SB 100", "Sydney 15/15 · synkinesis 0/3"),
        ("MODEL TOKENS", "366,872 / 14,149", "prompt / completion · audio map 1,967"),
        ("RUNTIME", "76.8 s / 193.1 s", "Alibaba Cloud wall / local total"),
    ]
    for index, (label, value, hint) in enumerate(kpis):
        x = 0.45 + index * 3.11
        _rect(slide, x, 1.35, 2.95, 1.18, PAPER, LINE)
        _tb(slide, x + 0.17, 1.47, 2.6, 0.25, label, size=8.0, color=MUTED, bold=True)
        _tb(slide, x + 0.17, 1.74, 2.65, 0.4, value, size=19.5, color=TEAL, bold=True, font=FONT_HEAD)
        _tb(slide, x + 0.17, 2.19, 2.65, 0.25, hint, size=8.0, color=MUTED)

    rows = [
        ["Metric", "R4 · calibrated control", "R8 · latest default"],
        ["Clipping prompt", "30,533", "30,866"],
        ["Total prompt", "244,309", "366,872"],
        ["First-pass calls", "15", "20 (retries)"],
        ["Cloud wall", "52.5 s", "76.8 s"],
        ["Local total", "171.7 s", "193.1 s"],
        ["Action labels", "13 / 13", "13 / 13"],
        ["Final scores", "HB I · SB 100 · Sydney 15", "HB I · SB 100 · Sydney 15"],
        ["Critic flags", "2", "3"],
    ]
    _table(slide, 0.45, 2.82, 12.43, 3.0, rows, [4.3, 4.065, 4.065], font_size=9.6)
    readouts = [
        ("R4 = token minimum", "244,309 prompt; calibrated anchors", GREEN),
        ("R8 = generic label recovery", "13/13 labels; LLM audio + alias prompt", TEAL_2),
        ("Cost of retries", "20 first-pass calls — not the audio map", ORANGE),
    ]
    for index, (title, detail, color) in enumerate(readouts):
        x = 0.45 + index * 4.18
        _rect(slide, x, 6.05, 4.02, 0.78, PAPER, color, line_width=1.0)
        _rect(slide, x + 0.12, 6.14, 0.08, 0.6, color, color, radius=False, line_width=0.1)
        _tb(slide, x + 0.32, 6.12, 3.55, 0.25, title, size=9.6, color=color, bold=True)
        _tb(slide, x + 0.32, 6.39, 3.55, 0.25, detail, size=8.0, color=MUTED)
    _footer(slide, 4)
    _notes(
        slide,
        "R8 is the latest default. It recovered all 12 expressions from noisy raw ASR and achieved 13/13 labels; final HB I / Sunnybrook 100 / Sydney 15, synkinesis 0/3. "
        "Cloud wall 76.8 s; local end-to-end 193.1 s. R4 remains the token minimum (244,309 prompt) but relies on reviewer-calibrated anchors. "
        "R8's extra tokens are mainly analysis retries (20 calls) and an early gentle_smile boundary; the audio map itself is only 1,967 prompt tokens. "
        "This is a single normal mock subject; abnormal-video sensitivity is not yet established. Human review and clinician confirmation remain mandatory.",
    )

    prs.save(PPTX_PATH)
    print(f"wrote {PPTX_PATH}")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    build()
