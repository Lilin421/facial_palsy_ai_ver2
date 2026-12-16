"""Build the English multi-run experiment report (DOCX) from saved agent artifacts.

Run with the bundled Python (python-docx):
  <bundled-python> scripts/build_experiment_report.py
Outputs:
  reports/Facial_Palsy_Agent_Experiment_Report_2026-12-17.docx
  reports/experiment_data.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "agent"
REPORT_DIR = ROOT / "reports"
DOCX_PATH = REPORT_DIR / "Facial_Palsy_Agent_Experiment_Report_2026-12-17.docx"
DATA_PATH = REPORT_DIR / "experiment_data.json"

TEAL = RGBColor(0x0B, 0x4F, 0x4A)
ORANGE = RGBColor(0xD0, 0x8A, 0x2E)
INK = RGBColor(0x14, 0x30, 0x2D)
MUTED = RGBColor(0x5D, 0x6D, 0x68)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE = "F7F5EE"
HEADER_FILL = "0B4F4A"
SUBTLE = "EDE9DB"

# Run definitions.  Token/time values were read from workflow/precision/raw
# artifacts; label metrics are recomputed below against the 13-clip reference.
RUNS: list[dict[str, Any]] = [
    {
        "id": "R0", "run": "qwen4_review_v3", "short": "Legacy rules",
        "audio": "Rules", "clipping": "v2 generic / 6 fps", "crop": "No", "critic": "No",
        "setup": "Rules · 6 fps · no crop · no critic",
        "labels": "13/13", "hb": "III", "sb": "78", "sydney": "13 + synk 1",
        "critic_flags": "—", "outcome": "Over-called",
        "audio_tokens": (0, 0), "clip_tokens": (89339, 924), "first_tokens": (298758, 7466), "critic_tokens": (0, 0),
        "audio_sec": None, "clip_sec": 28.27, "first_sec": 27.53, "critic_wall": None, "local_sec": None,
        "notes": "Legacy v3 pipeline; no critic; HB III / Sunnybrook 78 / Sydney 13 + synk 1.",
    },
    {
        "id": "R1", "run": "qwen4_precision_v4", "short": "Precision v4",
        "audio": "Rules", "clipping": "Inherited R0 / 6 fps", "crop": "No", "critic": "Yes",
        "setup": "Rules · inherited 6 fps · no crop",
        "labels": "13/13", "hb": "I", "sb": "100", "sydney": "15 + synk 0",
        "critic_flags": "2", "outcome": "Normal",
        "audio_tokens": (0, 0), "clip_tokens": (89339, 924), "first_tokens": (319930, 7378), "critic_tokens": (36805, 896),
        "audio_sec": None, "clip_sec": None, "first_sec": 30.28, "critic_wall": 10.509, "local_sec": None,
        "notes": "Normal-first precision + critic; clipping inherited from R0; no face crop.",
    },
    {
        "id": "R2", "run": "qwen4_precision_v5", "short": "Precision v5",
        "audio": "Rules", "clipping": "Inherited R0 / 6 fps", "crop": "No", "critic": "Yes",
        "setup": "Rules · inherited 6 fps · no crop",
        "labels": "13/13", "hb": "I", "sb": "100", "sydney": "15 + synk 0",
        "critic_flags": "3", "outcome": "Normal",
        "audio_tokens": (0, 0), "clip_tokens": (89339, 924), "first_tokens": (291664, 6921), "critic_tokens": (52317, 1451),
        "audio_sec": None, "clip_sec": None, "first_sec": 23.06, "critic_wall": 12.064, "local_sec": None,
        "notes": "Precision v5; clipping inherited from R0; no face crop; 3 critic flags.",
    },
    {
        "id": "R3", "run": "mock_exam", "short": "4 fps calibrated",
        "audio": "Rules", "clipping": "v2.1 calibrated / 4 fps", "crop": "Yes (12/13)", "critic": "Yes",
        "setup": "Rules · 4 fps calibrated · crop 12/13",
        "labels": "13/13", "hb": "I", "sb": "100", "sydney": "15 + synk 0",
        "critic_flags": "2", "outcome": "Normal",
        "audio_tokens": (0, 0), "clip_tokens": (60233, 1093), "first_tokens": (210480, 7909), "critic_tokens": (25995, 693),
        "audio_sec": None, "clip_sec": 18.57, "first_sec": 25.25, "critic_wall": 8.914, "local_sec": 94.44,
        "notes": "Face crop 12/13; platysma full frame; calibrated anchors; 2 critic flags.",
    },
    {
        "id": "R4", "run": "mock_exam_2fps", "short": "2 fps calibrated",
        "audio": "Rules", "clipping": "v2.1 calibrated / 2 fps", "crop": "Yes (12/13)", "critic": "Yes",
        "setup": "Rules · 2 fps calibrated · crop 12/13",
        "labels": "13/13", "hb": "I", "sb": "100", "sydney": "15 + synk 0",
        "critic_flags": "2", "outcome": "Normal",
        "audio_tokens": (0, 0), "clip_tokens": (30533, 1139), "first_tokens": (193906, 7306), "critic_tokens": (19870, 894),
        "audio_sec": None, "clip_sec": 17.89, "first_sec": 24.57, "critic_wall": 10.008, "local_sec": 171.73,
        "notes": "2 fps clipping halves clipping prompt; same labels/boundaries as 4 fps; 2 critic flags.",
    },
    {
        "id": "R5", "run": "mock_exam_2fps_generic", "short": "Generic rules",
        "audio": "Rules", "clipping": "v2 generic / 2 fps + targeted", "crop": "n/a", "critic": "n/a",
        "setup": "Rules · 2 fps generic + targeted 8 fps · no crop",
        "labels": "12/13", "hb": "—", "sb": "—", "sydney": "—",
        "critic_flags": "n/a", "outcome": "Coverage failure",
        "audio_tokens": (0, 0), "clip_tokens": (148453, 1264), "first_tokens": (0, 0), "critic_tokens": (0, 0),
        "audio_sec": None, "clip_sec": 37.80, "first_sec": None, "critic_wall": None, "local_sec": None,
        "notes": "Missing raise_upper_lip; duplicate gentle_eye_closure; targeted 118,220 prompt still failed.",
    },
    {
        "id": "R6", "run": "mock_exam_llm", "short": "LLM audio v1",
        "audio": "LLM v1", "clipping": "v2.2 alias / 2 fps + targeted", "crop": "Yes (12/13)", "critic": "Yes",
        "setup": "LLM v1 · 2 fps alias + targeted · crop 12/13",
        "labels": "12/13", "hb": "I", "sb": "100", "sydney": "— (synk 0)",
        "critic_flags": "3", "outcome": "Incomplete",
        "audio_tokens": (1785, 1364), "clip_tokens": (149689, 1274), "first_tokens": (237363, 8100), "critic_tokens": (40560, 1480),
        "audio_sec": 15.57, "clip_sec": 30.17, "first_sec": 30.96, "critic_wall": 11.489, "local_sec": 190.99,
        "notes": "Duplicate puff_cheeks; missing depress_lower_lip; Sydney n/a; targeted pass expensive.",
    },
    {
        "id": "R7", "run": "mock_exam_llm2", "short": "LLM audio v2 (clip only)",
        "audio": "LLM v2", "clipping": "v2.2 alias / 2 fps", "crop": "n/a", "critic": "n/a",
        "setup": "LLM v2 · 2 fps alias · clipping only",
        "labels": "13/13", "hb": "—", "sb": "—", "sydney": "—",
        "critic_flags": "n/a", "outcome": "Clipping valid",
        "audio_tokens": (1967, 1330), "clip_tokens": (30858, 1100), "first_tokens": (0, 0), "critic_tokens": (0, 0),
        "audio_sec": 14.00, "clip_sec": 13.64, "first_sec": None, "critic_wall": None, "local_sec": None,
        "notes": "Clipping-only check after sequence/duplicate guard; 13/13 labels; no analysis.",
    },
    {
        "id": "R8", "run": "mock_exam_llm3", "short": "LLM audio v2 (latest default)",
        "audio": "LLM v2", "clipping": "v2.2 alias / 2 fps", "crop": "Yes (12/13)", "critic": "Yes",
        "setup": "LLM v2 · 2 fps alias · crop 12/13 (default)",
        "labels": "13/13", "hb": "I", "sb": "100", "sydney": "15 + synk 0",
        "critic_flags": "3", "outcome": "Normal",
        "audio_tokens": (1967, 1301), "clip_tokens": (30866, 1170), "first_tokens": (292977, 10060), "critic_tokens": (41062, 1618),
        "audio_sec": 12.67, "clip_sec": 16.95, "first_sec": 34.61, "critic_wall": 12.571, "local_sec": 193.07,
        "notes": "Latest default; 13/13 labels; 20 first-pass calls; 3 critic flags; final normal.",
    },
]

CRITIC_ROWS = [
    ("R0", "—", "No critic in legacy v3."),
    ("R1", "2", "gentle_smile = downgrade; platysma = agree."),
    ("R2", "3", "raise_upper_lip = agree; platysma = agree; lip_pucker = downgrade."),
    ("R3", "2", "gentle_smile = downgrade; platysma = agree."),
    ("R4", "2", "gentle_smile = downgrade; big_smile = downgrade."),
    ("R5", "n/a", "Clipping-only run."),
    ("R6", "3", "gentle_smile = agree; platysma = downgrade; lip_pucker = downgrade."),
    ("R7", "n/a", "Clipping-only run."),
    ("R8", "3", "gentle_smile = downgrade; platysma = downgrade; lip_pucker = agree."),
]


# --------------------------------------------------------------------------- #
# Data helpers
# --------------------------------------------------------------------------- #
def _load(run: str, name: str) -> Any:
    path = OUT / run / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _manifest(run: str) -> list[dict[str, Any]]:
    payload = _load(run, "manifest.json") or {}
    return list(payload.get("candidates", []))


def _ref() -> list[dict[str, Any]]:
    return _manifest("mock_exam")


def _accuracy(run: str) -> dict[str, Any]:
    reference = _ref()
    candidates = _manifest(run)
    ref_counter = Counter(item["action"] for item in reference)
    got_counter = Counter(item["action"] for item in candidates)
    matched = sum(min(ref_counter[action], got_counter[action]) for action in set(ref_counter) | set(got_counter))
    missing = sorted(action for action in ref_counter if got_counter[action] < ref_counter[action])
    extra = sorted(action for action in got_counter if got_counter[action] > ref_counter[action])
    ref_by = {item["action"]: item for item in reference}
    seen: set[str] = set()
    start_errors: list[float] = []
    end_errors: list[float] = []
    for item in candidates:
        action = item["action"]
        if action in ref_by and action not in seen:
            seen.add(action)
            start_errors.append(item["start_sec"] - ref_by[action]["start_sec"])
            end_errors.append(item["end_sec"] - ref_by[action]["end_sec"])
    start_abs = [abs(value) for value in start_errors] or [0.0]
    end_abs = [abs(value) for value in end_errors] or [0.0]
    return {
        "clips": len(candidates),
        "matched": matched,
        "missing": missing,
        "extra": extra,
        "start_mae": round(sum(start_abs) / len(start_abs), 2),
        "start_max": round(max(start_abs), 2),
        "end_mae": round(sum(end_abs) / len(end_abs), 2),
        "end_max": round(max(end_abs), 2),
    }


def _totals(run: dict[str, Any]) -> dict[str, Any]:
    audio_p, audio_c = run["audio_tokens"]
    clip_p, clip_c = run["clip_tokens"]
    first_p, first_c = run["first_tokens"]
    critic_p, critic_c = run["critic_tokens"]
    prompt = audio_p + clip_p + first_p + critic_p
    completion = audio_c + clip_c + first_c + critic_c
    stages = [run["audio_sec"], run["clip_sec"], run["first_sec"], run["critic_wall"]]
    cloud = round(sum(value for value in stages if value is not None), 2) if any(value is not None for value in stages) else None
    return {
        "prompt": prompt,
        "completion": completion,
        "total": prompt + completion,
        "cloud_sec": cloud,
    }


def _provenance(candidate: dict[str, Any]) -> str:
    provenance = candidate.get("provenance") or {}
    parts = []
    for key, label in (("audio", "audio"), ("qwen", "qwen"), ("manual", "manual"), ("mediapipe", "mediapipe")):
        if provenance.get(key):
            parts.append(label)
    return " + ".join(parts) or "—"


# --------------------------------------------------------------------------- #
# DOCX helpers
# --------------------------------------------------------------------------- #
def _set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), fill)
    tc_pr.append(shading)


def _set_cell_text(cell, text: object, *, bold: bool = False, color: RGBColor | None = None, size: float = 8.0) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_before = Pt(2)
    paragraph.paragraph_format.space_after = Pt(2)
    run = paragraph.add_run(str(text))
    run.font.size = Pt(size)
    run.font.name = "Calibri"
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def _table_header(table, labels: list[str], *, size: float = 8.0) -> None:
    row = table.rows[0]
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)
    for index, label in enumerate(labels):
        cell = row.cells[index]
        _set_cell_shading(cell, HEADER_FILL)
        _set_cell_text(cell, label, bold=True, color=WHITE, size=size)
    row.height = Inches(0.34)


def _add_table(
    doc: Document,
    headers: list[str],
    rows: list[list[object]],
    widths: list[float],
    *,
    font_size: float = 8.0,
    caption: str | None = None,
    note: str | None = None,
) -> None:
    if caption:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(caption)
        run.bold = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = TEAL
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for index, width in enumerate(widths):
        table.columns[index].width = Inches(width)
    _table_header(table, headers, size=font_size)
    for row_index, values in enumerate(rows):
        cells = table.add_row().cells
        for index, value in enumerate(values):
            if row_index % 2 == 1:
                _set_cell_shading(cells[index], PALE)
            _set_cell_text(cells[index], value, size=font_size)
        tr_pr = table.rows[-1]._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        cant_split.set(qn("w:val"), "true")
        tr_pr.append(cant_split)
        for index, width in enumerate(widths):
            cells[index].width = Inches(width)
    if note:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(8)
        run = p.add_run(note)
        run.italic = True
        run.font.size = Pt(7.5)
        run.font.color.rgb = MUTED
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(3)


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    heading = doc.add_heading(text, level=level)
    heading.paragraph_format.keep_with_next = True
    for run in heading.runs:
        run.font.name = "Georgia" if level == 1 else "Calibri"
        run.font.color.rgb = TEAL
        if level == 1:
            run.font.size = Pt(16)
        elif level == 2:
            run.font.size = Pt(12.5)
        else:
            run.font.size = Pt(11)


def _add_para(doc: Document, text: str, *, style: str | None = None, size: float = 10.5, italic: bool = False, color: RGBColor | None = None, space_after: float = 6) -> Any:
    paragraph = doc.add_paragraph(style=style)
    paragraph.paragraph_format.space_after = Pt(space_after)
    paragraph.paragraph_format.line_spacing = 1.12
    run = paragraph.add_run(text)
    run.font.size = Pt(size)
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    return paragraph


def _add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        paragraph = doc.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.space_after = Pt(2)
        run = paragraph.add_run(item)
        run.font.size = Pt(10.2)


def _add_page_field(paragraph, field: str) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = f" {field} "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instruction)
    run._r.append(separate)
    run._r.append(text)
    run._r.append(end)
    run.font.size = Pt(8)
    run.font.color.rgb = MUTED


def _bottom_border(paragraph, color: str = "D08A2E", size: str = "12") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "6")
    bottom.set(qn("w:color"), color)
    borders.append(bottom)
    p_pr.append(borders)


def _format_number(value: object) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


# --------------------------------------------------------------------------- #
# Build data
# --------------------------------------------------------------------------- #
def build_data() -> dict[str, Any]:
    rows = []
    for run in RUNS:
        accuracy = _accuracy(run["run"])
        totals = _totals(run)
        rows.append(
            {
                **run,
                "accuracy": accuracy,
                "totals": totals,
                "tokens": {
                    "audio": run["audio_tokens"],
                    "clipping": run["clip_tokens"],
                    "first": run["first_tokens"],
                    "critic": run["critic_tokens"],
                },
            }
        )
    latest = next(row for row in rows if row["id"] == "R8")
    latest_clips = []
    reference = {item["action"]: item for item in _ref()}
    for candidate in _manifest("mock_exam_llm3"):
        ref = reference.get(candidate["action"], {})
        latest_clips.append(
            {
                "action": candidate["action"],
                "ref_start": ref.get("start_sec"),
                "ref_end": ref.get("end_sec"),
                "start": candidate["start_sec"],
                "end": candidate["end_sec"],
                "start_delta": round(candidate["start_sec"] - ref.get("start_sec", 0.0), 2),
                "end_delta": round(candidate["end_sec"] - ref.get("end_sec", 0.0), 2),
                "provenance": _provenance(candidate),
            }
        )
    return {"generated": date.today().isoformat(), "rows": rows, "latest_clips": latest_clips}


# --------------------------------------------------------------------------- #
# Document build
# --------------------------------------------------------------------------- #
def build_docx(data: dict[str, Any]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    doc = Document()
    doc.core_properties.title = "Facial Palsy Agent - Multi-Run Experiment Report"
    doc.core_properties.subject = "Clipping rate, semantic audio mapping, critic, token and runtime trade-offs"
    doc.core_properties.author = "Facial Palsy Agent project"

    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.left_margin = Inches(0.65)
    section.right_margin = Inches(0.65)
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.65)
    section.header_distance = Inches(0.3)
    section.footer_distance = Inches(0.3)
    section.different_first_page_header_footer = True

    # Base styles.
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = INK

    # Header / footer (from page 2 onward).
    header = section.header.paragraphs[0]
    header.text = ""
    run = header.add_run("FACIAL PALSY AGENT  ·  MULTI-RUN EXPERIMENT REPORT")
    run.font.size = Pt(7.5)
    run.font.color.rgb = MUTED
    run.font.name = "Calibri"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("Research decision support — not for clinical use    |    Page ")
    run.font.size = Pt(8)
    run.font.color.rgb = MUTED
    _add_page_field(footer, "PAGE")
    run = footer.add_run(" of ")
    run.font.size = Pt(8)
    run.font.color.rgb = MUTED
    _add_page_field(footer, "NUMPAGES")

    # ---------------- Cover ----------------
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(48)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run("FACIAL NERVE  ·  AGENT")
    run.font.size = Pt(9)
    run.bold = True
    run.font.color.rgb = ORANGE
    run.font.name = "Calibri"

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run("Facial Palsy Agent")
    run.font.size = Pt(34)
    run.font.name = "Georgia"
    run.font.color.rgb = TEAL
    run.bold = True

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(14)
    run = p.add_run("Multi-Run Experiment Report")
    run.font.size = Pt(23)
    run.font.name = "Georgia"
    run.font.color.rgb = TEAL

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(
        "Clipping rate, semantic audio mapping, critic behaviour, and the "
        "token / runtime trade-off on a standardised facial-nerve examination"
    )
    run.font.size = Pt(11.5)
    run.font.color.rgb = MUTED
    run.italic = True
    _bottom_border(p)

    # Cover metadata.
    meta_rows = [
        ("Prepared", "17 December 2026"),
        ("Experiments", "14–15 December 2026"),
        ("Data", "One mock examination video · 49.345 s · 12 expressions + rest"),
        ("Reference", "13 reviewer-confirmed clips (4 fps calibrated run)"),
        ("Model", "qwen4-35b-a3b · Alibaba Cloud Model Studio · temperature 0"),
        ("Runs", "9 experimental runs (R0–R8); 7 full scoring runs, 2 clipping-only runs"),
        ("Code", "commit dcd7a44 · github.com/Lilin421/facial_palsy_ai_ver2"),
    ]
    table = doc.add_table(rows=0, cols=2)
    table.autofit = False
    for label, value in meta_rows:
        cells = table.add_row().cells
        _set_cell_shading(cells[0], PALE)
        _set_cell_text(cells[0], label, bold=True, color=TEAL, size=9.2)
        _set_cell_text(cells[1], value, size=9.2)
        cells[0].width = Inches(1.25)
        cells[1].width = Inches(5.75)
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(18)
    run = p.add_run(
        "Scope: research decision support. These runs are not a clinical validation; "
        "all scores require clinician confirmation."
    )
    run.font.size = Pt(8.5)
    run.font.color.rgb = MUTED
    run.italic = True

    doc.add_page_break()

    # ---------------- Executive summary ----------------
    _add_heading(doc, "Executive summary", 1)
    _add_para(
        doc,
        "Nine runs on the same 49.3-second mock examination were compared across clipping "
        "rate, audio-command mapping, face cropping and critic settings. All runs used "
        "qwen4-35b-a3b through Alibaba Cloud Model Studio; all scored runs were "
        "auto-approved at the review gate for experiment purposes. The reference is the "
        "13-clip set previously confirmed by the reviewer (rest + 12 expressions).",
    )
    _add_para(
        doc,
        "The latest default configuration (R8: 2 fps, generic alias prompt, LLM semantic "
        "audio mapping, face crop, critic) recovered all 12 expressions from noisy raw ASR "
        "and produced 13/13 correct action labels, with mean absolute boundary errors of "
        "0.28 s at onset and 0.27 s at offset. Final scores were HB I, Sunnybrook 100 and "
        "Sydney 15 with synkinesis 0/3. Its end-to-end cloud cost was 366,872 prompt + "
        "14,149 completion tokens; measured Alibaba Cloud wall time was 76.8 s and local "
        "end-to-end wall time was 193.1 s.",
    )
    _add_para(
        doc,
        "The calibrated 2 fps run (R4) remains the most token-efficient configuration "
        "(244,309 prompt + 9,339 completion tokens; 52.5 s cloud wall; 171.7 s local), "
        "but it relies on reviewer-calibrated anchors. Rule-only generic clipping (R5) "
        "failed to recover raise_upper_lip even after an expensive targeted retry. "
        "The LLM audio layer is therefore the main improvement for unseen videos; the "
        "calibrated path is the preferred controlled setting for a known protocol.",
    )

    # At-a-glance strip.
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run("Latest default at a glance (R8)")
    run.bold = True
    run.font.size = Pt(9)
    run.font.color.rgb = TEAL
    glance = doc.add_table(rows=2, cols=4)
    glance.autofit = False
    glance.alignment = WD_TABLE_ALIGNMENT.CENTER
    labels = ["Action labels", "Final scores", "Prompt tokens", "Cloud / local time"]
    values = ["13 / 13", "HB I · SB 100 · Sydney 15", "366,872", "76.8 s / 193.1 s"]
    widths = [1.65, 2.15, 1.45, 1.85]
    for index in range(4):
        top = glance.rows[0].cells[index]
        bottom = glance.rows[1].cells[index]
        _set_cell_shading(top, PALE)
        _set_cell_text(top, labels[index], bold=True, color=TEAL, size=8.2)
        _set_cell_shading(bottom, "FFFFFF")
        _set_cell_text(bottom, values[index], bold=True, color=INK, size=10.0)
        top.width = Inches(widths[index])
        bottom.width = Inches(widths[index])
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    run = p.add_run("All scored runs: critic reviewed flagged clips; final scores are deterministic (fp.scales).")
    run.italic = True
    run.font.size = Pt(7.8)
    run.font.color.rgb = MUTED

    # ---------------- 1. Scope and method ----------------
    _add_heading(doc, "1. Scope, data and method", 1)
    _add_para(
        doc,
        "The examined video is a 1280×720 HEVC clip at 29 fps (video bitrate ≈190 kbps; "
        "49.345 s). The subject wears glasses, is back-lit by a window, and has a "
        "moderate face size in frame. The recording is adequate for gross movement "
        "screening but is not clinical-grade for subtle periorbital or neck findings. "
        "For model input, 12 of 13 clips were cropped around the face and neck to "
        "448×448; platysma kept the full 720p frame so neck bands remained visible.",
    )
    _add_para(
        doc,
        "Audio was transcribed locally with faster-whisper (tiny.en). Raw ASR segments, "
        "not just rule-mapped labels, are the input to the semantic audio mapper. The "
        "video call itself receives frames plus text; the API usage reports video and "
        "text tokens only, not raw-audio tokens.",
    )
    _add_para(
        doc,
        "Scoring follows the project's deterministic rules: movement 5 is normal and "
        "movement ≤4 is abnormal; asymmetry ≥0.3 is abnormal; normal-first screening "
        "suppresses subtle non-pathological asymmetry; synkinesis counts only when "
        "unilateral and ipsilateral to the affected side; sides are image-side unless "
        "mirroring is verified. HB, Sunnybrook and Sydney totals are computed by "
        "fp.scales, never by the VLM.",
    )
    _add_para(
        doc,
        "Reference: the 13 reviewer-confirmed clips in the 4 fps calibrated manifest "
        "(rest + 12 expressions). Label agreement is a multiset comparison of actions; "
        "boundary errors are absolute start/end differences paired by action. These are "
        "agreement metrics against that reference, not clinical accuracy.",
    )

    # ---------------- 2. Run matrix ----------------
    doc.add_page_break()
    _add_heading(doc, "2. Experiment matrix and headline outcomes", 1)
    rows = []
    for run in data["rows"]:
        rows.append(
            [
                run["id"],
                run["run"],
                run["setup"],
                run["labels"],
                run["hb"],
                run["sb"],
                run["sydney"],
                run["critic_flags"],
                run["outcome"],
            ]
        )
    _add_table(
        doc,
        ["ID", "Run directory", "Setup (audio · clipping · crop)", "Labels", "HB", "Sunnybrook", "Sydney (synk)", "Critic flags", "Outcome"],
        rows,
        widths=[0.3, 1.35, 1.55, 0.5, 0.34, 0.65, 0.78, 0.55, 1.05],
        font_size=7.4,
        caption="Table 1. Run configurations, label agreement and final scale scores.",
        note=(
            "Labels are action multiset agreement against the 13-clip reference. "
            "R1/R2 inherited R0 clipping. R5 and R7 were clipping-only checks. "
            "R6 could not produce a Sydney total because depress_lower_lip was missing. "
            "All scored runs reported moderate confidence; review was auto-approved in every run."
        ),
    )

    # ---------------- 3. Clipping agreement ----------------
    _add_heading(doc, "3. Clipping agreement", 1)
    _add_para(
        doc,
        "Table 2 separates label coverage from boundary error. Rules-only generic 2 fps "
        "clipping (R5) returned 13 clips but missed raise_upper_lip and duplicated "
        "gentle_eye_closure; its largest timing errors were 10.3 s at onset and 8.2 s "
        "at offset. The first LLM audio attempt (R6) recovered raise_upper_lip and "
        "lip_pucker, but mapped the second “pop on your cheeks” to a duplicate "
        "puff_cheeks; this was addressed in R7/R8 by the sequence/duplicate guard.",
    )
    rows = []
    for run in data["rows"]:
        accuracy = run["accuracy"]
        rows.append(
            [
                run["id"],
                accuracy["clips"],
                f"{accuracy['matched']}/13",
                ", ".join(accuracy["missing"]) or "—",
                ", ".join(accuracy["extra"]) or "—",
                f"{accuracy['start_mae']:.2f} / {accuracy['start_max']:.2f}",
                f"{accuracy['end_mae']:.2f} / {accuracy['end_max']:.2f}",
                run["notes"],
            ]
        )
    _add_table(
        doc,
        ["Run", "Clips", "Labels", "Missing", "Extra", "Start error (MAE / max, s)", "End error (MAE / max, s)", "Notes"],
        rows,
        widths=[0.35, 0.38, 0.5, 0.8, 1.1, 0.85, 0.8, 2.4],
        font_size=7.2,
        caption="Table 2. Clipping agreement against the reviewer-confirmed 13-clip set.",
        note=(
            "Labels are multiset agreement; paired timing errors are shown only for matched actions. "
            "R0–R4 inherited or reproduced the reference boundaries. R5's timing errors are inflated "
            "because duplicate/missing actions break per-action pairing; its primary failure is coverage. "
            "R7 is clipping-only; R8 is the latest full default run."
        ),
    )

    # ---------------- 4. Tokens ----------------
    _add_heading(doc, "4. Token consumption", 1)
    _add_para(
        doc,
        "Table 3 reports every Alibaba Cloud model call associated with each run. For "
        "R1/R2 the clipping call was inherited from R0, but is included in totals for "
        "end-to-end comparability. The audio map is cheap: 1,967 prompt tokens in R8. "
        "The high R8 total comes from 20 first-pass calls (retries) and a longer early "
        "gentle_smile clip, not from the audio map.",
    )
    rows = []
    for run in data["rows"]:
        totals = run["totals"]
        def pair(values: tuple[int, int]) -> str:
            prompt, completion = values
            if prompt == 0 and completion == 0:
                return "—"
            return f"{_format_number(prompt)} / {_format_number(completion)}"

        rows.append(
            [
                run["id"],
                pair(run["audio_tokens"]),
                pair(run["clip_tokens"]) + (" †" if run["id"] in {"R1", "R2"} else "") + (" ‡" if run["id"] in {"R5", "R6"} else ""),
                pair(run["first_tokens"]),
                pair(run["critic_tokens"]),
                _format_number(totals["prompt"]),
                _format_number(totals["completion"]),
                _format_number(totals["total"]),
            ]
        )
    _add_table(
        doc,
        ["Run", "Audio map (P / C)", "Clipping (P / C)", "First pass (P / C)", "Critic (P / C)", "Total prompt", "Total completion", "Total tokens"],
        rows,
        widths=[0.35, 0.8, 0.95, 0.95, 0.85, 0.8, 0.85, 0.8],
        font_size=7.6,
        caption="Table 3. Token consumption by stage (prompt / completion).",
        note=(
            "P = prompt tokens; C = completion tokens. † Clipping inherited from R0 (6 fps); "
            "included for end-to-end comparison. ‡ Clipping includes the targeted 8 fps pass: "
            "R5 118,220 / 200; R6 118,836 / 82. R1/R2 used the inherited v3 clipping manifest; "
            "R5 and R7 were clipping-only and have no analysis tokens. "
            "R8 total = 1,967 + 30,866 + 292,977 + 41,062 = 366,872 prompt."
        ),
    )

    # ---------------- 5. Runtime ----------------
    _add_heading(doc, "5. Runtime", 1)
    _add_para(
        doc,
        "Cloud wall time is the sum of measured stage wall times (audio map + clipping + "
        "first pass + critic wall). Concurrent calls within the first pass and critic "
        "are not summed; adding individual call latencies gives a larger sequential "
        "figure. Local wall time is prepare + analyze from workflow.json and includes "
        "ASR, MediaPipe, feature extraction, clip export and face cropping. "
        "For R8, the three critic calls run in parallel (10.03 + 10.55 + 12.57 s); "
        "summing every individual model call without parallelism gives ≈97.4 s, "
        "versus 76.8 s measured wall time.",
    )
    rows = []
    for run in data["rows"]:
        totals = run["totals"]
        rows.append(
            [
                run["id"],
                f"{run['audio_sec']:.2f}" if run["audio_sec"] is not None else "—",
                f"{run['clip_sec']:.2f}" if run["clip_sec"] is not None else ("inherited" if run["id"] in {"R1", "R2"} else "—"),
                f"{run['first_sec']:.2f}" if run["first_sec"] is not None else "—",
                f"{run['critic_wall']:.2f}" if run["critic_wall"] is not None else "—",
                f"{totals['cloud_sec']:.2f}" if totals["cloud_sec"] is not None else "—",
                f"{run['local_sec']:.2f}" if run["local_sec"] is not None else "n/a",
                run["notes"],
            ]
        )
    _add_table(
        doc,
        ["Run", "Audio map (s)", "Clipping (s)", "First pass (s)", "Critic wall (s)", "Cloud wall (s)", "Local total (s)", "Notes"],
        rows,
        widths=[0.35, 0.64, 0.62, 0.64, 0.66, 0.64, 0.68, 1.75],
        font_size=7.4,
        caption="Table 4. Measured cloud and local runtime (seconds).",
        note=(
            "Cloud wall for R1/R2 is analysis + critic only; clipping was inherited. "
            "R0 has no critic. R5/R7 are clipping-only. Local total was not captured for "
            "legacy and clipping-only runs. R8 stage details are in the text above."
        ),
    )

    # ---------------- 6. Critic / scoring ----------------
    _add_heading(doc, "6. Critic and scoring behaviour", 1)
    _add_para(
        doc,
        "The critic independently re-watched flagged clips at 10 fps with normalised "
        "MediaPipe evidence and the first-pass output. Flags were raised for movement "
        "≤4, asymmetry ≥0.3, synkinesis ≥1, or non-high confidence. Verdicts could be "
        "agree, downgrade, recheck or insufficient. Table 5 lists the verdicts; no run "
        "triggered a recheck in this set.",
    )
    _add_table(
        doc,
        ["Run", "Flagged", "Verdicts"],
        [[run_id, count, detail] for run_id, count, detail in CRITIC_ROWS],
        widths=[0.45, 0.55, 5.9],
        font_size=8.0,
        caption="Table 5. Critic flags and verdicts by run.",
        note=(
            "No critic was run in R0. R5/R7 were clipping-only. The critic is a safety "
            "challenge, not a ground-truth label; disagreement is resolved by the rule "
            "engine and ultimately by clinician review."
        ),
    )
    _add_para(
        doc,
        "The legacy v3 run (R0) over-called the examination (HB III / Sunnybrook 78 / "
        "Sydney 13 + synk 1). Precision v4/v5 (R1/R2) and the unified runs R3/R4/R8 all "
        "returned HB I / Sunnybrook 100 / Sydney 15 + synk 0. The over-call was driven by "
        "subtle asymmetry and low-confidence flags that were later handled by the "
        "normal-first gate and the critic. Headless normal data alone cannot establish "
        "sensitivity; an abnormal cohort is still required.",
    )

    # ---------------- 7. Discussion ----------------
    _add_heading(doc, "7. Discussion", 1)
    _add_para(
        doc,
        "Four effects are visible in the run set:",
    )
    _add_bullets(
        doc,
        [
            "Precision and normal-first rules removed the legacy over-call: HB III / SB 78 / Sydney 13 + synk 1 became HB I / SB 100 / Sydney 15 + synk 0 in every subsequent scored run.",
            "Two fps is safe for this protocol when anchors are correct: R4 returned the same 13 actions and boundaries as R3 while cutting clipping prompt tokens by 49.3% (60,233 → 30,533) and total prompt by 17.7% (296,708 → 244,309).",
            "Rules-only generic clipping is the weak point: R5 missed raise_upper_lip and duplicated gentle_eye_closure even after a 118,220-prompt targeted pass. Semantic LLM audio mapping recovered all 12 expression commands; with the alias prompt, R8 reached 13/13 labels and mean boundary errors below 0.3 s.",
            "The default R8 path is not the token minimum: 366,872 prompt tokens vs 244,309 for calibrated R4. The 20 first-pass calls (retries) and the early gentle_smile boundary are the main extra cost; the audio map itself is only 1,967 prompt tokens.",
        ],
    )
    _add_para(
        doc,
        "The latest run's largest timing residual is gentle_smile starting 2.5 s early, "
        "because the clip includes the spoken request and lead-in. A stricter onset rule "
        "or a short second visual check could reduce this. The largest label gains from "
        "the audio LLM were raise_upper_lip (from truncated “show me your”) and lip_pucker "
        "(from misheard “your eyes please”); the sequence guard was needed to turn the "
        "ambiguous second “pop on your cheeks” into depress_lower_lip rather than another "
        "puff. These gains depend on the alias table and on the tiny.en ASR text; raw audio "
        "is not sent to the model in this API path.",
    )

    # ---------------- 8. Recommendations ----------------
    _add_heading(doc, "8. Recommendations", 1)
    _add_bullets(
        doc,
        [
            "Keep two operating modes: calibrated prompt for a known, fixed protocol; generic alias prompt + semantic LLM audio map for new videos. Always retain the human review gate.",
            "Upgrade ASR (small.en/medium.en) or use an audio-capable endpoint if 'show top lip', 'show bottom teeth' or 'purse your lips' are critical; tiny.en remains the limiting factor behind the low-confidence audio reconstructions.",
            "Tighten gentle_smile onset and add a boundary check; this also reduces the number of analysis retries that inflated R8 tokens.",
            "Validate on abnormal videos with known HB/Sunnybrook/Sydney labels before claiming sensitivity; the current set is a single normal mock subject.",
            "Report cloud cost and local wall time separately: the latest cloud wall is 76.8 s, while local ASR/MediaPipe/clip preparation brings the end-to-end time to 193.1 s.",
        ],
    )

    # ---------------- 9. Limitations ----------------
    _add_heading(doc, "9. Limitations", 1)
    _add_bullets(
        doc,
        [
            "Single 49.3 s normal mock subject; no abnormal controls; no inter-rater or clinical validation.",
            "The reference clips and R4/R3 anchors were reviewer-confirmed; label agreement is not zero-shot accuracy.",
            "Audio map reads noisy ASR text, not raw audio; tiny.en errors are inferred from aliases/context and can be wrong.",
            "Boundary errors are measured against the reference clip times, not against frame-level clinical onset.",
            "R8 analysis used 20 first-pass calls including retries; token totals include those retries and the earlier gentle_smile lead-in.",
            "Token totals for R1/R2 include inherited R0 clipping; runtime values for those runs exclude clipping and local end-to-end time was not captured for legacy runs.",
            "Image quality (720p, ~190 kbps, back-light, glasses reflections, face crop 448) limits subtle periorbital and neck assessment.",
        ],
    )

    # ---------------- Appendix A ----------------
    doc.add_page_break()
    _add_heading(doc, "Appendix A. Per-clip mapping — latest default (R8)", 1)
    _add_para(
        doc,
        "Reference times are from the 13-clip reviewer-confirmed set. Deltas are latest "
        "minus reference, in seconds. Provenance is from the manifest: audio + qwen means "
        "the mapped ASR window overlaps the selected clip; qwen means visual-only; manual "
        "is the rest fallback.",
        size=9.2,
    )
    rows = []
    for item in data["latest_clips"]:
        rows.append(
            [
                item["action"],
                f"{item['ref_start']:.1f}–{item['ref_end']:.1f}",
                f"{item['start']:.1f}–{item['end']:.1f}",
                f"{item['start_delta']:+.1f}",
                f"{item['end_delta']:+.1f}",
                item["provenance"],
            ]
        )
    _add_table(
        doc,
        ["Action", "Reference (s)", "R8 (s)", "Δ start", "Δ end", "Provenance"],
        rows,
        widths=[1.3, 1.0, 1.0, 0.6, 0.6, 1.0],
        font_size=7.8,
        caption="Table A1. R8 per-clip boundaries and audio/visual provenance.",
        note=(
            "R8 label agreement 13/13; start MAE 0.28 s, max 2.50 s (gentle_smile); "
            "end MAE 0.27 s, max 0.80 s (lip_pucker)."
        ),
    )

    # ---------------- Appendix B ----------------
    _add_heading(doc, "Appendix B. Artifact index", 1)
    rows = []
    for run in data["rows"]:
        rows.append(
            [
                run["id"],
                f"outputs/agent/{run['run']}/",
                "report.json" if (OUT / run["run"] / "report.json").is_file() else "manifest only",
                run["short"],
            ]
        )
    _add_table(
        doc,
        ["ID", "Run directory", "Result artifact", "Configuration"],
        rows,
        widths=[0.4, 2.4, 1.3, 2.6],
        font_size=7.8,
        caption="Table B1. Result artifacts used for this report.",
        note=(
            "Outputs are local and gitignored. The reproducible prompts and code are in the "
            "repository; outputs/agent/<run>/ contains manifest, analyses, critic, report, "
            "workflow and raw API metadata."
        ),
    )

    # ---------------- Appendix C ----------------
    doc.add_page_break()
    _add_heading(doc, "Appendix C. Reproducibility notes", 1)
    _add_para(
        doc,
        "The reported metrics are derived from saved run artifacts rather than from a "
        "separate spreadsheet. Table C1 maps each metric group to its source; the "
        "checklist lists the exact prompts and commands used.",
        size=9.4,
    )
    _add_table(
        doc,
        ["Metric group", "Source artifacts", "How it is used"],
        [
            ["Tokens", "workflow.json; precision_run.json; raw_runs/*/run_metadata.json; audio_map/run_metadata.json", "Stage prompt/completion sums; includes retries and inherited clipping where noted."],
            ["Labels and boundaries", "manifest.json vs outputs/agent/mock_exam/manifest.json", "Action multiset agreement; per-action absolute start/end deltas."],
            ["Scale scores", "report.json", "HB, Sunnybrook and Sydney totals; synkinesis is reported separately."],
            ["Runtime", "workflow.timing; precision_run.first_elapsed_sec; critic_usage[].elapsed_sec; raw metadata", "Cloud wall (parallel-aware) and local prepare + analyze."],
            ["Critic", "precision_run.flagged; critic_results.json", "Flag count and verdicts (agree / downgrade / recheck / insufficient)."],
        ],
        widths=[1.15, 3.05, 2.75],
        font_size=7.6,
        caption="Table C1. Source of each metric reported in this document.",
        note="All outputs/ artifacts are local and gitignored; the report itself is the durable summary.",
    )
    _add_heading(doc, "Reproduction checklist", 2)
    _add_bullets(
        doc,
        [
            "Model: qwen4-35b-a3b via https://dashscope.aliyuncs.com/compatible-mode/v1; temperature 0, seed 0, reasoning_effort none.",
            "Reference/current video: data/video/mock_exam.mp4 (local copy of the mock exam; not committed).",
            "Latest default command: python scripts/run_workflow.py run --video data/video/mock_exam.mp4 --auto-approve (2 fps, LLM audio map, alias prompt, face crop, critic).",
            "Calibrated control command: add --clipping-prompt agent/prompts/qwen4_clipping_v2_1_calibrated.txt.",
            "Audio map prompt: agent/prompts/qwen4_audio_map_v1.txt; alias clipping prompt: agent/prompts/qwen4_clipping_v2_2_aliases.txt.",
            "Report generated from outputs/agent; code commit dcd7a44; 483 tests OK (skipped 1) at the time of the experiment.",
        ],
    )

    doc.save(DOCX_PATH)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    data = build_data()
    DATA_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    build_docx(data)
    print(f"wrote {DOCX_PATH}")
    print(f"wrote {DATA_PATH}")


if __name__ == "__main__":
    main()
