"""Build the latest workflow specification (English DOCX)."""

from __future__ import annotations

import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
DOCX_PATH = REPORT_DIR / "Facial_Palsy_Agent_Workflow_Specification_2026-12-17.docx"

TEAL = RGBColor(0x0B, 0x4F, 0x4A)
ORANGE = RGBColor(0xD0, 0x8A, 0x2E)
INK = RGBColor(0x14, 0x30, 0x2D)
MUTED = RGBColor(0x5D, 0x6D, 0x68)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE = "F7F5EE"
HEADER_FILL = "0B4F4A"


def _shade(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), fill)
    tc_pr.append(shading)


def _cell(cell, text: object, *, bold: bool = False, color: RGBColor | None = None, size: float = 8.2) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(str(text))
    run.font.size = Pt(size)
    run.font.name = "Calibri"
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def _table(doc, headers, rows, widths, *, font_size=8.2, caption=None, note=None) -> None:
    if caption:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(9)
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
    for index, label in enumerate(headers):
        cell = table.rows[0].cells[index]
        _shade(cell, HEADER_FILL)
        _cell(cell, label, bold=True, color=WHITE, size=font_size)
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)
    for row_index, values in enumerate(rows):
        cells = table.add_row().cells
        for index, value in enumerate(values):
            if row_index % 2 == 1:
                _shade(cells[index], PALE)
            _cell(cells[index], value, size=font_size)
            cells[index].width = Inches(widths[index])
        tr_pr = table.rows[-1]._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        cant_split.set(qn("w:val"), "true")
        tr_pr.append(cant_split)
    if note:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(8)
        run = p.add_run(note)
        run.italic = True
        run.font.size = Pt(7.6)
        run.font.color.rgb = MUTED
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(3)


def _heading(doc, text: str, level: int = 1) -> None:
    heading = doc.add_heading(text, level=level)
    heading.paragraph_format.keep_with_next = True
    for run in heading.runs:
        run.font.name = "Georgia" if level == 1 else "Calibri"
        run.font.color.rgb = TEAL
        run.font.size = Pt(16 if level == 1 else 12)


def _para(doc, text: str, *, size: float = 10.2, italic: bool = False, color: RGBColor | None = None, space_after: float = 5) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.1
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def _bullets(doc, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(item)
        run.font.size = Pt(9.8)


def _code(doc, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.16)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run(text)
    run.font.name = "Consolas"
    run.font.size = Pt(8.2)
    run.font.color.rgb = INK


def _page_field(paragraph, field: str) -> None:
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


def _border(paragraph, color="D08A2E", size="12") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "6")
    bottom.set(qn("w:color"), color)
    borders.append(bottom)
    p_pr.append(borders)


def build() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    doc = Document()
    doc.core_properties.title = "Facial Palsy Agent - Workflow Specification"
    doc.core_properties.subject = "Latest default workflow: semantic audio mapping, 2 fps clipping, face-crop analysis, critic, deterministic scoring"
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
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.2)
    normal.font.color.rgb = INK

    header = section.header.paragraphs[0]
    header.text = ""
    run = header.add_run("FACIAL PALSY AGENT  ·  WORKFLOW SPECIFICATION")
    run.font.size = Pt(7.5)
    run.font.color.rgb = MUTED
    run.font.name = "Calibri"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("Research decision support — not for clinical use    |    Page ")
    run.font.size = Pt(8)
    run.font.color.rgb = MUTED
    _page_field(footer, "PAGE")
    run = footer.add_run(" of ")
    run.font.size = Pt(8)
    run.font.color.rgb = MUTED
    _page_field(footer, "NUMPAGES")

    # Cover.
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(46)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run("FACIAL NERVE  ·  AGENT")
    run.font.size = Pt(9)
    run.bold = True
    run.font.color.rgb = ORANGE
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run("Facial Palsy Agent")
    run.font.size = Pt(34)
    run.font.name = "Georgia"
    run.font.color.rgb = TEAL
    run.bold = True
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(12)
    run = p.add_run("Workflow Specification")
    run.font.size = Pt(25)
    run.font.name = "Georgia"
    run.font.color.rgb = TEAL
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(
        "Latest default: LLM semantic audio mapping · 2 fps clipping · "
        "448 face-crop inputs · independent critic · deterministic HB / Sunnybrook / Sydney"
    )
    run.font.size = Pt(11)
    run.font.color.rgb = MUTED
    run.italic = True
    _border(p)

    meta = [
        ("Version", "v2.1 default (latest workflow)"),
        ("Date", "17 December 2026"),
        ("Entry point", "python scripts/run_workflow.py prepare | analyze | run | status"),
        ("Model", "qwen4-35b-a3b · Alibaba Cloud Model Studio · OpenAI-compatible API"),
        ("Code", "workflow commit dcd7a44 · report commit 402d22f"),
        ("Repository", "github.com/Lilin421/facial_palsy_ai_ver2"),
        ("Scope", "Research decision support; human review required; not a diagnosis"),
    ]
    table = doc.add_table(rows=0, cols=2)
    table.autofit = False
    for label, value in meta:
        cells = table.add_row().cells
        _shade(cells[0], PALE)
        _cell(cells[0], label, bold=True, color=TEAL, size=9.2)
        _cell(cells[1], value, size=9.2)
        cells[0].width = Inches(1.2)
        cells[1].width = Inches(5.8)
    doc.add_page_break()

    # 1. Purpose.
    _heading(doc, "1. Purpose and scope", 1)
    _para(
        doc,
        "This document specifies the current default facial-palsy agent workflow. "
        "A single full examination video is converted into reviewable expression clips, "
        "per-clip observations, independent critic checks and deterministic House–Brackmann, "
        "Sunnybrook and Sydney scores, then rendered in a web workflow view.",
    )
    _para(
        doc,
        "The workflow is split into a local preparation stage, a cloud VLM clipping stage, "
        "a mandatory human review gate, a cloud analysis/critic stage, and a deterministic "
        "aggregation/output stage. The workflow is intentionally auditable: prompts, raw "
        "responses, hashes, per-call usage and every intermediate artifact are written under "
        "outputs/agent/<run>/.",
    )
    _para(
        doc,
        "Decision support only. The system is not a diagnosis and is not a validated clinical "
        "device. All scores require clinician confirmation. The current validation set is one "
        "49.3-second normal mock examination; abnormal-video sensitivity is not yet established.",
    )

    # 2. At a glance.
    _heading(doc, "2. Workflow at a glance", 1)
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run("Full video  →  local prep + semantic audio map  →  2 fps Qwen4 clipping  →  HUMAN REVIEW GATE  →  face-crop analysis  →  critic / recheck  →  consistency + deterministic scores  →  report + web views")
    run.font.size = Pt(9.2)
    run.bold = True
    run.font.color.rgb = TEAL

    stage_rows = [
        ["1 · Local prep", "Probe the video; extract 16 kHz mono audio; run faster-whisper (tiny.en); run MediaPipe 478 landmarks and normalised features.", "ffmpeg, faster-whisper, MediaPipe, fp.agent.audio / mediapipe / features", "audio_commands.json, asr_segments.json, landmarks.json, features.json", "ASR failure is a degradation; continue visual-only."],
        ["2 · Semantic audio map", "Read raw ASR segments with the text LLM; apply alias table and sequence/duplicate guard; produce canonical command windows.", "qwen4-35b-a3b text-only; qwen4_audio_map_v1.txt; audio_llm.py", "audio_commands.llm.json; audio_map/run_metadata.json", "On failure: fall back to deterministic rules; record diagnostic."],
        ["3 · Low-fps clipping", "Watch the full video at 2 fps with the audio map as a weak prior; return visible attempts, onset/peak/offset and confidence.", "qwen4-35b-a3b video; qwen4_clipping_v2_2_aliases.txt; qwen4_repro_pipeline.py", "manifest.json (pending); clips; 3 keyframes per clip; raw_runs/", "Missing actions: targeted 8 fps pass; never invent an action."],
        ["4 · Human review gate", "Play clips, inspect keyframes, edit label/times, reject bad attempts, approve the manifest.", "web/agent-review.html; review.py; /api/agent/review", "approved manifest.json; review history fields", "HARD GATE: analyze refuses a pending manifest. --auto-approve is demo only."],
        ["5 · Model inputs", "Crop face + neck to a 448×448 square; keep platysma full-frame; keep original review clips unchanged.", "face_inputs.py; ffmpeg; MediaPipe bbox", "model_manifest.json; model_inputs.json; model_inputs/", "Crop failure falls back to the original full-frame clip."],
        ["6 · Expression analysis", "One call per clip: 8 fps video + 3 keyframes + action skill + reference + examples; validate JSON; retry low-confidence clips.", "analyze.py; skills/actions/*; agent/reference; agent/examples", "analyses.first_pass.json; analyses.json", "Low confidence triggers retry/examples; final score remains provisional."],
        ["7 · Critic / recheck", "Independently re-watch flagged clips at 10 fps with normalised MediaPipe evidence and first-pass output; return a verdict.", "critic.py; critic/SKILL.md; mediapipe_evidence.py", "critic_results.json; critic_summary.json; mediapipe_evidence.json", "recheck gets one 12 fps retry; insufficient → low confidence + human review."],
        ["8 · Consistency + scores", "Resolve affected side, enforce unilateral ipsilateral synkinesis, compute data completeness and deterministic scale totals.", "cross-check logic; fp.scales; aggregate.py", "cross_check.json; report.json; report.md", "Missing data → no score; VLM never computes totals."],
        ["9 · Report + web", "Write the report, workflow state, artifacts and web views; expose replayable review and process pages.", "run_workflow.py; web/serve.py; agent-flow.*", "report.md/json; workflow.json; agent-flow.html; agent-review.html", "Run paths are confined to outputs/agent; no raw key in artifacts."],
    ]
    _table(
        doc,
        ["Stage", "What happens", "Inputs / tools", "Outputs", "Gate / failure handling"],
        stage_rows,
        widths=[1.05, 1.85, 1.45, 1.5, 1.35],
        font_size=7.3,
        caption="Table 1. Stage-by-stage workflow contract (latest default).",
        note="All runs are auditable under outputs/agent/<run>/: manifest, clips, analyses, critic, report, workflow and raw API metadata. The review gate is the only place where a human can change the candidate set.",
    )

    # 3. Detailed steps.
    _heading(doc, "3. Detailed process", 1)
    _heading(doc, "3.1 Prepare (no scoring yet)", 2)
    _para(doc, "Run: python scripts/run_workflow.py prepare --video <video> --out outputs/agent. The command creates outputs/agent/<video_stem>/ and stops at pending_review.")
    _bullets(
        doc,
        [
            "Probe the video: duration, dimensions, fps, audio presence. A single-face exam is expected; missing audio is allowed.",
            "Extract audio with ffmpeg (16 kHz mono) and run faster-whisper in a separate interpreter (FP_ASR_PYTHON) or in-process if importable. Raw ASR segments are saved as asr_work/asr_segments.json.",
            "Semantic audio mapping: send raw ASR segments to qwen4-35b-a3b text-only with qwen4_audio_map_v1.txt. The prompt contains command aliases (e.g. screw up nose → nose_wrinkle; show top lip → raise_upper_lip), and a standard-order/duplicate guard. Output is audio_commands.llm.json.",
            "MediaPipe: extract 478 landmarks at 10 fps, normalise features against rest, and save features.json and landmarks.json.",
            "Clipping: send the full video at 2 fps plus the LLM audio map to Qwen4 with qwen4_clipping_v2_2_aliases.txt. The clipper returns canonical actions, approximate onset/offset, confidence and visible evidence. If a canonical action is missing, one targeted pass at 8 fps is run.",
            "Export clips and three keyframes (onset, peak, offset) per attempt; write manifest.json with status pending_review.",
        ],
    )
    _heading(doc, "3.2 Human review gate", 2)
    _para(
        doc,
        "Open /agent-review.html?run=outputs/agent/<run>/manifest.json. The reviewer inspects each clip and its keyframes, verifies label and time boundaries, edits if needed, rejects bad attempts and approves the whole manifest. Editing or rejecting after approval resets the status; analysis is blocked until re-approval. In production this gate is mandatory; --auto-approve is for experiments only and is recorded as reviewer auto-demo.",
    )
    _heading(doc, "3.3 Analyze", 2)
    _para(doc, "Run: python scripts/run_workflow.py analyze --run outputs/agent/<run>. The run must be approved.")
    _bullets(
        doc,
        [
            "Build model inputs: compute a face+neck box from landmarks; crop each clip to 448×448 and crop its keyframes; keep platysma full-frame. Original review clips are never modified.",
            "First pass: one Qwen4 call per clip at 8 fps video + 3 keyframes + action skill + reference + examples. The analyzer validates the JSON schema and scores; low-confidence results are retried with examples/reference.",
            "Critic: every clip with movement < 5, asymmetry ≥ 0.3, synkinesis ≥ 1, non-high confidence, status failure, or rest asymmetry/eye abnormality is flagged. The critic gets 10 fps video, normalised MediaPipe evidence, the first-pass output and examples, then returns agree / downgrade / recheck / insufficient.",
            "Recheck: a recheck verdict receives one independent retry at 12 fps; the final verdict and before/after scores are recorded.",
            "Cross-expression consistency: side consensus is computed from confident abnormal votes; synkinesis must be unilateral and ipsilateral to the affected side; bilateral effort/contralateral synkinesis is set to 0. Ambiguous side is recorded as unknown/mixed, never forced into a palsy label.",
            "Aggregation: fp.scales computes HB, Sunnybrook and Sydney totals deterministically. The VLM never supplies totals. Missing components produce missing totals, not imputed values.",
            "Output: report.md/report.json; workflow.json with stages, tokens, timing, scores and artifacts; web workflow view refreshes.",
        ],
    )

    # 4. Rules.
    _heading(doc, "4. Decision rules", 1)
    rule_rows = [
        ["Normal-first", "A subtle or non-pathological asymmetry is normal if it is not clinically significant. Abnormal requires a definite clinical sign.", "Avoids over-calling subtle normal variants."],
        ["Movement (0–5)", "Only 5 is normal. 4 is mild but definite abnormal. ≤4 is abnormal. The model must not label 4 as normal.", "Lower movement scores are abnormal flags."],
        ["Asymmetry (0–1)", "Asymmetry ≥ 0.3 is abnormal; < 0.3 alone is not enough for an abnormal movement label.", "Used together with movement and critic review."],
        ["Synkinesis (0–3)", "Count only unilateral, ipsilateral synkinesis. Bilateral effort or contralateral movement = 0. Severe synkinesis should look strained/painful.", "Prevents bilateral effort from being scored as synkinesis."],
        ["Side labels", "Image-side labels unless mirroring is proven. Conflicting sides are mixed/indeterminate; do not force a palsy side.", "Prevents side flips from becoming wrong severity."],
        ["Critic flag rule", "Flag if status ≠ ok or confidence ≠ high; rest asymmetry ≥ 0.3 or rest_eye > 0; movement < 5; asymmetry ≥ 0.3; synkinesis ≥ 1.", "Independent safety check on all clinically relevant clips."],
        ["Critic verdicts", "agree: keep scores; downgrade: apply suggested/normal values; recheck: one 12 fps retry; insufficient: low confidence + human review.", "No silent score changes; before/after is recorded."],
        ["Missing data", "A missing expression or unusable clip produces no score for that component; the report records missing data and lowers confidence.", "Never invent a clip or an aggregate total."],
        ["Deterministic totals", "HB/Sunnybrook/Sydney are computed only by fp.scales from per-item scores, never by the VLM.", "Reproducible, inspectable arithmetic."],
    ]
    _table(
        doc,
        ["Rule", "Definition / implementation", "Effect"],
        rule_rows,
        widths=[1.1, 3.1, 3.0],
        font_size=7.8,
        caption="Table 2. Clinical and aggregation rules implemented in the current workflow.",
        note="Reference: agent/skills/expression_analysis/SKILL.md, agent/skills/score_aggregation/SKILL.md and scripts/qwen4_precision_pipeline.py. These are project rules, not a substitute for clinical judgement.",
    )

    # 5. Failure / fallback.
    _heading(doc, "5. Failure and fallback paths", 1)
    _table(
        doc,
        ["Failure / edge case", "Handling", "User-visible result"],
        [
            ["No audio / ASR failure", "Continue visual-only; save diagnostics; clipping uses no audio prior.", "Audio stage notes degradation; clips can still be reviewed."],
            ["LLM audio map failure", "Fall back to deterministic audio_commands.json; record warning.", "Clipping still runs; labels may be less accurate."],
            ["Missing canonical action", "Targeted 8 fps pass on the whole video; merge attempts; if still absent, list in missing_actions.", "Missing component; no invented clip."],
            ["Pending manifest", "analyze refuses unless --auto-approve (demo only).", "Workflow remains pending_review."],
            ["Face crop failure", "Use original full-frame clip for model input.", "Model input note records fallback."],
            ["Low-confidence analysis", "Retry with reference/examples; if still low, keep provisional and flag for critic/human.", "Confidence low; human review required."],
            ["Critic recheck", "One 12 fps critic retry; record final verdict.", "No unbounded loop; max one recheck."],
            ["Critic insufficient", "Set low confidence and add uncertainty; do not fabricate scores.", "Clinician/higher-fps review."],
            ["Unsupported/invalid JSON", "Schema validation and one repair/retry; fallback to low confidence.", "Artifacts record the failure; no crash."],
        ],
        widths=[1.55, 3.25, 2.4],
        font_size=7.8,
        caption="Table 3. Failure handling and bounded retries.",
        note="The workflow never invents missing actions, never silently converts a failed clip into a normal score, and never lets the critic or VLM compute final scale totals.",
    )

    # 6. Artifacts.
    _heading(doc, "6. Artifacts and data contracts", 1)
    _table(
        doc,
        ["Artifact", "Producer", "Purpose"],
        [
            ["audio_commands.json", "audio.py (rules)", "Deterministic audio mapping fallback/audit."],
            ["audio_commands.llm.json", "audio_llm.py", "Semantic LLM audio map used by clipping (aliases + sequence guard)."],
            ["audio_map/run_metadata.json", "audio_llm.py", "Prompt hash, raw response, usage, unmapped/missing notes."],
            ["features.json / landmarks.json", "mediapipe.py / features.py", "Local visual evidence and normalised MediaPipe inputs."],
            ["manifest.json", "qwen4_repro_pipeline.py", "Candidate actions/times, provenance, review status; pending until approved."],
            ["model_manifest.json / model_inputs.json", "face_inputs.py", "448 model inputs, crop boxes, original-vs-model paths."],
            ["analyses.json / analyses.first_pass.json", "analyze.py / precision pipeline", "Per-expression observations, regional scores, confidence, uncertainties."],
            ["critic_results.json / critic_summary.json", "critic.py / precision pipeline", "Independent verdicts, reasons, before/after scores."],
            ["cross_check.json", "precision pipeline", "Side consensus, synkinesis notes, consistency issues."],
            ["report.json / report.md", "aggregate.py / fp.scales", "Scale totals, data completeness, confidence, human-readable report."],
            ["workflow.json", "run_workflow.py", "Stages, timings, tokens, scores, artifacts and review URLs."],
            ["raw_runs/ + audio_map/", "API wrappers", "Prompt used, raw response, SHA-256 hashes, usage, model id."],
        ],
        widths=[1.85, 1.7, 3.65],
        font_size=7.7,
        caption="Table 4. Durable artifacts under outputs/agent/<run>/.",
        note="outputs/ is gitignored. The web UI reads only manifests/runs under outputs/agent; path access is confined by serve.py.",
    )

    # 7. Commands.
    _heading(doc, "7. Commands and configuration", 1)
    _code(
        doc,
        "$env:DASHSCOPE_API_KEY = '<workspace key>'\n"
        "$env:FP_ASR_PYTHON = '<faster-whisper venv>\\Scripts\\python.exe'\n\n"
        "# 1) prepare only: ASR + audio map + MediaPipe + 2 fps clipping\n"
        "python scripts/run_workflow.py prepare --video data/video/mock_exam.mp4 --out outputs/agent\n\n"
        "# 2) review and approve at /agent-review.html?run=outputs/agent/mock_exam/manifest.json\n\n"
        "# 3) analyze approved clips: face crop + analysis + critic + scores\n"
        "python scripts/run_workflow.py analyze --run outputs/agent/mock_exam\n\n"
        "# demo only: prepare + auto-approve + analyze\n"
        "python scripts/run_workflow.py run --video data/video/mock_exam.mp4 --auto-approve\n\n"
        "# web views\n"
        "python web/serve.py   # http://127.0.0.1:8080/agent-flow.html?run=mock_exam",
    )
    _para(
        doc,
        "Key defaults: --clip-fps 2; --audio-mapper llm (rules fallback); --video-fps 8; "
        "--critic-fps 10; --workers 4; clipping prompt qwen4_clipping_v2_2_aliases.txt; "
        "audio-map prompt qwen4_audio_map_v1.txt. For a known protocol, the reviewer-calibrated "
        "prompt qwen4_clipping_v2_1_calibrated.txt can be supplied with --clipping-prompt. "
        "Use --clip-fps 4 for very short/fast actions.",
        size=9.3,
    )

    # 8. Latest run.
    _heading(doc, "8. Latest verified run (R8, default configuration)", 1)
    _table(
        doc,
        ["Metric", "Value"],
        [
            ["Video / reference", "mock_exam.mp4 · 49.345 s · 1280×720 HEVC · 12 expressions + rest · 13 reviewer-confirmed clips"],
            ["Clipping", "2 fps · generic alias prompt · LLM audio map · 13/13 action labels · 0 missing"],
            ["Boundary error", "start MAE 0.28 s (max 2.50 s, gentle_smile); end MAE 0.27 s (max 0.80 s)"],
            ["Critic", "3 flags: gentle_smile = downgrade; platysma = downgrade; lip_pucker = agree"],
            ["Final scores", "HB I · Sunnybrook 100 · Sydney 15/15 · synkinesis 0/3 · confidence moderate"],
            ["Tokens", "366,872 prompt + 14,149 completion = 381,021 · audio map 1,967 / 1,301 · 20 first-pass calls"],
            ["Runtime", "Alibaba Cloud wall 76.8 s · local end-to-end 193.1 s (prepare 130.49 + analyze 62.58)"],
            ["Calibrated control (R4)", "244,309 prompt + 9,339 completion · cloud 52.5 s · local 171.7 s · same 13 labels and boundaries"],
            ["Review state", "auto-approved for experiment (reviewer auto-demo); production requires human approval"],
        ],
        widths=[1.55, 5.65],
        font_size=8.2,
        caption="Table 5. Latest verified default run and the calibrated control.",
        note="Full multi-run evidence is in reports/Facial_Palsy_Agent_Experiment_Report_2026-12-17.docx; raw metrics in reports/experiment_data.json.",
    )

    # 9. Security / limits.
    _heading(doc, "9. Security, privacy and limitations", 1)
    _bullets(
        doc,
        [
            "API keys are read from the environment; no key is stored in prompts, code, reports or git. The local key file lives outside the repository.",
            "The video call receives frames plus text; raw audio is not sent to Qwen4 in this path. Audio is handled locally by ASR; the LLM reads raw ASR text.",
            "Review screenshots with the subject's face, videos, model weights, outputs and the API key are gitignored. The repository contains code, prompts/skills, synthetic examples and documents.",
            "Network access is limited to the configured Alibaba Cloud endpoint; ASR/MediaPipe run locally. Web access is confined to outputs/agent.",
            "Single 49.3 s normal mock subject; no abnormal control; no inter-rater or clinical validation. Image quality (720p, backlight, glasses reflections, 448 face crop) limits subtle findings.",
            "tiny.en ASR remains a limiting factor for aliases such as 'show top lip', 'show bottom teeth' and 'purse your lips'. The LLM can infer some of these, but low-confidence mappings require review.",
            "The critic and LLM never compute totals. If a component is missing or uncertain, the report must say so; it must not impute a normal score.",
        ],
    )

    _heading(doc, "10. Change summary", 1)
    _bullets(
        doc,
        [
            "Audio is now read semantically by the text LLM from raw ASR segments, with an alias table and a standard-order/duplicate guard; deterministic mapping remains the fallback.",
            "Clipping defaults to 2 fps; the generic clipping prompt carries the same aliases and an explicit visual-wins rule. A calibrated prompt remains available for a known protocol.",
            "Model inputs use 448×448 face+neck crops with platysma as the full-frame exception; original review clips are preserved.",
            "The critic reviews all flagged clips and can downgrade/recheck; the recheck is bounded to one 12 fps retry.",
            "The web workflow view exposes stages, scores, critic verdicts, tokens, runtime and artifacts; the review gate remains the only place where the candidate set is edited.",
        ],
    )
    _para(
        doc,
        "Companion diagram: reports/Facial_Palsy_Agent_Workflow_Flowchart_2026-12-17.pptx (editable shapes and arrows).",
        size=8.8,
        italic=True,
        color=MUTED,
    )

    _heading(doc, "Appendix A. Module-to-code map", 1)
    _table(
        doc,
        ["Module", "Primary code / prompt", "Main artifact"],
        [
            ["Local prep", "audio.py, asr_worker.py, mediapipe.py, features.py", "audio_commands.json, features.json, landmarks.json"],
            ["Semantic audio map", "audio_llm.py, qwen4_audio_map_v1.txt", "audio_commands.llm.json, audio_map/run_metadata.json"],
            ["Low-fps clipping", "qwen4_repro_pipeline.py, qwen4_video_segment.py, qwen4_clipping_v2_2_aliases.txt", "manifest.json, clips, keyframes, raw_runs/"],
            ["Human review", "review.py, web/agent-review.*, /api/agent/review", "approved manifest.json"],
            ["Model inputs", "face_inputs.py", "model_manifest.json, model_inputs.json"],
            ["Expression analysis", "analyze.py, expression_analysis/SKILL.md, actions/*.md, agent/reference, agent/examples", "analyses.first_pass.json, analyses.json"],
            ["Critic", "critic.py, critic/SKILL.md, mediapipe_evidence.py", "critic_results.json, critic_summary.json, mediapipe_evidence.json"],
            ["Consistency + scores", "qwen4_precision_pipeline.py, aggregate.py, fp.scales", "cross_check.json, report.json, report.md"],
            ["Workflow + UI", "run_workflow.py, web/serve.py, web/agent-flow.*", "workflow.json, agent-flow.html, agent-review.html"],
        ],
        widths=[1.25, 3.2, 2.75],
        font_size=7.7,
        caption="Table A1. Module-to-code map for the current default.",
        note="All paths are relative to the repository root. The workflow diagram is supplied separately as an editable PowerPoint file.",
    )

    doc.save(DOCX_PATH)
    print(f"wrote {DOCX_PATH}")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    build()
