"""Build ``web/data/cases.json`` from one or more pipeline ``case.json`` files.

The frontend is deliberately build-free; this script is the only glue needed
after the pipeline produces a new case.  It keeps the full ``CaseResult``
structure intact (``cases[].case``) so the UI never has to know about a
different schema.

Examples
--------
Default (the two demo cases used by the v1 UI)::

    python scripts/build_web_cases.py

Explicit cases (id=path, repeatable)::

    python scripts/build_web_cases.py \
        --case normal=outputs/demo/demo_synthetic/case.json \
        --case abnormal=outputs/demo_abnormal/demo_synthetic/case.json

Real case::

    python scripts/build_web_cases.py \
        --case patient01=outputs/patient01/case.json \
        --out web/data/cases.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = ROOT / "web" / "data" / "cases.json"
DEFAULT_INPUTS = {
    "normal": ROOT / "outputs" / "demo" / "demo_synthetic" / "case.json",
    "abnormal": ROOT / "outputs" / "demo_abnormal" / "demo_synthetic" / "case.json",
}


def _load_case(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"case.json not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "meta" not in payload or "scores" not in payload:
        raise ValueError(f"not a CaseResult JSON (meta/scores missing): {path}")
    return payload


def build(cases: dict[str, Path], out: Path) -> dict:
    records = []
    for case_id, path in cases.items():
        payload = _load_case(path)
        meta = payload.get("meta", {})
        records.append(
            {
                "id": case_id,
                "label": case_id.replace("_", " ").title(),
                "scenario": (
                    "MockVLMClient fixture"
                    if str(payload.get("model_version", "")).startswith("mock")
                    else "pipeline output"
                ),
                "tag": "synthetic smoke-test fixture"
                if "demo_synthetic" in str(meta.get("video_id", ""))
                else "pipeline output",
                "source": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                "case": payload,
            }
        )
    document = {
        "schema": "fp.web.cases.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources": [record["source"] for record in records],
        "cases": records,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return document


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        action="append",
        default=None,
        metavar="ID=PATH",
        help="case id and path to case.json; repeatable (default: demo normal+abnormal)",
    )
    parser.add_argument("--out", default=str(DEFAULT_CASES), help="output cases.json")
    args = parser.parse_args(argv)

    if args.case:
        cases: dict[str, Path] = {}
        for spec in args.case:
            if "=" not in spec:
                parser.error(f"--case expects ID=PATH, got {spec!r}")
            case_id, raw_path = spec.split("=", 1)
            case_id = case_id.strip()
            if not case_id:
                parser.error(f"empty case id in {spec!r}")
            cases[case_id] = Path(raw_path).expanduser().resolve()
    else:
        cases = dict(DEFAULT_INPUTS)

    out = Path(args.out).expanduser().resolve()
    document = build(cases, out)
    print(f"wrote {out}")
    for record in document["cases"]:
        scores = {score["scale"]: score.get("total") for score in record["case"].get("scores", [])}
        print(f"  {record['id']:12s} {record['source']}  totals={scores}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
