"""Write an unlabeled, non-tuning diagnostic for selected local images."""
import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from image_pipeline import run_local_image_pipeline


def summarize(path: Path) -> dict:
    result = run_local_image_pipeline(str(path))
    agents = result.get("agents", {}) or {}
    forensic = agents.get("forensics", {}) or {}
    crossref = agents.get("cross_reference", {}) or {}
    decision = result.get("final_decision", {}) or {}
    return {
        "path": str(path.relative_to(ROOT)),
        "intended_category": path.parent.name,
        "ground_truth_status": "USER_SUPPLIED_INTENDED_CATEGORY_NOT_INDEPENDENTLY_VERIFIED",
        "pipeline_status": result.get("status"),
        "timing_ms": result.get("timing_ms"),
        "forensics_score": forensic.get("forensics_score"),
        "screening_assessment": forensic.get("screening_assessment"),
        "media_authenticity": forensic.get("media_authenticity"),
        "confidence": forensic.get("confidence"),
        "score_reasoning": forensic.get("score_reasoning", []),
        "module_execution": forensic.get("module_execution", {}),
        "raw_findings": forensic.get("raw_findings", {}),
        "ocr": crossref.get("ocr", {}),
        "contextual_observations": crossref.get("contextual_observations", []),
        "provider_diagnostics": crossref.get("provider_diagnostics", {}),
        "publisher": crossref.get("publisher", {}),
        "news_card_fields": crossref.get("news_card_fields", {}),
        "news_card_comparison": crossref.get("news_card_comparison", {}),
        "accepted_evidence": decision.get("accepted_evidence_contributions", []),
        "rejected_evidence": decision.get("non_decisive_screening_signals", []),
        "support_scores": decision.get("evidence_support_scores", {}),
        "final_verdict": decision.get("category"),
        "decision_reasons": decision.get("decision_reasons", []),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    output = (ROOT / args.output).resolve()
    if ROOT not in output.parents:
        raise ValueError("Output must remain inside the project")
    existing = {}
    if args.reuse and output.is_file():
        existing = {
            item.get("path"): item
            for item in json.loads(output.read_text(encoding="utf-8")).get("images", [])
        }
    records = []
    for value in args.paths:
        path = (ROOT / value).resolve()
        if not path.is_file() or ROOT not in path.parents:
            records.append({"path": value, "pipeline_status": "missing"})
            continue
        record = summarize(path)
        existing[record["path"]] = record
        print(f"{record['path']}: {record['forensics_score']} {record['final_verdict']}", flush=True)
    records = list(existing.values()) if args.reuse else records
    if not args.reuse:
        # In a fresh run, records were accumulated directly above.
        records = list(existing.values())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "label_warning": "Folder names are intended categories, not independently verified ground truth.",
        "images": records,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
