"""One-pass unlabeled recovery diagnostic. Predictions are not ground truth."""
import json
import importlib.util
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from image_pipeline import run_local_image_pipeline


OUTPUT = ROOT / "result" / "recovery-post-20261129.json"
BASELINE_ENGINE = ROOT / "recovery-checkpoints" / "20261129-2045-baseline" / "decision_engine.py"
INPUTS = [
    ROOT / "adobe-20220124-C.jpg",
    ROOT / "c2pa_adobe_positive.jpg",
    ROOT / "imageprocessor.jpeg",
    ROOT / "knownImage.jpeg",
    ROOT / "eba7611a-676c-4dd6-b83c-8d1f063b5d8a.png",
    ROOT / "TrueLens_Test_Images" / "news" / "chek.jpeg",
    ROOT / "TrueLens_Test_Images" / "news" / "fakenews.webp",
    ROOT / "TrueLens_Test_Images" / "news" / "images (1).jpeg",
    ROOT / "TrueLens_Test_Images" / "news" / "newsntvfake.jpg",
    ROOT / "TrueLens_Test_Images" / "AI" / "AI1.png",
    ROOT / "TrueLens_Test_Images" / "AI" / "AI2.jpeg",
    ROOT / "TrueLens_Test_Images" / "real" / "r1.png",
    ROOT / "TrueLens_Test_Images" / "real" / "r2.png",
    ROOT / "TrueLens_Test_Images" / "real" / "r3.png",
]


def load_baseline_engine():
    spec = importlib.util.spec_from_file_location("baseline_decision_engine", BASELINE_ENGINE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASELINE = load_baseline_engine()


def signal_trace(forensics, decision):
    traces = []
    findings = forensics.get("raw_findings", {}) or {}
    accepted = decision.get("accepted_evidence_contributions", []) or []
    screening = decision.get("non_decisive_screening_signals", []) or []
    for module_name, module in findings.items():
        if module_name == "photographic_regions" or not isinstance(module, dict):
            continue
        metrics = module.get("metrics", {}) if isinstance(module.get("metrics"), dict) else {}
        for flag in module.get("flags", []) or []:
            traces.append({
                "source_agent": "forensics", "module": module_name,
                "signal": flag, "scope": "whole_image", "coordinates": None,
                "raw_measurements": metrics, "applicability": module.get("module_status"),
                "accepted": bool(decision.get("decision_state", {}).get("strong_manipulation_evidence")),
                "rejection_reason": None if decision.get("decision_state", {}).get("strong_manipulation_evidence")
                else "WHOLE_IMAGE_SCREENING_ONLY_NOT_QUALIFIED",
            })
    regions = (findings.get("photographic_regions", {}) or {}).get("regions", []) or []
    for region in regions:
        for module_name, module in (region.get("forensic_findings", {}) or {}).items():
            if not isinstance(module, dict):
                continue
            metrics = module.get("metrics", {}) if isinstance(module.get("metrics"), dict) else {}
            for flag in module.get("flags", []) or []:
                rejected = [item for item in screening
                            if item.get("region_id") == region.get("region_id")
                            and item.get("signal") == flag]
                contributions = [item for item in accepted
                                 if item.get("region_id") == region.get("region_id")]
                traces.append({
                    "source_agent": "forensics", "module": module_name,
                    "signal": flag, "scope": "region",
                    "region_id": region.get("region_id"),
                    "coordinates": region.get("bounding_box"),
                    "raw_measurements": metrics,
                    "applicability": region.get("analysis_status"),
                    "accepted": bool(contributions) and not rejected,
                    "rejection_reason": rejected[0].get("reason") if rejected else None,
                    "accepted_policy_contribution": contributions,
                })
    return traces


def summarize(path):
    result = run_local_image_pipeline(str(path))
    agents = result.get("agents", {}) or {}
    forensic = agents.get("forensics", {}) or {}
    crossref = agents.get("cross_reference", {}) or {}
    decision = result.get("final_decision", {}) or {}
    baseline_decision = BASELINE.run_decision_engine(
        agents.get("ingestor", {}), agents.get("provenance", {}),
        forensic, crossref,
    )
    return {
        "path": str(path.relative_to(ROOT)),
        "ground_truth": None,
        "ground_truth_status": "UNLABELED_NO_INDEPENDENT_SOURCE_RECORD",
        "pipeline_status": result.get("status"),
        "timing_ms": result.get("timing_ms"),
        "forensic_screening": forensic.get("screening_assessment"),
        "forensics_score": forensic.get("forensics_score"),
        "forensic_confidence": forensic.get("confidence"),
        "media_authenticity": forensic.get("media_authenticity"),
        "applicable_modules": forensic.get("module_execution"),
        "all_flags": forensic.get("all_flags", []),
        "signal_trace": signal_trace(forensic, decision),
        "accepted_evidence": decision.get("accepted_evidence_contributions", []),
        "rejected_screening_evidence": decision.get("non_decisive_screening_signals", []),
        "support_scores": decision.get("evidence_support_scores"),
        "final_verdict": decision.get("category"),
        "policy_confidence": decision.get("confidence"),
        "decision_reasons": decision.get("decision_reasons"),
        "baseline_policy_replay": {
            "support_scores": baseline_decision.get("evidence_support_scores"),
            "final_verdict": baseline_decision.get("category"),
            "policy_confidence": baseline_decision.get("confidence"),
            "accepted_evidence": baseline_decision.get("accepted_evidence_contributions", []),
            "rejected_screening_evidence": baseline_decision.get("non_decisive_screening_signals", []),
        },
        "external_status": crossref.get("search_status"),
        "provider_diagnostics": crossref.get("provider_diagnostics"),
        "reference_status": crossref.get("visual_similarity"),
    }


def main():
    logging.disable(logging.CRITICAL)
    available = [path for path in INPUTS if path.is_file()]
    previous = {}
    if OUTPUT.is_file():
        previous = {
            item.get("path"): item
            for item in json.loads(OUTPUT.read_text(encoding="utf-8")).get("images", [])
            if item.get("pipeline_status") == "completed"
        }
    records = []
    for path in available:
        relative_path = str(path.relative_to(ROOT))
        record = previous.get(relative_path) or summarize(path)
        records.append(record)
        print(f"{record['path']}: {record['final_verdict']} {record['support_scores']}", flush=True)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "label_warning": "No class labels were inferred from filenames or directories.",
        "requested_but_missing": [
            "carson-screenshot8_0.png",
            "independently documented original/manipulated pairs",
            "authoritative misleading-context records",
        ],
        "images": records,
    }
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
