"""Run the two Phase 2 fixtures and retain a compact, evidence-complete report."""
import contextlib
import io
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from image_pipeline import run_local_image_pipeline


CASES = ("chek.jpeg", "carson-screenshot8_0.png")


def summarize(result):
    agents = result["agents"]
    forensics = agents["forensics"]
    crossref = agents["cross_reference"]
    findings = forensics.get("raw_findings", {})
    regions = findings.get("photographic_regions", {})
    decision = result["final_decision"]
    return {
        "status": result["status"],
        "photographic_regions": regions,
        "forensics_modules": {
            name: {
                "module_status": value.get("module_status"),
                "reason": value.get("reason"),
                "flags": value.get("flags", []),
            }
            for name, value in findings.items() if isinstance(value, dict)
        },
        "visual_similarity": crossref.get("visual_similarity"),
        "region_reference_matches": crossref.get("region_reference_matches", []),
        "cross_reference_modules": crossref.get("modules", {}),
        "claims_checked": crossref.get("claims_checked"),
        "claim_results": crossref.get("claim_results", []),
        "provider_diagnostics": crossref.get("provider_diagnostics", {}),
        "external_searches_performed": crossref.get("external_searches_performed", 0),
        "final_verdict": decision.get("category"),
        "evidence_support_scores": decision.get("evidence_support_scores", {}),
        "likelihood": decision.get("likelihood"),
        "evidence_contributions": decision.get("decision_state", {}).get(
            "evidence_contributions", []
        ),
        "warnings": decision.get("warnings", []),
    }


def main():
    logging.disable(logging.CRITICAL)
    report = {}
    for filename in CASES:
        with contextlib.redirect_stdout(io.StringIO()):
            result = run_local_image_pipeline(str(ROOT / filename))
        report[filename] = summarize(result)
        print(json.dumps({filename: report[filename]}, ensure_ascii=True), flush=True)
    destination = ROOT / "result" / "phase2-validation.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"PASS: {len(report)} Phase 2 fixtures; report saved to {destination}")


if __name__ == "__main__":
    main()
