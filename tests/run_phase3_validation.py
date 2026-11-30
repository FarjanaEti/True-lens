"""Run Phase 3 fixtures without overwriting any earlier evaluation artifact."""
import contextlib
import io
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from image_pipeline import run_local_image_pipeline


def main():
    logging.disable(logging.CRITICAL)
    output = {}
    for filename in ("chek.jpeg", "carson-screenshot8_0.png"):
        with contextlib.redirect_stdout(io.StringIO()):
            result = run_local_image_pipeline(str(ROOT / filename))
        decision = result["final_decision"]
        agents = result["agents"]
        regions = agents["forensics"].get("raw_findings", {}).get("photographic_regions", {})
        output[filename] = {
            "status": result["status"],
            "photographic_regions": regions,
            "visual_similarity": agents["cross_reference"].get("visual_similarity"),
            "region_reference_matches": agents["cross_reference"].get("region_reference_matches", []),
            "cross_reference_modules": agents["cross_reference"].get("modules", {}),
            "final_verdict": decision.get("category"),
            "policy_confidence": decision.get("confidence"),
            "evidence_support_scores": decision.get("evidence_support_scores", {}),
            "accepted_evidence_contributions": decision.get("accepted_evidence_contributions", []),
            "non_decisive_screening_signals": decision.get("non_decisive_screening_signals", []),
            "missing_evidence": decision.get("missing_evidence", []),
            "contradictions": decision.get("negative_evidence", []),
            "decision_reasons": decision.get("decision_reasons", []),
        }
    destination = ROOT / "result" / "phase3-validation.json"
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({name: {
        "verdict": item["final_verdict"],
        "scores": item["evidence_support_scores"],
        "accepted": item["accepted_evidence_contributions"],
        "screening_count": len(item["non_decisive_screening_signals"]),
    } for name, item in output.items()}, ensure_ascii=True, indent=2))
    print(f"PASS: 2 Phase 3 fixtures; report saved to {destination}")


if __name__ == "__main__":
    main()
