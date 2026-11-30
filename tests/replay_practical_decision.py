"""Replay preserved joint-recovery summaries through the current decision policy."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from decision_engine import run_decision_engine

SOURCE = ROOT / "result" / "joint-recovery-after-20261129.json"
OUTPUT = ROOT / "result" / "practical-decision-replay-20261129.json"


def main():
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    images = []
    for record in source.get("images", []):
        ingestor = {"status": "success", "ready_for_next_agent": True, "media_type": "image"}
        provenance = {"status": "success", "integrity_check": {"hash_mismatch": False}}
        forensics = {
            "status": "success",
            "media_authenticity": record.get("media_authenticity"),
            "confidence": record.get("confidence"),
            "forensics_score": record.get("forensics_score"),
            "screening_assessment": record.get("screening_assessment", {}),
            "raw_findings": record.get("raw_findings", {}),
            "module_execution": record.get("module_execution", {}),
            "all_flags": [],
        }
        crossref = {
            "status": "completed", "claims_checked": 0,
            "contextual_observations": record.get("contextual_observations", []),
            "provider_diagnostics": record.get("provider_diagnostics", {}),
            "ocr": record.get("ocr", {}),
        }
        decision = run_decision_engine(ingestor, provenance, forensics, crossref)
        images.append({
            "path": record.get("path"),
            "ground_truth_status": record.get("ground_truth_status"),
            "previous_verdict": record.get("final_verdict"),
            "practical_verdict": decision.get("category"),
            "confidence": decision.get("confidence"),
            "assessment_level": decision.get("assessment_level"),
            "strict_verification": decision.get("strict_verification_status"),
            "screening_support": decision.get("screening_support_scores"),
            "qualified_support": decision.get("evidence_support_scores"),
            "supporting_observations": decision.get("supporting_screening_observations"),
            "reasoning": decision.get("decision_reasons"),
            "evidence_coverage": decision.get("evidence_coverage"),
        })
    OUTPUT.write_text(json.dumps({
        "source": str(SOURCE.relative_to(ROOT)),
        "replay_limitation": (
            "The source artifact stores summarized outputs rather than complete four-agent dictionaries; "
            "unavailable fields were left neutral. No forensic pipeline was rerun."
        ),
        "images": images,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for item in images:
        print(item["path"], item["previous_verdict"], "->", item["practical_verdict"],
              item["strict_verification"]["status"], item["screening_support"])


if __name__ == "__main__":
    main()
