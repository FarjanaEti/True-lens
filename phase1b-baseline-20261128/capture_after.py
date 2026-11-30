"""Capture post-Phase-1B outputs without altering the preserved Phase 1 files."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from image_pipeline import run_local_image_pipeline


def main() -> None:
    output_dir = Path(__file__).resolve().parent
    summaries = {}
    for filename in ("chek.jpeg", "carson-screenshot8_0.png"):
        result = run_local_image_pipeline(str(ROOT / filename))
        (output_dir / f"after-{filename}.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        decision = result.get("final_decision", {})
        crossref = result.get("agents", {}).get("cross_reference", {})
        summaries[filename] = {
            "category": decision.get("category"),
            "likelihood": decision.get("likelihood"),
            "evidence_contributions": decision.get("decision_state", {}).get(
                "evidence_contributions", []
            ),
            "crossref_score": crossref.get("crossref_score"),
            "search_status": crossref.get("search_status"),
            "claims": crossref.get("claims"),
            "queries": crossref.get("queries"),
            "external_searches_performed": crossref.get("external_searches_performed"),
            "routed_queries": crossref.get("routed_queries"),
            "provider_diagnostics": crossref.get("provider_diagnostics"),
            "sources": crossref.get("sources"),
            "modules": crossref.get("modules"),
        }
    (output_dir / "after-summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
