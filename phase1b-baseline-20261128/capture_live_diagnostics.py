"""Capture concise, credential-free Phase 1B live search diagnostics."""

import json

from agent import crossReff


QUERIES = (
    "পদ্মা সেতু উদ্বোধন ২৫ জুন ২০২২",
    "NASA Perseverance landed on Mars February 18 2021",
)


def reset_ddg_circuit() -> None:
    crossReff._ddg_circuit_open = False
    crossReff._ddg_consecutive_failures = 0
    crossReff._ddg_circuit_opened_at = None


def main() -> None:
    output = {}
    for query in QUERIES:
        reset_ddg_circuit()
        result = crossReff.search_trusted_sources(query, max_results=3)
        output[query] = {
            "status": result.get("status"),
            "actual_network_requests": result.get("network_requests"),
            "raw_results_count": result.get("raw_parsed_results"),
            "trusted_results_count": result.get("trusted_results"),
            "duplicate_results_filtered": result.get("duplicates_filtered"),
            "blocked_response": result.get("blocked_response"),
            "response_diagnostics": result.get("response_diagnostics"),
            "results": result.get("results"),
        }

    destination = "phase1b-baseline-20261128/live-search-diagnostics.json"
    with open(destination, "w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
    # Keep Windows consoles with legacy code pages from failing on Bengali.
    print(json.dumps(output, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
