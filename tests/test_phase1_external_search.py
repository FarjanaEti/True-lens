"""Deterministic Phase 1 coverage for provider configuration and diagnostics."""

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from agent import crossReff


BANGLA_CLAIM = "ঢাকার দুই সিটিতে ত্রিমুখী লড়াই"


class Phase1ExternalSearchTests(unittest.TestCase):
    def setUp(self):
        crossReff._ddg_circuit_open = False
        crossReff._ddg_consecutive_failures = 0
        crossReff._ddg_circuit_opened_at = None

    def test_credentials_are_read_from_environment_without_exposure(self):
        source = Path(crossReff.__file__).read_text(encoding="utf-8")
        self.assertIn('os.getenv("GOOGLE_FACTCHECK_API_KEY"', source)
        self.assertIn('os.getenv("NEWS_API_KEY"', source)
        self.assertNotIn('GOOGLE_FACTCHECK_API_KEY = ""', source)
        self.assertNotIn('NEWS_API_KEY = ""', source)

    def test_missing_optional_credentials_are_not_configured(self):
        self.assertEqual(crossReff.query_google_factcheck("claim", "")["status"], "NOT_CONFIGURED")
        self.assertEqual(crossReff.query_news_api("claim", "")["status"], "NOT_CONFIGURED")

    def test_google_factcheck_uses_bengali_bcp47_code(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"claims": []}
        with patch.object(crossReff.requests, "get", return_value=response) as request:
            result = crossReff.query_google_factcheck(BANGLA_CLAIM, "configured", "bn")
        self.assertEqual(result["status"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(request.call_args.kwargs["params"]["languageCode"], "bn")

    def test_news_api_does_not_force_english_for_bengali(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"articles": []}
        with patch.object(crossReff.requests, "get", return_value=response) as request:
            crossReff.query_news_api(BANGLA_CLAIM, "configured", "bn")
        self.assertNotIn("language", request.call_args.kwargs["params"])
        self.assertIn("ঢাকার", request.call_args.kwargs["params"]["q"])

    def test_open_circuit_routes_without_counting_network_request(self):
        crossReff._ddg_circuit_open = True
        crossReff._ddg_circuit_opened_at = crossReff.time.time()
        result = crossReff.search_trusted_sources(BANGLA_CLAIM)
        self.assertEqual(result["network_requests"], 0)
        self.assertFalse(result["attempted"])
        self.assertEqual(result["status"], "SEARCH_FAILED")

    def test_provider_failure_is_distinct_from_insufficient_evidence(self):
        failure = {"status": "SEARCH_FAILED", "results": [], "requests_made": 0,
                   "network_requests": 0, "error": "offline"}
        claim = {"text": BANGLA_CLAIM, "entities": {}, "language": "bn",
                 "is_fact_checkable": True}
        with patch.object(crossReff, "search_trusted_sources", return_value=failure):
            result = crossReff.verify_claims([claim])
        self.assertEqual(result["search_status"], "SEARCH_FAILED")
        self.assertEqual(result["external_searches_performed"], 0)
        self.assertGreater(result["routed_queries"], 0)

    def test_bengali_domains_still_require_two_source_corroboration(self):
        self.assertTrue(crossReff.is_trusted_domain("prothomalo.com"))
        one_result = {"status": "EVIDENCE_FOUND", "requests_made": 1,
                      "network_requests": 1, "results": [{
                          "title": BANGLA_CLAIM, "snippet": BANGLA_CLAIM,
                          "url": "https://prothomalo.com/example", "domain": "prothomalo.com"}]}
        claim = {"text": BANGLA_CLAIM, "entities": {}, "language": "bn",
                 "is_fact_checkable": True}
        comparison = {"source": "prothomalo.com", "source_type": "trusted_web_search",
                      "url": "https://prothomalo.com/example", "trusted_domain": True,
                      "final_verdict": "CORROBORATED", "overlap_score": 1,
                      "entity_mismatches": []}
        with patch.object(crossReff, "search_trusted_sources", return_value=one_result), \
             patch.object(crossReff, "compare_claim_to_evidence", return_value=comparison):
            result = crossReff.verify_claims([claim])
        self.assertEqual(result["claim_results"][0]["verdict"], "PARTIALLY_SUPPORTED")

    def test_frontend_renders_structured_and_domain_sources(self):
        page = (Path(__file__).resolve().parents[1] / "frontend" / "app" / "page.tsx").read_text(encoding="utf-8")
        self.assertIn("crossref.sources", page)
        self.assertIn("crossref.source_results", page)
        self.assertIn("sourceDomains", page)


if __name__ == "__main__":
    unittest.main()
