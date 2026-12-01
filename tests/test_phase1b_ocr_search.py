"""Phase 1B OCR reconstruction and DuckDuckGo parser regressions."""

import unittest
from unittest.mock import Mock, patch

from agent import crossReff


class OcrReconstructionTests(unittest.TestCase):
    def test_news_card_reference_comparison_detects_headline_alteration(self):
        visual = {"matches": [{
            "status": "GEOMETRICALLY_VERIFIED_MATCH",
            "reference_id": "reviewed-card", "publisher": "Prothom Alo",
            "source_url": "local-reviewed://card",
            "contextual_information": {"news_card_fields": {
                "headline": {"text": "টিকিট জালিয়াতি চক্রের ৩ সদস্য গ্রেপ্তার"},
                "caption": {"text": "রেলওয়ে পুলিশের অভিযানে তিন সদস্য গ্রেপ্তার"},
            }},
        }]}
        fields = {"regions": {
            "headline": {"text": "রেলে থামছে না নাশকতা ৪ মাসে ৩৪ ঘটনা"},
            "caption": {"text": "রেলে নাশকতা ঠেকাতে বাহিনী মোতায়েন"},
        }}
        result = crossReff.compare_news_card_reference(
            visual, [], {"name": "Prothom Alo"}, fields)
        self.assertEqual(result["status"], "CONFIRMED_ALTERED_NEWS_CARD")
        self.assertTrue(result["confirmed_alteration"])

    def test_exact_photo_region_does_not_authenticate_edited_card(self):
        region_matches = [{"region_id": "photo-1", "matches": [{
            "status": "EXACT_HASH_MATCH", "method": "SHA-256",
            "reference_id": "reviewed-card", "publisher": "Prothom Alo",
            "source_url": "local-reviewed://card",
            "contextual_information": {"news_card_fields": {
                "headline": {"text": "টিকিট জালিয়াতি চক্রের ৩ সদস্য গ্রেপ্তার"},
                "caption": {"text": "রেলওয়ে পুলিশের অভিযানে তিন সদস্য গ্রেপ্তার"},
            }},
        }]}]
        fields = {"regions": {
            "headline": {"text": "রেলে থামছে না নাশকতা ৪ মাসে ৩৪ ঘটনা"},
            "caption": {"text": "রেলে নাশকতা ঠেকাতে বাহিনী মোতায়েন"},
        }}
        result = crossReff.compare_news_card_reference(
            {"matches": []}, region_matches, {"name": "Prothom Alo"}, fields)
        self.assertEqual(result["status"], "CONFIRMED_ALTERED_NEWS_CARD")
        self.assertEqual(result["visual_linkage"]["scope"], "photographic_region")
        self.assertEqual(result["headline_verification"]["status"], "MATERIAL_ALTERATION")
        self.assertEqual(result["caption_verification"]["status"], "COMPARED")

    def test_exact_whole_card_still_preserves_reviewed_original(self):
        visual = {"matches": [{
            "status": "EXACT_HASH_MATCH", "method": "SHA-256",
            "reference_id": "reviewed-card", "publisher": "Prothom Alo",
            "source_url": "local-reviewed://card",
            "contextual_information": {"news_card_fields": {}},
        }]}
        result = crossReff.compare_news_card_reference(
            visual, [], {"name": "Prothom Alo"}, {"regions": {}})
        self.assertEqual(result["status"], "REVIEWED_ORIGINAL_EXACT_MATCH")
        self.assertTrue(result["reviewed_original"])
        self.assertEqual(result["visual_linkage"]["scope"], "whole_image")

    def test_ai_disclosure_is_context_only(self):
        observations = crossReff.detect_contextual_annotations(
            "AI-Generated Image"
        )
        self.assertEqual(observations[0]["type"], "VISIBLE_AI_GENERATION_DISCLOSURE")
        self.assertEqual(observations[0]["decision_effect"], "CONTEXT_ONLY_NO_QUALIFIED_SUPPORT")

    def test_false_fact_check_label_does_not_label_graphic_fake(self):
        observations = crossReff.detect_contextual_annotations(
            "WEBQOOF FACT CHECK FALSE"
        )
        self.assertEqual(observations[0]["type"], "VISIBLE_FACT_CHECK_ANNOTATION")
        self.assertEqual(observations[0]["decision_effect"], "CONTEXT_ONLY_REQUIRES_SOURCE_VERIFICATION")

    def test_bengali_truncated_prefix_is_replaced_by_complete_line(self):
        merged = crossReff._merge_ocr_passes([
            "ঢাকার দুই সিটিতে ত্রিমুখী লড়াই\nদেখার অপেক্ষায় রাজ",
            "দেখার অপেক্ষায় রাজধানীবাসী",
        ])
        self.assertEqual(merged.splitlines(), [
            "ঢাকার দুই সিটিতে ত্রিমুখী লড়াই",
            "দেখার অপেক্ষায় রাজধানীবাসী",
        ])
        reconstructed = crossReff.reconstruct_news_headline(merged)
        self.assertEqual(
            reconstructed["text"],
            "ঢাকার দুই সিটিতে ত্রিমুখী লড়াই দেখার অপেক্ষায় রাজধানীবাসী",
        )

    def test_english_overlap_keeps_complete_headline(self):
        merged = crossReff._merge_ocr_passes([
            "Officials announce new flood warning for",
            "Officials announce new flood warning for coastal districts",
        ])
        self.assertEqual(merged, "Officials announce new flood warning for coastal districts")

    def test_mixed_language_layout_preserves_distinct_regions(self):
        merged = crossReff._merge_ocr_passes([
            "NTV Online\nঢাকার দুই সিটিতে ত্রিমুখী লড়াই",
            "দেখার অপেক্ষায় রাজধানীবাসী\nShare 25 comments",
        ])
        self.assertIn("NTV Online", merged)
        self.assertIn("ঢাকার দুই সিটিতে ত্রিমুখী লড়াই", merged)
        self.assertIn("দেখার অপেক্ষায় রাজধানীবাসী", merged)

    def test_unanchored_single_word_noise_is_not_added_to_headline(self):
        result = crossReff.reconstruct_news_headline(
            "বাউল\nঢাকার দুই সিটিতে ত্রিমুখী লড়াই\nদেখার অপেক্ষায় রাজধানীবাসী"
        )
        self.assertEqual(
            result["text"],
            "ঢাকার দুই সিটিতে ত্রিমুখী লড়াই দেখার অপেক্ষায় রাজধানীবাসী",
        )

    def test_search_queries_start_with_exact_and_complete_headline(self):
        headline = "ঢাকার দুই সিটিতে ত্রিমুখী লড়াই দেখার অপেক্ষায় রাজধানীবাসী"
        queries = crossReff.build_search_queries(headline, crossReff.extract_entities(headline))
        self.assertEqual(queries[0], headline)
        self.assertEqual(queries[1], f'"{headline}"')
        self.assertNotIn("লড়াই ঢাকা", queries)
        self.assertLessEqual(len(queries), crossReff.MAX_SEARCH_QUERIES_PER_CLAIM)

    @patch("agent.crossReff.search_trusted_sources")
    def test_verification_uses_complete_reconstructed_headline_as_search_context(self, search):
        search.return_value = {
            "status": "INSUFFICIENT_EVIDENCE", "results": [],
            "network_requests": 1, "raw_parsed_results": 0,
            "trusted_results": 0, "duplicates_filtered": 0,
            "response_diagnostics": [], "available": True,
        }
        claim_text = "ঢাকার দুই সিটিতে ত্রিমুখী লড়াই"
        headline = claim_text + " দেখার অপেক্ষায় রাজধানীবাসী"
        claim = {
            "text": claim_text,
            "entities": crossReff.extract_entities(claim_text),
            "language": "bn", "confidence": 0.8,
            "original_ocr_text": claim_text,
            "source_text": claim_text, "source_lines": [claim_text],
            "reconstruction_status": "NOT_RECONSTRUCTED",
            "claim_type": "FACTUAL_CLAIM",
        }
        result = crossReff.verify_claims([claim], reconstructed_headline=headline)
        self.assertEqual(result["claim_results"][0]["search_queries"][0], headline)
        self.assertEqual(result["claim_results"][0]["claim"], claim_text)


class DdgParserTests(unittest.TestCase):
    def setUp(self):
        crossReff._ddg_circuit_open = False
        crossReff._ddg_consecutive_failures = 0
        crossReff._ddg_circuit_opened_at = None

    @staticmethod
    def response(html):
        response = Mock()
        response.status_code = 200
        response.headers = {"Content-Type": "text/html; charset=UTF-8"}
        response.content = html.encode("utf-8")
        response.text = html
        response.url = "https://html.duckduckgo.com/html/"
        response.history = []
        response.raise_for_status.return_value = None
        return response

    def test_redirect_url_is_decoded_and_selectors_are_counted(self):
        html = '''<div class="result"><h2 class="result__title"><a
          href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fprothomalo.com%2Fbangladesh%2Fstory">Story</a></h2>
          <a class="result__snippet">ঢাকার দুই সিটিতে ত্রিমুখী লড়াই</a></div>'''
        with patch.object(crossReff.requests, "post", return_value=self.response(html)):
            result = crossReff._run_ddg_search("query", 3)
        self.assertEqual(result["status"], "EVIDENCE_FOUND")
        self.assertEqual(result["raw_parsed_result_count"], 1)
        self.assertEqual(result["results"][0]["domain"], "prothomalo.com")

    def test_http_200_challenge_is_not_successful_empty_search(self):
        html = "<html><body><div class='anomaly-modal'>Verify you are human CAPTCHA</div></body></html>"
        with patch.object(crossReff.requests, "post", return_value=self.response(html)):
            result = crossReff._run_ddg_search("query", 3)
        self.assertEqual(result["status"], "BLOCKED_RESPONSE")
        self.assertTrue(result["challenge_indicators"])

    def test_successful_empty_html_is_insufficient_evidence(self):
        html = "<html><body><div>No results.</div></body></html>"
        with patch.object(crossReff.requests, "post", return_value=self.response(html)):
            result = crossReff._run_ddg_search("query", 3)
        self.assertEqual(result["status"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(result["result_container_count"], 0)


if __name__ == "__main__":
    unittest.main()
