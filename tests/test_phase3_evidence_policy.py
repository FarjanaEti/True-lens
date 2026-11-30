import unittest

from decision_engine import run_decision_engine


class Phase3EvidencePolicyTests(unittest.TestCase):
    def setUp(self):
        self.ingestor = {"status": "success", "ready_for_next_agent": True, "media_type": "image"}
        self.provenance = {"status": "success", "integrity_check": {"hash_mismatch": False}}
        self.forensics = {
            "status": "success", "media_authenticity": "UNCERTAIN", "confidence": 60,
            "raw_findings": {}, "all_flags": [],
        }
        self.crossref = {"status": "completed", "claims_checked": 0}

    def decide(self):
        return run_decision_engine(
            self.ingestor, self.provenance, self.forensics, self.crossref
        )

    def trusted_c2pa(self):
        self.provenance["c2pa"] = {
            "c2pa_present": True, "c2pa_valid": True,
            "applicable_verification": True, "signature_valid": True,
            "asset_binding_valid": True, "credential_trusted": True,
            "c2pa_status": "C2PA_VERIFIED", "verification_status": "VALID",
        }

    def region(self, scene_flags, *, face_status="ok", coverage="complete", face_size=120):
        return {
            "module_status": "complete",
            "regions": [{
                "region_id": "region-7", "bounding_box": [10, 20, 300, 200],
                "region_classification": "PHOTOGRAPHIC_REGION", "analysis_status": "COMPLETE",
                "forensic_findings": {
                    "face_artifacts": {
                        "module_status": face_status, "coverage_status": coverage,
                        "faces_found": 1,
                        "face_analyses": [{
                            "bounding_box": {"x": 30, "y": 20, "w": face_size, "h": face_size},
                            "eyes_detected": 2,
                        }], "flags": [],
                    },
                    "scene_texture_lighting_edges": {"module_status": "ok", "flags": scene_flags},
                    "noise_frequency": {"module_status": "ok", "flags": []},
                    "hand_artifacts": {"module_status": "ok", "flags": []},
                },
            }],
        }

    def test_trusted_valid_c2pa_is_distinct_from_crypto_only(self):
        self.trusted_c2pa()
        result = self.decide()
        self.assertEqual(result["category"], "Likely Authentic")
        self.assertEqual(result["evidence_support_scores"]["authentic"], 80)
        self.assertTrue(result["decision_state"]["credential_trusted"])

    def test_hash_continuity_and_clean_forensics_add_no_authenticity(self):
        self.provenance["hash_matches_ingestor"] = True
        self.forensics.update(media_authenticity="AUTHENTIC", explainability=[{
            "execution_state": "RAN_AND_FOUND_NOTHING", "confidence": 90,
            "result": "No anomaly", "contribution_to_score": 0,
        }])
        result = self.decide()
        self.assertEqual(result["category"], "Needs Review")
        self.assertEqual(result["evidence_support_scores"]["authentic"], 0)

    def test_single_weak_region_signal_is_screening_only(self):
        self.forensics["raw_findings"]["photographic_regions"] = self.region([
            "LIGHTING_DIRECTION_SEVERE: natural variation is possible"
        ])
        result = self.decide()
        self.assertEqual(result["evidence_support_scores"]["manipulated"], 0)
        self.assertEqual(result["category"], "Needs Review")
        self.assertTrue(result["non_decisive_screening_signals"])

    def test_correlated_face_flags_count_as_one_family(self):
        self.forensics["raw_findings"]["photographic_regions"] = self.region([
            "FACE_ASYMMETRY_ANOMALY", "EYE_CATCHLIGHT_MISMATCH"
        ])
        result = self.decide()
        self.assertEqual(result["evidence_support_scores"]["manipulated"], 0)
        self.assertEqual(result["category"], "Needs Review")

    def test_two_applicable_region_families_are_capped_non_decisive_support(self):
        self.forensics["raw_findings"]["photographic_regions"] = self.region([
            "FACE_ASYMMETRY_ANOMALY", "TEXTURE_INCONSISTENCY"
        ])
        result = self.decide()
        self.assertEqual(result["evidence_support_scores"]["manipulated"], 10)
        self.assertEqual(result["category"], "Needs Review")
        contribution = result["accepted_evidence_contributions"][0]
        self.assertEqual(contribution["region_id"], "region-7")
        self.assertEqual(contribution["coordinates"], [10, 20, 300, 200])

    def test_three_region_families_remain_screening_without_validation(self):
        self.forensics["raw_findings"]["photographic_regions"] = self.region([
            "FACE_ASYMMETRY_ANOMALY", "TEXTURE_INCONSISTENCY", "FFT_ANOMALY"
        ])
        result = self.decide()
        self.assertEqual(result["category"], "Needs Review")
        self.assertEqual(result["evidence_support_scores"]["manipulated"], 15)
        self.assertFalse(result["decision_state"]["strong_manipulation_evidence"])

    def test_unaccepted_whole_family_does_not_discard_applicable_region(self):
        self.forensics["all_flags"] = ["FACE_ASYMMETRY_ANOMALY"]
        self.forensics["raw_findings"]["photographic_regions"] = self.region([
            "FACE_ASYMMETRY_ANOMALY", "TEXTURE_INCONSISTENCY"
        ])
        result = self.decide()
        self.assertEqual(result["evidence_support_scores"]["manipulated"], 10)
        self.assertTrue(result["accepted_evidence_contributions"])

    def test_accepted_whole_family_rejects_duplicate_region_family(self):
        self.forensics.update(
            media_authenticity="MANIPULATED", confidence=90,
            all_flags=["FACE_ASYMMETRY_ANOMALY"],
        )
        self.forensics["raw_findings"]["photographic_regions"] = self.region([
            "FACE_ASYMMETRY_ANOMALY", "TEXTURE_INCONSISTENCY"
        ])
        result = self.decide()
        self.assertEqual(result["evidence_support_scores"]["manipulated"], 80)
        self.assertTrue(any(item.get("reason") == "DUPLICATES_WHOLE_IMAGE_EVIDENCE_FAMILY"
                            for item in result["non_decisive_screening_signals"]))

    def test_whole_and_distinct_region_families_can_both_contribute(self):
        self.forensics.update(
            media_authenticity="MANIPULATED", confidence=90,
            all_flags=["FACE_ASYMMETRY_ANOMALY"],
        )
        self.forensics["raw_findings"]["photographic_regions"] = self.region([
            "TEXTURE_INCONSISTENCY", "FFT_ANOMALY"
        ])
        result = self.decide()
        self.assertEqual(result["evidence_support_scores"]["manipulated"], 90)

    def test_neither_inapplicable_observation_contributes(self):
        self.forensics["all_flags"] = ["FACE_ASYMMETRY_ANOMALY"]
        self.forensics["raw_findings"]["photographic_regions"] = self.region(
            ["FACE_ASYMMETRY_ANOMALY"], face_status="partial",
            coverage="partial", face_size=24,
        )
        result = self.decide()
        self.assertEqual(result["evidence_support_scores"]["manipulated"], 0)

    def test_duplicate_families_across_crops_count_once(self):
        first = self.region(["TEXTURE_INCONSISTENCY", "FFT_ANOMALY"])
        second = self.region(["TEXTURE_INCONSISTENCY", "FFT_ANOMALY"])["regions"][0]
        second.update(region_id="region-8", bounding_box=[400, 20, 300, 200])
        first["regions"].append(second)
        self.forensics["raw_findings"]["photographic_regions"] = first
        result = self.decide()
        self.assertEqual(result["evidence_support_scores"]["manipulated"], 10)

    def test_correlated_face_findings_remain_one_family(self):
        self.forensics["raw_findings"]["photographic_regions"] = self.region([
            "FACE_ASYMMETRY_ANOMALY", "EYE_COLOR_MISMATCH",
            "EYE_CATCHLIGHT_MISMATCH",
        ])
        result = self.decide()
        self.assertEqual(result["evidence_support_scores"]["manipulated"], 0)

    def test_small_face_and_partial_coverage_reject_face_family(self):
        self.forensics["raw_findings"]["photographic_regions"] = self.region(
            ["FACE_ASYMMETRY_ANOMALY"], face_status="partial",
            coverage="partial", face_size=24,
        )
        result = self.decide()
        self.assertEqual(result["evidence_support_scores"]["manipulated"], 0)
        self.assertTrue(any(item.get("reason") == "SMALL_PARTIAL_OR_MULTI_SUBJECT_FACE_COVERAGE"
                            for item in result["non_decisive_screening_signals"]))

    def test_whole_image_and_region_family_are_not_double_counted(self):
        self.forensics["all_flags"] = ["TEXTURE_INCONSISTENCY"]
        self.forensics["raw_findings"]["photographic_regions"] = self.region([
            "TEXTURE_INCONSISTENCY", "FACE_ASYMMETRY_ANOMALY"
        ])
        result = self.decide()
        self.assertEqual(result["evidence_support_scores"]["manipulated"], 10)
        self.assertFalse(any(item.get("reason") == "DUPLICATES_WHOLE_IMAGE_EVIDENCE_FAMILY"
                             for item in result["non_decisive_screening_signals"]))

    def test_composite_face_geometry_remains_screening_only(self):
        analysis = self.region(["FACE_ASYMMETRY_ANOMALY", "LIGHTING_DIRECTION_SEVERE"])
        analysis["classification"] = "COMPOSITE_WITH_PHOTOGRAPHIC_REGIONS"
        self.forensics["raw_findings"]["photographic_regions"] = analysis
        result = self.decide()
        self.assertEqual(result["evidence_support_scores"]["manipulated"], 0)
        self.assertTrue(any(
            item.get("reason") == "COMPOSITE_SCREENSHOT_FACE_HEURISTIC_SCREENING_ONLY"
            for item in result["non_decisive_screening_signals"]
        ))

    def test_missing_external_evidence_and_reference_match_are_neutral(self):
        self.crossref.update(
            modules={"external_verification": "SEARCH_FAILED", "visual_similarity": "complete"},
            visual_similarity={"checked": True, "verdict": "GEOMETRICALLY_VERIFIED_MATCH",
                               "matches": [{"reference_id": "ref-1"}]},
            image_matches=[{"verdict": "NEAR_DUPLICATE_FOUND"}],
        )
        result = self.decide()
        self.assertEqual(result["evidence_support_scores"], {
            "authentic": 0, "manipulated": 0, "misleading_context": 0,
        })
        self.assertEqual(result["category"], "Needs Review")
        self.assertTrue(result["decision_state"]["source_image_match"])

    def test_support_scores_are_independent_not_forced_to_sum_100(self):
        self.trusted_c2pa()
        self.forensics.update(media_authenticity="MANIPULATED", confidence=90)
        result = self.decide()
        self.assertEqual(result["evidence_support_scores"]["authentic"], 80)
        self.assertEqual(result["evidence_support_scores"]["manipulated"], 80)
        self.assertEqual(sum(result["evidence_support_scores"].values()), 160)
        self.assertEqual(result["category"], "Likely Manipulated")


if __name__ == "__main__":
    unittest.main()
