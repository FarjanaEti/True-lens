"""Regression coverage for photo-scene versus document forensic routing."""
import tempfile
from pathlib import Path
import unittest
from unittest import mock

import cv2
import numpy as np

from agent.forensic import (
    analyze_noise_and_frequency,
    analyze_ai_generation_heuristics,
    classify_image_content,
    calculate_forensics_score,
    detect_copy_move_candidates,
    detect_face_artifacts,
    run_forensics_agent,
    run_forensics_guard,
)


ROOT = Path(__file__).resolve().parents[1]


class ForensicsRoutingTests(unittest.TestCase):
    def test_forensics_guard_missing_original_fails_neutrally(self):
        result = run_forensics_guard(str(ROOT / 'does-not-exist.png'))
        self.assertFalse(result['applicable'])
        self.assertIsNone(result['prediction'])
        self.assertIn(result['module_status'], {'unavailable', 'error'})

    def _image(self, name):
        path = ROOT / name
        if not path.exists():
            self.skipTest(f"regression fixture not available: {name}")
        return str(path)

    def test_ai_flood_image_is_photo_scene_and_face_is_detected(self):
        path = self._image("images.jpeg")
        content = classify_image_content(path)
        self.assertEqual(content["content_type"], "PHOTO_SCENE")
        self.assertFalse(content["document_like"])

        faces = detect_face_artifacts(path)
        self.assertEqual(faces["module_status"], "ok")
        self.assertGreater(faces["faces_found"], 0)

        result = run_forensics_agent({
            "status": "success",
            "ready_for_next_agent": True,
            "file_path": path,
            "source_file_path": path,
            "media_type": "image",
        })
        findings = result["raw_findings"]
        self.assertEqual(findings["content_classification"]["content_type"], "PHOTO_SCENE")
        self.assertEqual(findings["face_artifacts"]["module_status"], "ok")
        self.assertEqual(findings["ai_heuristics"]["module_status"], "ok")
        self.assertNotIn("NOT_APPLICABLE", " ".join(
            findings["ai_heuristics"].get("not_applicable_checks", [])
        ))
        self.assertIn(result["evidence_strength"], {"WEAK", "MODERATE", "STRONG"})

    def test_ntv_bangla_graphic_remains_document_layout(self):
        path = self._image("chek.jpeg")
        content = classify_image_content(path)
        self.assertEqual(content["content_type"], "DOCUMENT_OR_LAYOUT")
        self.assertTrue(content["document_like"])

    def test_flat_color_low_noise_is_non_diagnostic(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "flat.png")
            image = np.full((120, 180, 3), 128, dtype=np.uint8)
            self.assertTrue(cv2.imwrite(path, image))
            noise = analyze_noise_and_frequency(path)
            flag = next(item for item in noise["diagnostic_observations"]
                        if item.startswith("LOW_NOISE_STD"))
            self.assertIn("weak, non-diagnostic", flag)
            self.assertEqual(noise["flags"], [])
            result = run_forensics_agent({
                "status": "success", "ready_for_next_agent": True,
                "file_path": path, "source_file_path": path,
                "media_type": "image", "c2pa": {},
            })
            self.assertNotEqual(result["media_authenticity"], "MANIPULATED")

    def test_one_eye_is_partial_not_clean(self):
        path = self._image("canonical_image_173dfd1761cab29e.png")
        faces = detect_face_artifacts(path)
        one_eye = any(item.get("eyes_detected") == 1 for item in faces.get("face_analyses", []))
        if not one_eye:
            self.skipTest("fixture did not reproduce one-eye detector coverage")
        self.assertEqual(faces["module_status"], "partial")
        self.assertEqual(faces["coverage_status"], "partial")
        self.assertNotIn("clean_evidence_text", faces)

    def test_gradient_orientation_metric_is_diagnostic_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "textured.png")
            image = np.random.default_rng(19).integers(
                0, 256, (180, 240, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(path, image))
            result = analyze_ai_generation_heuristics(
                path, [], {"document_like": False})
            self.assertIn(
                "strong_gradient_orientation_circular_variance",
                result["metrics"],
            )
            self.assertFalse(any("LIGHTING_DIRECTION" in flag
                                 for flag in result["flags"]))

    def test_one_eye_coverage_suppresses_symmetry_and_eye_flags(self):
        class OneEyeCascade:
            def detectMultiScale(self, *_args, **_kwargs):
                return np.array([[20, 20, 25, 15]])

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "face.png")
            image = np.random.default_rng(23).integers(
                0, 256, (160, 160, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(path, image))
            with mock.patch("agent.forensic._get_cascade", return_value=OneEyeCascade()):
                result = analyze_ai_generation_heuristics(
                    path, [[20, 20, 120, 120]], {"document_like": False})
            self.assertEqual(
                result["metrics"]["facial_geometry_coverage"],
                "INSUFFICIENT_EYE_COVERAGE",
            )
            self.assertFalse(any(flag.startswith(("FACE_OVER", "FACE_ASYMMETRY", "EYE_"))
                                 for flag in result["flags"]))

    def test_unaligned_face_and_eye_roi_measurements_are_diagnostic_only(self):
        class TwoEyeCascade:
            def detectMultiScale(self, *_args, **_kwargs):
                return np.array([[18, 22, 25, 18], [72, 20, 25, 18]])
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "face.png")
            image = np.random.default_rng(29).integers(0, 256, (160, 160, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(path, image))
            with mock.patch("agent.forensic._get_cascade", return_value=TwoEyeCascade()):
                result = analyze_ai_generation_heuristics(
                    path, [[20, 20, 120, 120]], {"document_like": False})
            self.assertFalse(any(flag.startswith(("FACE_", "EYE_", "EAR_"))
                                 for flag in result["flags"]))
            self.assertTrue(result["diagnostic_observations"])
            self.assertIn("DIAGNOSTIC_ONLY", result["metrics"]["facial_symmetry_interpretation"])

    def test_hand_count_diagnostic_does_not_reduce_screening_score(self):
        flag = "HAND_FINGER_COUNT_ANOMALY: estimated 12 protrusions"
        score, reasoning = calculate_forensics_score([flag], "image", {})
        self.assertEqual(score, 85)
        self.assertFalse(any("-5 pts" in item or "-10 pts" in item for item in reasoning))

    def test_copy_move_requires_geometrically_consistent_distinct_regions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "copy.png")
            image = np.full((500, 700), 110, dtype=np.uint8)
            patch = np.random.default_rng(31).integers(0, 256, (140, 160), dtype=np.uint8)
            image[60:200, 70:230] = patch
            image[280:420, 430:590] = patch
            self.assertTrue(cv2.imwrite(path, image))
            result = detect_copy_move_candidates(path)
            self.assertTrue(any(flag.startswith("COPY_MOVE_GEOMETRIC_CANDIDATE")
                                for flag in result["flags"]))
            self.assertGreaterEqual(result["ransac_inliers"], 12)


if __name__ == "__main__":
    unittest.main()
