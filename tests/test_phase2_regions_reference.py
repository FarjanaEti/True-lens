import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from agent import forensic, reference_images


class PhotographicRegionTests(unittest.TestCase):
    def test_photo_scene_has_stable_full_image_region(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.png"
            image = np.random.default_rng(7).integers(0, 256, (120, 180, 3), dtype=np.uint8)
            cv2.imwrite(str(path), image)
            result = forensic.detect_photographic_regions(
                str(path), {"document_like": False}, source_hash="source-hash"
            )
            self.assertEqual(result["classification"], "STANDALONE_PHOTOGRAPH")
            self.assertEqual(result["regions"][0]["bounding_box"], [0, 0, 180, 120])
            self.assertEqual(result["regions"][0]["source_image_hash"], "source-hash")
            skipped = {item["module"] for item in result["regions"][0]["skipped_forensic_modules"]}
            self.assertIn("ela", skipped)

    def test_uncertain_region_is_not_run_through_photo_forensics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "layout.png"
            cv2.imwrite(str(path), np.zeros((60, 80, 3), dtype=np.uint8))
            detection = {"module_status": "complete", "regions": [{
                "region_id": "region-1", "bounding_box": [0, 0, 80, 60],
                "region_classification": "UNCERTAIN_VISUAL_REGION",
            }]}
            with mock.patch.object(forensic, "analyze_noise_and_frequency") as noise:
                result = forensic.analyze_photographic_regions(str(path), detection)
            self.assertEqual(result["regions"][0]["analysis_status"], "NOT_APPLICABLE")
            noise.assert_not_called()


@unittest.skipUnless(reference_images.IMAGEHASH_AVAILABLE, "ImageHash is not installed")
class ReferenceImageTests(unittest.TestCase):
    def _feature_image(self):
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        rng = np.random.default_rng(11)
        for _ in range(60):
            center = tuple(int(value) for value in rng.integers([10, 10], [310, 230]))
            color = tuple(int(value) for value in rng.integers(40, 255, 3))
            cv2.circle(image, center, int(rng.integers(3, 14)), color, -1)
        cv2.putText(image, "TRUE LENS", (45, 125), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        return image

    def test_registration_persists_required_metadata_and_exact_match(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "reference.png"
            store_path = Path(directory) / "store.json"
            cv2.imwrite(str(image_path), self._feature_image())
            record = reference_images.add_reference(
                str(image_path), "https://example.test/story", "Example Publisher",
                "SOURCE_REVIEWED", {"caption": "Reviewed caption"}, store_path=store_path,
            )
            persisted = json.loads(store_path.read_text(encoding="utf-8"))["references"][0]
            required = ("reference_id", "source_url", "publisher", "acquisition_timestamp",
                        "sha256", "phash", "dhash", "dimensions", "verification_status",
                        "contextual_information", "local_path")
            for field in required:
                self.assertIn(field, persisted)
            self.assertEqual(persisted["reference_id"], record["reference_id"])
            match = reference_images.match_image(str(image_path), store_path)
            self.assertEqual(match["verdict"], "EXACT_HASH_MATCH")
            self.assertEqual(match["matches"][0]["method"], "SHA-256")

    def test_orb_match_requires_ransac_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            reference_path = Path(directory) / "reference.png"
            candidate_path = Path(directory) / "candidate.png"
            original = self._feature_image()
            cv2.imwrite(str(reference_path), original)
            transform = cv2.getRotationMatrix2D((160, 120), 5.0, 0.96)
            cv2.imwrite(str(candidate_path), cv2.warpAffine(original, transform, (320, 240)))
            result = reference_images._orb_geometric_match(str(candidate_path), str(reference_path))
            self.assertEqual(result["status"], "GEOMETRICALLY_VERIFIED_MATCH")
            self.assertGreaterEqual(result["inliers"], reference_images.ORB_MIN_INLIERS)
            self.assertGreaterEqual(result["inlier_ratio"], reference_images.ORB_MIN_INLIER_RATIO)

    def test_empty_store_is_not_misreported_as_no_match(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "candidate.png"
            store_path = Path(directory) / "store.json"
            cv2.imwrite(str(image_path), self._feature_image())
            store_path.write_text('{"schema_version":1,"references":[]}', encoding="utf-8")
            result = reference_images.match_image(str(image_path), store_path)
            self.assertFalse(result["checked"])
            self.assertEqual(result["verdict"], "NOT_CHECKED")
            self.assertEqual(result["reason"], "NO_REFERENCE_DATABASE")


if __name__ == "__main__":
    unittest.main()
