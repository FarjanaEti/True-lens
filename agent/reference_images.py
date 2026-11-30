"""Persistent, reviewed reference-image storage and conservative matching.

This module performs local matching only.  A match establishes visual linkage,
not authenticity or contextual correctness.
"""

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

try:
    import imagehash

    IMAGEHASH_AVAILABLE = True
except ImportError:
    imagehash = None
    IMAGEHASH_AVAILABLE = False


DEFAULT_REFERENCE_STORE = Path(
    os.getenv(
        "TRUELENS_REFERENCE_STORE",
        Path(__file__).resolve().parents[1] / "data" / "reference_images.json",
    )
)
PHASH_CANDIDATE_DISTANCE = 8
DHASH_CANDIDATE_DISTANCE = 10
ORB_RATIO_TEST = 0.75
ORB_MIN_GOOD_MATCHES = 8
ORB_MIN_INLIERS = 6
ORB_MIN_INLIER_RATIO = 0.35


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hashes(path: str) -> dict:
    if not IMAGEHASH_AVAILABLE:
        return {}
    with Image.open(path) as image:
        normalized = image.convert("RGB")
        return {
            "phash": str(imagehash.phash(normalized)),
            "dhash": str(imagehash.dhash(normalized)),
        }


def load_reference_store(store_path=None) -> dict:
    path = Path(store_path or DEFAULT_REFERENCE_STORE)
    if not path.exists():
        return {"schema_version": 1, "references": [], "store_path": str(path)}
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "schema_version": 1,
            "references": [],
            "store_path": str(path),
            "error": f"REFERENCE_STORE_INVALID: {exc}",
        }
    references = payload.get("references", []) if isinstance(payload, dict) else []
    return {
        "schema_version": payload.get("schema_version", 1) if isinstance(payload, dict) else 1,
        "references": [item for item in references if isinstance(item, dict)],
        "store_path": str(path),
    }


def add_reference(
    image_path: str,
    source_url: str,
    publisher: str,
    verification_status: str,
    contextual_information=None,
    reference_id: str = "",
    store_path=None,
) -> dict:
    """Add a human-reviewed, legally accessible local reference image."""
    if not os.path.isfile(image_path):
        raise FileNotFoundError(image_path)
    if not source_url or not publisher or not verification_status:
        raise ValueError("source_url, publisher, and verification_status are required")
    if not IMAGEHASH_AVAILABLE:
        raise RuntimeError("ImageHash is required to create reference records")

    store = load_reference_store(store_path)
    if store.get("error"):
        raise ValueError(store["error"])
    sha256 = _sha256(image_path)
    with Image.open(image_path) as image:
        width, height = image.size
    record = {
        "reference_id": reference_id or f"ref-{sha256[:16]}",
        "source_url": source_url,
        "publisher": publisher,
        "acquisition_timestamp": datetime.now(timezone.utc).isoformat(),
        "sha256": sha256,
        **_hashes(image_path),
        "dimensions": {"width": width, "height": height},
        "verification_status": verification_status,
        "contextual_information": contextual_information or {},
        "local_path": str(Path(image_path).resolve()),
    }
    records = [item for item in store["references"] if item.get("reference_id") != record["reference_id"]]
    records.append(record)
    destination = Path(store_path or DEFAULT_REFERENCE_STORE)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": 1, "references": records}
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", delete=False, dir=destination.parent, suffix=".tmp"
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        temporary = handle.name
    os.replace(temporary, destination)
    return record


def _orb_geometric_match(candidate_path: str, reference_path: str) -> dict:
    candidate = cv2.imread(candidate_path, cv2.IMREAD_GRAYSCALE)
    reference = cv2.imread(reference_path, cv2.IMREAD_GRAYSCALE)
    if candidate is None or reference is None:
        return {"status": "NOT_CHECKED", "reason": "IMAGE_DECODE_FAILED"}
    orb = cv2.ORB_create(nfeatures=2000)
    candidate_points, candidate_desc = orb.detectAndCompute(candidate, None)
    reference_points, reference_desc = orb.detectAndCompute(reference, None)
    if candidate_desc is None or reference_desc is None:
        return {
            "status": "INSUFFICIENT_MATCH_EVIDENCE",
            "good_matches": 0,
            "inliers": 0,
            "reason": "INSUFFICIENT_ORB_FEATURES",
        }
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(candidate_desc, reference_desc, k=2)
    good = [first for first, second in pairs if first.distance < ORB_RATIO_TEST * second.distance]
    result = {"good_matches": len(good), "inliers": 0, "inlier_ratio": 0.0}
    if len(good) < ORB_MIN_GOOD_MATCHES:
        return {**result, "status": "INSUFFICIENT_MATCH_EVIDENCE", "reason": "TOO_FEW_GOOD_MATCHES"}
    source_points = np.float32([candidate_points[item.queryIdx].pt for item in good]).reshape(-1, 1, 2)
    target_points = np.float32([reference_points[item.trainIdx].pt for item in good]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(source_points, target_points, cv2.RANSAC, 5.0)
    inliers = int(mask.ravel().sum()) if mask is not None else 0
    ratio = inliers / max(len(good), 1)
    verified = inliers >= ORB_MIN_INLIERS and ratio >= ORB_MIN_INLIER_RATIO
    return {
        **result,
        "status": "GEOMETRICALLY_VERIFIED_MATCH" if verified else "INSUFFICIENT_MATCH_EVIDENCE",
        "inliers": inliers,
        "inlier_ratio": round(ratio, 3),
        "reason": "RANSAC_GEOMETRY_CONFIRMED" if verified else "RANSAC_GEOMETRY_INSUFFICIENT",
    }


def match_image(candidate_path: str, store_path=None) -> dict:
    store = load_reference_store(store_path)
    if store.get("error"):
        return {"checked": False, "verdict": "NOT_CHECKED", "reason": store["error"], "matches": []}
    records = store["references"]
    if not records:
        return {
            "checked": False,
            "verdict": "NOT_CHECKED",
            "reason": "NO_REFERENCE_DATABASE",
            "matches": [],
            "module_status": "NOT_CHECKED",
            "limitations": ["The local reference store is empty; no internet-wide search was performed."],
        }
    if not IMAGEHASH_AVAILABLE:
        return {
            "checked": False,
            "verdict": "NOT_CHECKED",
            "reason": "IMAGEHASH_NOT_INSTALLED",
            "matches": [],
            "module_status": "unavailable",
        }
    candidate_sha = _sha256(candidate_path)
    candidate_hashes = _hashes(candidate_path)
    matches = []
    for record in records:
        base = {
            "reference_id": record.get("reference_id"),
            "source_url": record.get("source_url"),
            "publisher": record.get("publisher"),
            "verification_status": record.get("verification_status"),
            "contextual_information": record.get("contextual_information", {}),
        }
        if record.get("sha256") == candidate_sha:
            matches.append({**base, "status": "EXACT_HASH_MATCH", "method": "SHA-256"})
            continue
        try:
            phash_distance = imagehash.hex_to_hash(record["phash"]) - imagehash.hex_to_hash(candidate_hashes["phash"])
            dhash_distance = imagehash.hex_to_hash(record["dhash"]) - imagehash.hex_to_hash(candidate_hashes["dhash"])
        except (KeyError, TypeError, ValueError):
            continue
        hash_candidate = phash_distance <= PHASH_CANDIDATE_DISTANCE or dhash_distance <= DHASH_CANDIDATE_DISTANCE
        reference_path = record.get("local_path")
        geometry = None
        if reference_path and os.path.isfile(reference_path):
            geometry = _orb_geometric_match(candidate_path, reference_path)
        if geometry and geometry.get("status") == "GEOMETRICALLY_VERIFIED_MATCH":
            status = "GEOMETRICALLY_VERIFIED_MATCH"
        elif hash_candidate:
            status = "NEAR_DUPLICATE_CANDIDATE"
        elif geometry and geometry.get("good_matches", 0) > 0:
            status = "INSUFFICIENT_MATCH_EVIDENCE"
        else:
            continue
        matches.append({
            **base,
            "status": status,
            "method": "pHash/dHash + ORB/RANSAC" if geometry else "pHash/dHash",
            "phash_distance": int(phash_distance),
            "dhash_distance": int(dhash_distance),
            "geometric_verification": geometry,
        })
    rank = {
        "EXACT_HASH_MATCH": 4,
        "GEOMETRICALLY_VERIFIED_MATCH": 3,
        "NEAR_DUPLICATE_CANDIDATE": 2,
        "INSUFFICIENT_MATCH_EVIDENCE": 1,
    }
    matches.sort(key=lambda item: rank.get(item["status"], 0), reverse=True)
    verdict = matches[0]["status"] if matches else "NO_MATCH"
    return {
        "checked": True,
        "verdict": verdict,
        "matches": matches,
        "module_status": "complete",
        "candidate_sha256": candidate_sha,
        "limitations": [
            "Visual linkage does not establish authenticity or correct context.",
            "A local reference store is not an internet-wide reverse-image search.",
        ],
    }


def match_regions(source_path: str, regions: list, store_path=None) -> list:
    image = cv2.imread(source_path)
    if image is None:
        return []
    output = []
    for region in regions:
        x, y, width, height = region.get("bounding_box", [0, 0, 0, 0])
        crop = image[y:y + height, x:x + width]
        if crop.size == 0:
            continue
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            crop_path = handle.name
        try:
            cv2.imwrite(crop_path, crop)
            result = match_image(crop_path, store_path=store_path)
            output.append({"region_id": region.get("region_id"), **result})
        finally:
            try:
                os.unlink(crop_path)
            except OSError:
                pass
    return output
