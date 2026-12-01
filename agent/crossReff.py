from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import cv2
import numpy as np
import requests
from urllib.parse import parse_qs, unquote, urlparse
from difflib import SequenceMatcher
from datetime import datetime, timezone
import time
import logging
import string
import json
import re
import os
import shutil
import unicodedata
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

from agent.reference_images import match_image, match_regions

# !apt install - y tesseract-ocr ffmpeg
# !pip install pytesseract Pillow requests openai-whisper imagehash
# !pip install google-api-python-client  # for Google Fact Check API
# # INSTALL (run this cell first in Colab/Kaggle):
# !apt install - y ffmpeg
# !pip install opencv-python-headless numpy Pillow scipy librosa
# !pip install torch torchvision torchaudio - -index-url https: // download.pytorch.org/whl/cu118


_LEGACY_PROVENANCE_JSON = r"""
 {
  "status": "success",
  "processed_at": "2026-08-28T17:31:33.470721",
  "agent": "provenance",
  "file_path": "/content/canonical_image.png",
  "file_hash": "9cfaa42b90fa4ca4171124b63dc2b5582f4200813c7001f7d51ec3417a695187",
  "metadata": {
    "raw": {
      "_xmp_detected": false,
      "_iptc_detected": false
    },
    "flags": [
      "NO_EXIF: Image has no EXIF data at all",
      "NO_THUMBNAIL: No embedded EXIF thumbnail found"
    ]
  },
  "c2pa": {
    "c2pa_present": false,
    "c2pa_valid": false,
    "c2pa_status": "NO_C2PA",
    "c2pa_issuer": null,
    "c2pa_timestamp": null,
    "c2pa_claims": [],
    "note": "No C2PA manifest found."
  },
  "hash_lookup": {
    "hash_match": false,
    "verdict": "NOT_CHECKED",
    "source": null,
    "detail": "External hash database lookup is not implemented in this build",
    "source_layer": "external"
  },
  "provenance_score": 45,
  "provenance_confidence": "LOW",
  "provenance_reasoning": [
    "NO_C2PA:No C2PA Content Credentials were found.This is only a weak negative signal because most online videoscurrently do not contain C2PA manifests.",
    "HASH_UNKNOWN: No prior record in internal database (external lookup not implemented)",
    "HASH_INTEGRITY_OK: Recomputed hash matches Ingestor Agent's reported hash",
    "METADATA_FLAG [LOW_CONFIDENCE]: NO_EXIF: Image has no EXIF data at all",
    "METADATA_FLAG [LOW_CONFIDENCE]: NO_THUMBNAIL: No embedded EXIF thumbnail found",
    "METADATA_PENALTY_APPLIED: -2 (capped at -25)"
  ],
  "chain_of_custody_established": false,
  "metadata_summary": {
    "media_type": "image",
    "software_or_encoder": null,
    "camera_make": null,
    "camera_model": null,
    "resolution": null,
    "codec": null,
    "container_format": null,
    "duration_seconds": null,
    "extraction_method": "exif/exifread",
    "total_flags_raised": 2
  },
  "confidence_breakdown": {
    "HIGH_CONFIDENCE": [],
    "MEDIUM_CONFIDENCE": [],
    "LOW_CONFIDENCE": [
      "NO_EXIF: Image has no EXIF data at all",
      "NO_THUMBNAIL: No embedded EXIF thumbnail found"
    ]
  },
  "integrity_check": {
    "recomputed_hash": "9cfaa42b90fa4ca4171124b63dc2b5582f4200813c7001f7d51ec3417a695187",
    "ingestor_reported_hash": "9cfaa42b90fa4ca4171124b63dc2b5582f4200813c7001f7d51ec3417a695187",
    "hash_mismatch": false
  },
  "hash_recomputed": "9cfaa42b90fa4ca4171124b63dc2b5582f4200813c7001f7d51ec3417a695187",
  "hash_matches_ingestor": true,
  "analysis_notes": [
    "External hash database lookup is a placeholder in this build \u2014 only the internal demo lookup table was actually queried."
  ],
  "ready_for_next_agent": true
}
"""

_LEGACY_FORENSICS_JSON = r"""
 {
  "status": "success",
  "processed_at": "2026-08-28T17:32:48.727380",
  "agent": "forensics",
  "file_path": "/content/canonical_image.png",
  "media_type": "image",
  "media_authenticity": "UNCERTAIN",
  "confidence": 85,
  "forensics_score": 50,
  "evidence": [
    "HIGH_ELA_MEAN: Average error level is 17.3 \u2014 suggests compression history mismatch",
    "No GAN fingerprints or frequency-domain anomalies detected",
    "No face could be located in this image by any detector in the fallback chain (YuNet DNN, Haar primary/secondary, skin-tone heuristic) \u2014 face-artifact analysis could not be performed. This does not confirm the image is clean; it means this module has no opinion.",
    "LIGHTING_DIRECTION_SEVERE: circ_var=0.98 \u2014 near-maximal directional inconsistency, well beyond normal single-light-source photography; strong indicator of synthetic/composited lighting",
    "No hand region found, or estimated finger count was plausible"
  ],
  "recommended_next_step": "SEND_TO_CROSS_REFERENCE",
  "explainability": [
    {
      "feature_checked": "Error Level Analysis (compression consistency)",
      "result": "HIGH_ELA_MEAN: Average error level is 17.3 \u2014 suggests compression history mismatch",
      "confidence": 70,
      "contribution_to_score": -10
    },
    {
      "feature_checked": "Noise & frequency-domain analysis",
      "result": "No GAN fingerprints or frequency-domain anomalies detected",
      "confidence": 85,
      "contribution_to_score": 0
    },
    {
      "feature_checked": "Face artifact / deepfake detector",
      "result": "No face could be located in this image by any detector in the fallback chain (YuNet DNN, Haar primary/secondary, skin-tone heuristic) \u2014 face-artifact analysis could not be performed. This does not confirm the image is clean; it means this module has no opinion.",
      "confidence": 15,
      "contribution_to_score": 0
    },
    {
      "feature_checked": "AI-generation heuristics (symmetry, eyes, ears, edges, texture, lighting)",
      "result": "LIGHTING_DIRECTION_SEVERE: circ_var=0.98 \u2014 near-maximal directional inconsistency, well beyond normal single-light-source photography; strong indicator of synthetic/composited lighting",
      "confidence": 90,
      "contribution_to_score": -20
    },
    {
      "feature_checked": "Hand/finger artifact heuristic",
      "result": "No hand region found, or estimated finger count was plausible",
      "confidence": 85,
      "contribution_to_score": 0
    }
  ],
  "analysis_limitations": [
    "Hand/finger artifact heuristic: NO_HAND_REGION_DETECTED: Hand-shaped region(s) found but too small/degenerate to analyze reliably \u2014 treated as informational, not evidence",
    "This agent uses heuristic and signal-based forensic techniques (compression analysis, pixel statistics, YuNet DNN + Haar-cascade face detection, classical CV symmetry/texture/lighting checks, spectral audio features) rather than trained deep-learning manipulation classifiers. Results should be treated as screening-level evidence, combined with cross-referencing, and not relied upon in isolation for high-stakes decisions."
  ],
  "score_reasoning": [
    "MODERATE_FLAG: HIGH_ELA_MEAN: Average error level is 17.3 \u2014 suggests compression history mismatch (-10 pts)",
    "CRITICAL_FLAG: LIGHTING_DIRECTION_SEVERE: circ_var=0.98 \u2014 near-maximal directional inconsistency, well beyond normal single-light-source photography; strong indicator of synthetic/composited lighting (-20 pts \u2014 high-reliability indicator)",
    "CORROBORATION_BONUS: 2 independent evidence dimensions show real findings (compression, structural_texture) (-5 pts, single bounded application)"
  ],
  "raw_findings": {
    "ela": {
      "ela_max": 250,
      "ela_mean": 17.324,
      "suspicious_region_percent": 4.17,
      "flags": [
        "HIGH_ELA_MEAN: Average error level is 17.3 \u2014 suggests compression history mismatch"
      ],
      "module_status": "ok",
      "clean_evidence_text": "Source format is PNG, which has no prior lossy-compression history for ELA to analyze against. A 'clean' ELA reading here is NOT evidence of authenticity \u2014 this module has no opinion on this file.",
      "clean_evidence_confidence": 10,
      "ela_module_applicable": false
    },
    "noise_frequency": {
      "noise_std": 29.134,
      "noise_mean": 21.431,
      "fft_freq_ratio": 1.21,
      "flags": [],
      "module_status": "ok"
    },
    "face_artifacts": {
      "faces_found": 0,
      "face_boxes": [],
      "detection_method": "none",
      "detection_confidence": "none",
      "clean_evidence_text": "No face could be located in this image by any detector in the fallback chain (YuNet DNN, Haar primary/secondary, skin-tone heuristic) \u2014 face-artifact analysis could not be performed. This does not confirm the image is clean; it means this module has no opinion.",
      "clean_evidence_confidence": 15,
      "flags": [],
      "module_status": "ok"
    },
    "ai_heuristics": {
      "metrics": {
        "edge_density_std": 0.0656,
        "texture_coefficient_of_variation": 0.53,
        "lighting_direction_circular_variance": 0.982
      },
      "flags": [
        "LIGHTING_DIRECTION_SEVERE: circ_var=0.98 \u2014 near-maximal directional inconsistency, well beyond normal single-light-source photography; strong indicator of synthetic/composited lighting"
      ],
      "module_status": "ok"
    },
    "hand_artifacts": {
      "hand_region_found": false,
      "regions_analyzed": 1,
      "estimated_finger_count": null,
      "region_results": [
        {
          "region_index": 1,
          "analyzable": false,
          "estimated_finger_count": null
        }
      ],
      "flags": [
        "NO_HAND_REGION_DETECTED: Hand-shaped region(s) found but too small/degenerate to analyze reliably \u2014 treated as informational, not evidence"
      ],
      "module_status": "ok"
    }
  },
  "all_flags": [
    "HIGH_ELA_MEAN: Average error level is 17.3 \u2014 suggests compression history mismatch",
    "LIGHTING_DIRECTION_SEVERE: circ_var=0.98 \u2014 near-maximal directional inconsistency, well beyond normal single-light-source photography; strong indicator of synthetic/composited lighting",
    "NO_HAND_REGION_DETECTED: Hand-shaped region(s) found but too small/degenerate to analyze reliably \u2014 treated as informational, not evidence"
  ],
  "total_flags_found": 3,
  "ready_for_next_agent": true
}
"""


# ============================================================
# OPTIONAL DEPENDENCIES
# ============================================================

try:
    from bs4 import BeautifulSoup

    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False
    print("WARNING: beautifulsoup4 not installed. Trusted web search unavailable.")


try:
    import pytesseract

    if shutil.which("tesseract") is None:
        windows_tesseract = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.path.exists(windows_tesseract):
            pytesseract.pytesseract.tesseract_cmd = windows_tesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    print("WARNING: pytesseract not installed. OCR unavailable.")


try:
    import whisper

    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    print("WARNING: whisper not installed. Audio transcription unavailable.")


try:
    import spacy

    try:
        _NLP = spacy.load("en_core_web_sm")
        SPACY_AVAILABLE = True
    except OSError:
        _NLP = None
        SPACY_AVAILABLE = False
        print(
            "WARNING: spaCy installed but en_core_web_sm is missing. "
            "Falling back to regex entity extraction."
        )

except ImportError:
    spacy = None
    _NLP = None
    SPACY_AVAILABLE = False
    print("WARNING: spaCy not installed — " "falling back to regex entity extraction.")


# PATCH: perceptual hashing for visual similarity module (see below)
try:
    import imagehash

    IMAGEHASH_AVAILABLE = True
except ImportError:
    IMAGEHASH_AVAILABLE = False
    print("WARNING: imagehash not installed. Visual similarity check unavailable.")


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO, format="[%(asctime)s] [CROSSREF] %(message)s", datefmt="%H:%M:%S"
)

log = logging.getLogger(__name__)


def _coerce_agent_dict(value, boundary_name: str) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{boundary_name} must be a dict or valid JSON object: {exc}") from exc
        if isinstance(decoded, dict):
            return decoded
    raise TypeError(f"{boundary_name} must be a dictionary")


# ============================================================
# CONFIGURATION
# ============================================================

def _load_environment_file() -> str:
    """Load an optional local .env before provider configuration is read."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return "process_environment"
    load_dotenv(override=False)
    return "process_environment_and_dotenv"


ENVIRONMENT_SOURCE = _load_environment_file()
GOOGLE_FACTCHECK_API_KEY = os.getenv("GOOGLE_FACTCHECK_API_KEY", "").strip()
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "").strip()

# Explicit trusted domains.
# Avoid using generic "gov" because it can match unrelated domains.
TRUSTED_DOMAINS = [
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "afp.com",
    "factcheck.afp.com",
    "politifact.com",
    "snopes.com",
    "factcheck.org",
    "who.int",
    "un.org",
    "nasa.gov",
    "cdc.gov",
    "fema.gov",
    "gov.uk",
    "gov.bd",
    "prothomalo.com",
    "bdnews24.com",
    "thedailystar.net",
    "dhakatribune.com",
    "banglatribune.com",
    "jugantor.com",
    "kalerkantho.com",
    "somoynews.tv",
    # Official publisher domains are eligible only after publisher detection;
    # appearing here never makes a logo or search hit authentic.
    "ntvbd.com",
]

# Source discovery, not a trust verdict. New publishers can be added without
# changing claim verification or the Decision Engine policy.
PUBLISHER_CATALOG = {
    "ntv": {"name": "NTV Bangladesh", "domain": "ntvbd.com", "aliases": ("ntv", "ntv news", "এনটিভি")},
    "prothomalo": {
        "name": "Prothom Alo", "domain": "prothomalo.com",
        "aliases": ("prothomalo.com", "prothom alo", "প্রথম আলো"),
    },
}

MAX_CLAIMS = 5
MAX_SEARCH_QUERIES_PER_CLAIM = 4
MAX_RESULTS_PER_QUERY = 3

# PATCH (DDG CIRCUIT BREAKER): timeout split into (connect, read) instead
# of one flat 10s value — a dead/unreachable host now fails on the connect
# phase in ~4s instead of waiting the full 10s every single time.
REQUEST_TIMEOUT = (2, 4)

# Query trusted domains in small groups instead of issuing one sequential
# request per domain. All domains remain eligible, but an evidence lookup now
# needs at most two DDG requests rather than fourteen.
TRUSTED_DOMAIN_GROUP_SIZE = 7

# PATCH: known-image hash database for visual similarity lookup.
# {phash_hex: {"label": str, "source": str, "context": str}}
# Empty until you populate it — see check_visual_similarity() below for how
# it's used and how to start building this up over time (e.g. by logging
# every processed image's pHash regardless of match/no-match).
KNOWN_IMAGE_HASH_DB = {}
VISUAL_SIMILARITY_MAX_DISTANCE = 8  # 64-bit pHash; ~32 is random-chance distance


# ============================================================
# PATCH (DDG CIRCUIT BREAKER)
#
# WHY: with no circuit breaker, a single blocked/unreachable network turns
# into a near-total hang: search_trusted_sources() tries all 14
# TRUSTED_DOMAINS, and verify_claims() calls that once per query (up to 5)
# per claim (up to 5) — worst case ~350 sequential timeout requests before
# the run ever finishes. This is exactly what happened on the video test:
# html.duckduckgo.com was unreachable and the run had to be killed manually.
#
# This adds a session-level breaker: after a small number of consecutive
# CONNECTION-level failures (timeouts, connection refused/reset — NOT
# normal "zero results" responses), it stops attempting further DDG calls
# entirely for a cooldown period, logs ONE clear message instead of
# repeating the same warning dozens of times, and lets the rest of the run
# finish fast using whatever other evidence sources are configured.
# ============================================================

# trip after this many connection-level failures in a row
_DDG_MAX_CONSECUTIVE_FAILURES = 2
# after tripping, don't retry DDG at all for this long
_DDG_CIRCUIT_COOLDOWN_SECONDS = 300

_ddg_consecutive_failures = 0
_ddg_circuit_open = False
_ddg_circuit_opened_at = None


def _ddg_circuit_is_open() -> bool:
    """True if the circuit breaker has tripped and DDG calls should be
    skipped entirely. Auto-resets after the cooldown, in case the network
    issue was transient (e.g. a temporary rate limit)."""
    global _ddg_circuit_open, _ddg_circuit_opened_at, _ddg_consecutive_failures

    if not _ddg_circuit_open:
        return False

    if (
        _ddg_circuit_opened_at
        and (time.time() - _ddg_circuit_opened_at) > _DDG_CIRCUIT_COOLDOWN_SECONDS
    ):
        log.info(
            "DDG circuit breaker cooldown elapsed — will retry DuckDuckGo search.")
        _ddg_circuit_open = False
        _ddg_consecutive_failures = 0
        _ddg_circuit_opened_at = None
        return False

    return True


def _ddg_record_failure(reason: str):
    global _ddg_consecutive_failures, _ddg_circuit_open, _ddg_circuit_opened_at

    _ddg_consecutive_failures += 1

    if _ddg_consecutive_failures >= _DDG_MAX_CONSECUTIVE_FAILURES and not _ddg_circuit_open:
        _ddg_circuit_open = True
        _ddg_circuit_opened_at = time.time()
        log.warning(
            f"DDG_CIRCUIT_BREAKER_TRIPPED: {_ddg_consecutive_failures} consecutive connection failures "
            f"to html.duckduckgo.com (last: {reason}). This looks like DuckDuckGo is unreachable from this "
            f"environment (common on Colab IP ranges), not an intermittent issue. Skipping all further "
            f"DuckDuckGo searches for the next {_DDG_CIRCUIT_COOLDOWN_SECONDS}s rather than retrying "
            f"per-domain, per-query, per-claim. Trusted-source web search will report no results for the "
            f"rest of this run unless Google Fact Check / News API keys are configured as alternate sources."
        )


def _ddg_record_success():
    global _ddg_consecutive_failures
    _ddg_consecutive_failures = 0


# ============================================================
# STEP 0 — FORENSIC CIRCUIT BREAKER
# ============================================================


def should_skip_cross_reference(forensics_output):
    """
    Cross-Reference is skipped ONLY when Forensics has
    sufficiently high-confidence evidence of manipulation.

    Routing policy:

        HIGH-CONFIDENCE MANIPULATED / AI_GENERATED
            -> skip Cross-Reference

        AUTHENTIC
            -> Cross-Reference

        UNCERTAIN
            -> Cross-Reference

        LOW-CONFIDENCE MANIPULATED
            -> Cross-Reference
    """

    if not isinstance(forensics_output, dict):
        return False, "FORENSICS_INVALID_INPUT"

    classification = (
        forensics_output.get("classification")
        or forensics_output.get("media_authenticity")
        or "UNCERTAIN"
    )

    classification = str(classification).upper().strip()

    raw_confidence = forensics_output.get("confidence", 0)

    try:
        confidence = float(raw_confidence)
    except (TypeError, ValueError):
        confidence = 0.0

    # Support both 0-1 and 0-100 confidence formats.
    if 0.0 <= confidence <= 1.0:
        confidence *= 100.0

    manipulated_states = {
        "MANIPULATED",
        "AI_GENERATED",
        "FAKE",
        "AI-GENERATED",
        "MANIPULATED_MEDIA",
    }

    if classification in manipulated_states and confidence >= 85:
        return (
            True,
            ("FORENSICS_HIGH_CONFIDENCE_MANIPULATION: " f"{classification} ({confidence:.1f}%)"),
        )

    return (False, ("FORENSICS_REQUIRES_CROSSREF: " f"{classification} ({confidence:.1f}%)"))


# ============================================================
# MEDIA TYPE
# ============================================================


def detect_media_type(file_path: str) -> str:

    if not file_path:
        return "unknown"

    ext = os.path.splitext(file_path)[1].lower()

    if ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"):
        return "image"

    if ext in (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"):
        return "video"

    return "unknown"


# ============================================================
# PATCH: VISUAL SIMILARITY MODULE
#
# WHY: every other module in this agent is gated on text (OCR overlay text
# or a spoken transcript). A bare photo with no caption and no on-screen
# text — like the flood-water test image — makes every downstream step a
# no-op: extract_claims() returns [], verify_claims() has nothing to check,
# and the agent's only output is a single NO_FACTUAL_CLAIM_EXTRACTED flag.
# That's a real coverage gap, not a correct "nothing to report" — reverse-
# image/perceptual-hash matching is a completely independent evidence type
# that doesn't need any text at all: "has this exact or near-identical
# image appeared online before, and under what story/date/context?" is
# often the single most useful cross-reference check for photo-only content
# (misattributed old disaster photos being the classic case).
#
# This ships as a real, callable module using a local perceptual-hash
# database. It returns NOT_CHECKED / NO_MATCH honestly rather than faking
# a result, and is written so wiring in a real external reverse-image API
# (Google Vision, TinEye, PimEyes, etc.) later is a drop-in replacement of
# the lookup step, not a redesign.
# ============================================================


def compute_perceptual_hashes(image_path: str) -> dict:
    """
    Compute perceptual hashes for one image.

    A valid hash may legitimately be all-zero for a perfectly uniform
    image, but an all-zero hash on the first video frame is commonly
    caused by a black/blank opening frame. The caller therefore validates
    the hashes before using them for visual matching.
    """
    if not IMAGEHASH_AVAILABLE:
        return {"error": "imagehash not installed"}

    with Image.open(image_path) as im:
        im = im.convert("RGB")

        hashes = {
            "phash": str(imagehash.phash(im)),
            "dhash": str(imagehash.dhash(im)),
            "average_hash": str(imagehash.average_hash(im)),
        }

    return hashes


def _hashes_are_degenerate(hashes: dict) -> bool:
    """Return True when every computed hash is all zeros."""
    if not hashes:
        return True

    return all(
        str(hashes.get(name, "")).lower() in {"0000000000000000", "0" * 16}
        for name in ("phash", "dhash", "average_hash")
    )


def _extract_hash_candidate_frames(video_path: str, max_candidates: int = 8) -> list:
    """
    Extract several evenly spaced frames instead of blindly hashing frame 0.
    This avoids using a black/blank opening frame as the representative hash.
    """
    frames = []

    try:
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            return frames

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= 0:
            cap.release()
            return frames

        positions = sorted(
            set(int(total_frames * i / max_candidates)
                for i in range(max_candidates))
        )

        for position in positions:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(position, total_frames - 1))

            ret, frame = cap.read()

            if not ret or frame is None:
                continue

            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(rgb))
            except Exception:
                continue

        cap.release()

    except Exception as e:
        log.warning(f"Hash candidate frame extraction failed: {e}")

    return frames


def check_visual_similarity(
    file_path: str,
    media_type: str,
    known_hash_db: dict = None,
    max_distance: int = VISUAL_SIMILARITY_MAX_DISTANCE,
) -> dict:
    """
    Independent visual-similarity check.

    For images, hash the supplied image.
    For videos, sample several frames and choose the first non-degenerate
    frame hash. A blank first frame must never be silently reported as the
    meaningful visual hash.

    IMPORTANT:
      NOT_CHECKED means no database exists.
      NO_MATCH means a populated database was actually checked.
      MODULE_UNAVAILABLE / error means the module could not complete.
    """
    log.info("Running visual similarity (perceptual hash) check...")

    if not known_hash_db:
        return {
            "checked": False,
            "verdict": "NOT_CHECKED",
            "flags": [
                "VISUAL_SIMILARITY_NO_DATABASE: No known-image database is populated; "
                "hashing was skipped and this result has no evidentiary weight."
            ],
            "module_status": "NOT_CHECKED",
            "reason": "NO_REFERENCE_DATABASE",
        }

    if not IMAGEHASH_AVAILABLE:
        return {
            "checked": False,
            "verdict": "MODULE_UNAVAILABLE",
            "flags": ["IMAGEHASH_NOT_INSTALLED: " "Visual similarity check skipped"],
            "module_status": "unavailable",
        }

    try:
        candidate_hashes = []

        if media_type == "image":
            hashes = compute_perceptual_hashes(file_path)

            if "error" in hashes:
                return {
                    "checked": False,
                    "verdict": "MODULE_UNAVAILABLE",
                    "flags": [f"VISUAL_SIMILARITY_ERROR: {hashes['error']}"],
                    "module_status": "error",
                }

            candidate_hashes.append(
                {"hashes": hashes, "frame_index": None,
                    "selection_reason": "SOURCE_IMAGE"}
            )

        elif media_type == "video":
            frames = _extract_hash_candidate_frames(
                file_path, max_candidates=8)

            if not frames:
                return {
                    "checked": False,
                    "verdict": "NOT_CHECKED",
                    "flags": [
                        "VISUAL_SIMILARITY_NO_FRAME: "
                        "Could not extract a usable frame from video for hashing"
                    ],
                    "module_status": "error",
                }

            for index, frame in enumerate(frames):
                temp_path = f"{file_path}._hash_frame_{index}.jpg"

                try:
                    frame.save(temp_path, "JPEG", quality=90)

                    hashes = compute_perceptual_hashes(temp_path)

                    candidate_hashes.append(
                        {
                            "hashes": hashes,
                            "frame_index": index,
                            "selection_reason": (
                                "FIRST_NON_DEGENERATE_FRAME"
                                if not _hashes_are_degenerate(hashes)
                                else "DEGENERATE_FRAME"
                            ),
                        }
                    )

                finally:
                    if os.path.exists(temp_path):
                        try:
                            os.remove(temp_path)
                        except OSError:
                            pass

            non_degenerate = [
                item for item in candidate_hashes if not _hashes_are_degenerate(item["hashes"])
            ]

            if non_degenerate:
                selected = non_degenerate[0]
            else:
                return {
                    "checked": False,
                    "verdict": "NOT_CHECKED",
                    "computed_hashes": (candidate_hashes[0]["hashes"] if candidate_hashes else {}),
                    "flags": [
                        "VISUAL_SIMILARITY_DEGENERATE_FRAMES: "
                        "All sampled video frames produced "
                        "degenerate all-zero perceptual hashes; "
                        "visual similarity was not scored."
                    ],
                    "module_status": "ok",
                }

            hashes = selected["hashes"]
            selected_frame_index = selected["frame_index"]
            selection_reason = selected["selection_reason"]

        else:
            return {
                "checked": False,
                "verdict": "MODULE_UNAVAILABLE",
                "flags": ["VISUAL_SIMILARITY_UNSUPPORTED_MEDIA_TYPE"],
                "module_status": "unavailable",
            }

        if not known_hash_db:
            return {
                "checked": True,
                "verdict": "NOT_CHECKED",
                "computed_hashes": hashes,
                "sampled_frame_index": (selected_frame_index if media_type == "video" else None),
                "selection_reason": (selection_reason if media_type == "video" else "SOURCE_IMAGE"),
                "flags": [
                    "VISUAL_SIMILARITY_NO_DATABASE: "
                    "Perceptual hash was computed but no known-image "
                    "database is populated yet. This is NOT_CHECKED, "
                    "not a clean/no-match result."
                ],
                "module_status": "ok",
            }

        query = imagehash.hex_to_hash(hashes["phash"])

        best_match = None
        best_dist = 999

        for known_hex, meta in known_hash_db.items():
            try:
                known_hash = imagehash.hex_to_hash(known_hex)
                dist = query - known_hash

                if dist < best_dist:
                    best_dist = dist
                    best_match = meta

            except Exception:
                continue

        if best_match is not None and best_dist <= max_distance:
            return {
                "checked": True,
                "verdict": "NEAR_DUPLICATE_FOUND",
                "match_distance": int(best_dist),
                "match_info": best_match,
                "computed_hashes": hashes,
                "sampled_frame_index": (selected_frame_index if media_type == "video" else None),
                "selection_reason": (selection_reason if media_type == "video" else "SOURCE_IMAGE"),
                "flags": [
                    "VISUAL_SIMILARITY_MATCH: "
                    "Near-duplicate found in known-image database "
                    f"(hash distance={best_dist}, "
                    f"threshold={max_distance})."
                ],
                "module_status": "ok",
            }

        return {
            "checked": True,
            "verdict": "NO_MATCH",
            "computed_hashes": hashes,
            "sampled_frame_index": (selected_frame_index if media_type == "video" else None),
            "selection_reason": (selection_reason if media_type == "video" else "SOURCE_IMAGE"),
            "flags": [],
            "module_status": "ok",
        }

    except Exception as e:
        log.warning(f"Visual similarity check failed: {e}")

        return {
            "checked": False,
            "verdict": "MODULE_UNAVAILABLE",
            "flags": [f"VISUAL_SIMILARITY_ERROR: {str(e)}"],
            "module_status": "error",
        }


# ============================================================
# FRAME EXTRACTION
# ============================================================


def extract_key_frames(video_path: str, num_frames: int = 8) -> list:

    log.info(f"Extracting up to {num_frames} key frames for OCR...")

    frames = []

    try:
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            log.warning("Could not open video for frame extraction.")
            return frames

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= 0:
            cap.release()
            return frames

        interval = max(1, total_frames // max(1, num_frames))

        for i in range(num_frames):

            cap.set(cv2.CAP_PROP_POS_FRAMES, min(
                i * interval, total_frames - 1))

            ret, frame = cap.read()

            if not ret or frame is None:
                continue

            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                frames.append(Image.fromarray(rgb))

            except Exception as frame_error:
                log.warning(f"Frame conversion failed: {frame_error}")

        cap.release()

    except Exception as e:
        log.warning(f"Frame extraction failed: {e}")

    return frames


# ============================================================
# OCR
# ============================================================


def _detect_text_regions(image, max_regions: int = 8) -> list:
    """Return bounded, reading-order text crops using inexpensive morphology."""
    rgb = image.convert("RGB")
    gray = cv2.cvtColor(__import__("numpy").array(rgb), cv2.COLOR_RGB2GRAY)
    # A wide kernel joins glyphs into lines without merging whole columns.
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, gray.shape[1] // 60), 3))
    joined = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    candidates = []
    image_area = gray.shape[0] * gray.shape[1]
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if w < 60 or h < 10 or area < image_area * .00035 or area > image_area * .45:
            continue
        pad = max(4, int(h * .18))
        box = (max(0, x-pad), max(0, y-pad), min(rgb.width, x+w+pad), min(rgb.height, y+h+pad))
        candidates.append((area, y, x, box))
    # Prefer meaningful large regions, then restore reading order.
    chosen = sorted(candidates, reverse=True)[:max_regions]
    chosen.sort(key=lambda item: (item[1], item[2]))
    return [(f"text_region_{index+1}", rgb.crop(item[3])) for index, item in enumerate(chosen)]


def _prepare_image_ocr_variants(file_path: str, layout_aware: bool = True) -> list:
    """Build conservative OCR variants without modifying the source image."""
    with Image.open(file_path) as source:
        original = ImageOps.exif_transpose(source).convert("RGB")
        base = original
        longest = max(original.size)
        if longest < 1600:
            scale = min(2.0, 1600 / max(longest, 1))
            base = base.resize(
                (max(1, int(base.width * scale)),
                 max(1, int(base.height * scale))),
                Image.Resampling.LANCZOS,
            )

    gray = ImageOps.grayscale(base)
    contrast = ImageEnhance.Contrast(ImageOps.autocontrast(gray)).enhance(1.5)
    denoised = contrast.filter(ImageFilter.MedianFilter(size=3))
    cv_gray = cv2.cvtColor(cv2.imread(file_path), cv2.COLOR_BGR2GRAY)
    if max(cv_gray.shape) < 1600:
        scale = min(2.0, 1600 / max(cv_gray.shape))
        cv_gray = cv2.resize(cv_gray, None, fx=scale,
                             fy=scale, interpolation=cv2.INTER_CUBIC)
    adaptive = cv2.adaptiveThreshold(
        cv_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )
    color_source = cv2.imread(file_path)
    if max(color_source.shape[:2]) < 1600:
        scale = min(2.0, 1600 / max(color_source.shape[:2]))
        color_source = cv2.resize(
            color_source, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )
    hsv = cv2.cvtColor(color_source, cv2.COLOR_BGR2HSV)
    # Preserve saturated overlay text (red FALSE/disclosure labels, coloured
    # captions) that can disappear in grayscale against a similar-luminance
    # background. This is a general OCR pass, not an image-specific crop.
    chromatic = cv2.inRange(hsv, np.array([0, 90, 55]), np.array([179, 255, 255]))
    color_text_mask = cv2.bitwise_not(chromatic)
    variants = [
        ("orientation_corrected", original, "--oem 3 --psm 3"),
        ("upscaled_sparse", base, "--oem 3 --psm 11"),
        ("document_grayscale", denoised, "--oem 3 --psm 4"),
        ("document_threshold", Image.fromarray(adaptive), "--oem 3 --psm 6"),
        ("chromatic_overlay_text", Image.fromarray(color_text_mask), "--oem 3 --psm 11"),
    ]
    # Isolate bounded horizontal runs of colour-dominant pixels. This recovers
    # disclosure/fact-check labels without assuming a fixed colour or location,
    # while excluding large photographic objects of the same colour.
    b, g, r = cv2.split(color_source)
    maximum = np.maximum(np.maximum(b, g), r)
    minimum = np.minimum(np.minimum(b, g), r)
    dominant = np.where((maximum >= 120) & ((maximum.astype(np.int16) - minimum) >= 70), 255, 0).astype(np.uint8)
    joined_color = cv2.morphologyEx(
        dominant, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3))
    )
    color_contours = cv2.findContours(joined_color, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    color_lines = []
    color_area = color_source.shape[0] * color_source.shape[1]
    for contour in color_contours:
        x, y, w, h = cv2.boundingRect(contour)
        coverage = w * h / max(color_area, 1)
        if w >= 100 and w >= 3 * h and 0.00015 <= coverage <= 0.06:
            pad = max(4, h // 4)
            x1, y1 = max(0, x-pad), max(0, y-pad)
            x2, y2 = min(dominant.shape[1], x+w+pad), min(dominant.shape[0], y+h+pad)
            crop = cv2.bitwise_not(dominant[y1:y2, x1:x2])
            color_lines.append((w*h, x1, y1, crop))
    for index, (_, _x, _y, crop) in enumerate(sorted(color_lines, reverse=True)[:6]):
        variants.append((f"chromatic_line_{index+1}", Image.fromarray(crop), "--oem 3 --psm 7"))
    if layout_aware:
        for name, crop in _detect_text_regions(original):
            scale = max(1.0, min(3.0, 70.0 / max(crop.height, 1)))
            if scale > 1.05:
                crop = crop.resize((int(crop.width*scale), int(crop.height*scale)), Image.Resampling.LANCZOS)
            crop = ImageEnhance.Contrast(ImageOps.autocontrast(ImageOps.grayscale(crop))).enhance(1.35)
            variants.append((name, crop, "--oem 3 --psm 7" if crop.width > crop.height * 4 else "--oem 3 --psm 6"))
    return variants


def extract_news_card_fields(file_path: str, ocr_language: str = "ben+eng") -> dict:
    """OCR stable news-card bands without merging caption, headline and footer.

    News cards are commonly square as well as portrait. Publisher OCR is not
    a prerequisite here: logos are frequently clipped or stylised, and using
    successful logo OCR to decide whether headline OCR should run creates a
    circular blind spot for previously unseen cards.
    """
    if not TESSERACT_AVAILABLE:
        return {"status": "unavailable", "applicable": False,
                "reason": "TESSERACT_NOT_AVAILABLE"}
    try:
        with Image.open(file_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        if height < 300 or width < 300:
            return {"status": "not_applicable", "applicable": False,
                    "reason": "IMAGE_TOO_SMALL_FOR_STRUCTURED_NEWS_CARD_OCR"}

        square_layout = height / max(width, 1) < 1.05
        if not square_layout:
            # Preserve the established portrait-card layout used by the
            # railway reference regression.
            bands = {
                "caption": (0, int(height * .48), width, int(height * .65)),
                "headline": (0, int(height * .62), width, int(height * .92)),
                "footer": (0, int(height * .90), width, height),
            }
        else:
            # Square publisher cards generally place the claim above a large
            # photograph and its credit. Keeping these bands separate stops
            # the photo credit from being promoted into the headline query.
            bands = {
                "headline": (0, 0, width, int(height * .40)),
                "caption": (0, int(height * .78), width, height),
                "footer": (0, int(height * .90), width, height),
            }
        output = {}
        for name, box in bands.items():
            crop = image.crop(box)
            scale = max(1.0, min(2.5, 1800 / max(crop.width, 1)))
            if scale > 1.05:
                crop = crop.resize((int(crop.width * scale), int(crop.height * scale)),
                                   Image.Resampling.LANCZOS)
            configs = ("--oem 3 --psm 6", "--oem 3 --psm 11") if name == "headline" else ("--oem 3 --psm 6",)
            readings = []
            for config in configs:
                candidate_raw = pytesseract.image_to_string(
                    crop, lang=ocr_language, config=config + _tessdata_config()
                )
                candidate_text = normalize_ocr_text(candidate_raw)["text"]
                quality = _ocr_quality(candidate_text)
                readings.append((quality["bangla_coverage"], quality["score"],
                                 candidate_raw, candidate_text))
            _, _, raw, normalized = max(readings, key=lambda item: (item[0], item[1]))
            output[name] = {
                "bounding_box": list(box), "text": normalized,
                "raw_text": raw, "quality_score": _ocr_quality(normalized)["score"],
            }
        if square_layout:
            headline_lines = [line.strip() for line in output["headline"]["text"].splitlines()
                              if line.strip()]
            if len(headline_lines) > 2:
                selected = sorted(range(len(headline_lines)),
                                  key=lambda index: len(headline_lines[index]), reverse=True)[:2]
                output["headline"]["text"] = "\n".join(
                    headline_lines[index] for index in sorted(selected))
        headline = reconstruct_news_headline(output["headline"]["text"])
        headline_words = headline.get("text", "").split()
        bangla_letters = sum("\u0980" <= char <= "\u09ff"
                             for char in headline.get("text", ""))
        # A bounded headline band supplies the structural context that generic
        # sentence extraction lacks for Bengali headlines. Do not require an
        # English-centric event/entity lexicon before searching the claim.
        if (headline.get("status") == "INCOMPLETE" and len(headline_words) >= 4
                and bangla_letters >= 8):
            headline["status"] = "COMPLETE"
            headline["reasons"] = ["STRUCTURED_NEWS_CARD_HEADLINE"]
        output["headline"]["reconstruction"] = headline
        output["headline"]["text"] = headline.get("text") or output["headline"]["text"]
        if headline.get("status") == "NOT_FOUND":
            return {"status": "not_applicable", "applicable": False,
                    "reason": "NO_COHERENT_HEADLINE_IN_NEWS_CARD_BAND",
                    "regions": output}
        return {"status": "complete", "applicable": True, "regions": output}
    except Exception as exc:
        return {"status": "error", "applicable": False,
                "reason": f"{type(exc).__name__}: {exc}"}


def compare_news_card_reference(visual_match: dict, region_matches: list,
                                publisher: dict, fields: dict) -> dict:
    """Compare separated card text only after exact/geometric visual linkage."""
    matches = [{**item, "match_scope": "whole_image"}
               for item in (visual_match or {}).get("matches", [])]
    for region in region_matches or []:
        matches.extend({**item, "match_scope": "photographic_region",
                        "region_id": region.get("region_id")}
                       for item in region.get("matches", []))
    linked = next((item for item in matches if item.get("status") in
                   {"EXACT_HASH_MATCH", "GEOMETRICALLY_VERIFIED_MATCH"}), None)
    if not linked:
        return {"status": "NOT_CHECKED", "confirmed_alteration": False,
                "reason": "NO_EXACT_OR_GEOMETRIC_REVIEWED_REFERENCE"}
    context = linked.get("contextual_information") or {}
    reference_fields = context.get("news_card_fields") or {}
    candidate_regions = (fields or {}).get("regions") or {}
    candidate_headline = str((candidate_regions.get("headline") or {}).get("text") or "").strip()
    reference_headline = str((reference_fields.get("headline") or {}).get("text") or "").strip()
    reference_publisher = str(linked.get("publisher") or "").casefold()
    detected_publisher = str((publisher or {}).get("name") or "").casefold()
    publisher_matches = bool(reference_publisher and detected_publisher
                             and reference_publisher == detected_publisher)
    visual_linkage = {
        "status": linked.get("status"), "scope": linked.get("match_scope"),
        "method": linked.get("method"), "region_id": linked.get("region_id"),
        "reference_id": linked.get("reference_id"),
    }
    # Only a hash of the complete upload can establish that the uploaded card
    # is the reviewed original.  A hash/geometric match from a photo crop only
    # links the photograph and must still be checked against the card text.
    if (linked.get("status") == "EXACT_HASH_MATCH"
            and linked.get("match_scope") == "whole_image"):
        return {"status": "REVIEWED_ORIGINAL_EXACT_MATCH", "confirmed_alteration": False,
                "reviewed_original": True, "publisher_matches": publisher_matches,
                "visual_linkage": visual_linkage,
                "reference_id": linked.get("reference_id"),
                "source_url": linked.get("source_url"),
                "candidate_headline": candidate_headline,
                "reference_headline": reference_headline,
                "reason": "Uploaded bytes exactly match the reviewed local original."}
    if not (candidate_headline and reference_headline and publisher_matches):
        return {"status": "VISUAL_LINK_ONLY", "confirmed_alteration": False,
                "reviewed_original": False, "publisher_matches": publisher_matches,
                "visual_linkage": visual_linkage,
                "reference_id": linked.get("reference_id"),
                "reason": "Photo linkage exists, but separated headline or publisher evidence is incomplete."}
    similarity = SequenceMatcher(None, _claim_key(candidate_headline),
                                 _claim_key(reference_headline)).ratio()
    altered = similarity < .55
    candidate_caption = str((candidate_regions.get("caption") or {}).get("text") or "").strip()
    reference_caption = str((reference_fields.get("caption") or {}).get("text") or "").strip()
    caption_similarity = (SequenceMatcher(None, _claim_key(candidate_caption),
                                          _claim_key(reference_caption)).ratio()
                          if candidate_caption and reference_caption else None)
    return {
        "status": "CONFIRMED_ALTERED_NEWS_CARD" if altered else "CONTEXT_CORROBORATED",
        "confirmed_alteration": altered, "reviewed_original": False,
        "publisher_matches": publisher_matches, "headline_similarity": round(similarity, 3),
        "visual_linkage": visual_linkage,
        "headline_verification": {
            "status": "MATERIAL_ALTERATION" if altered else "MATCHES_REFERENCE",
            "candidate_text": candidate_headline, "reference_text": reference_headline,
            "similarity": round(similarity, 3),
        },
        "caption_verification": {
            "status": ("COMPARED" if caption_similarity is not None else "INCONCLUSIVE"),
            "candidate_text": candidate_caption, "reference_text": reference_caption,
            "similarity": round(caption_similarity, 3) if caption_similarity is not None else None,
        },
        "candidate_headline": candidate_headline, "reference_headline": reference_headline,
        "candidate_caption": candidate_caption, "reference_caption": reference_caption,
        "reference_id": linked.get("reference_id"), "source_url": linked.get("source_url"),
        "reason": ("The same reviewed source photograph and publisher are present, but the separated headline contradicts the original."
                   if altered else "The linked photograph, publisher and separated headline agree with the reviewed reference."),
    }


def _ocr_quality(text: str, confidence=None) -> dict:
    """Score readability/script consistency rather than rewarding raw length."""
    value = unicodedata.normalize("NFC", str(text or "")).strip()
    chars = [ch for ch in value if not ch.isspace()]
    if not chars:
        return {"score": 0.0, "bangla_coverage": 0.0, "english_coverage": 0.0}
    alnum = sum(ch.isalnum() for ch in chars)
    letters = sum(ch.isalpha() for ch in chars)
    bangla = sum("\u0980" <= ch <= "\u09ff" for ch in chars)
    latin = sum("a" <= ch.casefold() <= "z" for ch in chars)
    suspicious = sum(not (ch.isalnum() or ch in ".,:;!?%()-/'\"&+৳") for ch in chars)
    tokens = re.findall(r"[\w\u0980-\u09ff]+", value, re.UNICODE)
    wordlike = sum(len(token) >= 2 for token in tokens) / max(1, len(tokens))
    repeats = len(re.findall(r"(.)\1{3,}", value, re.UNICODE))
    score = 12 + min(18, letters * .35) + 24*(alnum/len(chars)) + 20*wordlike
    score += 8 if len(tokens) >= 3 else 0
    score -= 28*(suspicious/len(chars)) + min(20, repeats*5)
    if confidence is not None:
        score = score*.85 + max(0, min(100, float(confidence)))*.15
    return {"score": round(max(0, min(100, score)), 1),
            "bangla_coverage": round(100*bangla/len(chars), 1),
            "english_coverage": round(100*latin/len(chars), 1)}


def _available_tesseract_languages() -> list:
    if not TESSERACT_AVAILABLE:
        return []
    try:
        return sorted(set(pytesseract.get_languages(config=_tessdata_config())))
    except Exception as exc:
        log.warning(f"Could not enumerate Tesseract languages: {exc}")
        return []


def _tessdata_config() -> str:
    """Use a bundled language pack when present, otherwise the installation default."""
    project_data = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tessdata"))
    if os.path.isfile(os.path.join(project_data, "eng.traineddata")):
        # Environment configuration works consistently with pytesseract on
        # Windows (its config tokenizer can preserve quotes as path content).
        os.environ["TESSDATA_PREFIX"] = project_data
        return ""
    return ""


def _ocr_language_config(available: list) -> tuple[str | None, list, str]:
    available_set = set(available)
    missing = [language for language in ("ben", "eng") if language not in available_set]
    if "ben" in available_set and "eng" in available_set:
        return "ben+eng", missing, "bn+en"
    if "ben" in available_set:
        return "ben", missing, "bn"
    if "eng" in available_set:
        return "eng", missing, "en"
    return None, missing, "unknown"


def _ocr_line_key(line: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFC", str(line or "")).casefold()
        if ch.isalnum()
    )


def _line_redundancy(candidate: str, existing: str) -> str | None:
    """Classify exact, contained, and high-confidence partial OCR duplicates."""
    candidate_key, existing_key = _ocr_line_key(candidate), _ocr_line_key(existing)
    if not candidate_key or not existing_key:
        return None
    if candidate_key == existing_key:
        return "EQUAL"
    shorter, longer = sorted((candidate_key, existing_key), key=len)
    if len(shorter) >= 8 and shorter in longer:
        return "CANDIDATE_CONTAINED" if len(candidate_key) < len(existing_key) else "EXISTING_CONTAINED"
    ratio = SequenceMatcher(None, candidate_key, existing_key).ratio()
    if min(len(candidate_key), len(existing_key)) >= 12 and ratio >= 0.86:
        return "CANDIDATE_SIMILAR" if len(candidate_key) <= len(existing_key) else "EXISTING_SIMILAR"
    return None


def _deduplicate_ocr_lines(lines: list) -> list:
    """Prefer complete lines over truncated duplicates while preserving order."""
    output = []
    for raw_line in lines:
        line = re.sub(r"\s+", " ", str(raw_line or "")).strip()
        if len(_ocr_line_key(line)) < 2:
            continue
        redundant = False
        for index, prior in enumerate(output):
            relation = _line_redundancy(line, prior)
            if relation in {"EQUAL", "CANDIDATE_CONTAINED", "CANDIDATE_SIMILAR"}:
                redundant = True
                break
            if relation in {"EXISTING_CONTAINED", "EXISTING_SIMILAR"}:
                output[index] = line
                redundant = True
                break
        if not redundant:
            output.append(line)
    return output


def _merge_ocr_passes(texts: list) -> str:
    """Keep strong passes while preferring complete localized OCR lines."""
    texts = [text.strip() for text in texts if text and text.strip()]
    if not texts:
        return ""
    texts.sort(key=lambda value: _ocr_quality(value)["score"], reverse=True)
    output_lines = []
    for text in texts:
        output_lines = _deduplicate_ocr_lines(output_lines + text.splitlines())
    return "\n".join(output_lines)


def normalize_ocr_text(raw_text: str) -> dict:
    """Conservatively isolate noise without correcting or inventing words."""
    kept, rejected = [], []
    for index, raw_line in enumerate(str(raw_text or "").splitlines()):
        line = unicodedata.normalize("NFC", raw_line)
        line = re.sub(r"[|\\]{2,}", " ", line)
        line = re.sub(r"\s+", " ", line).strip(" \t,;|_")
        quality = _ocr_quality(line)
        alnum = sum(ch.isalnum() for ch in line)
        reason = None
        if not line:
            reason = "EMPTY"
        elif alnum < 2:
            reason = "NO_MEANINGFUL_CHARACTERS"
        elif quality["score"] < 24:
            reason = "LOW_LINE_QUALITY"
        record = {"line_index": index, "raw_text": raw_line,
                  "normalized_text": line, "quality_score": quality["score"]}
        if reason:
            rejected.append({**record, "reason": reason})
        else:
            kept.append(record)
    return {"text": "\n".join(item["normalized_text"] for item in kept),
            "kept_lines": kept, "rejected_lines": rejected}


def detect_contextual_annotations(text: str) -> list:
    """Extract visible disclosures without authenticating their author or truth."""
    normalized = re.sub(r"[^a-z0-9]+", " ", str(text or "").casefold()).strip()
    observations = []
    disclosure_patterns = (
        r"\ba[il1] generated\b",
        r"\bai generated (?:image|photo|picture|content|media)\b",
        r"\b(?:image|photo|picture|content|media) generated by ai\b",
        r"\bsynthetic (?:image|media|content)\b",
    )
    if any(re.search(pattern, normalized) for pattern in disclosure_patterns):
        observations.append({
            "type": "VISIBLE_AI_GENERATION_DISCLOSURE",
            "status": "OBSERVED_UNVERIFIED",
            "text": "A visible annotation states that the image/content is AI-generated.",
            "reliability": "UNAUTHENTICATED_ANNOTATION",
            "decision_effect": "CONTEXT_ONLY_NO_QUALIFIED_SUPPORT",
        })
    fact_check_terms = []
    for term in ("false", "misleading", "fact check", "factcheck", "webqoof"):
        if re.search(rf"\b{re.escape(term)}\b", normalized):
            fact_check_terms.append(term)
    if fact_check_terms:
        observations.append({
            "type": "VISIBLE_FACT_CHECK_ANNOTATION",
            "status": "OBSERVED_UNVERIFIED",
            "terms": fact_check_terms,
            "text": "Fact-check-style wording is visible; it may describe a quoted claim rather than the graphic itself.",
            "reliability": "UNAUTHENTICATED_ANNOTATION_AND_LOGO",
            "decision_effect": "CONTEXT_ONLY_REQUIRES_SOURCE_VERIFICATION",
        })
    return observations


def extract_text_via_ocr(file_path: str, media_type: str, layout_aware: bool = True) -> dict:

    log.info("Running OCR text extraction...")

    if not TESSERACT_AVAILABLE:
        return {
            "ocr_text": "",
            "ocr_text_length": 0,
            "flags": ["TESSERACT_NOT_INSTALLED: OCR skipped"],
            "module_status": "unavailable",
        }

    extracted_texts = []
    flags = []

    try:

        if media_type == "image":
            available_languages = _available_tesseract_languages()
            ocr_language, missing_languages, detected_language = _ocr_language_config(available_languages)
            if ocr_language is None:
                return {
                    "ocr_text": "", "ocr_text_length": 0,
                    "flags": ["OCR_LANGUAGE_UNAVAILABLE: No supported Tesseract language data found"],
                    "module_status": "unavailable", "available_languages": available_languages,
                    "requested_languages": ["ben", "eng"], "missing_languages": missing_languages,
                    "language_detected": "unknown", "ocr_attempts": [],
                }
            if "ben" in missing_languages:
                flags.append(
                    "OCR_LANGUAGE_UNAVAILABLE: Bangla (ben) language data is not installed; "
                    "English OCR remains available but Bangla coverage is unavailable."
                )
            ocr_attempts = []
            variants = _prepare_image_ocr_variants(file_path, layout_aware=layout_aware)

            def run_pass(variant):
                name, image, config = variant
                text = pytesseract.image_to_string(
                    image, lang=ocr_language, config=f"{config} {_tessdata_config()}".strip()
                ).strip()
                return name, text

            with ThreadPoolExecutor(max_workers=min(4, len(variants))) as executor:
                futures = {executor.submit(run_pass, variant): variant[0] for variant in variants}
                for future in as_completed(futures):
                    name = futures[future]
                    try:
                        _, text = future.result()
                        quality = _ocr_quality(text)
                        accepted = bool(text and quality["score"] >= 28)
                        ocr_attempts.append({"name": name, "pass": name, "characters": len(text),
                                             "quality_score": quality["score"], "language": ocr_language,
                                             "accepted": accepted, "raw_text": text})
                        if accepted:
                            extracted_texts.append(text)
                    except Exception as pass_error:
                        log.warning(f"OCR pass {name} failed: {pass_error}")
            ocr_attempts.sort(key=lambda item: next(
                index for index, variant in enumerate(variants) if variant[0] == item["name"]
            ))
        elif media_type == "video":

            available_languages = _available_tesseract_languages()
            ocr_language, missing_languages, detected_language = _ocr_language_config(available_languages)
            if ocr_language is None:
                return {
                    "ocr_text": "", "ocr_text_length": 0,
                    "flags": ["OCR_LANGUAGE_UNAVAILABLE: No supported Tesseract language data found"],
                    "module_status": "unavailable", "available_languages": available_languages,
                    "requested_languages": ["ben", "eng"], "missing_languages": missing_languages,
                    "language_detected": "unknown", "ocr_attempts": [],
                }

            frames = extract_key_frames(file_path, num_frames=8)

            for i, frame in enumerate(frames):

                try:

                    text = pytesseract.image_to_string(
                        frame, lang=ocr_language,
                        config=f"--oem 3 --psm 3 {_tessdata_config()}".strip()).strip()

                    if text:
                        extracted_texts.append(text)

                except Exception as e:
                    log.warning(f"OCR failed for frame {i + 1}: {e}")

        else:

            return {
                "ocr_text": "",
                "ocr_text_length": 0,
                "flags": ["UNSUPPORTED_MEDIA_TYPE_FOR_OCR"],
                "module_status": "unavailable",
            }

        # Deduplicate while preserving order.
        combined_text = (
            _merge_ocr_passes(extracted_texts)
            if media_type == "image"
            else "\n".join(dict.fromkeys(t.strip() for t in extracted_texts if t.strip()))
        )

        # Basic sensational-overlay detection.
        for pattern in [
            r"\bBREAKING\b",
            r"\bLEAKED\b",
            r"\bEXCLUSIVE\b",
            r"\bSHOCKING\b",
            r"\bWATCH BEFORE DELETED\b",
        ]:

            if re.search(pattern, combined_text, re.IGNORECASE):
                flags.append(
                    "SENSATIONAL_OVERLAY_TEXT: " f"Found '{pattern}' in media")

        if not combined_text:
            flags.append(
                "OCR_NO_TEXT_DETECTED: " "OCR completed but no readable text was extracted."
            )

        normalized = normalize_ocr_text(combined_text)
        return {
            "ocr_text": combined_text,
            "raw_text": combined_text,
            "normalized_text": normalized["text"],
            "normalization": normalized,
            "ocr_text_length": len(combined_text),
            "flags": flags,
            "module_status": "partial" if missing_languages else ("complete" if combined_text else "failed"),
            "ocr_attempts": ocr_attempts if media_type == "image" else [],
            "available_languages": available_languages,
            "requested_languages": ["ben", "eng"],
            "missing_languages": missing_languages,
            "ocr_language": ocr_language,
            "quality_score": _ocr_quality(combined_text)["score"],
            "coverage": {k: v for k, v in _ocr_quality(combined_text).items() if k.endswith("coverage")},
            "language_detected": _detect_text_language(combined_text) if combined_text else detected_language,
        }

    except Exception as e:

        log.warning(f"OCR extraction failed: {e}")

        return {
            "ocr_text": "",
            "ocr_text_length": 0,
            "flags": [f"OCR_ERROR: {str(e)}"],
            "module_status": "error",
        }


# ============================================================
# AUDIO TRANSCRIPTION
# ============================================================


def transcribe_audio(file_path: str, media_type: str) -> dict:

    if media_type != "video":
        return {
            "transcript": "",
            "language": None,
            "transcript_length": 0,
            "flags": [],
            "module_status": "not_applicable",
        }

    log.info("Transcribing audio with Whisper...")

    if not WHISPER_AVAILABLE:
        return {
            "transcript": "",
            "language": None,
            "transcript_length": 0,
            "flags": ["WHISPER_NOT_INSTALLED: " "Transcription skipped"],
            "module_status": "unavailable",
        }

    try:

        model = whisper.load_model("base")

        result = model.transcribe(file_path, fp16=False)

        transcript = result.get("text", "").strip()

        language = result.get("language", "unknown")

        flags = []

        if not transcript:
            flags.append(
                "TRANSCRIPTION_NO_SPEECH_DETECTED: "
                "Whisper completed but no speech text was returned."
            )

        return {
            "transcript": transcript,
            "language": language,
            "transcript_length": len(transcript),
            "flags": flags,
            "module_status": "ok",
        }

    except Exception as e:

        log.warning(f"Transcription failed: {e}")

        return {
            "transcript": "",
            "language": None,
            "transcript_length": 0,
            "flags": [f"TRANSCRIPTION_ERROR: {str(e)}"],
            "module_status": "error",
        }


# ============================================================
# ENTITY KEYWORDS
# ============================================================

_EVENT_KEYWORDS_LEGACY = [
    "fire",
    "flood",
    "earthquake",
    "explosion",
    "attack",
    "protest",
    "election",
    "crash",
    "shooting",
    "storm",
    "coup",
    "bombing",
    "riot",
    "outbreak",
    "epidemic",
    "collapse",
    "cyclone",
    "landslide",
    "strike",
]

_DATE_PATTERNS = [
    r"\byesterday\b",
    r"\btoday\b",
    r"\btomorrow\b",
    r"\blast night\b",
    r"\bthis (morning|week|month|year)\b",
    r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}(st|nd|rd|th)?\b",
    r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
    r"\b20\d{2}\b",
    r"[০-৯]{1,2}\s+(?:জানুয়ারি|ফেব্রুয়ারি|মার্চ|এপ্রিল|মে|জুন|জুলাই|আগস্ট|সেপ্টেম্বর|অক্টোবর|নভেম্বর|ডিসেম্বর)\s+[০-৯]{4}",
]

_DEATH_CONTEXT = ["died", "dead", "killed", "casualties", "fatalities"]

_INJURY_CONTEXT = ["injured", "wounded", "hurt"]

_ORG_SUFFIXES = [
    "Inc",
    "Corp",
    "Ltd",
    "Police",
    "Government",
    "Ministry",
    "Department",
    "Agency",
    "University",
    "Company",
]

_PERSON_TITLES = [
    "Mr",
    "Mrs",
    "Dr",
    "President",
    "Minister",
    "Prime Minister",
    "Officer",
    "General",
    "Sheikh",
    "Senator",
    "Governor",
]


# ============================================================
# SEMANTIC CATEGORIES
# ============================================================

_DISASTER_KEYWORDS = [
    "flood",
    "flooding",
    "hurricane",
    "wildfire",
    "fire",
    "tornado",
    "earthquake",
    "tsunami",
    "landslide",
    "drought",
    "famine",
    "cyclone",
    "storm",
    "mudslide",
    "avalanche",
    "heatwave",
]

_ELECTION_KEYWORDS = [
    "election",
    "vote",
    "voting",
    "ballot",
    "poll",
    "candidate",
    "referendum",
    "parliament",
    "president-elect",
    "campaign",
    "inauguration",
]

_CONFLICT_KEYWORDS = [
    "war",
    "invasion",
    "ceasefire",
    "airstrike",
    "missile",
    "troops",
    "militant",
    "insurgent",
    "attack",
    "bombing",
    "shelling",
    "conflict",
]

_ACCIDENT_KEYWORDS = [
    "crash",
    "collision",
    "derailment",
    "capsized",
    "collapse",
    "explosion",
    "shooting",
]

_POLITICAL_KEYWORDS = [
    "announced",
    "declared",
    "statement",
    "policy",
    "sanction",
    "resign",
    "resigned",
    "impeach",
    "summit",
    "treaty",
]

_HEALTH_KEYWORDS = [
    "outbreak",
    "virus",
    "vaccine",
    "disease",
    "pandemic",
    "epidemic",
    "hospital",
    "infected",
    "symptoms",
    "cure",
]

_ECONOMIC_KEYWORDS = [
    "inflation",
    "recession",
    "market",
    "stocks",
    "gdp",
    "unemployment",
    "currency",
    "interest rate",
    "economy",
]

_SCIENTIFIC_KEYWORDS = [
    "study",
    "research",
    "scientists",
    "discovery",
    "nasa",
    "climate",
    "experiment",
    "peer-reviewed",
]

_ANNOUNCEMENT_KEYWORDS = [
    "launch",
    "launched",
    "release",
    "released",
    "unveil",
    "unveiled",
    "confirm",
    "confirmed",
]

_DEEPFAKE_KEYWORDS = [
    "deepfake",
    "deep fake",
    "ai generated",
    "ai-generated",
    "synthetic media",
    "face swap",
    "voice clone",
    "generated using ai",
    "digitally altered",
    "manipulated video",
]

_EVENT_KEYWORDS = list(
    dict.fromkeys(
        _EVENT_KEYWORDS_LEGACY
        + _DISASTER_KEYWORDS
        + _ELECTION_KEYWORDS
        + _CONFLICT_KEYWORDS
        + _ACCIDENT_KEYWORDS
    )
)

_CATEGORY_MAP = {
    "disaster": _DISASTER_KEYWORDS,
    "election": _ELECTION_KEYWORDS,
    "conflict": _CONFLICT_KEYWORDS,
    "accident": _ACCIDENT_KEYWORDS,
    "political_statement": _POLITICAL_KEYWORDS,
    "health": _HEALTH_KEYWORDS,
    "economic": _ECONOMIC_KEYWORDS,
    "scientific": _SCIENTIFIC_KEYWORDS,
    "announcement": _ANNOUNCEMENT_KEYWORDS,
    "deepfake_technology": _DEEPFAKE_KEYWORDS,
}


# ============================================================
# RELIGIOUS / EMOTIONAL TEXT DETECTION
# ============================================================

_BIBLE_BOOKS = (
    r"(Genesis|Exodus|Leviticus|Numbers|Deuteronomy|Joshua|Judges|Ruth|Samuel|"
    r"Kings|Chronicles|Ezra|Nehemiah|Esther|Job|Psalms?|Proverbs|Ecclesiastes|"
    r"Song of Solomon|Isaiah|Jeremiah|Lamentations|Ezekiel|Daniel|Hosea|Joel|"
    r"Amos|Obadiah|Jonah|Micah|Nahum|Habakkuk|Zephaniah|Haggai|Zechariah|Malachi|"
    r"Matthew|Mark|Luke|John|Acts|Romans|Corinthians|Galatians|Ephesians|"
    r"Philippians|Colossians|Thessalonians|Timothy|Titus|Philemon|Hebrews|"
    r"James|Peter|Jude|Revelation)"
)

_BIBLE_VERSE_PATTERN = re.compile(
    r"\b([1-3]\s?)?" + _BIBLE_BOOKS +
    r".?\s\d{1,3}(:\d{1,3}(-\d{1,3})?)?\b", re.IGNORECASE
)

_RELIGIOUS_APPEAL_WORDS = [
    "pray for",
    "prayers for",
    "god bless",
    "thoughts and prayers",
    "keep them in your prayers",
    "praying for",
]


def _contains_religious_appeal(text: str) -> bool:

    if not text:
        return False

    t = text.lower()

    return any(phrase in t for phrase in _RELIGIOUS_APPEAL_WORDS) or bool(
        _BIBLE_VERSE_PATTERN.search(text)
    )


# ============================================================
# REGEX ENTITY EXTRACTION
# ============================================================


def _regex_entities(text: str) -> dict:

    entities = {
        "events": [],
        "locations": [],
        "dates": [],
        "persons": [],
        "organizations": [],
        "numbers": [],
        "time_references": [],
        "religious_references": [],
    }

    if not text:
        return entities

    # Deterministic Bangla fallback; this remains useful without spaCy.
    bangla_locations = (
        "ঢাকা", "চট্টগ্রাম", "রাজশাহী", "খুলনা", "সিলেট", "বরিশাল", "রংপুর",
        "ময়মনসিংহ", "ময়মনসিংহ", "বাংলাদেশ",
    )
    bangla_organizations = (
        "এনটিভি", "এনটিভি অনলাইন", "ঢাকা উত্তর সিটি করপোরেশন",
        "ঢাকা দক্ষিণ সিটি করপোরেশন", "সিটি করপোরেশন", "সরকার", "সংসদ",
    )
    bangla_events = (
        "নির্বাচন", "লড়াই", "লড়াই", "দুর্ঘটনা", "আগুন", "বন্যা", "ভূমিকম্প",
        "নিহত", "আহত", "গ্রেপ্তার", "ঘোষণা",
    )
    for value in bangla_locations:
        if value in text:
            entities["locations"].append(value)
    for value in bangla_organizations:
        if value in text:
            entities["organizations"].append(value)
    if re.search(r"\bNTV(?:\s+Online)?\b", text, re.IGNORECASE):
        entities["organizations"].append(re.search(r"\bNTV(?:\s+Online)?\b", text, re.IGNORECASE).group(0))
    for value in bangla_events:
        if value in text:
            entities["events"].append(value)

    # Events
    for kw in _EVENT_KEYWORDS:

        pattern = r"\b\w+\s+" + \
            re.escape(kw) + r"\b|" r"\b" + re.escape(kw) + r"\b"

        for m in re.finditer(pattern, text, re.IGNORECASE):
            entities["events"].append(m.group(0).strip())

    # Dates/time references
    for pattern in _DATE_PATTERNS:

        for m in re.finditer(pattern, text, re.IGNORECASE):

            entities["dates"].append(m.group(0))

            entities["time_references"].append(m.group(0))

    # Numbers
    bangla_digit_map = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
    for m in re.finditer(r"(?<!\w)([0-9০-৯]+)(?!\w)", text):

        try:
            value = int(m.group(1).translate(bangla_digit_map))
        except ValueError:
            continue

        window = text[max(0, m.start() - 25): m.end() + 25].lower()

        if any(w in window for w in _DEATH_CONTEXT):
            context = "death_count"

        elif any(w in window for w in _INJURY_CONTEXT):
            context = "injury_count"

        else:
            context = "generic"

        entities["numbers"].append({"value": value, "context": context})

    # Bible references
    verse_spans = []

    for m in _BIBLE_VERSE_PATTERN.finditer(text):

        entities["religious_references"].append(m.group(0).strip())

        verse_spans.append((m.start(), m.end()))

    def _overlaps_verse(start, end):

        return any(not (end <= vs or start >= ve) for vs, ve in verse_spans)

    # Persons
    for title in _PERSON_TITLES:

        for m in re.finditer(re.escape(title) + r"\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", text):

            if not _overlaps_verse(m.start(), m.end()):
                entities["persons"].append(m.group(0).strip())

    # Organizations
    for suffix in _ORG_SUFFIXES:

        for m in re.finditer(
            r"([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)\s+" +
            re.escape(suffix), text
        ):

            if not _overlaps_verse(m.start(), m.end()):
                entities["organizations"].append(m.group(0).strip())

    # Locations
    for m in re.finditer(
        r"\b(?:in|at|near|from)\s+" r"([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)", text
    ):

        if not _overlaps_verse(m.start(), m.end()):
            entities["locations"].append(m.group(1).strip())

    # Deduplicate
    for key in entities:

        if key == "numbers":

            seen = set()
            deduped = []

            for n in entities[key]:

                k = (n["value"], n["context"])

                if k not in seen:
                    seen.add(k)
                    deduped.append(n)

            entities[key] = deduped

        else:

            entities[key] = list(dict.fromkeys(entities[key]))

    return entities


# ============================================================
# STRUCTURED ENTITY EXTRACTION
# ============================================================


def extract_entities(text: str) -> dict:

    empty = {
        "events": [],
        "locations": [],
        "dates": [],
        "persons": [],
        "organizations": [],
        "numbers": [],
        "time_references": [],
        "religious_references": [],
    }

    if not text or not text.strip():
        return empty

    heuristic = _regex_entities(text)

    if not SPACY_AVAILABLE:
        return heuristic

    try:

        doc = _NLP(text)

        verse_spans = [(m.start(), m.end())
                       for m in _BIBLE_VERSE_PATTERN.finditer(text)]

        def _overlaps_verse(start, end):

            return any(not (end <= vs or start >= ve) for vs, ve in verse_spans)

        persons = []
        orgs = []
        locations = []
        dates = []

        for ent in doc.ents:

            if _overlaps_verse(ent.start_char, ent.end_char):
                continue

            if ent.label_ == "PERSON":
                persons.append(ent.text)

            elif ent.label_ == "ORG":
                orgs.append(ent.text)

            elif ent.label_ in ("GPE", "LOC"):
                locations.append(ent.text)

            elif ent.label_ == "DATE":
                dates.append(ent.text)

        return {
            "events": heuristic["events"],
            "locations": list(dict.fromkeys(locations + heuristic["locations"])),
            "dates": list(dict.fromkeys(dates + heuristic["dates"])),
            "persons": list(dict.fromkeys(persons + heuristic["persons"])),
            "organizations": list(dict.fromkeys(orgs + heuristic["organizations"])),
            "numbers": heuristic["numbers"],
            "time_references": heuristic["time_references"],
            "religious_references": heuristic["religious_references"],
        }

    except Exception as e:

        log.warning(
            f"spaCy entity extraction failed; " f"using regex fallback: {e}")

        return heuristic


# ============================================================
# CLAIM CATEGORY CLASSIFICATION
# ============================================================


def _classify_sentence(sentence: str) -> list:

    s = sentence.lower()

    categories = []

    for category, keywords in _CATEGORY_MAP.items():

        if any(kw in s for kw in keywords):
            categories.append(category)

    return categories


_SOCIAL_UI_PATTERNS = [
    r"^@\w+$",
    r"^\d+(?:\.\d+)?[km]?\s+(?:views?|likes?|shares?|comments?|reposts?)$",
    r"^\d{1,2}:\d{2}\s*(?:am|pm)?(?:\s*[|,.-]?\s*(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\s+\d{1,2}(?:\s*,?\s*\d{2,4})?)?$",
    r"^(?:like|reply|share|follow|following|subscribe|home|search|notifications?)$",
]


def _normalize_claim_text(text: str) -> str:
    """Remove OCR punctuation artifacts without rewriting meaningful words."""
    value = str(text or "")
    value = value.replace("\u2018", "'").replace(
        "\u2019", "'").replace("\ufffd", " ")
    value = re.sub(r"[|\\]{2,}", " ", value)
    value = re.sub(r"\s+", " ", value).strip(" \t\r\n,;:|_-.")
    return value


def _claim_key(text: str) -> str:
    return " ".join(
        "".join(ch for ch in token.casefold() if ch.isalnum())
        for token in unicodedata.normalize("NFC", _normalize_claim_text(text)).split()
        if any(ch.isalnum() for ch in token)
    )


def _contains_bangla(text: str) -> bool:
    return any("\u0980" <= ch <= "\u09ff" for ch in str(text or ""))


def _detect_text_language(text: str) -> str:
    bangla = sum("\u0980" <= ch <= "\u09ff" for ch in str(text or ""))
    latin = sum("a" <= ch.casefold() <= "z" for ch in str(text or ""))
    if bangla and latin:
        return "bn+en"
    if bangla:
        return "bn"
    if latin:
        return "en"
    return "unknown"


def _is_social_ui_or_ocr_garbage(text: str) -> bool:
    value = _normalize_claim_text(text)
    low = value.lower()
    if not value or any(re.fullmatch(pattern, low, re.IGNORECASE) for pattern in _SOCIAL_UI_PATTERNS):
        return True
    if re.search(r"(?:^|\s)@\w+", value) and len(value.split()) <= 5:
        return True
    if re.search(r"\b\d+(?:\.\d+)?[km]?\s+views?\b", low):
        return True
    # Multiple fused CamelCase transitions in a short OCR line usually mean
    # adjacent words/regions were merged. Preserve the source elsewhere, but
    # do not search it as a confidently reconstructed assertion.
    fused_transitions = len(re.findall(r"(?<=[a-z])(?=[A-Z])", value))
    if fused_transitions >= 2 and len(value.split()) <= 12:
        return True
    alnum = sum(ch.isalnum() for ch in value)
    alpha = sum(ch.isalpha() for ch in value)
    if alnum and (alpha / alnum) < 0.55:
        return True
    words = re.findall(r"[^\W\d_]+", value, re.UNICODE)
    # Dates, locations and short headline fragments can still be searchable.
    if len(words) < 2 and not re.search(r"(?:19|20)\d{2}|\d{1,2}[-/.]\d{1,2}", value):
        return True
    # Random all-caps OCR headers are common in social screenshots. Preserve
    # known acronyms by applying this only to short, mostly uppercase fragments.
    letters = "".join(words)
    if not _contains_bangla(value) and len(words) <= 7 and letters and sum(ch.isupper() for ch in letters) / len(letters) > 0.85:
        return True
    return False


def _claims_are_duplicates(left: str, right: str) -> bool:
    a, b = _claim_key(left), _claim_key(right)
    if not a or not b:
        return False
    if a == b or (min(len(a), len(b)) >= 24 and (a in b or b in a)):
        return True
    a_words, b_words = set(a.split()), set(b.split())
    overlap = len(a_words & b_words) / max(1, min(len(a_words), len(b_words)))
    return overlap >= 0.82 or SequenceMatcher(None, a, b).ratio() >= 0.84


def _claim_candidates(ocr_text: str, transcript: str) -> list:
    """Split OCR by lines as well as punctuation so UI text cannot absorb a caption."""
    combined = f"{ocr_text}\n{transcript}"
    candidates = []
    lines = [_normalize_claim_text(line) for line in combined.splitlines()]
    for index, line in enumerate(lines):
        # A date printed on the immediately following line is part of an
        # event headline when the current line contains an event. Preserve
        # both verbatim; do not spell-correct or infer missing content.
        if index + 1 < len(lines):
            current_entities = extract_entities(line)
            next_entities = extract_entities(lines[index + 1])
            if current_entities.get("events") and next_entities.get("dates"):
                joined = _normalize_claim_text(f"{line} {lines[index + 1]}")
                if len(joined) >= 20:
                    candidates.append(joined)
        for fragment in re.split(r"(?<=[.!?])\s+", line):
            cleaned = _normalize_claim_text(fragment)
            if len(cleaned) >= 20:
                candidates.append(cleaned)
    return candidates


# ============================================================
# PRIMARY CLAIM DETECTION
# ============================================================


def _is_fact_checkable_sentence(sentence: str) -> tuple[bool, str]:
    """
    Decide whether a sentence makes a factual assertion that can reasonably
    be checked against external evidence.

    This deliberately excludes generic opinions, advice, predictions,
    rhetorical statements, and value judgments.
    """
    s = _normalize_claim_text(sentence)
    low = s.lower()

    if len(s) < 12:
        return False, "TOO_SHORT"

    if _is_social_ui_or_ocr_garbage(s):
        return False, "SOCIAL_UI_OR_OCR_GARBAGE"

    opinion_patterns = [
        r"\bwe need to\b",
        r"\bwe should\b",
        r"\bwe must\b",
        r"\bi think\b",
        r"\bi believe\b",
        r"\bi feel\b",
        r"\bin my opinion\b",
        r"\bit seems\b",
        r"\bit's important\b",
        r"\bwe need to be\b",
        r"\bhow we move forward\b",
        r"\bthe difference between\b",
        r"\bdangerous time\b",
        r"\bwould never say\b",
        r"\bthank you\b",
        r"\bstay woke\b",
        r"\bplease keep\b.*\bprayers?\b",
        r"\bthe world needs god\b",
        r"\bamen\b",
    ]

    if any(re.search(pattern, low) for pattern in opinion_patterns):
        return False, "OPINION_OR_ADVICE"

    factual_action_patterns = [
        r"\bwas\b",
        r"\bwere\b",
        r"\bis\b",
        r"\bare\b",
        r"\bhappened\b",
        r"\boccurred\b",
        r"\bkilled\b",
        r"\bdied\b",
        r"\barrested\b",
        r"\bannounced\b",
        r"\bconfirmed\b",
        r"\bdenied\b",
        r"\breported\b",
        r"\bwon\b",
        r"\blost\b",
        r"\bsigned\b",
        r"\blaunched\b",
        r"\battacked\b",
        r"\bstarted\b",
        r"\bended\b",
        r"\bcaused\b",
        r"\bcontains\b",
        r"\bshows\b",
        r"\boccurred\b",
    ]

    has_temporal_or_numeric_detail = bool(
        re.search(
            r"\b(19|20)\d{2}\b"
            r"|\b(yesterday|today|tomorrow|last night|this morning)\b"
            r"|\b\d+\b",
            low,
        )
    )

    has_event_category = bool(_classify_sentence(s))

    has_factual_action = any(re.search(pattern, low)
                             for pattern in factual_action_patterns)

    has_named_entity = bool(
        re.search(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\b", s))

    if _contains_bangla(s):
        bangla_words = re.findall(r"[\u0980-\u09ff]+", s)
        bangla_actions = (
            "হয়েছে", "হয়েছে", "হবে", "ছিল", "আছে", "দেখা", "ঘটেছে", "বলেছেন",
            "জানিয়েছেন", "জানিয়েছেন", "ঘোষণা", "নিহত", "আহত", "গ্রেপ্তার", "জয়ী",
            "লড়াই", "লড়াই", "নির্বাচন", "অপেক্ষায়", "অপেক্ষায়",
        )
        bangla_context = (
            "ঢাকা", "বাংলাদেশ", "সরকার", "সিটি", "করপোরেশন", "কর্পোরেশন",
            "মন্ত্রী", "নির্বাচন", "আজ", "গতকাল", "আগামীকাল",
        )
        if (len(bangla_words) >= 4 and any(word in s for word in bangla_actions)
                and (any(word in s for word in bangla_context) or has_temporal_or_numeric_detail)):
            return True, "BANGLA_FACTUAL_ASSERTION"

        # Error-tolerant path: a partially damaged Bangla headline remains
        # useful when it contains a place/agency/event plus another anchor.
        bangla_events = ("বন্যা", "ভূমিকম্প", "আগুন", "দুর্ঘটনা", "নির্বাচন", "হামলা", "নিহত", "আহত")
        anchors = sum((any(word in s for word in bangla_context),
                       any(word in s for word in bangla_events),
                       has_temporal_or_numeric_detail))
        if len(bangla_words) >= 3 and anchors >= 2:
            return True, "BANGLA_FACTUAL_FRAGMENT"

    # A name, place, date, or number alone is context/metadata, not an
    # assertion. Require an event/action plus some independently searchable
    # detail. This keeps real claims while rejecting captions such as prayer
    # requests and timestamp/view-count UI.
    if has_factual_action and (
        has_event_category or has_temporal_or_numeric_detail or has_named_entity
    ):
        return True, "FACTUAL_ASSERTION"

    if has_event_category and (has_temporal_or_numeric_detail or has_named_entity):
        return True, "FACTUAL_EVENT_ASSERTION"

    return False, "NO_FACTUAL_SIGNAL"


def detect_primary_claim(ocr_text: str, transcript: str, combined_entities: dict) -> dict | None:
    combined = (f"{ocr_text}\n{transcript}").strip()

    if not combined:
        return None

    combined_lower = combined.lower()

    # Explicit AI/deepfake language is a factual/media claim.
    if any(kw in combined_lower for kw in _DEEPFAKE_KEYWORDS):
        media_word = "video" if transcript else "media"

        return {
            "text": (
                f"This {media_word} contains an explicit "
                "claim about deepfake/AI-generated technology."
            ),
            "entities": combined_entities,
            "categories": ["deepfake_technology"],
            "derivation": "EXPLICIT_DEEPFAKE_LANGUAGE_DETECTED",
        }

    event_hit = None
    event_category = None

    for category_name, keyword_list in [
        ("disaster", _DISASTER_KEYWORDS),
        ("conflict", _CONFLICT_KEYWORDS),
        ("accident", _ACCIDENT_KEYWORDS),
        ("election", _ELECTION_KEYWORDS),
    ]:
        for kw in keyword_list:
            if re.search(r"\b" + re.escape(kw) + r"\b", combined_lower):
                event_hit = kw
                event_category = category_name
                break

        if event_hit:
            break

    location = None

    if combined_entities.get("locations"):
        location = combined_entities["locations"][0]

    # Event and location tokens may come from unrelated regions of a graphic.
    # Never synthesize a sentence that OCR did not actually contain.

    candidates = []

    for sentence in _claim_candidates(ocr_text, transcript):

        if not sentence:
            continue

        fact_checkable, _ = _is_fact_checkable_sentence(sentence)

        if not fact_checkable:
            continue

        cats = _classify_sentence(sentence)

        has_proper_noun = bool(
            re.search(r"\b[A-Z][a-z]+" r"(?:\s+[A-Z][a-z]+)*\b", sentence))

        has_action = bool(
            re.search(
                r"\b("
                r"said|announced|confirmed|denied|"
                r"killed|arrested|signed|launched|"
                r"attacked|died|won|lost|declared|"
                r"reported|happened|occurred"
                r")\b",
                sentence,
                re.IGNORECASE,
            )
        )

        score = len(cats) * 2 + int(has_proper_noun) + int(has_action)

        if score > 0:
            candidates.append((score, sentence, cats))

    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)

        _, best_sentence, best_cats = candidates[0]

        return {
            "text": best_sentence,
            "entities": extract_entities(best_sentence),
            "categories": (best_cats or ["uncategorized"]),
            "derivation": "BEST_SCORED_FACTUAL_SENTENCE",
        }

    return None


def extract_claims(ocr_text: str, transcript: str, return_stats: bool = False, ocr_result: dict = None):
    """
    Extract only externally verifiable claims.

    Opinion/advice/rhetorical sentences are retained in a separate
    excluded_claims list by verify_claims(), but are never sent to the
    external verification layer.
    """
    log.info("Extracting structured fact-checkable claims...")

    supplied_quality = float((ocr_result or {}).get("quality_score", 0) or 0)
    if ocr_result is not None and supplied_quality < 40 and not transcript.strip():
        stats = {"ocr_claim_candidates": 0, "reliable_claims": 0,
                 "filtered_claims": 0, "status": "OCR_TOO_POOR",
                 "reason": f"OCR quality {supplied_quality:.1f} is below the claim-extraction threshold (40)."}
        return ([], stats) if return_stats else []

    all_text = (f"{ocr_text}\n{transcript}").strip()

    if not all_text:
        empty_stats = {"ocr_claim_candidates": 0,
                       "reliable_claims": 0, "filtered_claims": 0}
        return ([], empty_stats) if return_stats else []

    combined_entities = extract_entities(all_text)

    claims = []

    primary = detect_primary_claim(ocr_text, transcript, combined_entities)

    if primary:
        claims.append(
            {
                "text": primary["text"],
                "entities": primary["entities"],
                "categories": primary["categories"],
                "derivation": primary["derivation"],
                "is_primary": True,
                "claim_type": "FACTUAL_CLAIM",
                "is_fact_checkable": True,
            }
        )

    raw_candidates = _claim_candidates(ocr_text, transcript)

    for sentence in raw_candidates:

        if primary and sentence == primary["text"]:
            continue

        fact_checkable, reason = _is_fact_checkable_sentence(sentence)

        if not fact_checkable:
            entities = extract_entities(sentence)
            entity_count = sum(len(value) for value in entities.values() if isinstance(value, list))
            # Preserve imperfect but searchable fragments. Two independent
            # anchors are required so ordinary captions/UI are not searched.
            has_date_or_number = bool(entities.get("dates") or entities.get("numbers"))
            has_context = bool(entities.get("locations") or entities.get("organizations") or entities.get("events"))
            if not (entity_count >= 2 and has_date_or_number and has_context):
                continue
            reason = "SEARCHABLE_FACTUAL_FRAGMENT"

        cats = _classify_sentence(sentence)

        has_proper_noun = bool(
            re.search(r"\b[A-Z][a-z]+" r"(?:\s+[A-Z][a-z]+)*\b", sentence))

        has_action = bool(
            re.search(
                r"\b("
                r"said|announced|confirmed|denied|"
                r"killed|arrested|signed|launched|"
                r"attacked|died|won|lost|declared|"
                r"reported|happened|occurred"
                r")\b",
                sentence,
                re.IGNORECASE,
            )
        )

        # For a generic sentence, require a stronger factual signal.
        if not cats and not has_action and not _contains_bangla(sentence):
            continue

        if (
            not has_proper_noun and not _contains_bangla(sentence)
            and not cats
            and not re.search(
                r"\b(yesterday|today|tomorrow|" r"last night|this morning|20\d{2})\b",
                sentence,
                re.IGNORECASE,
            )
        ):
            continue

        claims.append(
            {
                "text": sentence,
                "entities": extract_entities(sentence),
                "categories": cats,
                "derivation": "SECONDARY_FACTUAL_SENTENCE" if fact_checkable else reason,
                "is_primary": False,
                "claim_type": "FACTUAL_CLAIM",
                "is_fact_checkable": True,
            }
        )

    seen = set()
    deduped = []

    for claim in claims:
        original_ocr_text = claim["text"]
        claim["text"] = _normalize_claim_text(claim["text"])
        claim["original_ocr_text"] = original_ocr_text
        normalized = _claim_key(claim["text"])

        if normalized in seen or any(
            _claims_are_duplicates(claim["text"], prior["text"]) for prior in deduped
        ):
            continue
        seen.add(normalized)
        deduped.append(claim)

    deduped = deduped[:MAX_CLAIMS]

    log.info(
        f"Extracted {len(deduped)} fact-checkable claims " f"(primary={'yes' if primary else 'no'})"
    )

    stats = {
        "ocr_claim_candidates": len(raw_candidates),
        "reliable_claims": len(deduped),
        "filtered_claims": max(0, len(raw_candidates) - len(deduped)),
    }
    for claim in deduped:
        claim["language"] = _detect_text_language(claim["text"])
        quality = float((ocr_result or {}).get("quality_score", 0) or 0)
        base = 0.8 if claim.get("is_primary") else (0.7 if claim.get("derivation") == "SECONDARY_FACTUAL_SENTENCE" else 0.4)
        claim["confidence"] = round(min(base, quality / 100) if quality else base, 2)
        claim.setdefault("original_ocr_text", claim["text"])
        claim["raw_ocr_text"] = claim["original_ocr_text"]
        claim["source_text"] = claim.get("source_text", claim["original_ocr_text"])
        claim["source_lines"] = claim.get("source_lines", [claim["original_ocr_text"]])
        claim["normalized_text"] = claim["text"]
        claim["claim_text"] = claim["text"]
        claim["source_region"] = claim.get("source_region", "merged_ocr")
        claim["ocr_quality"] = quality or None
    return (deduped, stats) if return_stats else deduped


# ============================================================
# SEARCH QUERY GENERATION
# ============================================================

_STOPWORDS = {
    "the",
    "a",
    "an",
    "is",
    "was",
    "were",
    "are",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "and",
    "or",
    "with",
    "that",
    "this",
    "it",
    "as",
    "by",
    "from",
    "has",
    "have",
    "had",
    "will",
    "would",
    "said",
}


def _keywords(text: str) -> set:

    text = text.lower().translate(str.maketrans("", "", string.punctuation))

    return {word for word in text.split() if (word not in _STOPWORDS and len(word) > 2)}


def build_search_queries(
    claim_text: str, entities: dict, max_queries: int = MAX_SEARCH_QUERIES_PER_CLAIM
) -> list:
    event = entities["events"][0] if entities.get("events") else None
    location = entities["locations"][0] if entities.get("locations") else None
    date = entities["dates"][0] if entities.get("dates") else None
    person = entities["persons"][0] if entities.get("persons") else None
    org = entities["organizations"][0] if entities.get("organizations") else None

    # Preserve Unicode and search the reconstructed assertion before deriving
    # narrower variants. Quoting is provider syntax, not invented claim text.
    combos = []
    headline = _normalize_claim_text(claim_text)[:220]
    headline_words = headline.split()
    if headline:
        combos.extend((headline, f'"{headline}"'))
        if len(headline_words) >= 8:
            partial_width = min(12, max(6, len(headline_words) - 2))
            combos.append(" ".join(headline_words[:partial_width]))

    # Avoid generic pairs such as event + city. Use an entity query only when
    # at least two extracted anchors produce a sufficiently specific phrase.
    anchors = [value for value in (event, location, date, person, org) if value]
    if len(anchors) >= 2:
        entity_query = " ".join(dict.fromkeys(str(value) for value in anchors))
        if len(entity_query.split()) >= 4:
            combos.append(entity_query)

    if not combos:
        keywords = sorted(_keywords(claim_text), key=len, reverse=True)[:8]
        if keywords:
            combos.append(" ".join(keywords))
    if not combos and claim_text.strip():
        combos.append(claim_text[:150])
    return list(dict.fromkeys(query for query in combos if query.strip()))[:max_queries]


# ============================================================
# URL / DOMAIN HELPERS
# ============================================================


def normalize_domain(url: str) -> str:

    if not url:
        return ""

    value = url.strip()

    if not value.startswith(("http://", "https://")):
        value = "https://" + value

    try:

        hostname = (urlparse(value).hostname or "").lower()

        if hostname.startswith("www."):
            hostname = hostname[4:]

        return hostname

    except Exception:
        return ""


def is_trusted_domain(domain: str) -> bool:

    normalized = normalize_domain(domain)

    if not normalized:
        return False

    for trusted in TRUSTED_DOMAINS:

        trusted = trusted.lower()

        if normalized == trusted or normalized.endswith("." + trusted):
            return True

    return False


def _publisher_alias_matches(text: str, alias: str) -> bool:
    """Match an OCR branding token without accepting arbitrary substrings."""
    value = unicodedata.normalize("NFC", str(text or "")).casefold()
    token = unicodedata.normalize("NFC", str(alias or "")).casefold()
    if not value or not token:
        return False
    if token.isascii():
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", value))
    return token in value


def detect_publisher(ocr_text: str, ocr_attempts: list = None) -> dict:
    """Identify exact OCR branding evidence; a logo clue is never source proof."""
    evidence_inputs = [("merged_ocr", str(ocr_text or ""))]
    evidence_inputs.extend(
        (str(item.get("name") or item.get("pass") or "ocr_pass"), str(item.get("raw_text") or ""))
        for item in (ocr_attempts or []) if isinstance(item, dict)
    )
    for publisher in PUBLISHER_CATALOG.values():
        matches = []
        for pass_name, text in evidence_inputs:
            for alias in publisher["aliases"]:
                if _publisher_alias_matches(text, alias):
                    matches.append({"ocr_pass": pass_name, "matched_alias": alias})
        if matches:
            return {
                "detected": True, "name": publisher["name"], "domain": publisher["domain"],
                "confidence": "MEDIUM", "method": "EXACT_OCR_BRANDING_TOKEN",
                "evidence": matches,
                "note": "OCR branding only targets an official-domain search; it does not authenticate the media or claim.",
            }
    return {"detected": False, "name": None, "domain": None, "confidence": "NONE",
            "method": "NO_RELIABLE_PUBLISHER_CLUE", "evidence": [],
            "note": "No exact configured publisher branding token was recovered from OCR."}


def reconstruct_bangla_headline(ocr_text: str) -> str:
    """Join the strongest adjacent Bangla OCR lines into a searchable headline."""
    lines = [re.sub(r"\s+", " ", line).strip(" -–—|:।") for line in str(ocr_text or "").splitlines()]
    runs, current = [], []
    for line in lines:
        bangla = sum("\u0980" <= ch <= "\u09ff" for ch in line)
        if bangla >= 6 and bangla / max(len(line), 1) >= .45:
            current.append(line)
        elif current:
            runs.append(current); current = []
    if current:
        runs.append(current)
    if not runs:
        return ""
    candidate = max(runs, key=lambda run: sum(len(line) for line in run))
    return _normalize_claim_text(" ".join(candidate))


def reconstruct_news_headline(normalized_text: str) -> dict:
    """Return a traceable candidate and explicitly grade its completeness."""
    lines = [_normalize_claim_text(line) for line in str(normalized_text or "").splitlines()]
    def useful_line(line):
        bangla = sum("\u0980" <= ch <= "\u09ff" for ch in line)
        latin_words = re.findall(r"[A-Za-z]{2,}", line)
        if bangla and latin_words:
            return bangla >= 6 and len(latin_words) <= 1
        return bangla >= 4 or len(latin_words) >= 4
    lines = [line for line in lines if line and useful_line(line)
             and (extract_entities(line).get("dates")
                  or not _is_social_ui_or_ocr_garbage(line))]
    lines = _deduplicate_ocr_lines(lines)
    if not lines:
        return {"text": "", "status": "NOT_FOUND", "source_lines": [],
                "reasons": ["NO_COHERENT_OCR_LINES"]}
    candidates = []
    for index in range(len(lines)):
        for width in (1, 2, 3):
            source = lines[index:index + width]
            if len(source) != width:
                continue
            if width > 1:
                # Do not let an unanchored one-token OCR fragment win merely
                # because longer windows receive a larger length score.
                invalid_edge = False
                for edge in (source[0], source[-1]):
                    # Whitespace tokens are intentional here: Unicode regex
                    # word runs split Bengali base letters from combining marks.
                    edge_words = edge.split()
                    edge_entities = extract_entities(edge)
                    edge_anchor = any(edge_entities.get(key) for key in
                                      ("events", "locations", "dates", "persons", "organizations"))
                    if len(edge_words) < 2 and not edge_anchor:
                        invalid_edge = True
                        break
                if invalid_edge:
                    continue
            text = _normalize_claim_text(" ".join(source))
            fact_checkable, reason = _is_fact_checkable_sentence(text)
            entities = extract_entities(text)
            semantic_anchors = sum(bool(entities.get(key)) for key in
                                   ("events", "locations", "dates", "persons", "organizations"))
            numeric_anchors = int(bool(entities.get("numbers")))
            words = re.findall(r"[^\W\d_]+", text, re.UNICODE)
            has_event = bool(entities.get("events"))
            has_date = bool(entities.get("dates"))
            score = (len(words) + semantic_anchors * 4 + numeric_anchors
                     + (8 if fact_checkable else 0) + (14 if has_event and has_date else 0))
            candidates.append((score, text, source, fact_checkable, reason, semantic_anchors))
    _, text, source, fact_checkable, reason, semantic_anchors = max(candidates, key=lambda item: item[0])
    complete = (fact_checkable and len(re.findall(r"[^\W\d_]+", text, re.UNICODE)) >= 4
                and semantic_anchors >= 1 and not _is_social_ui_or_ocr_garbage(text))
    reasons = [] if complete else [reason if not fact_checkable else "INSUFFICIENT_COHERENT_CONTEXT"]
    entities = extract_entities(text)
    return {"text": text, "status": "COMPLETE" if complete else "INCOMPLETE",
            "source_lines": source, "reasons": reasons,
            "entities": entities, "language": _detect_text_language(text),
            "date_text": entities.get("dates", [None])[0] if entities.get("dates") else None}


# ============================================================
# DUCKDUCKGO SEARCH
# ============================================================


def _decode_ddg_url(url: str) -> str:
    value = str(url or "").strip()
    if value.startswith("//"):
        value = "https:" + value
    parsed = urlparse(value)
    if parsed.netloc.endswith("duckduckgo.com"):
        target = parse_qs(parsed.query).get("uddg", [""])[0]
        if target:
            return unquote(target)
    return value


def _run_ddg_search(query: str, max_results: int) -> dict:

    if not BS4_AVAILABLE:
        return {"status": "SEARCH_FAILED", "results": [],
                "network_request_attempted": False,
                "error": "beautifulsoup4 not installed"}

    # PATCH (DDG CIRCUIT BREAKER): short-circuit immediately if the breaker
    # has already tripped — this is what turns "350 sequential timeout
    # hangs" into "1 warning message, then instant no-op for the rest of
    # the run."
    if _ddg_circuit_is_open():
        return {"status": "SEARCH_FAILED", "results": [],
                "network_request_attempted": False, "error": "DDG_CIRCUIT_OPEN"}

    try:

        response = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={"User-Agent": "Mozilla/5.0 " "(TrueLens fact-check bot)"},
            timeout=REQUEST_TIMEOUT,
        )

        response.raise_for_status()

        response_diagnostics = {
            "network_request_attempted": True,
            "http_status": response.status_code,
            "content_type": response.headers.get("Content-Type"),
            "response_length": len(response.content or b""),
            "final_url": response.url,
            "redirect_count": len(response.history),
        }
        body_lower = response.text.casefold()
        challenge_tokens = {"captcha": "captcha", "anomaly": "anomaly-modal",
                            "bot_challenge": "bot challenge",
                            "verify_human": "verify you are human"}
        challenges = [name for name, token in challenge_tokens.items() if token in body_lower]

        soup = BeautifulSoup(response.text, "html.parser")

        results = []
        containers = soup.select(".result, .web-result")
        if challenges:
            _ddg_record_failure("anti-bot response")
            return {**response_diagnostics, "status": "BLOCKED_RESPONSE", "results": [],
                    "challenge_indicators": challenges,
                    "result_container_count": len(containers),
                    "title_selector_count": len(soup.select(".result__title, .result__a")),
                    "raw_parsed_result_count": 0}

        for result in containers:

            title_tag = result.select_one(".result__title") or result.select_one(".result__a")

            if not title_tag:
                continue

            link_tag = title_tag.find("a") or result.select_one(".result__url")

            url = ""

            if link_tag:
                url = _decode_ddg_url(link_tag.get("href") or "")

            if not url:
                url_tag = result.select_one(".result__url")

                if url_tag:
                    url = _decode_ddg_url(url_tag.get("href") or url_tag.get_text(strip=True))

            snippet_tag = result.select_one(".result__snippet")

            title = title_tag.get_text(" ", strip=True)

            snippet = snippet_tag.get_text(
                " ", strip=True) if snippet_tag else ""

            domain = normalize_domain(url)

            if not domain:
                continue

            results.append(
                {
                    "title": title,
                    "snippet": snippet,
                    "url": url,
                    "domain": domain,
                    "trusted_domain": is_trusted_domain(domain),
                }
            )

            if len(results) >= max_results:
                break

        _ddg_record_success()
        return {**response_diagnostics,
                "status": "EVIDENCE_FOUND" if results else "INSUFFICIENT_EVIDENCE",
                "results": results, "challenge_indicators": [],
                "result_container_count": len(containers),
                "title_selector_count": len(soup.select(".result__title, .result__a")),
                "raw_parsed_result_count": len(results)}

    except requests.exceptions.HTTPError as e:
        status_code = getattr(e.response, "status_code", None)
        if status_code in {403, 429}:
            _ddg_record_failure(f"HTTP {status_code}")
        log.warning(f"DuckDuckGo search failed for '{query}': {e}")
        return {"status": "SEARCH_FAILED", "results": [],
                "network_request_attempted": True, "http_status": status_code,
                "error": str(e)}

    except (
        requests.exceptions.ConnectTimeout,
        requests.exceptions.ConnectionError,
        requests.exceptions.ReadTimeout,
    ) as e:
        # PATCH (DDG CIRCUIT BREAKER): these are connection-level failures
        # — the kind that mean "this host is unreachable from here," not
        # "no results for this query." Only these count toward tripping
        # the breaker.
        _ddg_record_failure(str(e))
        log.warning(f"DuckDuckGo connection failed for '{query}': {e}")
        return {"status": "SEARCH_FAILED", "results": [],
                "network_request_attempted": True, "error": str(e)}

    except Exception as e:

        log.warning(f"DuckDuckGo search failed " f"for '{query}': {e}")

        return {"status": "SEARCH_FAILED", "results": [],
                "network_request_attempted": True, "error": str(e)}


# ============================================================
# TRUSTED SOURCE SEARCH
# ============================================================


def search_trusted_sources(query: str, max_results: int = MAX_RESULTS_PER_QUERY, domains: list = None) -> dict:

    if not BS4_AVAILABLE:

        return {"found": False, "results": [], "requests_made": 0,
                "routed_queries": 1, "network_requests": 0,
                "status": "SEARCH_FAILED", "error": "beautifulsoup4 not installed",
                "provider": "duckduckgo", "configured": True,
                "available": False, "attempted": False}

    # Search small groups of trusted domains. Results are still domain-filtered
    # below, but latency is bounded to two requests with the default domain set.
    aggregated = []
    seen_urls = set()
    requests_made = 0
    raw_results = 0
    trusted_results = 0
    response_diagnostics = []
    provider_statuses = []

    eligible_domains = domains or TRUSTED_DOMAINS
    domain_groups = [
        eligible_domains[index: index + TRUSTED_DOMAIN_GROUP_SIZE]
        for index in range(0, len(eligible_domains), TRUSTED_DOMAIN_GROUP_SIZE)
    ]
    for domains in domain_groups:

        if len(aggregated) >= max_results:
            break

        # PATCH (DDG CIRCUIT BREAKER): stop looping remaining domains the
        # moment the breaker trips mid-loop, instead of finishing out all
        # 14 domains for this query even though every one will fail the
        # same way.
        if _ddg_circuit_is_open():
            break

        domain_filter = " OR ".join(f"site:{domain}" for domain in domains)
        per_domain_query = f"{query} ({domain_filter})"

        raw_response = _run_ddg_search(per_domain_query, max_results)
        if isinstance(raw_response, list):
            # Backward-compatible seam for historical mocks.
            raw_response = {"status": "EVIDENCE_FOUND" if raw_response else "INSUFFICIENT_EVIDENCE",
                            "results": raw_response, "network_request_attempted": True,
                            "raw_parsed_result_count": len(raw_response)}
        if raw_response.get("network_request_attempted"):
            requests_made += 1
        results = raw_response.get("results", [])
        raw_results += int(raw_response.get("raw_parsed_result_count", len(results)) or 0)
        provider_statuses.append(raw_response.get("status", "SEARCH_FAILED"))
        response_diagnostics.append({key: raw_response.get(key) for key in (
            "status", "http_status", "content_type", "response_length", "final_url",
            "redirect_count", "challenge_indicators", "result_container_count",
            "title_selector_count", "raw_parsed_result_count", "error")})

        for result in results:

            url = result.get("url", "")

            canonical = url.lower().strip()

            if canonical in seen_urls:
                continue

            if not is_trusted_domain(result.get("domain", "")):
                continue
            trusted_results += 1

            seen_urls.add(canonical)

            result["query_used"] = per_domain_query

            aggregated.append(result)

            if len(aggregated) >= max_results:
                break

    blocked = any(status == "BLOCKED_RESPONSE" for status in provider_statuses)
    failed = any(status == "SEARCH_FAILED" for status in provider_statuses)
    status = ("EVIDENCE_FOUND" if aggregated else "SEARCH_FAILED"
              if failed or blocked or _ddg_circuit_is_open()
              else "INSUFFICIENT_EVIDENCE")
    return {
        "found": bool(aggregated),
        "results": aggregated,
        "requests_made": requests_made,
        "routed_queries": 1,
        "network_requests": requests_made,
        "provider": "duckduckgo",
        "configured": True,
        "available": BS4_AVAILABLE and not _ddg_circuit_is_open(),
        "attempted": requests_made > 0,
        "status": status,
        "blocked_response": blocked,
        "raw_parsed_results": raw_results,
        "trusted_results": trusted_results,
        "duplicates_filtered": max(0, trusted_results - len(aggregated)),
        "response_diagnostics": response_diagnostics,
    }


# ============================================================
# GOOGLE FACT CHECK API
# ============================================================


def query_google_factcheck(claim_text: str, api_key: str, language: str = "en") -> dict:

    if not api_key:
        return {"found": False, "results": [], "status": "NOT_CONFIGURED",
                "configured": False, "attempted": False, "network_requests": 0}

    try:

        response = requests.get(
            "https://factchecktools.googleapis.com/v1alpha1/claims:search",
            params={"key": api_key, "query": claim_text,
                    "languageCode": "bn" if language == "bn" else "en", "pageSize": 3},
            timeout=REQUEST_TIMEOUT,
        )

        response.raise_for_status()

        data = response.json()

        results = []

        for item in data.get("claims", [])[:3]:

            review = item.get("claimReview", [{}])[0]

            publisher = review.get("publisher", {}).get("name", "Unknown")
            review_url = review.get("url", "")
            publisher_domain = normalize_domain(review_url)

            results.append(
                {
                    "claim_text": item.get("text", ""),
                    "verdict": review.get("textualRating", "Unknown"),
                    "source": publisher_domain or publisher,
                    "publisher": publisher,
                    "url": review_url,
                    "source_type": "fact_check_database",
                }
            )

        return {"found": bool(results), "results": results,
                "status": "EVIDENCE_FOUND" if results else "INSUFFICIENT_EVIDENCE",
                "configured": True, "attempted": True, "network_requests": 1}

    except Exception as e:

        return {"found": False, "results": [], "error": str(e),
                "status": "SEARCH_FAILED", "configured": True,
                "attempted": True, "network_requests": 1}


# ============================================================
# NEWS API
# ============================================================


def query_news_api(claim_text: str, api_key: str, language: str = "en") -> dict:

    if not api_key:
        return {"found": False, "articles": [], "status": "NOT_CONFIGURED",
                "configured": False, "attempted": False, "network_requests": 0}

    try:

        params = {
            "apiKey": api_key,
            "q": " ".join(claim_text.split()[:8]),
            "sortBy": "relevancy",
            "pageSize": 3,
        }
        # NewsAPI does not list Bengali among its supported language filters;
        # omitting the filter preserves the Unicode query instead of forcing English.
        if language != "bn":
            params["language"] = "en"
        response = requests.get(
            "https://newsapi.org/v2/everything",
            params=params,
            timeout=REQUEST_TIMEOUT,
        )

        response.raise_for_status()

        articles = response.json().get("articles", [])

        clean_articles = []

        for article in articles[:3]:

            clean_articles.append(
                {
                    "title": article.get("title", ""),
                    "source": normalize_domain(article.get("url", "")) or article.get("source", {}).get("name", "Unknown"),
                    "publisher": article.get("source", {}).get("name", "Unknown"),
                    "url": article.get("url", ""),
                    "description": article.get("description", ""),
                }
            )

        return {"found": bool(clean_articles), "articles": clean_articles,
                "status": "EVIDENCE_FOUND" if clean_articles else "INSUFFICIENT_EVIDENCE",
                "configured": True, "attempted": True, "network_requests": 1,
                "language_filter": None if language == "bn" else "en"}

    except Exception as e:

        return {"found": False, "articles": [], "error": str(e),
                "status": "SEARCH_FAILED", "configured": True,
                "attempted": True, "network_requests": 1}


# ============================================================
# EVIDENCE COMPARISON
# ============================================================

_NEGATION_PHRASES = [
    "false",
    "fake",
    "hoax",
    "debunked",
    "denies",
    "denied",
    "no evidence",
    "incorrect",
    "misleading",
    "fabricated",
    "untrue",
    "disputed",
    "disproven",
    "did not",
    "never happened",
    "out of context",
    "not true",
]

_SUPPORT_PHRASES = [
    "confirmed",
    "verified",
    "officially confirmed",
    "official statement",
    "according to police",
    "according to authorities",
    "officials said",
]


def _contains_phrase(text: str, phrases: list) -> bool:

    lowered = text.lower()

    return any(phrase in lowered for phrase in phrases)


def _text_similarity(claim_text: str, evidence_text: str) -> dict:

    if not evidence_text.strip():

        return {
            "verdict": "UNRELATED",
            "overlap_score": 0.0,
            "keyword_overlap": 0.0,
            "sequence_similarity": 0.0,
        }

    claim_kw = _keywords(claim_text)

    evidence_kw = _keywords(evidence_text)

    if claim_kw and evidence_kw:

        keyword_overlap = len(claim_kw & evidence_kw) / \
            len(claim_kw | evidence_kw)

    else:
        keyword_overlap = 0.0

    seq_ratio = SequenceMatcher(
        None, claim_text.lower(), evidence_text.lower()).ratio()

    score = round(keyword_overlap * 0.7 + seq_ratio * 0.3, 3)

    evidence_lower = evidence_text.lower()

    has_negation = _contains_phrase(evidence_lower, _NEGATION_PHRASES)

    # IMPORTANT:
    # Words such as "confirmed" alone do NOT
    # prove the extracted claim is true.
    #
    # Therefore support language only becomes
    # useful when similarity is already strong.

    has_support = _contains_phrase(evidence_lower, _SUPPORT_PHRASES)

    if score < 0.15:

        verdict = "UNRELATED"

    elif has_negation and score >= 0.25:

        verdict = "CONTRADICTED"

    elif score >= 0.50 and has_support:

        verdict = "CORROBORATED"

    elif score >= 0.60:

        verdict = "CORROBORATED"

    elif score >= 0.25:

        verdict = "RELATED"

    else:

        verdict = "UNRELATED"

    return {
        "verdict": verdict,
        "overlap_score": score,
        "keyword_overlap": round(keyword_overlap, 3),
        "sequence_similarity": round(seq_ratio, 3),
    }


# ============================================================
# ENTITY COMPARISON
# ============================================================


def compare_entities(claim_entities: dict, evidence_entities: dict) -> dict:

    matches = []
    mismatches = []

    # Only call an entity a mismatch if BOTH
    # sides actually contain that entity type.
    #
    # Missing evidence is not the same thing
    # as contradictory evidence.

    for key in ["locations", "dates", "persons", "organizations"]:

        c_vals = {str(v).lower().strip()
                  for v in claim_entities.get(key, []) if str(v).strip()}

        e_vals = {str(v).lower().strip()
                  for v in evidence_entities.get(key, []) if str(v).strip()}

        if not c_vals or not e_vals:
            continue

        if c_vals & e_vals:
            matches.append(key)
        else:
            mismatches.append(key)

    # Numbers require more caution.
    c_nums = {n.get("value") for n in claim_entities.get(
        "numbers", []) if isinstance(n, dict)}

    e_nums = {n.get("value") for n in evidence_entities.get(
        "numbers", []) if isinstance(n, dict)}

    if c_nums and e_nums:

        if c_nums & e_nums:
            matches.append("numbers")
        else:
            mismatches.append("numbers")

    return {"matches": matches, "mismatches": mismatches}


# ============================================================
# CLAIM → EVIDENCE COMPARISON
# ============================================================


def compare_claim_to_evidence(
    claim: dict,
    evidence_text: str,
    evidence_source: str,
    evidence_url: str,
    source_type: str = "trusted_search",
) -> dict:

    text_result = _text_similarity(claim["text"], evidence_text)

    evidence_entities = extract_entities(evidence_text)

    entity_result = compare_entities(claim["entities"], evidence_entities)

    verdict = text_result["verdict"]

    # Entity mismatches are important,
    # but ONLY downgrade strong corroboration.
    if entity_result["mismatches"] and verdict == "CORROBORATED":
        verdict = "CONTRADICTED"

    trusted = is_trusted_domain(evidence_source)
    return {
        "source": evidence_source,
        "source_type": source_type,
        "url": evidence_url,
        "trusted_domain": trusted,
        "source_trust": {
            "trusted": trusted,
            "rationale": (
                "Domain is in the configured trusted-source allowlist."
                if trusted else
                "Domain is not in the configured trusted-source allowlist."
            ),
        },
        "matched_claim": claim.get("text"),
        "text_verdict": text_result["verdict"],
        "overlap_score": text_result["overlap_score"],
        "keyword_overlap": text_result["keyword_overlap"],
        "sequence_similarity": text_result["sequence_similarity"],
        "entity_matches": entity_result["matches"],
        "entity_mismatches": entity_result["mismatches"],
        "final_verdict": verdict,
    }


def _inspect_publisher_article(url: str, media_path: str = "",
                               photographic_regions: list = None) -> dict:
    """Read publisher-owned article metadata and compare its lead image.

    Search snippets remain discovery evidence.  This bounded follow-up records
    the publisher page's own headline and, when available, checks its declared
    lead image against the upload and detected photographic regions.
    """
    domain = normalize_domain(url)
    if not BS4_AVAILABLE or not url or not is_trusted_domain(domain):
        return {"status": "NOT_CHECKED", "reason": "INELIGIBLE_SOURCE_URL"}
    try:
        response = requests.get(
            url, headers={"User-Agent": "Mozilla/5.0 (TrueLens fact-check bot)"},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        headline_tag = (soup.select_one('meta[property="og:title"]')
                        or soup.select_one('meta[name="twitter:title"]'))
        image_tag = (soup.select_one('meta[property="og:image"]')
                     or soup.select_one('meta[name="twitter:image"]'))
        published_tag = (soup.select_one('meta[property="article:published_time"]')
                         or soup.select_one('meta[name="article:published_time"]'))
        headline = ((headline_tag.get("content") if headline_tag else "")
                    or (soup.title.get_text(" ", strip=True) if soup.title else ""))
        image_url = image_tag.get("content") if image_tag else ""
        result = {"status": "ARTICLE_RETRIEVED", "url": response.url,
                  "domain": normalize_domain(response.url),
                  "publisher_headline": _normalize_claim_text(headline),
                  "lead_image_url": image_url,
                  "published_date": ((published_tag.get("content", "")[:10]
                                      if published_tag else "") or None),
                  "image_comparison": {"status": "NOT_CHECKED"}}
        if not (image_url and media_path and IMAGEHASH_AVAILABLE):
            return result
        image_response = requests.get(
            image_url, headers={"User-Agent": "Mozilla/5.0 (TrueLens fact-check bot)"},
            timeout=REQUEST_TIMEOUT,
        )
        image_response.raise_for_status()
        from io import BytesIO
        with Image.open(BytesIO(image_response.content)) as remote_source:
            remote = ImageOps.exif_transpose(remote_source).convert("RGB")
            remote_hash = imagehash.phash(remote)
        candidates = []
        with Image.open(media_path) as local_source:
            local = ImageOps.exif_transpose(local_source).convert("RGB")
            candidates.append(("whole_upload", imagehash.phash(local)))
            for index, region in enumerate(photographic_regions or []):
                box = (region.get("bounding_box") or region.get("bbox")
                       or region.get("box"))
                if isinstance(box, (list, tuple)) and len(box) == 4:
                    x, y, third, fourth = [int(value) for value in box]
                    # Region detectors may emit either x1,y1,x2,y2 or x,y,w,h.
                    x2 = third if third > x else x + third
                    y2 = fourth if fourth > y else y + fourth
                    if x2 > x and y2 > y:
                        candidates.append((f"photographic_region_{index + 1}",
                                           imagehash.phash(local.crop((x, y, x2, y2)))))
        scope, distance = min(
            ((scope, int(remote_hash - candidate_hash))
             for scope, candidate_hash in candidates), key=lambda item: item[1]
        )
        result["image_comparison"] = {
            "status": ("VISUAL_SOURCE_MATCH" if distance <= VISUAL_SIMILARITY_MAX_DISTANCE
                       else "NO_VISUAL_SOURCE_MATCH"),
            "scope": scope, "phash_distance": distance,
        }
        return result
    except Exception as exc:
        return {"status": "RETRIEVAL_FAILED", "url": url,
                "error": f"{type(exc).__name__}: {exc}"}


def _publisher_terms(text: str) -> set:
    """Canonical Bengali spelling variants for publisher-result routing only."""
    value = unicodedata.normalize("NFC", _normalize_claim_text(text)).casefold()
    value = value.replace("য়", "য়").replace("ড়", "ড়").replace("ঢ়", "ঢ়")
    # Do not measure Bengali tokens after _claim_key: that helper removes
    # combining vowel signs, making valid words such as "তিন" appear to have
    # only two characters and silently dropping useful identity evidence.
    return {token for token in re.findall(r"[\u0980-\u09ff]+|[a-z0-9]+", value)
            if len(token) > 2}


def _publisher_text_key(text: str) -> str:
    """Comparable publisher text with equivalent Bengali code points unified."""
    value = unicodedata.normalize("NFC", _normalize_claim_text(text)).casefold()
    value = value.replace("য়", "য়").replace("ড়", "ড়").replace("ঢ়", "ঢ়")
    return _claim_key(value)


def _publisher_headline_similarity(left: str, right: str) -> float:
    return round(SequenceMatcher(
        None, _publisher_text_key(left), _publisher_text_key(right)).ratio(), 3)


def _bangla_date_key(text: str):
    digits = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
    months = {
        "জানুয়ারি": 1, "জানুয়ারি": 1, "ফেব্রুয়ারি": 2, "ফেব্রুয়ারি": 2,
        "মার্চ": 3, "এপ্রিল": 4, "মে": 5, "জুন": 6, "জুলাই": 7,
        "আগস্ট": 8, "সেপ্টেম্বর": 9, "অক্টোবর": 10, "নভেম্বর": 11,
        "ডিসেম্বর": 12,
    }
    value = unicodedata.normalize("NFC", str(text or "")).translate(digits)
    match = re.search(r"(\d{1,2})\s+(%s)\s+(\d{4})" % "|".join(months), value)
    if not match:
        return None
    return f"{int(match.group(3)):04d}-{months[match.group(2)]:02d}-{int(match.group(1)):02d}"


def _enrich_news_card_headline(fields: dict, ocr_attempts: list) -> dict:
    """Recover a missing adjacent headline line from already-produced OCR."""
    regions = (fields or {}).get("regions") or {}
    headline_region = regions.get("headline") or {}
    structured = _normalize_claim_text(headline_region.get("text", ""))
    if not structured or len(structured.split()) >= 6:
        return fields
    structured_terms = _publisher_terms(structured)
    if len(structured_terms) < 2:
        return fields
    candidates = []
    for attempt in ocr_attempts or []:
        lines = []
        for raw_line in str(attempt.get("raw_text") or "").splitlines():
            line = _normalize_claim_text(raw_line)
            if (len(line.split()) < 2 or "prothomalo.com" in line.casefold()
                    or _bangla_date_key(line) or "ছবি" in line):
                continue
            bangla = sum("\u0980" <= char <= "\u09ff" for char in line)
            if bangla < 5:
                continue
            lines.append(line)
        for index, line in enumerate(lines):
            for window in (lines[index:index + 1], lines[index:index + 2]):
                candidate = _normalize_claim_text(" ".join(window))
                terms = _publisher_terms(candidate)
                overlap = len(structured_terms & terms)
                if overlap >= 2 and len(candidate.split()) > len(structured.split()):
                    candidates.append((overlap, len(terms), candidate))
    if not candidates:
        return fields
    _, _, enriched = max(candidates, key=lambda item: (item[0], item[1]))
    headline_region["text"] = enriched
    reconstruction = reconstruct_news_headline(enriched)
    reconstruction["status"] = "COMPLETE"
    reconstruction["reasons"] = list(dict.fromkeys(
        list(reconstruction.get("reasons") or []) + ["ADJACENT_EXISTING_OCR_HEADLINE_LINE"]
    ))
    headline_region["reconstruction"] = reconstruction
    headline_region["structured_text_before_enrichment"] = structured
    return fields


def _news_card_photo_crops(image: Image.Image, fields: dict) -> list:
    """Return bounded photo candidates using the existing card text regions."""
    width, height = image.size
    regions = (fields or {}).get("regions") or {}
    headline_box = (regions.get("headline") or {}).get("bounding_box") or []
    caption_box = (regions.get("caption") or {}).get("bounding_box") or []
    boxes = []
    if len(headline_box) == 4 and len(caption_box) == 4:
        top = max(0, int(headline_box[3] * .85))
        bottom = min(height, int(caption_box[1] + height * .10))
        if bottom - top >= height * .25:
            boxes.append((0, top, width, bottom))
    # Common publisher cards put the photograph between the bounded headline
    # and credit/caption bands. These are layout candidates, not verdict rules.
    boxes.extend([
        (0, int(height * .25), width, int(height * .92)),
        (0, int(height * .30), width, int(height * .90)),
        (0, int(height * .35), width, int(height * .90)),
    ])
    unique = []
    for box in boxes:
        if box not in unique and box[3] > box[1]:
            unique.append(box)
    return [(f"card_photo_candidate_{index + 1}", image.crop(box), list(box))
            for index, box in enumerate(unique)]


def _feature_photo_comparison(image_bytes: bytes, media_path: str,
                              fields: dict) -> dict:
    """Geometrically link a publisher image to a photograph inside a card."""
    try:
        remote = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if remote is None:
            return {"status": "NOT_CHECKED", "reason": "SOURCE_IMAGE_DECODE_FAILED"}
        remote_scale = min(1.0, 1200 / max(remote.shape[:2]))
        if remote_scale < 1.0:
            remote = cv2.resize(remote, None, fx=remote_scale, fy=remote_scale,
                                interpolation=cv2.INTER_AREA)
        with Image.open(media_path) as source:
            local = ImageOps.exif_transpose(source).convert("RGB")
        detector = cv2.SIFT_create(nfeatures=1000)
        remote_points, remote_descriptors = detector.detectAndCompute(remote, None)
        if remote_descriptors is None or len(remote_points) < 8:
            return {"status": "NOT_CHECKED", "reason": "SOURCE_IMAGE_FEATURES_INSUFFICIENT"}
        best = {"status": "NO_VISUAL_SOURCE_MATCH", "inliers": 0,
                "good_matches": 0, "inlier_ratio": 0.0}
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        for scope, crop, box in _news_card_photo_crops(local, fields):
            candidate = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2GRAY)
            candidate_scale = min(1.0, 900 / max(candidate.shape[:2]))
            if candidate_scale < 1.0:
                candidate = cv2.resize(candidate, None, fx=candidate_scale,
                                       fy=candidate_scale, interpolation=cv2.INTER_AREA)
            local_points, local_descriptors = detector.detectAndCompute(candidate, None)
            if local_descriptors is None or len(local_points) < 8:
                continue
            pairs = matcher.knnMatch(remote_descriptors, local_descriptors, k=2)
            good = [first for first, second in pairs if first.distance < .75 * second.distance]
            if len(good) < 8:
                continue
            source_points = np.float32(
                [remote_points[item.queryIdx].pt for item in good]).reshape(-1, 1, 2)
            card_points = np.float32(
                [local_points[item.trainIdx].pt for item in good]).reshape(-1, 1, 2)
            _, mask = cv2.findHomography(source_points, card_points, cv2.RANSAC, 5.0)
            inliers = int(mask.sum()) if mask is not None else 0
            ratio = inliers / max(1, len(good))
            candidate_result = {
                "status": ("VISUAL_SOURCE_MATCH" if inliers >= 8 and ratio >= .30
                           else "NO_VISUAL_SOURCE_MATCH"),
                "method": "SIFT_RANSAC_GEOMETRIC_LINK", "scope": scope,
                "bounding_box": box, "good_matches": len(good),
                "inliers": inliers, "inlier_ratio": round(ratio, 3),
            }
            if (inliers, ratio) > (best.get("inliers", 0), best.get("inlier_ratio", 0)):
                best = candidate_result
        return best
    except Exception as exc:
        return {"status": "NOT_CHECKED", "reason": f"{type(exc).__name__}: {exc}"}


def _perceptual_photo_distance(image_bytes: bytes, media_path: str, fields: dict):
    """Cheaply rank source images before geometric verification."""
    if not IMAGEHASH_AVAILABLE:
        return None
    try:
        from io import BytesIO
        with Image.open(BytesIO(image_bytes)) as remote_source:
            remote_hash = imagehash.phash(ImageOps.exif_transpose(remote_source).convert("RGB"))
        with Image.open(media_path) as local_source:
            local = ImageOps.exif_transpose(local_source).convert("RGB")
            distances = [int(remote_hash - imagehash.phash(crop))
                         for _, crop, _ in _news_card_photo_crops(local, fields)]
        return min(distances) if distances else None
    except Exception:
        return None


def _prothomalo_search_results(query: str) -> list:
    response = requests.get(
        "https://www.prothomalo.com/search", params={"q": query},
        headers={"User-Agent": "Mozilla/5.0 (TrueLens source verifier)"},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    results = []
    for anchor in soup.select("h3 a[href]"):
        url = anchor.get("href", "")
        if normalize_domain(url) != "prothomalo.com":
            continue
        title = _normalize_claim_text(anchor.get_text(" ", strip=True))
        if title and url and not any(item["url"] == url for item in results):
            results.append({"title": title, "url": url, "method": "PUBLISHER_SEARCH"})
    return results[:12]


def _prothomalo_rss_results() -> list:
    response = requests.get(
        "https://www.prothomalo.com/stories.rss",
        headers={"User-Agent": "Mozilla/5.0 (TrueLens source verifier)"},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    root = ET.fromstring(response.content)
    media_namespace = "http://search.yahoo.com/mrss/"
    results = []
    for item in root.findall(".//item")[:80]:
        link = item.findtext("link", "").strip()
        title = item.findtext("title", "").strip()
        media = (item.find(f"{{{media_namespace}}}thumbnail")
                 or item.find(f"{{{media_namespace}}}content"))
        media_title = item.find(f".//{{{media_namespace}}}title")
        published = item.findtext("pubDate", "").strip()
        published_date = None
        if published:
            try:
                published_date = datetime.strptime(
                    published[:16], "%a, %d %b %Y").date().isoformat()
            except ValueError:
                pass
        if link and title and normalize_domain(link) == "prothomalo.com":
            results.append({
                "title": _normalize_claim_text(title),
                "url": link, "method": "PUBLISHER_RSS",
                "published_date": published_date,
                "image_url": media.get("url", "") if media else "",
                "caption": _normalize_claim_text(
                    " ".join(media_title.itertext()) if media_title is not None else ""),
            })
    return results


def verify_prothomalo_news_card(fields: dict, media_path: str) -> dict:
    """Retrieve and compare an unregistered Prothom Alo card to publisher data."""
    regions = (fields or {}).get("regions") or {}
    headline = _normalize_claim_text((regions.get("headline") or {}).get("text", ""))
    caption = _normalize_claim_text((regions.get("caption") or {}).get("text", ""))
    footer = _normalize_claim_text((regions.get("footer") or {}).get("text", ""))
    card_date = _bangla_date_key(footer)
    if not (fields or {}).get("applicable") or not headline or not media_path:
        return {"status": "NOT_APPLICABLE", "verified_original": False,
                "confirmed_alteration": False}

    def publisher_search():
        results = _prothomalo_search_results(headline)
        words = headline.split()
        if not results and len(words) > 6:
            results = _prothomalo_search_results(" ".join(words[:6]))
            for item in results:
                item["method"] = "PUBLISHER_SEARCH_SHORT_HEADLINE_FALLBACK"
        return results

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            search_future = executor.submit(publisher_search)
            rss_future = executor.submit(_prothomalo_rss_results)
            search_results = search_future.result()
            rss_results = rss_future.result()
    except Exception as exc:
        return {"status": "RETRIEVAL_FAILED", "verified_original": False,
                "confirmed_alteration": False,
                "error": f"{type(exc).__name__}: {exc}"}

    candidates = []
    seen = set()
    for item in search_results + rss_results:
        if item["url"] not in seen:
            seen.add(item["url"])
            candidates.append(item)

    # Publisher-search results with the strongest title relationship are
    # inspected first; RSS supplies direct current lead images even when an
    # edited headline no longer retrieves its original article.
    for item in candidates:
        item["headline_similarity"] = _publisher_headline_similarity(
            headline, item.get("title", ""))
        item["headline_term_overlap"] = len(
            _publisher_terms(headline) & _publisher_terms(item.get("title", "")))
        item["card_date_match"] = bool(
            card_date and item.get("published_date") == card_date)
    search_to_inspect = sorted(
        (item for item in candidates if str(item.get("method", "")).startswith("PUBLISHER_SEARCH")),
        key=lambda item: item["headline_similarity"], reverse=True)[:2]
    with ThreadPoolExecutor(max_workers=2) as executor:
        inspected = list(executor.map(
            lambda item: _inspect_publisher_article(item["url"]), search_to_inspect))
    for item, article in zip(search_to_inspect, inspected):
        if article.get("status") == "ARTICLE_RETRIEVED":
            item["title"] = article.get("publisher_headline") or item["title"]
            item["image_url"] = article.get("lead_image_url", "")
            item["published_date"] = article.get("published_date") or item.get("published_date")
            item["headline_similarity"] = _publisher_headline_similarity(
                headline, item["title"])
            item["headline_term_overlap"] = len(
                _publisher_terms(headline) & _publisher_terms(item["title"]))
            item["card_date_match"] = bool(
                card_date and item.get("published_date") == card_date)

    def download_candidate(item):
        image_url = item.get("image_url", "")
        if not image_url:
            return item
        try:
            response = requests.get(
                image_url, headers={"User-Agent": "Mozilla/5.0 (TrueLens source verifier)"},
                timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            item["_image_bytes"] = response.content
        except Exception as exc:
            item["image_comparison"] = {
                "status": "NOT_CHECKED", "reason": f"{type(exc).__name__}: {exc}"}
        return item

    headline_terms = _publisher_terms(headline)
    image_candidates = []
    for item in candidates:
        if not item.get("image_url"):
            continue
        title_terms = _publisher_terms(item.get("title", ""))
        # Search results are already ranked by the publisher. RSS is broader,
        # so retain items with subject overlap before downloading thumbnails.
        if (str(item.get("method", "")).startswith("PUBLISHER_SEARCH")
                or len(headline_terms & title_terms) >= 2
                or item.get("card_date_match")):
            image_candidates.append(item)
    # Network reads can overlap, while Pillow/OpenCV decoding remains on this
    # thread for deterministic behavior across Windows builds.
    with ThreadPoolExecutor(max_workers=4) as executor:
        ranked = list(executor.map(download_candidate, image_candidates[:25]))
    for item in ranked:
        if item.get("_image_bytes"):
            item["perceptual_distance"] = _perceptual_photo_distance(
                item["_image_bytes"], media_path, fields)
    ranked.sort(key=lambda item: (
        item.get("perceptual_distance") is None,
        item.get("perceptual_distance") if item.get("perceptual_distance") is not None else 999,
        -item.get("headline_similarity", 0)))
    compared = []
    for item in ranked[:2]:
        if item.get("_image_bytes"):
            item["image_comparison"] = _feature_photo_comparison(
                item.pop("_image_bytes"), media_path, fields)
        compared.append(item)
    for item in ranked[2:]:
        item.pop("_image_bytes", None)
    visual_matches = [item for item in compared
                      if (item.get("image_comparison") or {}).get("status") == "VISUAL_SOURCE_MATCH"]
    visual_matches.sort(key=lambda item: (
        (item.get("image_comparison") or {}).get("inliers", 0),
        item.get("headline_similarity", 0)), reverse=True)
    linked = visual_matches[0] if visual_matches else None
    if linked:
        similarity = linked.get("headline_similarity", 0)
        term_overlap = linked.get("headline_term_overlap", 0)
        source_caption = linked.get("caption", "")
        caption_similarity = (round(SequenceMatcher(
            None, _claim_key(caption), _claim_key(source_caption)).ratio(), 3)
            if caption and source_caption else None)
        altered = similarity < .55
        # Publisher video/article headlines often restate the same event with
        # different lead wording. A strong normalized lexical core plus the
        # geometrically linked photograph resolves that identity without
        # requiring near-verbatim text.
        original = similarity >= .72 or (similarity >= .58 and term_overlap >= 5)
        return {
            "status": ("SOURCE_VERIFIED_ALTERED_NEWS_CARD" if altered else
                       "SOURCE_VERIFIED_ORIGINAL_NEWS_CARD" if original else
                       "SOURCE_LINKED_TEXT_INCONCLUSIVE"),
            "verified_original": original, "confirmed_alteration": altered,
            "publisher": "Prothom Alo", "publisher_domain": "prothomalo.com",
            "source_url": linked["url"], "retrieval_method": linked.get("method"),
            "card_date": card_date, "source_date": linked.get("published_date"),
            "candidate_headline": headline, "source_headline": linked.get("title"),
            "headline_similarity": similarity, "headline_term_overlap": term_overlap,
            "candidate_caption": caption,
            "source_caption": source_caption,
            "caption_similarity": caption_similarity,
            "caption_comparison_status": (
                "MATCHES_SOURCE" if caption_similarity is not None and caption_similarity >= .72
                else "DIFFERS_FROM_SOURCE" if caption_similarity is not None
                else "SOURCE_CAPTION_UNAVAILABLE"),
            "photo_comparison": linked.get("image_comparison"),
            "reason": ("The official Prothom Alo source uses the same photograph but a materially different headline."
                       if altered else "The official Prothom Alo source matches the card photograph and headline."
                       if original else "The photograph is linked to Prothom Alo, but headline agreement is inconclusive."),
            "evidence": [{"url": item["url"], "headline": item.get("title"),
                          "published_date": item.get("published_date"),
                          "headline_similarity": item.get("headline_similarity"),
                          "photo_comparison": item.get("image_comparison")}
                         for item in visual_matches[:3]],
        }
    context = max(candidates, key=lambda item: item.get("headline_similarity", 0), default=None)
    return {
        "status": "CONTEXT_MATCH_ONLY" if context and context.get("headline_similarity", 0) >= .72
                  else "NO_RELIABLE_SOURCE_MATCH",
        "verified_original": False, "confirmed_alteration": False,
        "publisher": "Prothom Alo", "publisher_domain": "prothomalo.com",
        "source_url": context.get("url") if context else None,
        "candidate_headline": headline,
        "source_headline": context.get("title") if context else None,
        "headline_similarity": context.get("headline_similarity") if context else None,
        "reason": "No publisher photograph link was established; text-only retrieval cannot authenticate the card.",
    }


# ============================================================
# CLAIM VERIFICATION
# ============================================================


def verify_claims(
    claims: list, publisher: dict = None, reconstructed_headline: str = "",
    media_path: str = "", photographic_regions: list = None,
) -> dict:

    if not claims:

        return {
            "claims_checked": 0,
            "verified_count": 0,
            "debunked_count": 0,
            "unverified_count": 0,
            "claim_results": [],
            "flags": [],
            "sources_used": [],
            "external_searches_performed": 0,
            "routed_queries": 0,
            "provider_diagnostics": {
                "duckduckgo": {"configured": True, "status": "NOT_APPLICABLE"},
                "google_factcheck": {"configured": bool(GOOGLE_FACTCHECK_API_KEY), "status": "NOT_APPLICABLE"},
                "news_api": {"configured": bool(NEWS_API_KEY), "status": "NOT_APPLICABLE"},
            },
        }

    flags = []
    claim_results = []

    verified_count = 0
    debunked_count = 0

    all_sources_used = set()
    external_searches_performed = 0
    routed_queries = 0
    provider_diagnostics = {
        "duckduckgo": {"configured": True, "available": BS4_AVAILABLE,
                       "attempted": False, "routed_queries": 0,
                       "network_requests": 0, "results_returned": 0,
                       "raw_parsed_results": 0, "trusted_results": 0,
                       "duplicates_filtered": 0, "response_diagnostics": [],
                       "accepted_evidence": 0, "failures": 0, "status": "INSUFFICIENT_EVIDENCE"},
        "google_factcheck": {"configured": bool(GOOGLE_FACTCHECK_API_KEY),
                             "attempted": False, "network_requests": 0,
                             "results_returned": 0, "accepted_evidence": 0,
                             "failures": 0,
                             "status": "INSUFFICIENT_EVIDENCE" if GOOGLE_FACTCHECK_API_KEY else "NOT_CONFIGURED"},
        "news_api": {"configured": bool(NEWS_API_KEY), "attempted": False,
                     "network_requests": 0, "results_returned": 0,
                     "accepted_evidence": 0, "failures": 0,
                     "status": "INSUFFICIENT_EVIDENCE" if NEWS_API_KEY else "NOT_CONFIGURED"},
    }
    search_cache = {}

    for claim in claims:

        evidence_comparisons = []
        search_statuses = []
        search_trace = []

        # ----------------------------------------------------
        # Trusted web sources
        # ----------------------------------------------------

        search_text = claim["text"]
        normalized_headline = _normalize_claim_text(reconstructed_headline)
        normalized_claim = _normalize_claim_text(claim["text"])
        if normalized_headline and normalized_claim in normalized_headline:
            search_text = normalized_headline
        queries = build_search_queries(search_text, extract_entities(search_text))
        publisher_domain = (publisher or {}).get("domain") if (publisher or {}).get("detected") else None
        if publisher_domain:
            queries = [claim["text"]] + queries

        for query in queries:
            routed_queries += 1
            provider_diagnostics["duckduckgo"]["routed_queries"] += 1

            cache_key = _claim_key(query)
            if cache_key in search_cache:
                trusted = search_cache[cache_key]
            else:
                domain_scope = [publisher_domain] if publisher_domain and query == claim["text"] else None
                trusted = search_trusted_sources(
                    query, max_results=MAX_RESULTS_PER_QUERY, domains=domain_scope)
                search_cache[cache_key] = trusted
                actual_requests = int(trusted.get("network_requests",
                                      trusted.get("requests_made", 0)) or 0)
                external_searches_performed += actual_requests
                provider_diagnostics["duckduckgo"]["network_requests"] += actual_requests
                provider_diagnostics["duckduckgo"]["attempted"] |= actual_requests > 0
                provider_diagnostics["duckduckgo"]["results_returned"] += len(trusted.get("results", []))
                provider_diagnostics["duckduckgo"]["raw_parsed_results"] += int(trusted.get("raw_parsed_results", 0) or 0)
                provider_diagnostics["duckduckgo"]["trusted_results"] += int(trusted.get("trusted_results", 0) or 0)
                provider_diagnostics["duckduckgo"]["duplicates_filtered"] += int(trusted.get("duplicates_filtered", 0) or 0)
                provider_diagnostics["duckduckgo"]["response_diagnostics"].extend(trusted.get("response_diagnostics", []))
                provider_diagnostics["duckduckgo"]["status"] = trusted.get("status", "INSUFFICIENT_EVIDENCE")
                provider_diagnostics["duckduckgo"]["available"] = trusted.get(
                    "available", trusted.get("status") != "SEARCH_FAILED")
                if trusted.get("status") == "SEARCH_FAILED":
                    provider_diagnostics["duckduckgo"]["failures"] += 1
            search_statuses.append(trusted.get(
                "status", "INSUFFICIENT_EVIDENCE"))
            search_trace.append({
                "query": query,
                "status": trusted.get("status", "INSUFFICIENT_EVIDENCE"),
                "requests_made": int(trusted.get("requests_made", 0) or 0),
                "results": [{"title": result.get("title"), "url": result.get("url"),
                             "snippet": result.get("snippet"), "domain": result.get("domain"),
                             "query_used": result.get("query_used", query),
                             "publisher_identity": result.get("domain"),
                             "trusted_domain": is_trusted_domain(result.get("domain", "")),
                             "source_trust_rationale": (
                                 "Domain is in the configured trusted-source allowlist."
                                 if is_trusted_domain(result.get("domain", "")) else
                                 "Domain is not in the configured trusted-source allowlist."
                             )}
                            for result in trusted.get("results", [])],
                "error": trusted.get("error"),
                "provider_diagnostics": {
                    "blocked_response": trusted.get("blocked_response", False),
                    "raw_parsed_results": trusted.get("raw_parsed_results", 0),
                    "trusted_results": trusted.get("trusted_results", 0),
                    "duplicates_filtered": trusted.get("duplicates_filtered", 0),
                    "responses": trusted.get("response_diagnostics", []),
                },
            })

            for result in trusted.get("results", []):

                evidence_text = f"{result.get('title', '')} " f"{result.get('snippet', '')}"

                comp = compare_claim_to_evidence(
                    claim=claim,
                    evidence_text=evidence_text,
                    evidence_source=result.get("domain", "unknown"),
                    evidence_url=result.get("url", ""),
                    source_type=("official_publisher_search" if publisher_domain and result.get("domain") == publisher_domain else "trusted_web_search"),
                )
                comp.update({"title": result.get("title"),
                             "snippet": result.get("snippet"), "query": query,
                             "publisher_identity": result.get("domain"),
                             "detected_media_publisher": (publisher or {}).get("name"),
                             "detected_media_publisher_domain": (publisher or {}).get("domain")})

                configured_publisher = next(
                    (entry for entry in PUBLISHER_CATALOG.values()
                     if entry.get("domain") == result.get("domain")), None)
                if configured_publisher:
                    article = _inspect_publisher_article(
                        result.get("url", ""), media_path, photographic_regions)
                    comp["publisher_article"] = article
                    comp["retrieved_publisher"] = {
                        "name": configured_publisher.get("name"),
                        "domain": configured_publisher.get("domain"),
                        "method": "SEARCH_RESULT_AND_PUBLISHER_PAGE",
                        "logo_authenticated": False,
                    }
                    article_headline = article.get("publisher_headline", "")
                    if article_headline:
                        page_comp = compare_claim_to_evidence(
                            claim, article_headline, result.get("domain", "unknown"),
                            result.get("url", ""), "official_publisher_article")
                        for key in ("text_verdict", "overlap_score", "keyword_overlap",
                                    "sequence_similarity", "entity_matches",
                                    "entity_mismatches", "final_verdict"):
                            comp[key] = page_comp[key]

                evidence_comparisons.append(comp)

                if result.get("domain"):
                    all_sources_used.add(result["domain"])

        # ----------------------------------------------------
        # Google Fact Check
        # ----------------------------------------------------

        if GOOGLE_FACTCHECK_API_KEY:

            factcheck = query_google_factcheck(
                claim["text"], GOOGLE_FACTCHECK_API_KEY, claim.get("language", "en"))
            external_searches_performed += int(factcheck.get("network_requests", 0) or 0)
            provider_diagnostics["google_factcheck"].update({
                "attempted": factcheck.get("attempted", False),
                "network_requests": provider_diagnostics["google_factcheck"]["network_requests"] + int(factcheck.get("network_requests", 0) or 0),
                "results_returned": provider_diagnostics["google_factcheck"]["results_returned"] + len(factcheck.get("results", [])),
                "status": factcheck.get("status", "INSUFFICIENT_EVIDENCE"),
            })
            if factcheck.get("status") == "SEARCH_FAILED":
                provider_diagnostics["google_factcheck"]["failures"] += 1

            for item in factcheck.get("results", []):

                evidence_text = f"{item.get('claim_text', '')} " f"{item.get('verdict', '')}"

                comp = compare_claim_to_evidence(
                    claim=claim,
                    evidence_text=evidence_text,
                    evidence_source=item.get("source", "unknown"),
                    evidence_url=item.get("url", ""),
                    source_type="fact_check_database",
                )

                evidence_comparisons.append(comp)

                all_sources_used.add(item.get("source", "unknown"))

        # ----------------------------------------------------
        # News API
        # ----------------------------------------------------

        if NEWS_API_KEY:

            news_result = query_news_api(
                claim["text"], NEWS_API_KEY, claim.get("language", "en"))
            external_searches_performed += int(news_result.get("network_requests", 0) or 0)
            provider_diagnostics["news_api"].update({
                "attempted": news_result.get("attempted", False),
                "network_requests": provider_diagnostics["news_api"]["network_requests"] + int(news_result.get("network_requests", 0) or 0),
                "results_returned": provider_diagnostics["news_api"]["results_returned"] + len(news_result.get("articles", [])),
                "status": news_result.get("status", "INSUFFICIENT_EVIDENCE"),
            })
            if news_result.get("status") == "SEARCH_FAILED":
                provider_diagnostics["news_api"]["failures"] += 1

            for article in news_result.get("articles", []):

                evidence_text = f"{article.get('title', '')} " f"{article.get('description', '')}"

                comp = compare_claim_to_evidence(
                    claim=claim,
                    evidence_text=evidence_text,
                    evidence_source=article.get("source", "unknown"),
                    evidence_url=article.get("url", ""),
                    source_type="news_api",
                )

                evidence_comparisons.append(comp)

                all_sources_used.add(article.get("source", "unknown"))

        # ----------------------------------------------------
        # Aggregate evidence
        # ----------------------------------------------------

        corroborated = [
            c for c in evidence_comparisons if c["final_verdict"] == "CORROBORATED"]

        contradicted = [
            c for c in evidence_comparisons if c["final_verdict"] == "CONTRADICTED"]

        related = [
            c for c in evidence_comparisons if c["final_verdict"] == "RELATED"]

        # ----------------------------------------------------
        # Stronger aggregation logic
        # ----------------------------------------------------

        # Multiple independent corroborating sources
        # are stronger than a single matching result.
        unique_corroborating_sources = {c["source"]
                                        for c in corroborated if c.get("source")}

        unique_contradicting_sources = {c["source"]
                                        for c in contradicted if c.get("source")}

        if unique_corroborating_sources and unique_contradicting_sources:

            verdict = "CONFLICTING_EVIDENCE"

        elif len(unique_contradicting_sources) >= 1 and not unique_corroborating_sources:

            verdict = "DEBUNKED"
            debunked_count += 1

        elif len(unique_corroborating_sources) >= 2:

            verdict = "VERIFIED"
            verified_count += 1

        elif len(unique_corroborating_sources) == 1 and not contradicted:

            # One source is not enough for a strong
            # VERIFIED classification.
            verdict = "PARTIALLY_SUPPORTED"

        elif related:

            verdict = "PARTIALLY_SUPPORTED"

        elif search_statuses and all(status == "SEARCH_FAILED" for status in search_statuses):

            verdict = "SEARCH_FAILED"

        else:

            verdict = "INSUFFICIENT_EVIDENCE"

        # ----------------------------------------------------
        # Evidence confidence
        # ----------------------------------------------------

        source_count = len({c.get("source")
                           for c in evidence_comparisons if c.get("source")})

        if verdict == "VERIFIED":

            confidence = min(0.95, 0.55 + 0.10 * min(source_count, 4))

        elif verdict == "DEBUNKED":

            confidence = min(0.95, 0.60 + 0.08 * min(source_count, 4))

        elif verdict == "CONFLICTING_EVIDENCE":

            confidence = 0.50

        elif verdict == "PARTIALLY_SUPPORTED":

            confidence = 0.40

        else:

            confidence = 0.0

        confidence = round(confidence, 2)

        # ----------------------------------------------------
        # Reasoning
        # ----------------------------------------------------

        reasoning = []

        if contradicted:

            best = max(contradicted, key=lambda c: c["overlap_score"])

            reasoning.append(
                "Contradictory evidence found from " f"{best['source']}.")

            flags.append(
                "CLAIM_DEBUNKED: "
                f"'{claim['text'][:100]}...' — "
                f"contradicted by {best['source']}"
            )

        if corroborated:

            best = max(corroborated, key=lambda c: c["overlap_score"])

            reasoning.append(
                "Corroborating evidence found from " f"{best['source']}.")

        if len(unique_corroborating_sources) == 1:

            reasoning.append(
                "Only one corroborating source "
                "was found; treated as partial support "
                "rather than definitive verification."
            )

        if verdict == "CONFLICTING_EVIDENCE":

            reasoning.append(
                "Trusted-source evidence contains " "both supporting and contradictory signals."
            )

            flags.append(
                "CONFLICTING_EVIDENCE: "
                f"Claim '{claim['text'][:100]}...' "
                "has both corroborating and contradictory evidence."
            )

        if verdict == "SEARCH_FAILED":

            reasoning.append(
                "External search failed; no authenticity inference was made.")
            flags.append(f"SEARCH_FAILED: '{claim['text'][:100]}...'")

        elif not evidence_comparisons:

            reasoning.append(
                "No matching evidence was found " "from the configured external sources."
            )

            flags.append(
                "INSUFFICIENT_EVIDENCE: "
                f"'{claim['text'][:100]}...' — "
                "no trusted-source matches found."
            )

        elif verdict == "INSUFFICIENT_EVIDENCE":

            reasoning.append(
                "Search results were insufficient " "to establish or contradict the claim."
            )

        # ----------------------------------------------------
        # Store claim result
        # ----------------------------------------------------

        claim_results.append(
            {
                "claim": claim["text"],
                "language": claim.get("language", _detect_text_language(claim["text"])),
                "ocr_confidence": claim.get("confidence"),
                "original_ocr_text": claim.get("original_ocr_text", claim["text"]),
                "source_text": claim.get("source_text", claim.get("original_ocr_text", claim["text"])),
                "source_lines": claim.get("source_lines", [claim.get("original_ocr_text", claim["text"])]),
                "reconstruction_status": claim.get("reconstruction_status", "NOT_RECONSTRUCTED"),
                "claim_type": claim.get("claim_type", "FACTUAL_CLAIM"),
                "is_fact_checkable": claim.get("is_fact_checkable", True),
                "is_primary_claim": claim.get("is_primary", False),
                "categories": claim.get("categories", []),
                "matched_entities": claim.get("entities", {}),
                "evidence_sources": list(
                    dict.fromkeys(c["source"]
                                  for c in evidence_comparisons if c.get("source"))
                ),
                "evidence_comparisons": evidence_comparisons,
                "search_queries": queries,
                "search_trace": search_trace,
                "verdict": verdict,
                "search_status": (
                    "SEARCH_FAILED" if verdict == "SEARCH_FAILED" else (
                        "EVIDENCE_FOUND" if evidence_comparisons else "INSUFFICIENT_EVIDENCE"
                    )
                ),
                "structured_errors": (
                    [{
                        "status": "SEARCH_FAILED",
                        "reason": "External search provider unavailable",
                        "claim": claim["text"],
                    }]
                    if verdict == "SEARCH_FAILED" else []
                ),
                "confidence": confidence,
                "reasoning": reasoning,
                "verification_reason": "; ".join(reasoning) if reasoning else "No decisive evidence was returned.",
            }
        )

        log.info(
            f"Claim verdict: {verdict} "
            f"(confidence={confidence}) — "
            f"'{claim['text'][:80]}...'"
        )

    for item in claim_results:
        for comparison in item.get("evidence_comparisons", []):
            provider = {"trusted_web_search": "duckduckgo",
                        "official_publisher_search": "duckduckgo",
                        "fact_check_database": "google_factcheck",
                        "news_api": "news_api"}.get(comparison.get("source_type"))
            if provider and comparison.get("final_verdict") in {"CORROBORATED", "CONTRADICTED"}:
                provider_diagnostics[provider]["accepted_evidence"] += 1
    for details in provider_diagnostics.values():
        if details.get("accepted_evidence", 0):
            details["status"] = "EVIDENCE_FOUND"

    return {
        "claims_checked": len(claims),
        "verified_count": verified_count,
        "debunked_count": debunked_count,
        "unverified_count": len(claims) - verified_count - debunked_count,
        "claim_results": claim_results,
        "flags": flags,
        "sources_used": sorted(all_sources_used),
        "external_searches_performed": external_searches_performed,
        "routed_queries": routed_queries,
        "provider_diagnostics": provider_diagnostics,
        "search_status": (
            "NOT_CHECKED" if not claim_results else
            "SEARCH_FAILED" if all(item["verdict"] == "SEARCH_FAILED" for item in claim_results) else
            "CORROBORATED" if verified_count else
            "CONTRADICTED" if debunked_count else "INSUFFICIENT_EVIDENCE"
        ),
        "source_results": [result for item in claim_results
                           for trace in item.get("search_trace", [])
                           for result in trace.get("results", [])],
    }


# ============================================================
# CHEAPFAKE / MISCONTEXTUALIZATION DETECTION
# ============================================================

_STALE_REUSE_PHRASES = [
    "throwback",
    "file photo",
    "stock photo",
    "archive footage",
    "archival footage",
    "this happened in",
    "flashback to",
    "old footage",
]

_URGENCY_PHRASES = [
    "happening now",
    "just happened",
    "breaking news",
    "watch before",
    "they don't want you to see",
    "share before deleted",
    "leaked footage",
    "exclusive footage",
    "unedited",
    "real footage",
    "right now",
    "today",
]


def detect_cheapfake(ocr_text: str, transcript: str) -> dict:
    log.info("Running cheapfake / " "miscontextualization detection...")

    flags = []

    all_text = (f"{ocr_text} {transcript}").strip().lower()

    found_phrases = [
        phrase for phrase in _URGENCY_PHRASES if phrase in all_text]

    if found_phrases:
        flags.append(
            "CHEAPFAKE_LANGUAGE: " "Urgency/manipulation phrases found: " f"{found_phrases}"
        )

    # An "extraordinary claim" must be an actual event assertion.
    # Merely mentioning words such as "attack" or "war" in a hypothetical,
    # discussion, quotation, or general speech must not trigger it.
    extraordinary_event_patterns = [
        r"\b(?:an?|the)\s+(?:explosion|attack|assassination|"
        r"disaster|war|coup)\s+(?:happened|occurred|"
        r"took place|is happening|has happened)\b",
        r"\b\d+\s+(?:people|persons)\s+" r"(?:were\s+)?(?:killed|injured)\b",
        r"\b(?:was|were|has been|have been)\s+" r"(?:killed|assassinated|bombed|attacked)\b",
    ]

    has_extraordinary = any(
        re.search(pattern, all_text, re.IGNORECASE) for pattern in extraordinary_event_patterns
    )

    current_year = datetime.now(timezone.utc).year

    past_years = [
        int(year) for year in re.findall(r"\b(20\d{2})\b", all_text) if int(year) < current_year - 1
    ]

    if past_years:
        flags.append(
            "OLD_DATE_IN_TEXT: "
            f"Text mentions past year(s) "
            f"{past_years} — media may be older "
            "than the current context."
        )

    reuse_hits = [
        phrase for phrase in _STALE_REUSE_PHRASES if phrase in all_text]

    if reuse_hits:
        flags.append(
            "STALE_MEDIA_LANGUAGE: " "Text references old/archive footage: " f"{reuse_hits}"
        )

    if past_years and found_phrases:
        flags.append(
            "STALE_MEDIA_REPOSTED_AS_CURRENT: "
            f"Old date(s) {past_years} appear alongside "
            f"current/urgent framing {found_phrases}."
        )

    ocr_entities = extract_entities(ocr_text)

    transcript_entities = extract_entities(transcript)

    contradiction = compare_entities(ocr_entities, transcript_entities)

    if contradiction["mismatches"]:
        flags.append(
            "OCR_TRANSCRIPT_CONTRADICTION: "
            "On-screen text and spoken audio disagree "
            f"on {contradiction['mismatches']}."
        )

    caption_only_appeal = _contains_religious_appeal(all_text) and not any(
        re.search(r"\b" + re.escape(kw) + r"\b", all_text) for kw in _EVENT_KEYWORDS
    )

    if caption_only_appeal:
        flags.append(
            "CAPTION_LACKS_CONTEXT: "
            "Text appears primarily emotional/religious "
            "and contains no identifiable factual event."
        )

    return {
        "cheapfake_phrases_found": found_phrases,
        "extraordinary_claim_detected": has_extraordinary,
        "old_dates_in_text": past_years,
        "stale_media_language_found": reuse_hits,
        "caption_lacks_context": caption_only_appeal,
        "ocr_transcript_mismatches": contradiction["mismatches"],
        "flags": flags,
    }


# ============================================================
# IMPORTANT:
# NO CROSSREF TRUST SCORE
# ============================================================


def compute_crossref_score(
    claim_verification: dict, cheapfake_result: dict, visual_similarity_result: dict | None = None
) -> tuple[int, list]:
    """
    Compute the Cross-Reference evidence score.

    This is NOT the final media-trust score. The Decision Engine should
    still fuse Cross-Reference with Forensics and Provenance.

    Scoring policy:
      - 0 fact-checkable claims checked -> 50 (neutral)
      - claims checked but unresolved -> 50 (neutral)
      - each debunked claim -> -25
      - each verified claim -> +15
      - bounded to 0..100

    NOT_CHECKED visual similarity does not change the score because it has
    no evidentiary weight.
    """
    claims_checked = int(claim_verification.get("claims_checked", 0) or 0)

    verified_count = int(claim_verification.get("verified_count", 0) or 0)

    debunked_count = int(claim_verification.get("debunked_count", 0) or 0)

    score_reasoning = []

    if claims_checked == 0:
        score = 50
        score_reasoning.append(
            "CROSSREF_NEUTRAL: No fact-checkable claims were " "checked — scored as neutral (50)."
        )
    else:
        score = 50
        score_reasoning.append(
            "CROSSREF_ACTIVE_NEUTRAL: Fact-checkable claims were checked, but checking alone "
            "is not supporting evidence — baseline remains neutral (50)."
        )

        if debunked_count:
            penalty = debunked_count * 25
            score -= penalty
            score_reasoning.append(
                f"DEBUNKED_PENALTY: -{penalty} " f"({debunked_count} × 25).")

        if verified_count:
            bonus = verified_count * 15
            score += bonus
            score_reasoning.append(
                f"VERIFIED_BONUS: +{bonus} " f"({verified_count} × 15).")

    score = max(0, min(100, int(score)))

    if visual_similarity_result:
        visual_verdict = visual_similarity_result.get("verdict")

        if visual_verdict == "NOT_CHECKED":
            score_reasoning.append(
                "VISUAL_SIMILARITY_NEUTRAL: Visual similarity "
                "was not checked against a populated database; "
                "no score impact."
            )
        elif visual_verdict == "NEAR_DUPLICATE_FOUND":
            score_reasoning.append(
                "VISUAL_SIMILARITY_MATCH: Near-duplicate evidence "
                "was found; surfaced for Decision Engine review."
            )

    return score, score_reasoning


# ============================================================
# MASTER CROSS-REFERENCE AGENT
# ============================================================


def run_crossref_agent(provenance_output: dict, forensics_output: dict) -> dict:

    log.info("=" * 60)

    try:
        provenance_output = _coerce_agent_dict(
            provenance_output, "provenance_output")
        forensics_output = _coerce_agent_dict(
            forensics_output, "forensics_output")
    except (TypeError, ValueError) as exc:
        return {
            "status": "error",
            "agent": "cross_reference",
            "error_message": str(exc),
            "ready_for_next_agent": False,
        }
    log.info("CROSS-REFERENCE AGENT STARTING")
    log.info("=" * 60)

    # --------------------------------------------------------
    # Validate Forensics input
    # --------------------------------------------------------

    if not isinstance(forensics_output, dict):

        return {
            "status": "error",
            "error_message": "Invalid forensics_output: " "expected dictionary.",
            "ready_for_next_agent": False,
        }

    # --------------------------------------------------------
    # Forensic routing
    # --------------------------------------------------------

    skip_crossref, routing_reason = should_skip_cross_reference(
        forensics_output)

    if skip_crossref:

        log.info("Cross-Reference skipped: " + routing_reason)

        return {
            "status": "skipped",
            "reason": routing_reason,
            "routing": "DECISION_ENGINE",
            "ready_for_next_agent": True,
            # Crossref does NOT score skipped media.
            "crossref_score": None,
            "claims_checked": 0,
            "claim_results": [],
            "sources_used": [],
            "reasoning": [routing_reason],
            "flags": [routing_reason],
            "cheapfake_analysis": None,
            "visual_similarity": None,
            "ocr_text": "",
            "transcript": "",
            "language_detected": None,
            "processed_at": datetime.now(timezone.utc).isoformat(),
        }

    # --------------------------------------------------------
    # File path
    # --------------------------------------------------------

    file_path = forensics_output.get(
        "file_path") or provenance_output.get("file_path")

    if not file_path:

        return {
            "status": "error",
            "error_message": "No file_path available " "from Forensics or Provenance output.",
            "ready_for_next_agent": False,
        }

    if not os.path.exists(file_path):

        return {
            "status": "error",
            "error_message": f"Media file does not exist: " f"{file_path}",
            "file_path": file_path,
            "ready_for_next_agent": False,
        }

    media_type = (
        forensics_output.get("media_type")
        or provenance_output.get("media_type")
        or detect_media_type(file_path)
    )

    # --------------------------------------------------------
    # Main processing
    # --------------------------------------------------------

    try:

        all_flags = []

        # ----------------------------------------------------
        # OCR
        # ----------------------------------------------------

        content_info = (forensics_output.get("raw_findings", {}) or {}).get(
            "content_classification", {}
        )
        layout_aware = media_type == "image" and (
            content_info.get("document_like")
            or content_info.get("content_type") == "DOCUMENT_OR_LAYOUT"
        )
        # Unknown image content still receives bounded region detection; known
        # natural scenes retain the cheaper whole-image passes.
        if media_type == "image" and not content_info:
            layout_aware = True
        ocr_result = extract_text_via_ocr(file_path, media_type, layout_aware=layout_aware)

        all_flags.extend(ocr_result.get("flags", []))

        ocr_text = ocr_result.get("ocr_text", "")
        normalized_ocr = ocr_result.get("normalized_text") or normalize_ocr_text(ocr_text)["text"]
        contextual_observations = detect_contextual_annotations(ocr_text)
        publisher = detect_publisher(ocr_text, ocr_result.get("ocr_attempts", []))
        structured_image_path = provenance_output.get("source_file_path") or file_path
        if not os.path.exists(structured_image_path):
            structured_image_path = file_path
        news_card_candidate = bool(
            media_type == "image"
            and (publisher.get("detected") or layout_aware
                 or (normalized_ocr.strip()
                     and float(ocr_result.get("quality_score", 0) or 0) >= 40))
        )
        news_card_fields = (
            extract_news_card_fields(
                structured_image_path, ocr_result.get("ocr_language") or "ben+eng")
            if news_card_candidate
            else {"status": "not_applicable", "applicable": False}
        )
        if news_card_fields.get("applicable"):
            news_card_fields = _enrich_news_card_headline(
                news_card_fields, ocr_result.get("ocr_attempts", []))
        separated_headline = (
            ((news_card_fields.get("regions") or {}).get("headline") or {}).get("text")
        )
        headline_result = (
            ((news_card_fields.get("regions") or {}).get("headline") or {}).get("reconstruction")
            if separated_headline else None
        ) or reconstruct_news_headline(normalized_ocr)
        headline = headline_result["text"]
        ocr_quality = float(ocr_result.get("quality_score", 0) or 0)
        text_presence_confirmed = bool(
            normalized_ocr.strip()
            and ocr_quality >= 40
            and (layout_aware or headline_result["status"] == "COMPLETE")
        )
        if media_type == "image" and not text_presence_confirmed:
            ocr_result["text_presence"] = "NOT_CONFIRMED"
            ocr_result["claim_extraction_reason"] = (
                "OCR did not produce coherent text with sufficient quality; "
                "claim extraction was skipped."
            )
            normalized_claim_text = ""
        else:
            ocr_result["text_presence"] = "CONFIRMED" if normalized_ocr.strip() else "NO_TEXT_FOUND"
            normalized_claim_text = separated_headline or normalized_ocr

        # ----------------------------------------------------
        # Transcription
        # ----------------------------------------------------

        transcript_result = {
            "transcript": "",
            "language": None,
            "flags": [],
            "module_status": "not_applicable",
        }

        if media_type == "video":

            transcript_result = transcribe_audio(file_path, media_type)

            all_flags.extend(transcript_result.get("flags", []))

        transcript = transcript_result.get("transcript", "")

        # ----------------------------------------------------
        # PATCH: Visual similarity — runs independently of
        # OCR/transcript, so it still produces a result when
        # there is zero text on the media.
        # ----------------------------------------------------

        visual_source_path = (
            provenance_output.get(
                "source_file_path") if media_type == "image" else file_path
        )
        if not visual_source_path or not os.path.exists(visual_source_path):
            visual_source_path = file_path
        if media_type == "image":
            visual_similarity_result = match_image(visual_source_path)
        else:
            # Preserve historical bounded frame hashing for video. The new
            # persistent store currently contains still-image references.
            visual_similarity_result = check_visual_similarity(
                visual_source_path, media_type, known_hash_db=KNOWN_IMAGE_HASH_DB
            )

        photographic_region_analysis = (
            (forensics_output.get("raw_findings", {}) or {}).get(
                "photographic_regions", {}
            )
        )
        photographic_regions = photographic_region_analysis.get("regions", [])
        region_reference_matches = (
            match_regions(file_path, photographic_regions)
            if media_type == "image" and photographic_regions else []
        )
        news_card_comparison = compare_news_card_reference(
            visual_similarity_result, region_reference_matches, publisher,
            news_card_fields,
        ) if news_card_fields.get("applicable") else {
            "status": "NOT_APPLICABLE", "confirmed_alteration": False,
        }
        prothomalo_card_verification = (
            verify_prothomalo_news_card(news_card_fields, structured_image_path)
            if media_type == "image" and news_card_fields.get("applicable")
            else {"status": "NOT_APPLICABLE", "verified_original": False,
                  "confirmed_alteration": False}
        )

        all_flags.extend(visual_similarity_result.get("flags", []))

        # ----------------------------------------------------
        # Claims
        # ----------------------------------------------------

        claims, claim_filter_stats = extract_claims(
            normalized_claim_text, transcript, return_stats=True, ocr_result=ocr_result)
        if text_presence_confirmed and headline_result["status"] == "COMPLETE" and headline and not claims:
            claims.insert(0, {
                "text": headline, "original_ocr_text": headline, "entities": extract_entities(headline),
                "categories": [], "derivation": "RECONSTRUCTED_BANGLA_HEADLINE", "is_primary": True,
                "claim_type": "NEWS_HEADLINE", "is_fact_checkable": True,
                "language": "bn", "confidence": round(min(0.8, float(ocr_result.get("quality_score", 0) or 0) / 100), 2),
                "source_text": "\n".join(headline_result["source_lines"]),
                "source_lines": headline_result["source_lines"],
                "reconstruction_status": headline_result["status"],
            })
            claims = claims[:MAX_CLAIMS]

        if not claims:

            claim_verification = {
                "claims_checked": 0,
                "verified_count": 0,
                "debunked_count": 0,
                "unverified_count": 0,
                "claim_results": [],
                "flags": [],
                "sources_used": [],
                "external_searches_performed": 0,
                "routed_queries": 0,
                "provider_diagnostics": {
                    "duckduckgo": {"configured": True, "status": "NOT_APPLICABLE"},
                    "google_factcheck": {"configured": bool(GOOGLE_FACTCHECK_API_KEY), "status": "NOT_APPLICABLE"},
                    "news_api": {"configured": bool(NEWS_API_KEY), "status": "NOT_APPLICABLE"},
                },
            }

            # PATCH: clarified that this is specifically about
            # text-based claim checking having nothing to work
            # with — visual_similarity above is a separate,
            # independently-run module and is NOT covered by
            # this limitation.
            all_flags.append(
                "NO_FACTUAL_CLAIM_EXTRACTED: "
                "No fact-checkable factual claim was extracted "
                "from available OCR/transcript text. Opinion, "
                "advice, and rhetorical statements are excluded "
                "from external verification. See visual_similarity "
                "for the independent perceptual-hash check."
            )

        else:

            claim_verification = verify_claims(
                claims,
                publisher=publisher,
                reconstructed_headline=(
                    headline if headline_result["status"] == "COMPLETE" else ""
                ),
                media_path=file_path,
                photographic_regions=photographic_regions,
            )

            all_flags.extend(claim_verification.get("flags", []))

        # ----------------------------------------------------
        # Cheapfake analysis
        # ----------------------------------------------------

        cheapfake_result = detect_cheapfake(ocr_text, transcript)

        all_flags.extend(cheapfake_result.get("flags", []))

        # ----------------------------------------------------
        # Build final evidence output
        # ----------------------------------------------------

        crossref_score, crossref_score_reasoning = compute_crossref_score(
            claim_verification, cheapfake_result, visual_similarity_result
        )

        result = {
            "status": "completed",
            "agent": "cross_reference",
            "file_path": file_path,
            "media_type": media_type,
            # Evidence score only; Decision Engine owns final fusion.
            "crossref_score": crossref_score,
            "crossref_note": "CROSSREF_NEUTRAL" if crossref_score == 50 else "CROSSREF_EVIDENCE",
            "crossref_score_reasoning": crossref_score_reasoning,
            "claims_checked": claim_verification["claims_checked"],
            "claim_results": claim_verification["claim_results"],
            "verified_count": claim_verification["verified_count"],
            "debunked_count": claim_verification["debunked_count"],
            "unverified_count": claim_verification["unverified_count"],
            "sources_used": claim_verification.get("sources_used", []),
            "source_results": claim_verification.get("source_results", []),
            "sources": [
                {
                    "domain": comparison.get("source"),
                    "publisher": comparison.get("publisher") or comparison.get("detected_media_publisher"),
                    "url": comparison.get("url"),
                    "title": comparison.get("title"),
                    "snippet": comparison.get("snippet"),
                    "source_type": comparison.get("source_type"),
                    "trusted_domain": comparison.get("trusted_domain"),
                    "final_verdict": comparison.get("final_verdict"),
                    "overlap_score": comparison.get("overlap_score"),
                }
                for claim in claim_verification["claim_results"]
                for comparison in claim.get("evidence_comparisons", [])
                if comparison.get("url")
            ],
            "search_status": claim_verification.get("search_status", "NOT_CHECKED"),
            "external_searches_performed": claim_verification.get(
                "external_searches_performed", 0
            ),
            "routed_queries": claim_verification.get("routed_queries", 0),
            "provider_diagnostics": claim_verification.get("provider_diagnostics", {}),
            "reasoning": all_flags,
            "flags": all_flags,
            "cheapfake_analysis": cheapfake_result,
            "contextual_observations": contextual_observations,
            # PATCH: new independent field
            "visual_similarity": visual_similarity_result,
            "photographic_regions": photographic_region_analysis,
            "region_reference_matches": region_reference_matches,
            "news_card_fields": news_card_fields,
            "news_card_comparison": news_card_comparison,
            "prothomalo_card_verification": prothomalo_card_verification,
            "publisher": publisher,
            "source_matches": [comparison for claim in claim_verification["claim_results"] for comparison in claim.get("evidence_comparisons", []) if comparison.get("final_verdict") == "CORROBORATED"],
            "image_matches": (
                visual_similarity_result.get("matches", [])
                + [
                    {"region_id": item.get("region_id"), **match}
                    for item in region_reference_matches
                    for match in item.get("matches", [])
                ]
            ),
            "ocr_text": ocr_text,
            "transcript": transcript,
            "language_detected": ocr_result.get("language_detected") or transcript_result.get("language"),
            "ocr": {
                "status": ocr_result.get("module_status"),
                "language": ocr_result.get("ocr_language"),
                "selected_language": ocr_result.get("ocr_language"),
                "available_languages": ocr_result.get("available_languages", []),
                "missing_languages": ocr_result.get("missing_languages", []),
                "attempts": ocr_result.get("ocr_attempts", []),
                "passes": ocr_result.get("ocr_attempts", []),
                "quality_score": ocr_result.get("quality_score", 0),
                "coverage": ocr_result.get("coverage", {}),
                "text": ocr_text,
                "raw_text": ocr_text,
                "normalized_text": normalized_ocr,
                "reconstructed_headline": headline,
                "headline_reconstruction": headline_result,
                "reconstructed_claims": [
                    {
                        "text": claim.get("text"),
                        "source_text": claim.get("source_text"),
                        "source_lines": claim.get("source_lines", []),
                        "reconstruction_status": claim.get("reconstruction_status", "NOT_RECONSTRUCTED"),
                        "entities": claim.get("entities", {}),
                    }
                    for claim in claims
                ],
                "normalization": ocr_result.get("normalization", normalize_ocr_text(ocr_text)),
                "claim_extraction_reliable": bool(ocr_result.get("quality_score", 0) >= 40),
                "text_presence": ocr_result.get("text_presence", "UNKNOWN"),
                "claim_extraction_reason": ocr_result.get("claim_extraction_reason"),
            },
            "routing_reason": routing_reason,
            "modules": {
                "ocr": ocr_result.get("module_status"),
                "transcription": transcript_result.get("module_status"),
                "claim_extraction": "ok" if claims else "no_fact_checkable_claims",
                "external_verification": claim_verification.get("search_status", "NOT_CHECKED") if claims else "not_applicable",
                "cheapfake_analysis": "ok",
                # PATCH: new module status entry
                "visual_similarity": visual_similarity_result.get("module_status", "unknown"),
                "photographic_region_detection": photographic_region_analysis.get(
                    "module_status", "not_applicable"
                ),
                "region_reference_matching": (
                    "complete" if region_reference_matches else
                    visual_similarity_result.get("module_status", "NOT_CHECKED")
                ),
            },
            "analysis_summary": {
                "claims_found": len(claims),
                "ocr_claim_candidates_before_filtering": claim_filter_stats[
                    "ocr_claim_candidates"
                ],
                "reliable_claims_after_filtering": claim_filter_stats["reliable_claims"],
                "claims_filtered_as_noise_or_duplicates": claim_filter_stats["filtered_claims"],
                "fact_checkable_claims_checked": claim_verification.get("claims_checked", 0),
                "external_searches_performed": claim_verification.get(
                    "external_searches_performed", 0
                ),
                "routed_queries": claim_verification.get("routed_queries", 0),
                "primary_claim_found": any(c.get("is_primary", False) for c in claims),
                "external_evidence_found": bool(claim_verification.get("sources_used")),
                "search_status": claim_verification.get("search_status", "NOT_CHECKED"),
                "cheapfake_flags_found": len(cheapfake_result.get("flags", [])),
                # PATCH: new summary field
                "visual_similarity_verdict": visual_similarity_result.get("verdict", "NOT_CHECKED"),
                "photographic_regions_detected": len(photographic_regions),
                "region_reference_matches": sum(
                    len(item.get("matches", [])) for item in region_reference_matches
                ),
            },
            "ready_for_next_agent": True,
            "processed_at": datetime.now(timezone.utc).isoformat(),
        }

        log.info(
            "Cross-Reference complete — "
            f"claims_checked="
            f"{result['claims_checked']}, "
            f"visual_similarity="
            f"{visual_similarity_result.get('verdict')}"
        )

        return result

    except Exception as e:

        log.error("Cross-Reference Agent FAILED: " f"{e}")

        import traceback

        traceback.print_exc()

        return {
            "status": "error",
            "agent": "cross_reference",
            "error_message": str(e),
            "file_path": file_path,
            "crossref_score": None,
            "claims_checked": 0,
            "claim_results": [],
            "verified_count": 0,
            "debunked_count": 0,
            "unverified_count": 0,
            "sources_used": [],
            "flags": ["CROSSREF_AGENT_ERROR: " + str(e)],
            "cheapfake_analysis": None,
            "visual_similarity": None,
            "ready_for_next_agent": False,
            "processed_at": datetime.now(timezone.utc).isoformat(),
        }


# ============================================================
# Convert JSON strings → Python dictionaries
if __name__ == "__main__":
    import sys

    from agent.forensic import run_forensics_agent
    from agent.ingestor import run_ingestor_agent
    from agent.provinence import run_provenance_agent

    local_image = sys.argv[1] if len(sys.argv) > 1 else "imageprocessor.jpeg"
    ingestor_result = run_ingestor_agent(local_image)
    provenance_result = run_provenance_agent(ingestor_result)
    forensics_result = run_forensics_agent(provenance_result)
    crossref_result = run_crossref_agent(provenance_result, forensics_result)
    print(json.dumps(crossref_result, indent=2, default=str))
