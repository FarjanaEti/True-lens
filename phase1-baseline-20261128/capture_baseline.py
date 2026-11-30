"""Capture Phase 1 baseline results without changing project source files."""

import importlib.metadata
import json
import os
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from image_pipeline import run_local_image_pipeline


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main():
    output_dir = Path(__file__).resolve().parent
    packages = [
        "Pillow", "requests", "yt-dlp", "exifread", "mutagen", "numpy",
        "opencv-python-headless", "scipy", "pytesseract", "ImageHash",
        "beautifulsoup4", "fastapi", "uvicorn", "python-multipart",
        "c2pa-python", "openai-whisper", "librosa", "spacy",
    ]
    configuration = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {name: package_version(name) for name in packages},
        "executables": {
            name: shutil.which(name) for name in ("tesseract", "ffmpeg", "ffprobe")
        },
        "environment_presence_only": {
            name: bool(os.getenv(name))
            for name in (
                "GOOGLE_FACTCHECK_API_KEY", "NEWS_API_KEY",
                "TRUELENS_CORS_ORIGINS", "NEXT_PUBLIC_API_URL",
            )
        },
    }
    (output_dir / "runtime-configuration.json").write_text(
        json.dumps(configuration, indent=2), encoding="utf-8"
    )

    summaries = {}
    for filename in ("chek.jpeg", "carson-screenshot8_0.png"):
        result = run_local_image_pipeline(str(ROOT / filename))
        (output_dir / f"baseline-{filename}.json").write_text(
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
            "external_searches_performed": crossref.get(
                "external_searches_performed"
            ),
            "modules": crossref.get("modules"),
        }
    (output_dir / "baseline-summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
