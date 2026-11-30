"""CLI for adding a reviewed image to the local TrueLens reference store."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.reference_images import add_reference


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add a legally accessible, human-reviewed local reference image."
    )
    parser.add_argument("image")
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--publisher", required=True)
    parser.add_argument("--verification-status", required=True)
    parser.add_argument("--reference-id", default="")
    parser.add_argument("--context", default="{}", help="JSON contextual information")
    parser.add_argument("--store", default=None)
    args = parser.parse_args()
    record = add_reference(
        args.image,
        args.source_url,
        args.publisher,
        args.verification_status,
        contextual_information=json.loads(args.context),
        reference_id=args.reference_id,
        store_path=args.store,
    )
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
