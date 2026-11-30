"""Persistent JSON-lines CPU worker for the local Forensics Guard model."""

import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification
from transformers.utils import logging as transformers_logging


MODEL_DIR = Path(__file__).resolve().parent
transformers_logging.set_verbosity_error()
transformers_logging.disable_progress_bar()


def main() -> None:
    processor = AutoImageProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForImageClassification.from_pretrained(
        MODEL_DIR, local_files_only=True
    ).eval().cpu()
    artificial_index = next(
        int(index) for index, label in model.config.id2label.items()
        if str(label).lower() == "artificial"
    )

    for line in sys.stdin:
        started = time.perf_counter()
        try:
            request = json.loads(line)
            image_path = Path(request["image_path"])
            with Image.open(image_path) as image:
                inputs = processor(images=image.convert("RGB"), return_tensors="pt")
            with torch.inference_mode():
                probabilities = torch.softmax(model(**inputs).logits[0], dim=-1)
            predicted_id = int(probabilities.argmax())
            response = {
                "module_status": "ok",
                "execution_status": "COMPLETED",
                "applicable": True,
                "model": "Tamarillo/ai-image-forensics-guard-base",
                "device": "cpu",
                "prediction": model.config.id2label[predicted_id],
                "raw_artificial_score": float(probabilities[artificial_index]),
                "raw_human_score": float(probabilities[1 - artificial_index]),
                "threshold": 0.5,
                "label_mapping": {"0": "artificial", "1": "human"},
                "is_calibrated_probability": False,
                "inference_ms": round((time.perf_counter() - started) * 1000, 2),
                "error": None,
            }
        except Exception as exc:
            response = {
                "module_status": "error",
                "execution_status": "FAILED",
                "applicable": False,
                "prediction": None,
                "raw_artificial_score": None,
                "raw_human_score": None,
                "threshold": 0.5,
                "is_calibrated_probability": False,
                "inference_ms": round((time.perf_counter() - started) * 1000, 2),
                "error": f"{type(exc).__name__}: {exc}",
            }
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
