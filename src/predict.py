"""Inference stage: load saved selected model and run validated JSONL or single-text predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from src.config import ID_TO_LABEL, get_output_paths, resolve_path
from src.models import explain_linear_prediction, predict_with_scores


class InputValidationError(ValueError):
    """Raised when an inference record is invalid, empty, or malformed."""


def validate_sentence_input(value: Any, line_number: int | None = None) -> str:
    """Validate that input text is a non-empty string after trimming whitespace."""
    prefix = f"Line {line_number}: " if line_number is not None else ""
    if not isinstance(value, str):
        raise InputValidationError(
            f"{prefix}Field 'sentence' must be a string, got {type(value).__name__}."
        )
    if not value.strip():
        raise InputValidationError(
            f"{prefix}Field 'sentence' must not be empty or whitespace-only."
        )
    return value


def load_saved_model_and_meta(output_dir: str | Path) -> tuple[Any, dict[str, Any]]:
    """Load the saved selected model pipeline and its metadata from <output-dir>/models/."""
    paths = get_output_paths(output_dir)
    if not paths["selected_model"].exists() or not paths["selected_meta"].exists():
        raise FileNotFoundError(
            f"Saved selected model artifacts not found in {paths['models_dir']}. Run 'train' first."
        )
    model = joblib.load(paths["selected_model"])
    meta = json.loads(paths["selected_meta"].read_text(encoding="utf-8"))
    return model, meta


def predict_sentences(
    texts: list[str],
    output_dir: str | Path,
    include_explanation: bool = False,
) -> list[dict[str, Any]]:
    """Validate and classify a list of sentences using the saved model and metadata."""
    validated = [validate_sentence_input(t, line_number=i + 1) for i, t in enumerate(texts)]
    model, meta = load_saved_model_and_meta(output_dir)
    id_to_label = {int(k): v for k, v in meta["id_to_label"].items()}

    pred_ids, pred_scores, score_type, raw_pos_scores = predict_with_scores(model, validated)
    results: list[dict[str, Any]] = []
    for i, text in enumerate(validated):
        lbl_id = int(pred_ids[i])
        item: dict[str, Any] = {
            "sentence": text,
            "label_id": lbl_id,
            "label": id_to_label.get(lbl_id, ID_TO_LABEL[lbl_id]),
            "score": round(float(pred_scores[i]), 6),
            "score_type": score_type,
            "positive_score": round(float(raw_pos_scores[i]), 6),
        }
        if include_explanation:
            item["top_features"] = explain_linear_prediction(model, text, top_k=8)
        results.append(item)
    return results


def load_and_validate_jsonl(input_path: str | Path) -> list[dict[str, Any]]:
    """Read and strictly validate every line of an inference JSONL file."""
    path = resolve_path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input JSONL file not found: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                raise InputValidationError(
                    f"Line {line_no}: Blank line encountered; expected JSON object with 'sentence'."
                )
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise InputValidationError(
                    f"Line {line_no}: Invalid JSON syntax ({exc.msg})."
                ) from exc

            if not isinstance(obj, dict):
                raise InputValidationError(
                    f"Line {line_no}: Expected a JSON object, got {type(obj).__name__}."
                )
            if "sentence" not in obj:
                raise InputValidationError(
                    f"Line {line_no}: Missing required field 'sentence'."
                )
            validate_sentence_input(obj["sentence"], line_number=line_no)
            records.append(obj)

    if not records:
        raise InputValidationError(f"Input file {path} contains 0 records.")
    return records


def run_predict(
    output_dir: str | Path,
    input_path: str | Path,
    output_path: str | Path,
) -> list[dict[str, Any]]:
    """Load saved selected model, validate JSONL input, and write JSONL predictions."""
    records = load_and_validate_jsonl(input_path)
    preds = predict_sentences([r["sentence"] for r in records], output_dir=output_dir)

    out_rows: list[dict[str, Any]] = []
    for src, pred in zip(records, preds):
        row: dict[str, Any] = {}
        if "idx" in src:
            row["idx"] = src["idx"]
        row.update(pred)
        out_rows.append(row)

    dest = resolve_path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return out_rows
