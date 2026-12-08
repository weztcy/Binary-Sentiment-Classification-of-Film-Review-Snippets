"""Final evaluation on official validation (final_labeled), error analysis, and official test inference."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.config import DEFAULT_DATASET_DIR, ID_TO_LABEL, LABEL_ORDER, get_output_paths
from src.data_loader import load_assignments_by_role
from src.models import predict_with_scores

_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|neither|nor|nothing|nowhere|hardly|barely|scarcely|without)\b|n\s*'t\b",
    re.IGNORECASE,
)
_MIXED_CUE_RE = re.compile(
    r"\b(?:but|though|although|yet|however|while|despite|still|whereas|even\s+if|nonetheless)\b",
    re.IGNORECASE,
)


def _assign_length_bucket(word_count: int, buckets: list[dict[str, Any]]) -> str:
    for b in buckets:
        lo = int(b["min_words"])
        hi = b["max_words"]
        if word_count >= lo and (hi is None or word_count <= int(hi)):
            return str(b["name"])
    return str(buckets[-1]["name"])


def _compute_full_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    labels_idx = [0, 1]
    macro_f1 = round(float(f1_score(y_true, y_pred, labels=labels_idx, average="macro", zero_division=0)), 4)
    acc = round(float(accuracy_score(y_true, y_pred)), 4)
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)

    per_class: dict[str, dict[str, Any]] = {}
    for idx, name in enumerate(LABEL_ORDER):
        per_class[name] = {
            "precision": round(float(prec[idx]), 4),
            "recall": round(float(rec[idx]), 4),
            "f1": round(float(f1[idx]), 4),
            "support": int(sup[idx]),
        }

    cm_row_pct = []
    for r in range(cm.shape[0]):
        row_sum = int(cm[r].sum())
        cm_row_pct.append(
            [round(float(cm[r, c] / row_sum * 100.0), 2) if row_sum > 0 else 0.0 for c in range(cm.shape[1])]
        )

    return {
        "support_total": int(len(y_true)),
        "macro_f1": macro_f1,
        "accuracy": acc,
        "per_class": per_class,
        "confusion_matrix": {
            "label_order": LABEL_ORDER,
            "counts": cm.tolist(),
            "row_percentages": cm_row_pct,
        },
    }


def _categorize_error(text: str) -> str:
    if _NEGATION_RE.search(text):
        return "negation"
    if _MIXED_CUE_RE.search(text):
        return "mixed_sentiment"
    return "weak_or_implicit_sentiment"


def run_evaluate(
    output_dir: str | Path,
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Evaluate locked baseline and selected model on final_labeled and infer official test."""
    paths = get_output_paths(output_dir)
    paths["metrics_dir"].mkdir(parents=True, exist_ok=True)
    paths["predictions_dir"].mkdir(parents=True, exist_ok=True)

    effective_config = json.loads(paths["effective_config"].read_text(encoding="utf-8"))
    selection = json.loads(paths["selection_json"].read_text(encoding="utf-8"))
    selected_meta = json.loads(paths["selected_meta"].read_text(encoding="utf-8"))
    baseline_cfg = json.loads(paths["baseline_config"].read_text(encoding="utf-8"))

    role_datasets, split_manifest, data_audit = load_assignments_by_role(
        output_dir=output_dir, dataset_dir=dataset_dir
    )

    if split_manifest["split_list_id"] != effective_config["dataset"]["split_list_id"]:
        raise RuntimeError(
            "Split list ID mismatch between effective_config.json and splits/manifest.json."
        )

    baseline_model = joblib.load(paths["baseline_model"])
    selected_model = joblib.load(paths["selected_model"])

    eval_data = role_datasets["final_labeled"]
    test_data = role_datasets["predict_only"]

    X_eval = eval_data.texts
    y_eval = np.asarray(eval_data.labels, dtype=np.int64)
    word_counts = [len(t.strip().split()) if t.strip() else 0 for t in X_eval]
    length_buckets_cfg = data_audit["fit_derived_length_buckets"]
    example_buckets = [_assign_length_bucket(wc, length_buckets_cfg) for wc in word_counts]

    # Run both models on identical final_labeled IDs
    base_pred, base_score, base_score_type, _ = predict_with_scores(baseline_model, X_eval)
    sel_pred, sel_score, sel_score_type, sel_pos_score = predict_with_scores(
        selected_model, X_eval
    )

    baseline_metrics = _compute_full_metrics(y_eval, base_pred)
    selected_metrics = _compute_full_metrics(y_eval, sel_pred)

    # Write evaluation.jsonl (one row per example per model)
    eval_rows: list[str] = []
    model_runs = [
        (baseline_cfg["model_name"], base_pred, base_score, base_score_type),
        (selected_meta["model_name"], sel_pred, sel_score, sel_score_type),
    ]
    for model_name, preds, scores, stype in model_runs:
        for i in range(len(X_eval)):
            rec = {
                "example_id": eval_data.example_ids[i],
                "row_index": eval_data.row_indices[i],
                "source_split": eval_data.source_splits[i],
                "model": model_name,
                "split": "final_labeled",
                "true_label_id": int(y_eval[i]),
                "true_label": ID_TO_LABEL[int(y_eval[i])],
                "pred_label_id": int(preds[i]),
                "pred_label": ID_TO_LABEL[int(preds[i])],
                "score": round(float(scores[i]), 6),
                "score_type": stype,
                "word_count": word_counts[i],
                "length_bucket": example_buckets[i],
            }
            eval_rows.append(json.dumps(rec, ensure_ascii=False))
    paths["evaluation_preds"].write_text("\n".join(eval_rows) + "\n", encoding="utf-8")

    # Length bucket evaluation (buckets defined from fit split)
    length_bucket_metrics: list[dict[str, Any]] = []
    for bucket_def in length_buckets_cfg:
        bname = str(bucket_def["name"])
        idxs = [i for i, b in enumerate(example_buckets) if b == bname]
        if not idxs:
            length_bucket_metrics.append(
                {
                    "bucket": bname,
                    "support": 0,
                    "selected_macro_f1": None,
                    "selected_accuracy": None,
                    "baseline_macro_f1": None,
                    "note": "zero_support",
                }
            )
            continue
        yt_b = y_eval[idxs]
        yp_b = sel_pred[idxs]
        yb_b = base_pred[idxs]
        present_labels = sorted(set(int(v) for v in yt_b))
        # Use [0, 1] if both classes exist; if only one class exists in bucket, note partial class support
        note = "ok" if len(present_labels) == 2 else f"single_class_only_{ID_TO_LABEL[present_labels[0]]}"
        length_bucket_metrics.append(
            {
                "bucket": bname,
                "support": len(idxs),
                "class_support": {
                    name: int((yt_b == idx).sum()) for idx, name in enumerate(LABEL_ORDER)
                },
                "selected_macro_f1": round(
                    float(f1_score(yt_b, yp_b, labels=present_labels, average="macro", zero_division=0)),
                    4,
                ),
                "selected_accuracy": round(float(accuracy_score(yt_b, yp_b)), 4),
                "baseline_macro_f1": round(
                    float(f1_score(yt_b, yb_b, labels=present_labels, average="macro", zero_division=0)),
                    4,
                ),
                "note": note,
            }
        )

    # Error analysis & deterministic inspection selection
    error_categories: dict[str, list[dict[str, Any]]] = {
        "negation": [],
        "mixed_sentiment": [],
        "weak_or_implicit_sentiment": [],
    }
    correct_examples: dict[str, list[dict[str, Any]]] = {
        "negation": [],
        "mixed_sentiment": [],
        "weak_or_implicit_sentiment": [],
    }

    for i in range(len(X_eval)):
        text = X_eval[i]
        cat = _categorize_error(text)
        entry = {
            "example_id": eval_data.example_ids[i],
            "sentence": text,
            "true_label": ID_TO_LABEL[int(y_eval[i])],
            "pred_label": ID_TO_LABEL[int(sel_pred[i])],
            "score": round(float(sel_score[i]), 4),
            "score_type": sel_score_type,
            "word_count": word_counts[i],
            "category": cat,
        }
        if int(sel_pred[i]) != int(y_eval[i]):
            error_categories[cat].append(entry)
        else:
            correct_examples[cat].append(entry)

    # Deterministic selection rule for inspection:
    # Sort errors by highest confidence (most confident mistakes first) and successes by clear representative examples
    inspected_errors: dict[str, list[dict[str, Any]]] = {}
    inspected_successes: dict[str, list[dict[str, Any]]] = {}
    for cat in error_categories:
        errs_sorted = sorted(error_categories[cat], key=lambda d: (-d["score"], d["example_id"]))
        succ_sorted = sorted(correct_examples[cat], key=lambda d: (-d["score"], d["example_id"]))
        inspected_errors[cat] = errs_sorted[:5]
        inspected_successes[cat] = succ_sorted[:3]

    # Official test inference (predict_only)
    X_test = test_data.texts
    test_pred, test_score, test_score_type, _ = predict_with_scores(selected_model, X_test)
    test_lines: list[str] = []
    test_pred_counts = {name: 0 for name in LABEL_ORDER}
    for i in range(len(X_test)):
        lbl_id = int(test_pred[i])
        lbl_name = ID_TO_LABEL[lbl_id]
        test_pred_counts[lbl_name] += 1
        row_obj = {
            "idx": test_data.example_ids[i],
            "label_id": lbl_id,
            "label": lbl_name,
            "score": round(float(test_score[i]), 6),
            "score_type": test_score_type,
        }
        test_lines.append(json.dumps(row_obj, ensure_ascii=False))
    paths["official_test_preds"].write_text("\n".join(test_lines) + "\n", encoding="utf-8")

    # Summary JSON
    final_payload = {
        "evaluation_split": "final_labeled (official SST-2 validation)",
        "split_list_id": split_manifest["split_list_id"],
        "is_subset": split_manifest["is_subset"],
        "rounding_rule": "4 decimal places for metrics and ratios; 2 decimal places for percentages",
        "units": "Macro-F1, accuracy, precision, recall, F1 in [0, 1]; support in row counts",
        "label_order": LABEL_ORDER,
        "selected_model": {
            "model_name": selected_meta["model_name"],
            "tune_macro_f1": selection["selected_tune_macro_f1"],
            "final_labeled": selected_metrics,
        },
        "baseline_model": {
            "model_name": baseline_cfg["model_name"],
            "learned_majority_label": baseline_cfg["learned_majority_label"],
            "tune_macro_f1": selection["baseline_tune_macro_f1"],
            "final_labeled": baseline_metrics,
        },
        "delta_selected_minus_baseline": {
            "macro_f1": round(
                selected_metrics["macro_f1"] - baseline_metrics["macro_f1"], 4
            ),
            "accuracy": round(
                selected_metrics["accuracy"] - baseline_metrics["accuracy"], 4
            ),
        },
        "length_bucket_evaluation": length_bucket_metrics,
        "error_analysis": {
            "selection_rule": "All final_labeled rows categorized into negation, mixed_sentiment, or weak_or_implicit_sentiment; top 5 highest-confidence errors and top 3 high-confidence successes per category sampled deterministically.",
            "total_errors": sum(len(v) for v in error_categories.values()),
            "total_correct": sum(len(v) for v in correct_examples.values()),
            "category_counts": {
                cat: {
                    "errors": len(error_categories[cat]),
                    "correct": len(correct_examples[cat]),
                    "reviewed_errors": len(inspected_errors[cat]),
                    "reviewed_correct": len(inspected_successes[cat]),
                }
                for cat in error_categories
            },
            "inspected_errors": inspected_errors,
            "inspected_successes": inspected_successes,
        },
        "official_test_predictions": {
            "num_predictions": len(test_lines),
            "output_file": str(paths["official_test_preds"]),
            "predicted_class_counts": test_pred_counts,
            "labeled_metrics_note": "Official test labels are -1 (unlabeled); all labeled metrics are computed on official validation (final_labeled).",
            "train_test_overlap_note": data_audit["leakage_checks"][
                "train_vs_official_test_overlap_note"
            ],
        },
    }
    paths["final_metrics"].write_text(
        json.dumps(final_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return final_payload
