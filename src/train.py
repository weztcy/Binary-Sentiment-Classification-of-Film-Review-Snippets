"""Training stage: fit baseline and candidate models on fit, select on tune, save bundles."""

from __future__ import annotations

import csv
import json
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from src.config import (
    DEFAULT_DATASET_DIR,
    ID_TO_LABEL,
    LABEL_ORDER,
    collect_environment_info,
    get_output_paths,
)
from src.data_loader import load_assignments_by_role
from src.models import (
    CandidateSpec,
    build_estimator,
    get_candidate_specs,
    predict_with_scores,
)
from src.preprocessing import get_tokenizer_documentation


def _extract_vocab_size(estimator: Any) -> int:
    if not hasattr(estimator, "named_steps"):
        return 0
    features = estimator.named_steps.get("features")
    if features is None:
        return 0
    if hasattr(features, "vocabulary_"):
        return len(features.vocabulary_)
    if hasattr(features, "transformer_list"):
        return sum(
            len(tr.vocabulary_)
            for _, tr in features.transformer_list
            if hasattr(tr, "vocabulary_")
        )
    return 0


def run_train(
    output_dir: str | Path,
    seed: int | None = None,
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Train majority baseline and candidate models on fit, select on tune, and save artifacts."""
    paths = get_output_paths(output_dir)
    paths["training_dir"].mkdir(parents=True, exist_ok=True)
    paths["models_dir"].mkdir(parents=True, exist_ok=True)

    role_datasets, split_manifest, data_audit = load_assignments_by_role(
        output_dir=output_dir, dataset_dir=dataset_dir
    )
    effective_seed = int(seed if seed is not None else split_manifest["seed"])

    fit_ds = role_datasets["fit"]
    tune_ds = role_datasets["tune"]
    X_fit, y_fit = fit_ds.texts, np.asarray(fit_ds.labels, dtype=np.int64)
    X_tune, y_tune = tune_ds.texts, np.asarray(tune_ds.labels, dtype=np.int64)

    specs: list[CandidateSpec] = get_candidate_specs(effective_seed)
    experiments: list[dict[str, Any]] = []
    fitted_items: list[dict[str, Any]] = []

    for spec in specs:
        estimator = build_estimator(spec)
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimator.fit(X_fit, y_fit)
            y_pred, _, score_type, _ = predict_with_scores(estimator, X_tune)
        duration_sec = round(time.perf_counter() - t0, 4)

        warn_list = [f"{w.category.__name__}: {w.message}" for w in caught]
        status = "warning" if warn_list else "success"

        macro_f1 = float(f1_score(y_tune, y_pred, labels=[0, 1], average="macro", zero_division=0))
        acc = float(accuracy_score(y_tune, y_pred))
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_tune, y_pred, labels=[0, 1], zero_division=0
        )

        row = {
            "model_name": spec.name,
            "family": spec.family,
            "is_baseline": spec.is_baseline,
            "complexity_rank": spec.complexity_rank,
            "params": json.dumps(spec.params, sort_keys=True),
            "n_fit": len(X_fit),
            "n_tune": len(X_tune),
            "seed": effective_seed,
            "duration_sec": duration_sec,
            "vocab_size": _extract_vocab_size(estimator),
            "score_type": score_type,
            "tune_macro_f1": round(macro_f1, 4),
            "tune_macro_f1_raw": round(macro_f1, 6),
            "tune_accuracy": round(acc, 4),
            "tune_precision_neg": round(float(prec[0]), 4),
            "tune_recall_neg": round(float(rec[0]), 4),
            "tune_f1_neg": round(float(f1[0]), 4),
            "tune_precision_pos": round(float(prec[1]), 4),
            "tune_recall_pos": round(float(rec[1]), 4),
            "tune_f1_pos": round(float(f1[1]), 4),
            "status": status,
            "warnings": "; ".join(warn_list) if warn_list else "none",
        }
        experiments.append(row)
        fitted_items.append(
            {
                "spec": spec,
                "estimator": estimator,
                "metrics": row,
            }
        )

    # Save experiments.csv
    fieldnames = list(experiments[0].keys())
    with paths["experiments_csv"].open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(experiments)

    baseline_item = next(item for item in fitted_items if item["spec"].is_baseline)
    candidate_items = [item for item in fitted_items if not item["spec"].is_baseline]

    # Select candidate by tune_macro_f1 (reported 4-decimal precision), tie-break by lower complexity_rank
    candidate_items.sort(
        key=lambda item: (
            -item["metrics"]["tune_macro_f1"],
            item["spec"].complexity_rank,
            -item["metrics"]["tune_macro_f1_raw"],
        )
    )
    selected_item = candidate_items[0]

    # Save baseline artifacts
    base_est = baseline_item["estimator"]
    joblib.dump(base_est, paths["baseline_model"])
    baseline_cfg = {
        "model_name": baseline_item["spec"].name,
        "family": baseline_item["spec"].family,
        "params": baseline_item["spec"].params,
        "learned_majority_label_id": int(base_est.majority_class_),
        "learned_majority_label": ID_TO_LABEL[int(base_est.majority_class_)],
        "class_priors": {ID_TO_LABEL[k]: round(v, 6) for k, v in base_est.class_priors_.items()},
        "split_list_id": split_manifest["split_list_id"],
        "seed": effective_seed,
    }
    paths["baseline_config"].write_text(
        json.dumps(baseline_cfg, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Save selected model + metadata
    sel_spec = selected_item["spec"]
    sel_est = selected_item["estimator"]
    sel_score_type = selected_item["metrics"]["score_type"]
    threshold = 0.5 if sel_score_type == "probability" else 0.0
    tokenizer_doc = get_tokenizer_documentation()

    joblib.dump(sel_est, paths["selected_model"])
    selected_meta = {
        "model_name": sel_spec.name,
        "family": sel_spec.family,
        "complexity_rank": sel_spec.complexity_rank,
        "params": sel_spec.params,
        "label_order": LABEL_ORDER,
        "id_to_label": {str(k): v for k, v in ID_TO_LABEL.items()},
        "classes_": [int(c) for c in sel_est.classes_],
        "score_type": sel_score_type,
        "threshold": threshold,
        "split_list_id": split_manifest["split_list_id"],
        "seed": effective_seed,
        "preprocessing": tokenizer_doc,
        "tune_metrics": selected_item["metrics"],
    }
    paths["selected_meta"].write_text(
        json.dumps(selected_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    selection = {
        "split_list_id": split_manifest["split_list_id"],
        "seed": effective_seed,
        "selection_metric": "tune_macro_f1",
        "reported_precision_decimals": 4,
        "tie_breaker_rule": (
            "Choose highest tune macro-F1 rounded to 4 decimals; if tied at reported precision, "
            "choose lower pipeline complexity_rank."
        ),
        "baseline_model_name": baseline_item["spec"].name,
        "baseline_learned_majority_label": baseline_cfg["learned_majority_label"],
        "baseline_tune_macro_f1": baseline_item["metrics"]["tune_macro_f1"],
        "selected_model_name": sel_spec.name,
        "selected_tune_macro_f1": selected_item["metrics"]["tune_macro_f1"],
        "selected_tune_accuracy": selected_item["metrics"]["tune_accuracy"],
        "selected_params": sel_spec.params,
        "selection_rationale": (
            f"Selected {sel_spec.name} with tune macro-F1={selected_item['metrics']['tune_macro_f1']:.4f} "
            f"(accuracy={selected_item['metrics']['tune_accuracy']:.4f}), beating majority baseline "
            f"{baseline_item['spec'].name} (macro-F1={baseline_item['metrics']['tune_macro_f1']:.4f})."
        ),
        "candidate_ranking": [
            {
                "rank": idx + 1,
                "model_name": item["spec"].name,
                "family": item["spec"].family,
                "complexity_rank": item["spec"].complexity_rank,
                "tune_macro_f1": item["metrics"]["tune_macro_f1"],
                "tune_accuracy": item["metrics"]["tune_accuracy"],
                "vocab_size": item["metrics"]["vocab_size"],
                "duration_sec": item["metrics"]["duration_sec"],
            }
            for idx, item in enumerate(candidate_items)
        ],
    }
    paths["selection_json"].write_text(
        json.dumps(selection, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    effective_config = {
        "project": "Binary Sentiment Classification of Film Review Snippets",
        "dataset": {
            "repo": split_manifest["dataset_repo"],
            "revision": split_manifest["dataset_revision"],
            "split_list_id": split_manifest["split_list_id"],
            "split_seed": split_manifest["seed"],
            "is_subset": split_manifest["is_subset"],
            "subset_info": split_manifest["subset_info"],
            "role_counts": split_manifest["role_counts"],
            "label_order": LABEL_ORDER,
        },
        "training_seed": effective_seed,
        "preprocessing": tokenizer_doc,
        "baseline_model": baseline_cfg,
        "selected_model": {
            "model_name": sel_spec.name,
            "family": sel_spec.family,
            "params": sel_spec.params,
            "score_type": sel_score_type,
            "threshold": threshold,
        },
        "environment": collect_environment_info(),
    }
    paths["effective_config"].write_text(
        json.dumps(effective_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {"selection": selection, "effective_config": effective_config}
