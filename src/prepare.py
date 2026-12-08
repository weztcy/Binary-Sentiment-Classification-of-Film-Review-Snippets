"""Dataset loading, auditing, deduplication, leakage filtering, and split assignment."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import datasets
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import (
    DEFAULT_DATASET_DIR,
    DEFAULT_SEED,
    ID_TO_LABEL,
    LABEL_ORDER,
    get_output_paths,
    resolve_path,
)
from src.preprocessing import audit_normalization_key


def _word_count(text: str) -> int:
    stripped = text.strip()
    return len(stripped.split()) if stripped else 0


def _length_stats(lengths: list[int]) -> dict[str, float | int]:
    if not lengths:
        return {
            "count": 0,
            "min": 0,
            "p25": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "max": 0,
        }
    arr = np.asarray(lengths, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": int(arr.min()),
        "p25": round(float(np.percentile(arr, 25)), 2),
        "median": round(float(np.percentile(arr, 50)), 2),
        "mean": round(float(arr.mean()), 2),
        "p75": round(float(np.percentile(arr, 75)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": int(arr.max()),
    }


def _audit_split_raw(ds_split: datasets.Dataset, split_name: str) -> dict[str, Any]:
    sentences = ds_split["sentence"]
    labels = ds_split["label"]
    indices = ds_split["idx"]

    empty_count = sum(1 for s in sentences if not isinstance(s, str) or not s.strip())
    label_counter = Counter(int(y) for y in labels)
    unlabeled_minus_one = int(label_counter.get(-1, 0))
    labeled_distribution = {
        name: int(label_counter.get(idx, 0)) for idx, name in enumerate(LABEL_ORDER)
    }

    keys = [audit_normalization_key(s) for s in sentences]
    key_groups: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for row_idx, (ex_id, key, lbl) in enumerate(zip(indices, keys, labels)):
        key_groups[key].append((row_idx, int(ex_id), int(lbl)))

    duplicate_groups = [v for v in key_groups.values() if len(v) > 1]
    extra_duplicate_rows = len(sentences) - len(key_groups)
    conflicting_groups = []
    for key, entries in key_groups.items():
        distinct_labels = sorted({lbl for _, _, lbl in entries})
        if len(distinct_labels) > 1:
            conflicting_groups.append(
                {
                    "normalized_key": key,
                    "row_indices": [r for r, _, _ in entries],
                    "example_ids": [eid for _, eid, _ in entries],
                    "labels": [lbl for _, _, lbl in entries],
                }
            )

    word_lengths = [_word_count(s) for s in sentences]
    return {
        "split": split_name,
        "num_rows": len(sentences),
        "empty_text_count": int(empty_count),
        "label_value_counts": {str(k): int(v) for k, v in sorted(label_counter.items())},
        "class_distribution": labeled_distribution,
        "unlabeled_minus_one_count": unlabeled_minus_one,
        "unique_normalized_keys": len(key_groups),
        "duplicate_group_count": len(duplicate_groups),
        "extra_duplicate_rows": int(extra_duplicate_rows),
        "conflicting_label_group_count": len(conflicting_groups),
        "conflicting_label_row_count": sum(len(g["row_indices"]) for g in conflicting_groups),
        "conflicting_label_groups": conflicting_groups,
        "word_length_stats": _length_stats(word_lengths),
    }


def _stratified_subset_indices(
    labels: list[int], target_size: int, seed: int
) -> set[int]:
    """Deterministically pick ``target_size`` positions preserving class ratios."""
    n = len(labels)
    if target_size >= n:
        return set(range(n))
    splitter = StratifiedShuffleSplit(
        n_splits=1, train_size=target_size, random_state=seed
    )
    chosen_idx, _ = next(splitter.split(np.zeros(n), np.asarray(labels)))
    return set(int(i) for i in chosen_idx)


def _deterministic_unlabeled_subset_indices(n: int, target_size: int, seed: int) -> set[int]:
    if target_size >= n:
        return set(range(n))
    rng = np.random.default_rng(seed)
    chosen = rng.choice(n, size=target_size, replace=False)
    return set(int(i) for i in chosen)


def _derive_length_buckets(fit_lengths: list[int]) -> list[dict[str, Any]]:
    """Derive 4 word-length buckets directly from quartiles of the fit split."""
    arr = np.asarray(fit_lengths, dtype=np.int64)
    q25 = int(round(float(np.percentile(arr, 25))))
    q50 = int(round(float(np.percentile(arr, 50))))
    q75 = int(round(float(np.percentile(arr, 75))))
    q50 = max(q50, q25 + 1)
    q75 = max(q75, q50 + 1)
    return [
        {"name": f"1-{q25} words (Q1)", "min_words": 1, "max_words": q25},
        {"name": f"{q25 + 1}-{q50} words (Q2)", "min_words": q25 + 1, "max_words": q50},
        {"name": f"{q50 + 1}-{q75} words (Q3)", "min_words": q50 + 1, "max_words": q75},
        {"name": f"{q75 + 1}+ words (Q4)", "min_words": q75 + 1, "max_words": None},
    ]


def run_prepare(
    output_dir: str | Path,
    seed: int = DEFAULT_SEED,
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    smoke: bool = False,
    smoke_fit: int = 600,
    smoke_tune: int = 120,
    smoke_eval: int = 120,
    smoke_test: int = 60,
) -> dict[str, Any]:
    """Audit SST-2 local dataset, filter leakage/duplicates, and save split assignments."""
    ds_path = resolve_path(dataset_dir)
    paths = get_output_paths(output_dir)
    paths["root"].mkdir(parents=True, exist_ok=True)
    paths["splits_dir"].mkdir(parents=True, exist_ok=True)

    manifest_path = ds_path / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    ds = datasets.load_from_disk(str(ds_path))

    expected_splits = manifest["spec"]["splits"]
    actual_splits = list(ds.keys())
    if set(actual_splits) != set(expected_splits):
        raise ValueError(
            f"Split mismatch: expected {expected_splits}, found {actual_splits}"
        )

    split_metadata: dict[str, Any] = {}
    for sp in expected_splits:
        expected_rows = int(manifest["rows"][sp])
        actual_rows = int(ds[sp].num_rows)
        if actual_rows != expected_rows:
            raise ValueError(
                f"Row count mismatch for '{sp}': expected {expected_rows}, got {actual_rows}"
            )
        for col in manifest["spec"]["columns"]:
            if col not in ds[sp].column_names:
                raise ValueError(f"Missing column '{col}' in split '{sp}'")
        if "idx" not in ds[sp].column_names:
            raise ValueError(f"Missing built-in ID column 'idx' in split '{sp}'")

        info_path = ds_path / sp / "dataset_info.json"
        info_data = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
        split_metadata[sp] = {
            "num_rows": actual_rows,
            "columns": list(ds[sp].column_names),
            "features": {k: str(v) for k, v in ds[sp].features.items()},
            "dataset_name": info_data.get("dataset_name"),
            "config_name": info_data.get("config_name"),
        }

    label_feature = ds["train"].features["label"]
    if hasattr(label_feature, "names") and list(label_feature.names) != LABEL_ORDER:
        raise ValueError(
            f"Label names mismatch: expected {LABEL_ORDER}, got {label_feature.names}"
        )

    # 1. Raw per-split audit
    raw_audit = {sp: _audit_split_raw(ds[sp], sp) for sp in expected_splits}

    # 2. Cross-split overlap audit
    split_key_to_rows: dict[str, dict[str, list[tuple[int, int, int]]]] = {}
    for sp in expected_splits:
        mapping: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        for row_idx, (ex_id, sent, lbl) in enumerate(
            zip(ds[sp]["idx"], ds[sp]["sentence"], ds[sp]["label"])
        ):
            mapping[audit_normalization_key(sent)].append((row_idx, int(ex_id), int(lbl)))
        split_key_to_rows[sp] = mapping

    pairwise_overlap: dict[str, Any] = {}
    for sp_a, sp_b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        keys_a = set(split_key_to_rows[sp_a].keys())
        keys_b = set(split_key_to_rows[sp_b].keys())
        shared = sorted(keys_a & keys_b)
        pairwise_overlap[f"{sp_a}__{sp_b}"] = {
            "unique_shared_keys": len(shared),
            f"{sp_a}_rows_affected": sum(len(split_key_to_rows[sp_a][k]) for k in shared),
            f"{sp_b}_rows_affected": sum(len(split_key_to_rows[sp_b][k]) for k in shared),
            "examples": [
                {
                    "normalized_key": k,
                    f"{sp_a}_indices": [r for r, _, _ in split_key_to_rows[sp_a][k]],
                    f"{sp_b}_indices": [r for r, _, _ in split_key_to_rows[sp_b][k]],
                    f"{sp_a}_labels": [l for _, _, l in split_key_to_rows[sp_a][k]],
                    f"{sp_b}_labels": [l for _, _, l in split_key_to_rows[sp_b][k]],
                }
                for k in shared[:20]
            ],
        }

    # 3. Length shift between raw train and validation
    train_len_stats = raw_audit["train"]["word_length_stats"]
    val_len_stats = raw_audit["validation"]["word_length_stats"]
    length_shift = {
        "train_median_words": train_len_stats["median"],
        "validation_median_words": val_len_stats["median"],
        "median_diff_val_minus_train": round(
            float(val_len_stats["median"]) - float(train_len_stats["median"]), 2
        ),
        "median_ratio_val_over_train": round(
            float(val_len_stats["median"]) / max(float(train_len_stats["median"]), 1e-9), 2
        ),
        "train_p95_words": train_len_stats["p95"],
        "validation_p95_words": val_len_stats["p95"],
    }

    # 4. Filtering and splitting rules
    val_keys = set(split_key_to_rows["validation"].keys())
    train_groups: dict[str, list[tuple[int, int, int, str]]] = defaultdict(list)
    for row_idx, (ex_id, sent, lbl) in enumerate(
        zip(ds["train"]["idx"], ds["train"]["sentence"], ds["train"]["label"])
    ):
        train_groups[audit_normalization_key(sent)].append(
            (row_idx, int(ex_id), int(lbl), sent)
        )

    train_records: list[dict[str, Any]] = []
    clean_train_candidates: list[dict[str, Any]] = []
    exclusion_counts: Counter[str] = Counter()

    train_row_status: dict[int, tuple[str, str | None]] = {}
    for key, entries in train_groups.items():
        entries_sorted = sorted(entries, key=lambda x: x[0])
        distinct_labels = {lbl for _, _, lbl, _ in entries_sorted}

        if key in val_keys:
            for row_idx, _, _, _ in entries_sorted:
                train_row_status[row_idx] = ("excluded", "overlap_with_validation")
                exclusion_counts["overlap_with_validation"] += 1
        elif len(distinct_labels) > 1:
            for row_idx, _, _, _ in entries_sorted:
                train_row_status[row_idx] = ("excluded", "conflicting_label_group")
                exclusion_counts["conflicting_label_group"] += 1
        else:
            keep_row_idx, keep_ex_id, keep_lbl, keep_sent = entries_sorted[0]
            if not isinstance(keep_sent, str) or not keep_sent.strip() or keep_lbl not in (0, 1):
                for row_idx, _, _, _ in entries_sorted:
                    train_row_status[row_idx] = ("excluded", "invalid_or_empty")
                    exclusion_counts["invalid_or_empty"] += 1
            else:
                train_row_status[keep_row_idx] = ("clean_train", None)
                clean_train_candidates.append(
                    {
                        "source_split": "train",
                        "row_index": keep_row_idx,
                        "example_id": keep_ex_id,
                        "label": keep_lbl,
                        "word_count": _word_count(keep_sent),
                        "normalized_key": key,
                    }
                )
                for row_idx, _, _, _ in entries_sorted[1:]:
                    train_row_status[row_idx] = ("excluded", "duplicate_in_train")
                    exclusion_counts["duplicate_in_train"] += 1

    clean_train_candidates.sort(key=lambda r: r["row_index"])

    clean_labels = np.asarray([r["label"] for r in clean_train_candidates], dtype=np.int64)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=seed)
    fit_pos, tune_pos = next(splitter.split(np.zeros(len(clean_train_candidates)), clean_labels))
    fit_set = set(int(i) for i in fit_pos)

    for pos, rec in enumerate(clean_train_candidates):
        if pos in fit_set:
            rec["role"] = "fit"
            train_row_status[rec["row_index"]] = ("fit", None)
        else:
            rec["role"] = "tune"
            train_row_status[rec["row_index"]] = ("tune", None)

    val_records: list[dict[str, Any]] = []
    for row_idx, (ex_id, sent, lbl) in enumerate(
        zip(ds["validation"]["idx"], ds["validation"]["sentence"], ds["validation"]["label"])
    ):
        is_valid = isinstance(sent, str) and bool(sent.strip()) and int(lbl) in (0, 1)
        if is_valid:
            val_records.append(
                {
                    "source_split": "validation",
                    "row_index": row_idx,
                    "example_id": int(ex_id),
                    "role": "final_labeled",
                    "reason": None,
                    "label": int(lbl),
                    "word_count": _word_count(sent),
                    "normalized_key": audit_normalization_key(sent),
                }
            )
        else:
            exclusion_counts["invalid_validation"] += 1
            val_records.append(
                {
                    "source_split": "validation",
                    "row_index": row_idx,
                    "example_id": int(ex_id),
                    "role": "excluded",
                    "reason": "invalid_or_empty",
                    "label": int(lbl),
                    "word_count": _word_count(sent),
                    "normalized_key": audit_normalization_key(sent),
                }
            )

    test_records: list[dict[str, Any]] = []
    for row_idx, (ex_id, sent, lbl) in enumerate(
        zip(ds["test"]["idx"], ds["test"]["sentence"], ds["test"]["label"])
    ):
        test_records.append(
            {
                "source_split": "test",
                "row_index": row_idx,
                "example_id": int(ex_id),
                "role": "predict_only",
                "reason": None,
                "label": int(lbl),
                "word_count": _word_count(sent),
                "normalized_key": audit_normalization_key(sent),
            }
        )

    for row_idx, (ex_id, sent, lbl) in enumerate(
        zip(ds["train"]["idx"], ds["train"]["sentence"], ds["train"]["label"])
    ):
        role, reason = train_row_status[row_idx]
        train_records.append(
            {
                "source_split": "train",
                "row_index": row_idx,
                "example_id": int(ex_id),
                "role": role,
                "reason": reason,
                "label": int(lbl),
                "word_count": _word_count(sent),
                "normalized_key": audit_normalization_key(sent),
            }
        )

    all_records = train_records + val_records + test_records

    subset_info: dict[str, Any] = {"is_subset": bool(smoke)}
    if smoke:
        role_targets = {
            "fit": smoke_fit,
            "tune": smoke_tune,
            "final_labeled": smoke_eval,
            "predict_only": smoke_test,
        }
        subset_ids_by_role: dict[str, list[int]] = {}
        for role_name, target_n in role_targets.items():
            role_recs = [r for r in all_records if r["role"] == role_name]
            if target_n < len(role_recs):
                if role_name == "predict_only":
                    keep_pos = _deterministic_unlabeled_subset_indices(
                        len(role_recs), target_n, seed
                    )
                else:
                    keep_pos = _stratified_subset_indices(
                        [r["label"] for r in role_recs], target_n, seed
                    )
                for pos, rec in enumerate(role_recs):
                    if pos not in keep_pos:
                        rec["role"] = "excluded"
                        rec["reason"] = "smoke_subset_excluded"
                        exclusion_counts["smoke_subset_excluded"] += 1
            kept = [r["example_id"] for r in role_recs if r["role"] == role_name]
            subset_ids_by_role[role_name] = kept

        subset_info.update(
            {
                "rule": "deterministic stratified subset within fit/tune/final_labeled and RNG-seeded subset within predict_only after deduplication and leakage filtering",
                "target_sizes": role_targets,
                "actual_sizes": {k: len(v) for k, v in subset_ids_by_role.items()},
                "selected_example_ids": subset_ids_by_role,
            }
        )

    fit_keys = {r["normalized_key"] for r in all_records if r["role"] == "fit"}
    tune_keys = {r["normalized_key"] for r in all_records if r["role"] == "tune"}
    eval_keys = {r["normalized_key"] for r in all_records if r["role"] == "final_labeled"}
    if (fit_keys | tune_keys) & eval_keys:
        raise AssertionError("Leakage detected between train (fit/tune) and final_labeled!")
    if fit_keys & tune_keys:
        raise AssertionError("Duplicate normalized keys leaked between fit and tune!")

    for check_role in ("fit", "tune", "final_labeled"):
        role_labels = {r["label"] for r in all_records if r["role"] == check_role}
        if role_labels != {0, 1}:
            raise AssertionError(
                f"Role '{check_role}' missing required classes: found {role_labels}"
            )

    role_summary: dict[str, Any] = {}
    for role_name in ("fit", "tune", "final_labeled", "predict_only", "excluded"):
        recs = [r for r in all_records if r["role"] == role_name]
        lbl_counts = Counter(r["label"] for r in recs)
        lengths = [r["word_count"] for r in recs]
        role_summary[role_name] = {
            "count": len(recs),
            "class_distribution": (
                {name: int(lbl_counts.get(idx, 0)) for idx, name in enumerate(LABEL_ORDER)}
                if role_name in ("fit", "tune", "final_labeled")
                else None
            ),
            "unlabeled_minus_one_count": int(lbl_counts.get(-1, 0)),
            "word_length_stats": _length_stats(lengths),
        }

    fit_lengths = [r["word_count"] for r in all_records if r["role"] == "fit"]
    length_buckets = _derive_length_buckets(fit_lengths)

    assignment_lines: list[str] = []
    for rec in all_records:
        row_obj: dict[str, Any] = {
            "source_split": rec["source_split"],
            "row_index": rec["row_index"],
            "example_id": rec["example_id"],
            "role": rec["role"],
        }
        if rec["reason"] is not None:
            row_obj["reason"] = rec["reason"]
        assignment_lines.append(json.dumps(row_obj, ensure_ascii=False))

    assignments_payload = "\n".join(assignment_lines) + "\n"
    paths["assignments"].write_text(assignments_payload, encoding="utf-8")
    split_list_id = hashlib.sha256(assignments_payload.encode("utf-8")).hexdigest()[:16]

    split_manifest = {
        "split_list_id": split_list_id,
        "seed": seed,
        "dataset_repo": manifest["spec"]["repo"],
        "dataset_revision": manifest["revision"],
        "is_subset": bool(smoke),
        "role_counts": {k: v["count"] for k, v in role_summary.items()},
        "exclusion_counts": dict(exclusion_counts),
        "subset_info": subset_info,
    }
    paths["split_manifest"].write_text(
        json.dumps(split_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    audit_payload = {
        "dataset_source": {
            "repo": manifest["spec"]["repo"],
            "config": manifest["spec"]["config"],
            "folder": manifest["spec"]["folder"],
            "revision": manifest["revision"],
            "downloaded_at_utc": manifest.get("downloaded_at_utc"),
            "label_names": LABEL_ORDER,
            "label_to_id": {name: i for i, name in enumerate(LABEL_ORDER)},
            "id_to_label": {str(k): v for k, v in ID_TO_LABEL.items()},
            "splits_metadata": split_metadata,
        },
        "seed": seed,
        "split_list_id": split_list_id,
        "normalization_for_audit": "Unicode NFKC, casefold, whitespace collapse",
        "raw_split_audit": raw_audit,
        "pairwise_overlap": pairwise_overlap,
        "length_shift_train_vs_validation": length_shift,
        "filtering_rules": [
            "Keep all valid official validation rows as final_labeled.",
            "Keep all official test rows as predict_only (labels are -1).",
            "Remove from train any normalized key appearing in official validation.",
            "Remove from train all rows belonging to conflicting-label groups.",
            "For consistent duplicate groups in train, retain the single row with smallest original row_index and exclude remaining duplicates.",
            "Split remaining clean train rows 90/10 into fit and tune using StratifiedShuffleSplit with fixed seed.",
        ],
        "exclusion_counts": dict(exclusion_counts),
        "post_filter_roles": role_summary,
        "fit_derived_length_buckets": length_buckets,
        "subset_info": subset_info,
        "leakage_checks": {
            "fit_tune_vs_final_labeled_overlap_keys": 0,
            "fit_vs_tune_overlap_keys": 0,
            "train_vs_official_test_overlap_note": (
                f"{pairwise_overlap['train__test']['unique_shared_keys']} normalized keys overlap between raw train and official test; retained in train per protocol and noted when interpreting official test predictions."
            ),
        },
    }
    paths["data_audit"].write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return audit_payload
