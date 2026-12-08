"""Shared dataset and split-assignment loading helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import datasets

from src.config import DEFAULT_DATASET_DIR, get_output_paths, resolve_path


@dataclass
class RoleDataset:
    """Texts, labels, IDs, and metadata for one split role."""

    role: str
    texts: list[str]
    labels: list[int]
    example_ids: list[int]
    row_indices: list[int]
    source_splits: list[str]


def load_assignments_by_role(
    output_dir: str | Path, dataset_dir: str | Path = DEFAULT_DATASET_DIR
) -> tuple[dict[str, RoleDataset], dict[str, Any], dict[str, Any]]:
    """Load SST-2 rows grouped by assigned role using saved assignments and manifest."""
    paths = get_output_paths(output_dir)
    if not paths["assignments"].exists():
        raise FileNotFoundError(
            f"Split assignments not found at {paths['assignments']}. Run 'prepare' first."
        )

    split_manifest = json.loads(paths["split_manifest"].read_text(encoding="utf-8"))
    data_audit = json.loads(paths["data_audit"].read_text(encoding="utf-8"))

    ds = datasets.load_from_disk(str(resolve_path(dataset_dir)))

    grouped: dict[str, dict[str, list[Any]]] = {}
    with paths["assignments"].open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            role = rec["role"]
            if role == "excluded":
                continue
            src_split = rec["source_split"]
            row_idx = int(rec["row_index"])
            row = ds[src_split][row_idx]
            if int(row["idx"]) != int(rec["example_id"]):
                raise ValueError(
                    f"Example ID mismatch at {src_split}[{row_idx}]: expected {rec['example_id']}, got {row['idx']}"
                )
            bucket = grouped.setdefault(
                role,
                {
                    "texts": [],
                    "labels": [],
                    "example_ids": [],
                    "row_indices": [],
                    "source_splits": [],
                },
            )
            bucket["texts"].append(row["sentence"])
            bucket["labels"].append(int(row["label"]))
            bucket["example_ids"].append(int(rec["example_id"]))
            bucket["row_indices"].append(row_idx)
            bucket["source_splits"].append(src_split)

    role_datasets = {
        role: RoleDataset(
            role=role,
            texts=vals["texts"],
            labels=vals["labels"],
            example_ids=vals["example_ids"],
            row_indices=vals["row_indices"],
            source_splits=vals["source_splits"],
        )
        for role, vals in grouped.items()
    }
    return role_datasets, split_manifest, data_audit
