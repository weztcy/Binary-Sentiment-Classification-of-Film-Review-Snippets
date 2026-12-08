"""Project-wide configuration, path resolution, and environment metadata."""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

LABEL_ORDER = ["negative", "positive"]
LABEL_TO_ID = {"negative": 0, "positive": 1}
ID_TO_LABEL = {0: "negative", 1: "positive"}
DEFAULT_SEED = 42


def resolve_path(path_value: str | Path, base_dir: Path = PROJECT_ROOT) -> Path:
    """Resolve a relative path against base_dir or return absolute path as-is."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def get_output_paths(output_dir: str | Path) -> dict[str, Path]:
    """Return canonical artifact paths inside the given output directory."""
    root = resolve_path(output_dir)
    return {
        "root": root,
        "data_audit": root / "data_audit.json",
        "splits_dir": root / "splits",
        "assignments": root / "splits" / "assignments.jsonl",
        "split_manifest": root / "splits" / "manifest.json",
        "training_dir": root / "training",
        "experiments_csv": root / "training" / "experiments.csv",
        "selection_json": root / "training" / "selection.json",
        "models_dir": root / "models",
        "baseline_model": root / "models" / "baseline_majority.joblib",
        "baseline_config": root / "models" / "baseline_majority_config.json",
        "selected_model": root / "models" / "selected_model.joblib",
        "selected_meta": root / "models" / "selected_model_meta.json",
        "effective_config": root / "effective_config.json",
        "metrics_dir": root / "metrics",
        "final_metrics": root / "metrics" / "final.json",
        "predictions_dir": root / "predictions",
        "evaluation_preds": root / "predictions" / "evaluation.jsonl",
        "official_test_preds": root / "predictions" / "official_test.jsonl",
    }


def collect_environment_info() -> dict[str, Any]:
    """Collect runtime Python, OS, CPU, and RAM details."""
    ram_gb: float | None = None
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                ram_gb = round(stat.ullTotalPhys / (1024**3), 2)
        except Exception:
            ram_gb = None

    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "compute_device": "cpu",
        "total_ram_gb": ram_gb,
    }
