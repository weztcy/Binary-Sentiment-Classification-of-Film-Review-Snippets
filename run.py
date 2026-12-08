"""Main CLI entry point for Binary Sentiment Classification of Film Review Snippets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config import DEFAULT_DATASET_DIR, DEFAULT_OUTPUT_DIR, DEFAULT_SEED
from src.evaluate import run_evaluate
from src.predict import InputValidationError, run_predict
from src.prepare import run_prepare
from src.train import run_train


def build_parser() -> argparse.ArgumentParser:
    common_output = argparse.ArgumentParser(add_help=False)
    common_output.add_argument(
        "--output-dir",
        default=argparse.SUPPRESS,
        help="Directory for derived artifacts (default: outputs). E.g. --output-dir outputs/smoke.",
    )

    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Binary Sentiment Classification of Film Review Snippets (SST-2)",
        parents=[common_output],
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # prepare
    p_prep = subparsers.add_parser(
        "prepare",
        parents=[common_output],
        help="Audit local SST-2 dataset, filter duplicates/conflicts, and create stratified splits.",
    )
    p_prep.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 42).")
    p_prep.add_argument(
        "--dataset-dir",
        default=str(DEFAULT_DATASET_DIR),
        help="Path to local HuggingFace dataset saved on disk (default: dataset).",
    )
    p_prep.add_argument(
        "--smoke",
        action="store_true",
        help="Use deterministic small subsets inside each role for smoke runs.",
    )
    p_prep.add_argument("--smoke-fit", type=int, default=600, help="Smoke subset size for fit.")
    p_prep.add_argument("--smoke-tune", type=int, default=120, help="Smoke subset size for tune.")
    p_prep.add_argument("--smoke-eval", type=int, default=120, help="Smoke subset size for final_labeled.")
    p_prep.add_argument("--smoke-test", type=int, default=60, help="Smoke subset size for predict_only.")

    # train
    p_train = subparsers.add_parser(
        "train",
        parents=[common_output],
        help="Train baseline and candidate models on fit, select on tune, and save model bundles.",
    )
    p_train.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Training random seed (defaults to split seed from prepare).",
    )
    p_train.add_argument(
        "--dataset-dir",
        default=str(DEFAULT_DATASET_DIR),
        help="Path to local HuggingFace dataset (default: dataset).",
    )

    # evaluate
    p_eval = subparsers.add_parser(
        "evaluate",
        parents=[common_output],
        help="Evaluate locked baseline and selected model on final_labeled and infer official test.",
    )
    p_eval.add_argument(
        "--dataset-dir",
        default=str(DEFAULT_DATASET_DIR),
        help="Path to local HuggingFace dataset (default: dataset).",
    )

    # predict
    p_pred = subparsers.add_parser(
        "predict",
        parents=[common_output],
        help="Run inference from saved selected model on a JSONL input file.",
    )
    p_pred.add_argument("--input", required=True, help="Path to input JSONL file.")
    p_pred.add_argument("--output", required=True, help="Path to output JSONL file.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    output_dir = Path(getattr(args, "output_dir", str(DEFAULT_OUTPUT_DIR)))

    if args.command == "prepare":
        audit = run_prepare(
            output_dir=output_dir,
            seed=args.seed,
            dataset_dir=args.dataset_dir,
            smoke=args.smoke,
            smoke_fit=args.smoke_fit,
            smoke_tune=args.smoke_tune,
            smoke_eval=args.smoke_eval,
            smoke_test=args.smoke_test,
        )
        print(
            json.dumps(
                {
                    "stage": "prepare",
                    "output_dir": str(output_dir),
                    "split_list_id": audit["split_list_id"],
                    "is_subset": audit["subset_info"]["is_subset"],
                    "role_counts": {k: v["count"] for k, v in audit["post_filter_roles"].items()},
                },
                indent=2,
            )
        )
        return 0

    if args.command == "train":
        res = run_train(output_dir=output_dir, seed=args.seed, dataset_dir=args.dataset_dir)
        sel = res["selection"]
        print(
            json.dumps(
                {
                    "stage": "train",
                    "output_dir": str(output_dir),
                    "split_list_id": res["effective_config"]["dataset"]["split_list_id"],
                    "selected_model": sel["selected_model_name"],
                    "selected_tune_macro_f1": sel["selected_tune_macro_f1"],
                    "baseline_tune_macro_f1": sel["baseline_tune_macro_f1"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "evaluate":
        summary = run_evaluate(output_dir=output_dir, dataset_dir=args.dataset_dir)
        print(
            json.dumps(
                {
                    "stage": "evaluate",
                    "output_dir": str(output_dir),
                    "split_list_id": summary["split_list_id"],
                    "baseline": {
                        "name": summary["baseline_model"]["model_name"],
                        "macro_f1": summary["baseline_model"]["final_labeled"]["macro_f1"],
                        "accuracy": summary["baseline_model"]["final_labeled"]["accuracy"],
                    },
                    "selected": {
                        "name": summary["selected_model"]["model_name"],
                        "macro_f1": summary["selected_model"]["final_labeled"]["macro_f1"],
                        "accuracy": summary["selected_model"]["final_labeled"]["accuracy"],
                    },
                    "official_test_predictions": summary["official_test_predictions"]["num_predictions"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "predict":
        try:
            preds = run_predict(
                output_dir=output_dir,
                input_path=args.input,
                output_path=args.output,
            )
        except (InputValidationError, FileNotFoundError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(
            json.dumps(
                {
                    "stage": "predict",
                    "output_dir": str(output_dir),
                    "num_predictions": len(preds),
                    "output_file": args.output,
                },
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
