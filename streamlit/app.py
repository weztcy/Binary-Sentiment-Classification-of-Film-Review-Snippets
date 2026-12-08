"""Streamlit dashboard for Binary Sentiment Classification of Film Review Snippets (SST-2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ID_TO_LABEL  # noqa: E402
from src.models import explain_linear_prediction, predict_with_scores  # noqa: E402
from src.preprocessing import preprocess_text, tokenize_words  # noqa: E402


st.set_page_config(
    page_title="SST-2 Film Review Sentiment Classification",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _artifact_path(*parts: str) -> Path:
    """Resolve an artifact path from project root, falling back to outputs/ if present."""
    direct = PROJECT_ROOT.joinpath(*parts)
    if direct.exists():
        return direct
    legacy = PROJECT_ROOT.joinpath("outputs", *parts)
    if legacy.exists():
        return legacy
    return direct


@st.cache_resource(show_spinner="Loading sentiment model pipeline...")
def load_model_and_meta() -> tuple[Any, dict[str, Any]]:
    model_path = _artifact_path("models", "selected_model.joblib")
    meta_path = _artifact_path("models", "selected_model_meta.json")
    if not model_path.exists():
        raise FileNotFoundError(f"Selected model not found: {model_path}")
    model = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return model, meta


@st.cache_data(show_spinner=False)
def load_json_artifact(rel_parts: tuple[str, ...]) -> Any:
    path = _artifact_path(*rel_parts)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_experiments_df() -> pd.DataFrame:
    path = _artifact_path("training", "experiments.csv")
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_examples_jsonl_text() -> str:
    path = _artifact_path("examples", "inference.jsonl")
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


@st.cache_data(show_spinner=False)
def load_official_test_predictions() -> list[dict[str, Any]]:
    path = _artifact_path("predictions", "official_test.jsonl")
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _dark_figure_path(filename: str) -> Path:
    """Resolve dark-theme figure in streamlit/figures_dark/, falling back to figures/."""
    dark_path = Path(__file__).resolve().parent / "figures_dark" / filename
    if dark_path.exists():
        return dark_path
    return _artifact_path("figures", filename)


def _classify_single(text: str) -> dict[str, Any]:
    model, meta = load_model_and_meta()
    id_to_label = {int(k): v for k, v in meta.get("id_to_label", ID_TO_LABEL).items()}
    pred_ids, pred_scores, score_type, pos_scores = predict_with_scores(model, [text])
    lbl_id = int(pred_ids[0])
    return {
        "label_id": lbl_id,
        "label": id_to_label.get(lbl_id, ID_TO_LABEL[lbl_id]),
        "score": float(pred_scores[0]),
        "score_type": score_type,
        "positive_score": float(pos_scores[0]),
        "normalized": preprocess_text(text),
        "tokens": tokenize_words(text),
        "top_features": explain_linear_prediction(model, text, top_k=10),
    }


def _classify_jsonl_batch(raw_jsonl: str) -> tuple[list[dict[str, Any]], list[str]]:
    model, meta = load_model_and_meta()
    id_to_label = {int(k): v for k, v in meta.get("id_to_label", ID_TO_LABEL).items()}
    lines = raw_jsonl.splitlines()
    if not any(l.strip() for l in lines):
        return [], ["Batch JSONL input is empty."]

    errors: list[str] = []
    valid_records: list[tuple[int, str]] = []
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            errors.append(f"Line {idx}: Blank line encountered; expected JSON object with 'sentence'.")
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {idx}: Invalid JSON ({exc.msg}).")
            continue
        if not isinstance(obj, dict) or "sentence" not in obj:
            errors.append(f"Line {idx}: Missing required field 'sentence'.")
            continue
        sent = obj["sentence"]
        if not isinstance(sent, str) or not sent.strip():
            errors.append(f"Line {idx}: Field 'sentence' must be a non-empty string.")
            continue
        valid_records.append((idx, sent))

    if not valid_records:
        return [], errors

    texts = [s for _, s in valid_records]
    pred_ids, pred_scores, score_type, pos_scores = predict_with_scores(model, texts)
    rows = []
    for (line_no, sent), lbl_id, sc, p_sc in zip(valid_records, pred_ids, pred_scores, pos_scores):
        lid = int(lbl_id)
        rows.append(
            {
                "line": line_no,
                "sentence": sent,
                "label_id": lid,
                "label": id_to_label.get(lid, ID_TO_LABEL[lid]),
                "score": f"{float(sc):.4f}",
                "score_type": score_type,
                "positive_score": f"{float(p_sc):.4f}",
            }
        )
    return rows, errors


def page_interactive_inference() -> None:
    st.title("Interactive Film Review Sentiment Inference")
    st.markdown(
        "Classify English film review snippets into `negative` (`0`) or `positive` (`1`) "
        "using the locked saved pipeline (`tfidf_word_char_linearsvc_c1.0`)."
    )

    _, meta = load_model_and_meta()
    score_type = meta.get("score_type", "margin")
    threshold = meta.get("threshold", 0.0)

    presets = {
        "Mixed / Contrastive (Default)": "The film starts slowly but ends beautifully.",
        "Strong Positive": "A breathtaking visual feast with unforgettable performances!",
        "Negation / Contractions": "This sequel isn't funny, isn't scary, and wastes a talented cast.",
        "Strong Negative ('never')": "I would never recommend this dull and disjointed mess.",
        "Concessive ('Despite')": "Despite a few clumsy scenes, the heart and humor shine through.",
        "Negated Positive ('Not terrible')": "Not terrible, just painfully forgettable from start to finish.",
        "Custom Snippet": "",
    }
    preset_names = list(presets.keys())
    if "sst2_preset_name" not in st.session_state:
        st.session_state["sst2_preset_name"] = preset_names[0]
    if "sst2_sentence_input" not in st.session_state:
        st.session_state["sst2_sentence_input"] = presets[preset_names[0]]

    def _on_preset_change() -> None:
        chosen = st.session_state["sst2_preset_select"]
        st.session_state["sst2_preset_name"] = chosen
        st.session_state["sst2_sentence_input"] = presets[chosen]

    c_left, c_right = st.columns([1.52, 1.48], vertical_alignment="top")
    with c_left:
        st.selectbox(
            "Choose a preset snippet or write your own below:",
            options=preset_names,
            index=preset_names.index(st.session_state["sst2_preset_name"]),
            key="sst2_preset_select",
            on_change=_on_preset_change,
        )
    with c_right:
        st.info(
            f"Score type: `{score_type}` | Decision threshold: `{threshold}`\n\n"
            "Mapping: `0 -> negative`, `1 -> positive`"
        )

    snippet = st.text_area(
        "Film review snippet (`sentence`):",
        key="sst2_sentence_input",
        height=90,
        help="Provide a non-empty English film review sentence.",
    )
    clicked = st.button("Classify Snippet", type="primary")

    if not snippet or not snippet.strip():
        if clicked:
            st.error("Field 'sentence' must not be empty or whitespace-only.")
        else:
            st.info("Enter a film review snippet above and click **Classify Snippet**.")
    else:
        res = _classify_single(snippet)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted Label", res["label"].upper())
        m2.metric("Label ID", str(res["label_id"]))
        m3.metric(f"Score ({res['score_type']})", f"{res['score']:.4f}")
        m4.metric("Signed Positive Score", f"{res['positive_score']:+.4f}")

        st.subheader("Preprocessing & Negation-Preserving Tokenization")
        st.markdown(f"- Normalized text: `{res['normalized']}`")
        st.markdown(f"- Extracted word tokens: `{res['tokens']}`")

        st.subheader("Top Contributing N-gram Features")
        if res["top_features"]:
            feat_df = pd.DataFrame(res["top_features"])
            for col in ("tfidf", "weight", "contribution"):
                if col in feat_df.columns:
                    feat_df[col] = feat_df[col].map(lambda v: f"{float(v):.4f}")
            st.dataframe(feat_df, hide_index=True, use_container_width=True)

    st.divider()
    st.subheader("Batch JSONL Inference Check (`examples/inference.jsonl`)")
    default_jsonl = load_examples_jsonl_text()
    batch_text = st.text_area(
        'JSONL records (one `{"sentence": "..."}` per line):',
        value=default_jsonl,
        height=165,
        key="sst2_batch_jsonl",
    )
    rows, errors = _classify_jsonl_batch(batch_text)
    for err in errors:
        st.error(err)
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def page_data_audit() -> None:
    st.title("Dataset Contract, Audit & Leakage Filtering")

    audit = load_json_artifact(("data_audit.json",)) or {}
    ds = audit.get("dataset_source", {})
    st.markdown(
        f"Source: `{ds.get('repo', 'stanfordnlp/sst2')}` | "
        f"Revision: `{ds.get('revision', '')}` | "
        f"Split List ID: `{audit.get('split_list_id', '')}`"
    )

    roles = audit.get("post_filter_roles", {})
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("fit (train 90%)", f"{roles.get('fit', {}).get('count', 0):,}")
    m2.metric("tune (train 10%)", f"{roles.get('tune', {}).get('count', 0):,}")
    m3.metric("final_labeled (val)", f"{roles.get('final_labeled', {}).get('count', 0):,}")
    m4.metric("predict_only (test)", f"{roles.get('predict_only', {}).get('count', 0):,}")
    m5.metric("excluded (train)", f"{roles.get('excluded', {}).get('count', 0):,}")

    st.subheader("Raw Split Audit vs Post-Filter Roles")
    raw_audit = audit.get("raw_split_audit", {})
    raw_rows = []
    for split_name in ("train", "validation", "test"):
        sp = raw_audit.get(split_name, {})
        if not sp:
            continue
        wstats = sp.get("word_length_stats", {})
        raw_rows.append(
            {
                "Split": split_name,
                "Rows": sp.get("num_rows", 0),
                "Empty": sp.get("empty_text_count", 0),
                "Unique Keys": sp.get("unique_normalized_keys", 0),
                "Extra Dups": sp.get("extra_duplicate_rows", 0),
                "Conflict Groups": sp.get("conflicting_label_group_count", 0),
                "Unlabeled (-1)": sp.get("unlabeled_minus_one_count", 0),
                "Median Words": f"{float(wstats.get('median', 0.0)):.4f}",
                "p95 Words": f"{float(wstats.get('p95', 0.0)):.4f}",
            }
        )
    if raw_rows:
        st.dataframe(pd.DataFrame(raw_rows), hide_index=True, use_container_width=True)

    st.subheader("Leakage, Conflict & Length Shift Summary")
    excl = audit.get("exclusion_counts", {})
    lshift = audit.get("length_shift_train_vs_validation", {})
    st.markdown(
        f"- **Deduplication & conflicts in `train`**: Removed **{excl.get('duplicate_in_train', 366)}** "
        "consistent duplicate rows (keeping smallest original `row_index`) and "
        f"**{excl.get('conflicting_label_group', 10)}** rows across **5** conflicting-label groups "
        "(`laughably`, `the only reason`, `excruciatingly`, `sleeper`, `sillier`).\n"
        "- **Cross-split overlap**: `train vs validation = 0`, `validation vs test = 0`, "
        "`train vs test = 2` (`no . .` and `what 's next ?`).\n"
        f"- **Length shift (`train` vs `validation`)**: Median **{lshift.get('train_median_words', 7.0)}** words "
        f"in `train` vs **{lshift.get('validation_median_words', 19.0)}** words in `validation` "
        f"({lshift.get('median_ratio_val_over_train', 2.71)}x longer)."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.image(str(_dark_figure_path("01_label_distribution.png")), use_container_width=True)
    with c2:
        st.image(str(_dark_figure_path("02_snippet_lengths.png")), use_container_width=True)


def page_model_evaluation() -> None:
    st.title("Model Comparison & Final Evaluation")

    selection = load_json_artifact(("training", "selection.json")) or {}
    experiments_df = load_experiments_df()
    final_metrics = load_json_artifact(("metrics", "final.json")) or {}

    st.markdown(
        f"Selection rule: {selection.get('tie_breaker_rule', '')} "
        f"— Selected: `{selection.get('selected_model_name', 'tfidf_word_char_linearsvc_c1.0')}`."
    )

    st.subheader("1. Candidate & Baseline Comparison on `tune` Split (n=6,698)")
    if not experiments_df.empty:
        exp_rows = []
        for _, row in experiments_df.iterrows():
            exp_rows.append(
                {
                    "Model": row.get("model_name", ""),
                    "Baseline": str(bool(row.get("is_baseline", False))),
                    "Rank": int(row.get("complexity_rank", 0)),
                    "Vocab": int(row.get("vocab_size", 0)),
                    "Time (s)": f"{float(row.get('duration_sec', 0.0)):.4f}",
                    "Tune Macro-F1": f"{float(row.get('tune_macro_f1', 0.0)):.4f}",
                    "Tune Acc": f"{float(row.get('tune_accuracy', 0.0)):.4f}",
                    "Neg F1": f"{float(row.get('tune_f1_neg', 0.0)):.4f}",
                    "Pos F1": f"{float(row.get('tune_f1_pos', 0.0)):.4f}",
                    "Status": row.get("status", ""),
                }
            )
        st.dataframe(pd.DataFrame(exp_rows), hide_index=True, use_container_width=True)

    if not experiments_df.empty:
        st.image(str(_dark_figure_path("03_validation_model_comparison.png")), use_container_width=True)

    st.subheader("2. Final Evaluation on `final_labeled` (Official SST-2 `validation`, n=872)")
    base_res = final_metrics.get("baseline_model", {})
    sel_res = final_metrics.get("selected_model", {})
    base_fl = base_res.get("final_labeled", {})
    sel_fl = sel_res.get("final_labeled", {})

    if base_fl and sel_fl:
        comp_rows = [
            {
                "Model": base_res.get("model_name", "majority_baseline"),
                "Role": "Baseline",
                "Support": base_fl.get("support_total", 872),
                "Macro-F1": f"{base_fl.get('macro_f1', 0.0):.4f}",
                "Accuracy": f"{base_fl.get('accuracy', 0.0):.4f}",
                "Neg F1": f"{base_fl.get('per_class', {}).get('negative', {}).get('f1', 0.0):.4f}",
                "Pos F1": f"{base_fl.get('per_class', {}).get('positive', {}).get('f1', 0.0):.4f}",
            },
            {
                "Model": sel_res.get("model_name", "tfidf_word_char_linearsvc_c1.0"),
                "Role": "Selected",
                "Support": sel_fl.get("support_total", 872),
                "Macro-F1": f"{sel_fl.get('macro_f1', 0.0):.4f}",
                "Accuracy": f"{sel_fl.get('accuracy', 0.0):.4f}",
                "Neg F1": f"{sel_fl.get('per_class', {}).get('negative', {}).get('f1', 0.0):.4f}",
                "Pos F1": f"{sel_fl.get('per_class', {}).get('positive', {}).get('f1', 0.0):.4f}",
            },
        ]
        st.dataframe(pd.DataFrame(comp_rows), hide_index=True, use_container_width=True)

    c_left, c_right = st.columns([1.0, 1.0])
    with c_left:
        st.image(str(_dark_figure_path("04_final_confusion_matrix.png")), use_container_width=True)
    with c_right:
        st.markdown("**Per-Class Breakdown on `final_labeled` (Selected Model)**")
        per_class = sel_fl.get("per_class", {})
        pc_rows = []
        for cls in ("negative", "positive"):
            cinfo = per_class.get(cls, {})
            pc_rows.append(
                {
                    "Class": cls,
                    "Support": cinfo.get("support", 0),
                    "Precision": f"{cinfo.get('precision', 0.0):.4f}",
                    "Recall": f"{cinfo.get('recall', 0.0):.4f}",
                    "F1": f"{cinfo.get('f1', 0.0):.4f}",
                }
            )
        st.dataframe(pd.DataFrame(pc_rows), hide_index=True, use_container_width=True)
        deltas = final_metrics.get("delta_selected_minus_baseline", {})
        st.markdown(
            f"- **Macro-F1 delta vs baseline:** `{deltas.get('macro_f1', 0.0):+.4f}`\n"
            f"- **Accuracy delta vs baseline:** `{deltas.get('accuracy', 0.0):+.4f}`\n"
            "- **Length-shift effect:** `validation` has median **19.0 words** vs **7.0 words** in "
            "`train` (`633/872` validation snippets fall in `14+ words (Q4)`), explaining the "
            "generalization gap from `tune` (`0.9323`) to `final_labeled` (`0.8265`)."
        )

    st.markdown("**Performance by Fit-Derived Word Length Bucket (Full Width)**")
    buckets = final_metrics.get("length_bucket_evaluation", [])
    if buckets:
        b_rows = []
        for b in buckets:
            cs = b.get("class_support", {})
            b_rows.append(
                {
                    "Length Bucket": b.get("bucket", ""),
                    "Support": b.get("support", 0),
                    "Neg / Pos": f"{cs.get('negative', 0)} / {cs.get('positive', 0)}",
                    "Selected Macro-F1": f"{b.get('selected_macro_f1', 0.0):.4f}",
                    "Selected Acc": f"{b.get('selected_accuracy', 0.0):.4f}",
                    "Baseline Macro-F1": f"{b.get('baseline_macro_f1', 0.0):.4f}",
                    "Note": b.get("note", "ok"),
                }
            )
        st.dataframe(pd.DataFrame(b_rows), hide_index=True, use_container_width=True)


def page_error_analysis() -> None:
    st.title("Error Analysis & Official Test Predictions")

    final_metrics = load_json_artifact(("metrics", "final.json")) or {}
    err = final_metrics.get("error_analysis", {})
    cats = err.get("category_counts", {})
    total_err = err.get("total_errors", 151)
    total_n = total_err + err.get("total_correct", 721)

    st.caption(err.get("selection_rule", ""))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Errors (final_labeled)", f"{total_err} / {total_n}")
    m2.metric("Negation Errors", str(cats.get("negation", {}).get("errors", 0)))
    m3.metric("Mixed Sentiment Errors", str(cats.get("mixed_sentiment", {}).get("errors", 0)))
    m4.metric(
        "Weak/Implicit Cue Errors",
        str(cats.get("weak_or_implicit_sentiment", {}).get("errors", 0)),
    )

    st.subheader("Category Breakdown on `final_labeled`")
    cat_rows = []
    for cname in ("negation", "mixed_sentiment", "weak_or_implicit_sentiment"):
        cinfo = cats.get(cname, {})
        e_cnt = int(cinfo.get("errors", 0))
        ok_cnt = int(cinfo.get("correct", 0))
        tot = e_cnt + ok_cnt
        rate = (100.0 * e_cnt / tot) if tot else 0.0
        cat_rows.append(
            {
                "Category": cname,
                "Errors": e_cnt,
                "Correct": ok_cnt,
                "Total": tot,
                "Category Error Rate": f"{rate:.1f}%",
                "Examples Inspected": cinfo.get("reviewed_errors", 5),
            }
        )
    st.dataframe(pd.DataFrame(cat_rows), hide_index=True, use_container_width=True)

    inspected = err.get("inspected_errors", {})
    sections = [
        ("negation", "Negation Errors (Top-5 Confident Mistakes)"),
        ("mixed_sentiment", "Mixed / Contrastive Sentiment Errors (Top-5 Confident Mistakes)"),
        ("weak_or_implicit_sentiment", "Weak / Implicit Cue Errors (Top-5 Confident Mistakes)"),
    ]
    for key, heading in sections:
        st.subheader(heading)
        items = inspected.get(key, [])
        if items:
            trows = [
                {
                    "ID": it.get("example_id"),
                    "Words": it.get("word_count"),
                    "True": it.get("true_label"),
                    "Pred": it.get("pred_label"),
                    "Margin": f"{float(it.get('score', 0.0)):.4f}",
                    "Sentence": it.get("sentence", ""),
                }
                for it in items
            ]
            st.table(pd.DataFrame(trows), hide_index=True)

    test_preds = load_official_test_predictions()
    st.subheader(f"Official `test` Predictions Preview (`predict_only`, {len(test_preds):,} rows)")
    st.info(
        "Official test labels are -1 (unlabeled); all labeled metrics are computed on "
        "official validation (final_labeled)."
    )
    if test_preds:
        neg_cnt = sum(1 for r in test_preds if r.get("label") == "negative")
        pos_cnt = sum(1 for r in test_preds if r.get("label") == "positive")
        tot_t = len(test_preds)
        st.markdown(
            f"- **Predicted distribution**: `negative = {neg_cnt}` ({100.0*neg_cnt/tot_t:.1f}%), "
            f"`positive = {pos_cnt}` ({100.0*pos_cnt/tot_t:.1f}%)\n"
            "- **Leakage note**: 2 normalized keys overlap between raw train and official test; "
            "retained in train per protocol and noted when interpreting official test predictions."
        )
        preview = [
            {
                "idx": r.get("idx"),
                "label_id": r.get("label_id"),
                "label": r.get("label"),
                "score": f"{float(r.get('score', 0.0)):.4f}",
                "score_type": r.get("score_type", "margin"),
            }
            for r in test_preds[:15]
        ]
        st.dataframe(
            pd.DataFrame(preview),
            hide_index=True,
            use_container_width=True,
            height=(len(preview) + 1) * 35 + 3,
        )


def main() -> None:
    audit = load_json_artifact(("data_audit.json",)) or {}
    final_metrics = load_json_artifact(("metrics", "final.json")) or {}
    sel_info = final_metrics.get("selected_model", {})
    final_f1 = sel_info.get("final_labeled", {}).get("macro_f1", 0.8265)
    tune_f1 = sel_info.get("tune_macro_f1", 0.9323)

    pages = [
        st.Page(page_interactive_inference, title="Interactive Inference", icon="🎬"),
        st.Page(page_data_audit, title="Dataset & Split Audit", icon="📊"),
        st.Page(page_model_evaluation, title="Model Evaluation", icon="📈"),
        st.Page(page_error_analysis, title="Error Analysis & Test", icon="🔍"),
    ]
    nav = st.navigation(pages)

    with st.sidebar:
        st.subheader("Pipeline Summary")
        st.markdown(f"Dataset: `{audit.get('dataset_source', {}).get('repo', 'stanfordnlp/sst2')}`")
        st.markdown(f"Split ID: `{audit.get('split_list_id', '9f827c9ed412cabc')}`")
        st.markdown("Selected:")
        st.code(sel_info.get("model_name", "tfidf_word_char_linearsvc_c1.0"), language=None)
        st.metric("Final Macro-F1 (validation)", f"{final_f1:.4f}")
        st.metric("Tune Macro-F1", f"{tune_f1:.4f}")
        st.markdown('Theme: Dark (`base = "dark"`)')

    nav.run()


if __name__ == "__main__":
    main()
