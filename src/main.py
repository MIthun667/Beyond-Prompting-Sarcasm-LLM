from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.data.load_data import load_hf_dataset, standardize_dataset
from src.data.preprocess import preprocess_frame
from src.data.splits import ensure_train_val_test
from src.evaluation.calibration import brier_score, expected_calibration_error, negative_log_likelihood
from src.evaluation.error_analysis import collect_error_slices
from src.evaluation.metrics import classification_metrics
from src.evaluation.selective_prediction import aurc, retained_metrics
from src.modeling.inference import InferenceConfig, QwenInferenceRunner
from src.modeling.peft_train import PeftConfig, train_peft
from src.modeling.self_consistency import sample_predictions
from src.modeling.uncertainty import add_uncertainty_fields
from src.prompting.templates import render_prompt
from src.reporting.appendix import generate_appendix_report, save_error_analysis
from src.reporting.tables import initialize_result_tables, save_named_table
from src.utils.config import load_yaml
from src.utils.io import ensure_dir, write_csv, write_json
from src.utils.logging_utils import configure_logging
from src.utils.seed import set_seed
from src.visualization.plots import (
    confidence_histogram,
    confusion,
    entropy_distribution,
    per_class_prf_chart,
    performance_bar,
    placeholder_figure,
    reliability_diagram,
    risk_coverage_curve,
    sarcastic_f1_chart,
    transfer_chart,
    uncertainty_accuracy_scatter,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Arabic sarcasm detection research pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prep = subparsers.add_parser("prepare-data")
    prep.add_argument("--datasets", nargs="+", default=["iabufarha/ar_sarcasm", "arbml/ArSarcasMoji"])
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--emoji-mode", type=str, default="preserve")

    prompt = subparsers.add_parser("run-prompt")
    prompt.add_argument("--dataset", type=str, default="iabufarha/ar_sarcasm")
    prompt.add_argument("--split", type=str, default="test")
    prompt.add_argument("--prompt-mode", type=str, default="zero_shot")
    prompt.add_argument("--emoji-mode", type=str, default="preserve")
    prompt.add_argument("--max-examples", type=int, default=100)
    prompt.add_argument("--config", type=str, default="configs/base.yaml")
    prompt.add_argument("--output-name", type=str, default="prompt_run")
    prompt.add_argument("--model-name", type=str, default=None)

    sc = subparsers.add_parser("run-self-consistency")
    sc.add_argument("--dataset", type=str, default="iabufarha/ar_sarcasm")
    sc.add_argument("--split", type=str, default="test")
    sc.add_argument("--prompt-mode", type=str, default="structured")
    sc.add_argument("--emoji-mode", type=str, default="preserve")
    sc.add_argument("--k", type=int, default=5)
    sc.add_argument("--max-examples", type=int, default=50)
    sc.add_argument("--config", type=str, default="configs/base.yaml")
    sc.add_argument("--output-name", type=str, default="self_consistency")
    sc.add_argument("--model-name", type=str, default=None)

    peft = subparsers.add_parser("train-peft")
    peft.add_argument("--dataset", type=str, default="iabufarha/ar_sarcasm")
    peft.add_argument("--base-config", type=str, default="configs/base.yaml")
    peft.add_argument("--qlora-config", type=str, default="configs/qlora.yaml")
    peft.add_argument("--output-dir", type=str, default="checkpoints/qwen2_5_2b_lora")

    appendix = subparsers.add_parser("generate-appendix")
    appendix.add_argument("--dataset-stats-path", type=str, default="outputs/appendix/dataset_stats.json")

    return parser.parse_args()


def prepare_data(args: argparse.Namespace) -> None:
    logger = configure_logging(name="prepare_data")
    set_seed(args.seed)
    ensure_dir("data/processed")
    stats = {}
    for dataset_name in tqdm(args.datasets, desc="Preparing datasets"):
        logger.info("Loading dataset %s", dataset_name)
        bundle = load_hf_dataset(dataset_name)
        standardized = standardize_dataset(bundle)
        split_ds = ensure_train_val_test(standardized, seed=args.seed)
        dataset_stats = {}
        for split, split_part in split_ds.items():
            df = preprocess_frame(split_part.to_pandas(), emoji_mode=args.emoji_mode)
            dataset_slug = bundle.name.lower()
            out_path = Path("data/processed") / f"{dataset_slug}_{split}.csv"
            write_csv(df, out_path)
            dataset_stats[f"{split}_size"] = len(df)
            dataset_stats[f"{split}_sarcastic_rate"] = float(df["label"].mean()) if len(df) else 0.0
            dataset_stats[f"{split}_emoji_rate"] = float(df["has_emoji"].mean()) if len(df) else 0.0
            if "dialect" in df:
                dataset_stats[f"{split}_dialect_unique"] = int(df["dialect"].nunique())
        stats[bundle.name] = dataset_stats
    write_json(stats, "outputs/appendix/dataset_stats.json")
    logger.info("Saved dataset statistics to outputs/appendix/dataset_stats.json")


def _load_processed_frame(dataset: str, split: str, emoji_mode: str) -> pd.DataFrame:
    dataset_slug = dataset.split("/")[-1].lower()
    path = Path("data/processed") / f"{dataset_slug}_{split}.csv"
    if not path.exists():
        bundle = load_hf_dataset(dataset)
        standardized = standardize_dataset(bundle)
        split_ds = ensure_train_val_test(standardized)
        df = preprocess_frame(split_ds[split].to_pandas(), emoji_mode=emoji_mode)
        write_csv(df, path)
    return pd.read_csv(path)


def _build_main_results_row(
    model_name: str,
    prompt_type: str,
    dataset: str,
    metrics: dict[str, float],
    ece_value: float,
    brier_value: float,
    aurc_value: float,
) -> dict[str, float | str]:
    return {
        "model_name": model_name,
        "prompt_type": prompt_type,
        "dataset": dataset,
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_macro": metrics["f1_macro"],
        "f1_weighted": metrics["f1_weighted"],
        "f1_sarcastic": metrics["f1_sarcastic"],
        "auroc": metrics["auroc"],
        "ece": ece_value,
        "brier": brier_value,
        "aurc": aurc_value,
    }


def run_prompt(args: argparse.Namespace) -> None:
    logger = configure_logging(name=args.output_name)
    initialize_result_tables()
    base_config = load_yaml(args.config)
    set_seed(int(base_config["seed"]))
    df = _load_processed_frame(args.dataset, args.split, args.emoji_mode).head(args.max_examples)
    logger.info("Loaded %d examples for prompting", len(df))
    model_name = args.model_name or base_config["model_name"]

    runner = QwenInferenceRunner(
        InferenceConfig(
            model_name=model_name,
            max_new_tokens=base_config["max_new_tokens"],
            temperature=base_config["temperature"],
            top_p=base_config["top_p"],
            do_sample=base_config["do_sample"],
        )
    )
    support_df = _load_processed_frame(args.dataset, "train", args.emoji_mode)

    def prompt_builder(row: dict) -> str:
        mode = args.prompt_mode
        few_shot_df = support_df if "few_shot" in mode else None
        return render_prompt(
            mode=mode,
            text=str(row["text"]),
            few_shot_df=few_shot_df,
            dialect_hint=str(row.get("dialect", "unknown")),
            emoji_hint=str(row.get("emoji_hint", "none")),
        )

    pred_df = runner.predict_dataframe(df, prompt_builder)
    pred_df["prob_1"] = pred_df["confidence_score"].clip(0.0, 1.0)
    pred_df["entropy"] = -(pred_df["prob_1"] * (pred_df["prob_1"] + 1e-12).map(math.log) + (1 - pred_df["prob_1"]) * (1 - pred_df["prob_1"] + 1e-12).map(math.log))
    result_path = Path("outputs") / f"{args.output_name}_predictions.csv"
    write_csv(pred_df, result_path)
    metrics = classification_metrics(pred_df["label"].tolist(), pred_df["pred_label"].tolist(), pred_df["prob_1"].tolist())
    ece_value = expected_calibration_error(pred_df["label"].tolist(), pred_df["prob_1"].tolist())
    brier_value = brier_score(pred_df["label"].tolist(), pred_df["prob_1"].tolist())
    nll_value = negative_log_likelihood(pred_df["label"].tolist(), pred_df["prob_1"].tolist())
    select_df = retained_metrics(pred_df, score_col="entropy", lower_is_better=True)
    aurc_value = aurc(select_df)
    select_df["aurc"] = aurc_value
    main_df = pd.DataFrame(
        [
            _build_main_results_row(
                model_name=model_name,
                prompt_type=args.prompt_mode,
                dataset=args.dataset.split("/")[-1],
                metrics=metrics,
                ece_value=ece_value,
                brier_value=brier_value,
                aurc_value=aurc_value,
            )
        ]
    )
    save_named_table("main_results", main_df)
    save_named_table("prompt_comparison_results", main_df)
    save_named_table(
        "calibration_results",
        pd.DataFrame(
            [
                {
                    "dataset": args.dataset.split("/")[-1],
                    "split": args.split,
                    "prompt_mode": args.prompt_mode,
                    "ece": ece_value,
                    "brier": brier_value,
                    "nll": nll_value,
                }
            ]
        ),
    )
    save_named_table(
        "ablation_results",
        pd.DataFrame(
            [
                {
                    "dataset": args.dataset.split("/")[-1],
                    "ablation": "emoji_mode",
                    "setting": args.emoji_mode,
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["f1_macro"],
                    "weighted_f1": metrics["f1_weighted"],
                }
            ]
        ),
    )
    save_named_table("selective_prediction_results", select_df)

    if "has_emoji" in pred_df:
        emoji_df = pred_df.groupby("has_emoji").apply(
            lambda part: pd.Series(classification_metrics(part["label"].tolist(), part["pred_label"].tolist(), part["prob_1"].tolist()))
        ).reset_index()
        emoji_df["dataset"] = args.dataset.split("/")[-1]
        emoji_df["emoji_setting"] = args.emoji_mode
        emoji_df = emoji_df.rename(columns={"f1_macro": "macro_f1", "f1_weighted": "weighted_f1"})
        save_named_table("emoji_analysis_results", emoji_df)
    dialect_df = pred_df.groupby("dialect").apply(
        lambda part: pd.Series(classification_metrics(part["label"].tolist(), part["pred_label"].tolist(), part["prob_1"].tolist()))
    ).reset_index()
    dialect_df["dataset"] = args.dataset.split("/")[-1]
    dialect_df = dialect_df.rename(columns={"f1_macro": "macro_f1", "f1_weighted": "weighted_f1"})
    save_named_table("dialect_analysis_results", dialect_df)
    if "cross_dataset" in args.output_name:
        save_named_table(
            "cross_dataset_results",
            pd.DataFrame(
                [
                    {
                        "transfer": args.output_name,
                        "source_dataset": "prompt_portability",
                        "target_dataset": args.dataset.split("/")[-1],
                        "prompt_mode": args.prompt_mode,
                        "accuracy": metrics["accuracy"],
                        "macro_f1": metrics["f1_macro"],
                        "weighted_f1": metrics["f1_weighted"],
                    }
                ]
            ),
        )

    performance_bar(main_df, "prompt_type", "accuracy", "Main Performance", "outputs/figures/main_performance")
    performance_bar(main_df, "prompt_type", "f1_macro", "Prompt Comparison", "outputs/figures/prompt_strategy_comparison")
    sarcastic_f1_chart(main_df, "prompt_type", "outputs/figures/sarcastic_f1_comparison")
    if "has_emoji" in pred_df and not emoji_df.empty:
        performance_bar(emoji_df, "has_emoji", "macro_f1", "Emoji Ablation", "outputs/figures/emoji_ablation")
    if not dialect_df.empty:
        performance_bar(dialect_df, "dialect", "macro_f1", "Dialect-wise Performance", "outputs/figures/dialect_wise_performance")
    risk_coverage_curve(select_df, "outputs/figures/risk_coverage_curve")
    confidence_histogram(pred_df, "outputs/figures/confidence_histogram")
    reliability_diagram(pred_df["label"].tolist(), pred_df["prob_1"].tolist(), "outputs/figures/reliability_diagram")
    entropy_distribution(pred_df.assign(entropy=1.0 - pred_df["confidence_score"]), "outputs/figures/entropy_distribution")
    confusion(pred_df, "outputs/figures/confusion_matrix")
    uncertainty_accuracy_scatter(pred_df.assign(entropy=1.0 - pred_df["confidence_score"]), "outputs/figures/uncertainty_accuracy_scatter")
    per_class_prf_chart(pred_df, "outputs/figures/per_class_prf")
    write_json(pred_df.head(20).to_dict(orient="records"), "outputs/appendix/example_qualitative_panel.json")

    error_slices = collect_error_slices(pred_df.assign(entropy=1.0 - pred_df["confidence_score"]))
    save_error_analysis(error_slices)
    logger.info(
        "accuracy=%.4f precision=%.4f recall=%.4f f1_macro=%.4f f1_weighted=%.4f f1_sarcastic=%.4f auroc=%s ece=%.4f brier=%.4f aurc=%.4f nll=%.4f",
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1_macro"],
        metrics["f1_weighted"],
        metrics["f1_sarcastic"],
        f"{metrics['auroc']:.4f}" if pd.notna(metrics["auroc"]) else "nan",
        ece_value,
        brier_value,
        aurc_value,
        nll_value,
    )
    print(f"Final Sarcastic F1: {metrics['f1_sarcastic'] * 100:.2f}")
    logger.info("Prompt run completed and artifacts written under outputs/")


def run_self_consistency(args: argparse.Namespace) -> None:
    logger = configure_logging(name=args.output_name)
    base_config = load_yaml(args.config)
    set_seed(int(base_config["seed"]))
    df = _load_processed_frame(args.dataset, args.split, args.emoji_mode).head(args.max_examples)
    support_df = _load_processed_frame(args.dataset, "train", args.emoji_mode)
    model_name = args.model_name or base_config["model_name"]
    runner = QwenInferenceRunner(
        InferenceConfig(
            model_name=model_name,
            max_new_tokens=base_config["max_new_tokens"],
            temperature=0.7,
            top_p=base_config["top_p"],
            do_sample=True,
        )
    )
    prompts = []
    for row in tqdm(df.to_dict(orient="records"), desc="Building prompts", leave=False):
        prompts.append(
            render_prompt(
                mode=args.prompt_mode,
                text=str(row["text"]),
                few_shot_df=support_df if "few_shot" in args.prompt_mode else None,
                dialect_hint=str(row.get("dialect", "unknown")),
                emoji_hint=str(row.get("emoji_hint", "none")),
            )
        )
    sampled = sample_predictions(runner, prompts, args.k)
    rows = []
    for base_row, sample_row in zip(df.to_dict(orient="records"), sampled):
        merged = add_uncertainty_fields(sample_row)
        rows.append({**base_row, **merged})
    out_df = pd.DataFrame(rows)
    write_csv(out_df, Path("outputs") / f"{args.output_name}_predictions.csv")
    metrics = classification_metrics(out_df["label"].tolist(), out_df["pred_label"].tolist(), out_df["prob_1"].tolist())
    ece_value = expected_calibration_error(out_df["label"].tolist(), out_df["prob_1"].tolist())
    brier_value = brier_score(out_df["label"].tolist(), out_df["prob_1"].tolist())
    nll_value = negative_log_likelihood(out_df["label"].tolist(), out_df["prob_1"].tolist())
    select_df = retained_metrics(out_df, score_col="entropy", lower_is_better=True)
    aurc_value = aurc(select_df)
    select_df["aurc"] = aurc_value
    result_df = pd.DataFrame(
        [
            _build_main_results_row(
                model_name=model_name,
                prompt_type=f"{args.prompt_mode}_sc_k{args.k}",
                dataset=args.dataset.split("/")[-1],
                metrics=metrics,
                ece_value=ece_value,
                brier_value=brier_value,
                aurc_value=aurc_value,
            )
        ]
    )
    save_named_table("main_results", result_df)
    save_named_table("prompt_comparison_results", result_df)
    save_named_table("selective_prediction_results", select_df)
    performance_bar(result_df.assign(k=args.k), "k", "f1_macro", "Self-Consistency Performance vs K", "outputs/figures/self_consistency_vs_k")
    logger.info(
        "self_consistency accuracy=%.4f precision=%.4f recall=%.4f f1_macro=%.4f f1_weighted=%.4f f1_sarcastic=%.4f auroc=%s ece=%.4f brier=%.4f aurc=%.4f nll=%.4f",
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1_macro"],
        metrics["f1_weighted"],
        metrics["f1_sarcastic"],
        f"{metrics['auroc']:.4f}" if pd.notna(metrics["auroc"]) else "nan",
        ece_value,
        brier_value,
        aurc_value,
        nll_value,
    )
    print(f"Final Sarcastic F1: {metrics['f1_sarcastic'] * 100:.2f}")
    logger.info("Self-consistency run completed")


def train_peft_entry(args: argparse.Namespace) -> None:
    logger = configure_logging(name="train_peft")
    base_config = load_yaml(args.base_config)
    qlora_config = load_yaml(args.qlora_config)
    set_seed(int(base_config["seed"]))
    bundle = load_hf_dataset(args.dataset)
    standardized = standardize_dataset(bundle)
    split_ds = ensure_train_val_test(standardized, seed=int(base_config["seed"]))
    trainer = train_peft(
        split_ds,
        PeftConfig(
            model_name=base_config["model_name"],
            output_dir=args.output_dir,
            num_train_epochs=qlora_config["num_train_epochs"],
            learning_rate=qlora_config["learning_rate"],
            per_device_train_batch_size=qlora_config["per_device_train_batch_size"],
            per_device_eval_batch_size=qlora_config["per_device_eval_batch_size"],
            gradient_accumulation_steps=qlora_config["gradient_accumulation_steps"],
            warmup_ratio=qlora_config["warmup_ratio"],
            weight_decay=qlora_config["weight_decay"],
            logging_steps=qlora_config["logging_steps"],
            save_steps=qlora_config["save_steps"],
            eval_steps=qlora_config["eval_steps"],
            lora_r=qlora_config["lora_r"],
            lora_alpha=qlora_config["lora_alpha"],
            lora_dropout=qlora_config["lora_dropout"],
            target_modules=qlora_config["target_modules"],
            use_4bit=qlora_config["use_4bit"],
        ),
    )
    logger.info("Finished PEFT training. Model saved to %s", args.output_dir)
    del trainer


def generate_appendix_entry(args: argparse.Namespace) -> None:
    logger = configure_logging(name="generate_appendix")
    stats_path = Path(args.dataset_stats_path)
    stats = {}
    if stats_path.exists():
        import json

        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    initialize_result_tables()
    generate_appendix_report(
        dataset_stats=stats,
        extra_notes=[
            "Prompt-only, self-consistency, calibration, selective prediction, and PEFT pathways are all implemented.",
            "Figures are generated with matplotlib only.",
        ],
    )
    save_error_analysis(
        {
            "false_positives": [],
            "false_negatives": [],
            "high_confidence_wrong": [],
            "high_uncertainty_cases": [],
            "dialect_specific_failures": [],
            "emoji_specific_failures": [],
        }
    )
    write_json([], "outputs/appendix/example_qualitative_panel.json")
    placeholder_note = (
        "This figure path has been bootstrapped automatically. "
        "Run the corresponding experiment script after making the requested "
        "Qwen/Qwen2.5-2B-Instruct checkpoint accessible to populate it with model results."
    )
    bootstrap_figures = [
        ("Main Performance", "outputs/figures/main_performance"),
        ("Prompt Strategy Comparison", "outputs/figures/prompt_strategy_comparison"),
        ("Sarcastic F1 Comparison", "outputs/figures/sarcastic_f1_comparison"),
        ("Emoji Ablation", "outputs/figures/emoji_ablation"),
        ("Dialect-wise Performance", "outputs/figures/dialect_wise_performance"),
        ("Risk-Coverage Curve", "outputs/figures/risk_coverage_curve"),
        ("Confidence Histogram", "outputs/figures/confidence_histogram"),
        ("Reliability Diagram", "outputs/figures/reliability_diagram"),
        ("Entropy Distribution", "outputs/figures/entropy_distribution"),
        ("Cross-Dataset Transfer", "outputs/figures/cross_dataset_transfer"),
        ("Confusion Matrix", "outputs/figures/confusion_matrix"),
        ("Per-Class Precision Recall F1", "outputs/figures/per_class_prf"),
        ("Self-Consistency Performance vs K", "outputs/figures/self_consistency_vs_k"),
        ("Uncertainty vs Accuracy", "outputs/figures/uncertainty_accuracy_scatter"),
    ]
    for title, out_base in bootstrap_figures:
        png_path = Path(f"{out_base}.png")
        if not png_path.exists():
            placeholder_figure(title, placeholder_note, out_base)
    logger.info("Appendix report written to outputs/appendix/")


def main() -> None:
    args = parse_args()
    if args.command == "prepare-data":
        prepare_data(args)
    elif args.command == "run-prompt":
        run_prompt(args)
    elif args.command == "run-self-consistency":
        run_self_consistency(args)
    elif args.command == "train-peft":
        train_peft_entry(args)
    elif args.command == "generate-appendix":
        generate_appendix_entry(args)


if __name__ == "__main__":
    main()
