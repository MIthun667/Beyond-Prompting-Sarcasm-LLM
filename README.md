# Beyond Prompting: Dialect-Aware, Emoji-Sensitive, and Uncertainty-Aware LLMs for Arabic Sarcasm Detection

This repository implements a complete, reproducible, publication-quality research pipeline for **LLM-only Arabic sarcasm detection** using **`Qwen/Qwen2.5-3B-Instruct`** as the sole backbone model. The project studies how prompt design, structured pragmatic reasoning, self-consistency, uncertainty estimation, selective prediction, and parameter-efficient adaptation affect sarcasm detection performance on Arabic social media data.

The project is designed to support both:

1. **Prompt-only inference experiments**
2. **PEFT adaptation experiments** via **LoRA/QLoRA** on `Qwen/Qwen2.5-3B-Instruct`

All experiments, tables, figures, and appendix artifacts are generated automatically through command-line scripts.

## Research Motivation

Arabic sarcasm detection is challenging because sarcasm often depends on pragmatic contrast, dialect variation, emoji cues, and implicit sentiment reversal. Conventional classifiers may capture lexical patterns, but they often under-model pragmatic structure and uncertainty. This repository explores whether a compact instruction-tuned LLM can improve sarcasm detection when guided with:

- dialect-aware prompts
- emoji-sensitive prompts
- structured pragmatic reasoning
- self-consistency decoding
- explicit verbalized confidence
- calibration analysis
- selective prediction with abstention
- lightweight PEFT adaptation

## Datasets

This project uses exactly the following Hugging Face datasets:

```python
from datasets import load_dataset
ds = load_dataset("iabufarha/ar_sarcasm")

from datasets import load_dataset
ds = load_dataset("arbml/ArSarcasMoji")
```

### Dataset 1: `iabufarha/ar_sarcasm`

Used as the primary sarcasm detection benchmark. The pipeline automatically inspects the schema, identifies sarcasm labels, attempts to preserve dialect and sentiment metadata when available, and creates deterministic train/validation/test splits when the dataset does not provide the required partitioning.

### Dataset 2: `arbml/ArSarcasMoji`

Used for emoji-sensitive sarcasm/irony experiments and cross-dataset transfer. The pipeline preserves emoji-rich text, builds optional emoji-removed and emoji-described views, and documents label mapping decisions for cross-dataset evaluation.

## Research Objectives

The repository implements and reports the following objectives:

1. **Objective 1:** Evaluate how well Qwen 2.5 Instruct 3B performs on Arabic sarcasm detection under different prompt designs.
2. **Objective 2:** Study whether dialect-aware prompting improves sarcasm detection on Arabic text.
3. **Objective 3:** Study whether emoji-sensitive prompting improves irony/sarcasm understanding on emoji-rich Arabic text.
4. **Objective 4:** Design a structured pragmatic reasoning prompt that explicitly models dialect, literal sentiment, intended sentiment, contradiction, emoji role, and sarcasm label.
5. **Objective 5:** Estimate predictive uncertainty using self-consistency and generation-based disagreement.
6. **Objective 6:** Evaluate calibration and selective prediction so the model can abstain on uncertain cases.
7. **Objective 7:** Measure cross-dataset generalization between ArSarcasm and ArSarcasMoji.
8. **Objective 8:** Compare prompt-only methods against QLoRA/LoRA adaptation of Qwen 2.5 Instruct 3B.

## Methodology Overview

The pipeline follows a paper-style methodology:

### A. Data

- Load `iabufarha/ar_sarcasm` and `arbml/ArSarcasMoji` from Hugging Face
- Inspect schema automatically and standardize text and label columns
- Preserve dialect, sentiment, and emoji-related metadata where available
- Create deterministic train/validation/test splits using a fixed seed

### B. Preprocessing

- Arabic text cleaning with minimal semantic distortion
- URL, user mention, and hashtag normalization
- Emoji preservation mode
- Emoji removal mode
- Emoji textual-description mode
- Prompt-ready record serialization
- Dialect metadata propagation where available

### C. Prompting Modes

Implemented prompting strategies:

- zero-shot direct classification
- few-shot direct classification
- zero-shot chain-of-thought
- few-shot chain-of-thought
- structured pragmatic prompting
- dialect-aware prompting
- emoji-sensitive prompting
- dialect + emoji + structured prompting
- self-consistency prompting with multiple sampled generations
- verbalized confidence prompting

### D. Structured Pragmatic Reasoning

Structured outputs include the following fields whenever requested:

- `detected_dialect`
- `literal_sentiment`
- `intended_sentiment`
- `contradiction_present`
- `emoji_role`
- `sarcasm_label`
- `confidence_score`
- `rationale`

Robust parsing utilities convert model generations into validated prediction records and retry when outputs are malformed.

### E. Uncertainty and Selective Prediction

The framework computes:

- self-consistency vote distributions
- predictive entropy
- vote margin
- verbalized confidence statistics
- entropy-based abstention
- vote-margin abstention
- confidence-threshold abstention
- risk-coverage curves
- AURC
- selective accuracy
- retained-set macro-F1

### F. PEFT Adaptation

The repository supports:

- LoRA / QLoRA instruction tuning
- direct sarcasm classification tuning
- optional structured reasoning tuning
- post-training evaluation on the same reporting stack used for prompt-only methods

### G. Cross-Dataset Generalization

The framework supports:

- prompt on ArSarcasm, evaluate on ArSarcasMoji
- prompt on ArSarcasMoji, evaluate on ArSarcasm when label mapping is meaningful
- domain shift and portability analysis

### H. Error Analysis

Automatic appendix artifacts include:

- false positives
- false negatives
- high-confidence errors
- high-uncertainty cases
- dialect-specific failures
- emoji-specific failures

## Mathematical Formulation Summary

Let `x` be an Arabic input text. We model the latent pragmatic structure:

- `d`: dialect
- `s_l`: literal sentiment
- `s_i`: intended sentiment
- `e`: emoji role
- `y`: sarcasm label

The target joint prediction is:

```math
P(y, d, s_l, s_i, e \mid x)
```

The final sarcasm prediction is:

```math
\hat{y} = \arg\max_y P(y \mid x)
```

For self-consistency with `K` sampled generations:

```math
\hat{P}(y=c \mid x) = \frac{1}{K}\sum_{k=1}^{K}\mathbf{1}[y_k = c]
```

Predictive entropy:

```math
H(y\mid x) = - \sum_{c \in C} \hat{P}(y=c\mid x)\log \hat{P}(y=c\mid x)
```

Vote margin:

```math
M(x) = \hat{P}(y=c_1\mid x) - \hat{P}(y=c_2\mid x)
```

where `c_1` and `c_2` are the top two predicted classes.

Entropy-based abstention:

```math
\text{accept}(x) =
\begin{cases}
1 & \text{if } H(y\mid x) \le \tau \\
0 & \text{otherwise}
\end{cases}
```

Coverage:

```math
\text{Coverage}(\tau) = \frac{1}{N}\sum_i \mathbf{1}[H_i \le \tau]
```

Risk at coverage:

```math
\text{Risk}(\tau) =
\frac{\sum_i \mathbf{1}[H_i \le \tau]\mathbf{1}[\hat{y}_i \ne y_i]}
{\sum_i \mathbf{1}[H_i \le \tau]}
```

If PEFT training is used, the classification objective is:

```math
\mathcal{L}_{cls} = - \sum_i \sum_c y_{ic}\log p_\theta(c\mid x_i)
```

Optional structured multi-task tuning is represented as:

```math
\mathcal{L}_{total} =
\lambda_1 \mathcal{L}_{sar}
+ \lambda_2 \mathcal{L}_{dialect}
+ \lambda_3 \mathcal{L}_{sentiment}
+ \lambda_4 \mathcal{L}_{structure}
```

The full mathematical formulation is also exported to `outputs/appendix/mathematical_formulation.md`.

## Experimental Plan

The codebase implements the following experiment groups:

### Group A: Prompting Strategy Comparison

- zero-shot direct
- few-shot direct
- zero-shot CoT
- few-shot CoT
- structured prompting
- dialect-aware prompting
- emoji-aware prompting
- dialect + emoji + structured prompting

### Group B: Self-Consistency

- `K = 3, 5, 10`
- performance comparison
- uncertainty quality comparison

### Group C: Uncertainty and Selective Prediction

- entropy-based abstention
- vote-margin abstention
- confidence-based abstention
- risk-coverage analysis
- AURC

### Group D: Emoji Ablation

- original text
- emoji removed
- emoji normalized to descriptions
- emoji-role instructions added

### Group E: Dialect Analysis

- per-dialect scores
- dialect-aware prompt versus generic prompt

### Group F: QLoRA / LoRA Adaptation

- prompt-only vs PEFT-adapted Qwen 2.5 Instruct 3B
- direct classification tuning
- structured reasoning tuning

### Group G: Cross-Dataset Generalization

- ArSarcasm to ArSarcasMoji
- ArSarcasMoji to ArSarcasm when label mapping is meaningful
- portability analysis

### Group H: Error Analysis

- hardest examples
- dialect confusion cases
- emoji contradiction cases
- uncertainty failure cases

## Metrics

### Classification

- Accuracy
- Precision
- Recall
- F1
- Macro-F1
- Weighted-F1
- AUROC where probability-like scores are available
- AUPRC where meaningful

### Uncertainty and Calibration

- ECE
- Brier Score
- NLL where meaningful
- predictive entropy statistics
- vote margin statistics

### Selective Prediction

- AURC
- Coverage
- Risk at selected coverages
- Selective accuracy
- Retained-set Macro-F1

### Analysis Views

- per-dialect scores
- per-emoji-setting scores
- cross-dataset scores

## Project Structure

```text
project_root/
  README.md
  requirements.txt
  environment.yml
  .gitignore
  baseline_prompting.sh
  structured_prompting.sh
  proposed_method.sh
  uncertainty_eval.sh
  self_consistency.sh
  qlora_train.sh
  cross_dataset_eval.sh
  appendix_generate.sh
  run_all.sh
  configs/
    base.yaml
    prompting.yaml
    qlora.yaml
  prompts/
    zero_shot.txt
    few_shot.txt
    cot_zero_shot.txt
    cot_few_shot.txt
    structured_prompt.txt
    dialect_aware_prompt.txt
    emoji_sensitive_prompt.txt
  src/
    data/
    prompting/
    modeling/
    evaluation/
    visualization/
    reporting/
    utils/
  outputs/
    figures/
    tables/
    appendix/
  logs/
```

## Installation

### Python Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Optional Conda environment:

```bash
conda env create -f environment.yml
conda activate arabic-sarcasm-qwen
```

## Environment Requirements

- Python 3.10+
- CUDA-capable GPU recommended for inference and PEFT
- CPU mode supported with warnings and reduced speed
- Hugging Face access for model and dataset download

Recommended for QLoRA:

- 16GB+ GPU memory preferred
- `bitsandbytes`, `accelerate`, `peft`, `transformers`

## Main Commands

### Prompting Baselines

```bash
bash baseline_prompting.sh
```

### Structured and Dialect/Emoji-Aware Prompting

```bash
bash structured_prompting.sh
```

### Proposed Method

```bash
bash proposed_method.sh
```

### Self-Consistency and Uncertainty

```bash
bash self_consistency.sh
bash uncertainty_eval.sh
```

### QLoRA / LoRA Training

```bash
bash qlora_train.sh
```

### Cross-Dataset Evaluation

```bash
bash cross_dataset_eval.sh
```

### Appendix and Full Reporting

```bash
bash appendix_generate.sh
```

### Full Pipeline

```bash
bash run_all.sh
```

## Output Structure

The pipeline writes all machine-readable and paper-ready outputs under `outputs/`:

- `outputs/tables/main_results.csv`
- `outputs/tables/ablation_results.csv`
- `outputs/tables/calibration_results.csv`
- `outputs/tables/cross_dataset_results.csv`
- `outputs/tables/selective_prediction_results.csv`
- `outputs/tables/prompt_comparison_results.csv`
- `outputs/tables/emoji_analysis_results.csv`
- `outputs/tables/dialect_analysis_results.csv`
- `outputs/appendix/appendix_report.md`
- `outputs/appendix/error_analysis_examples.json`
- `outputs/appendix/high_uncertainty_cases.json`
- `outputs/appendix/prompt_templates.md`
- `outputs/figures/*.png`
- `outputs/figures/*.pdf`

## Reproducibility Notes

- The code uses deterministic seeds where practical.
- Dataset splitting is deterministic with a fixed seed.
- All experiment runners save intermediate predictions and final summaries.
- Prompt templates are versioned in `prompts/`.
- Configurations are stored in YAML files under `configs/`.
- Logs are written under `logs/`.
- All scripts print detailed progress and use `tqdm`.

## Notes on Resource Usage

- Prompt-only inference is the easiest entry point and can be run with reduced batch sizes.
- QLoRA training is optional and can be disabled if hardware is limited.
- When exact probability outputs are unavailable from generation, the pipeline derives uncertainty from sampled vote distributions and normalized confidence fields.

## Citation

If you use this codebase in academic work, please cite the relevant dataset sources, the Qwen 2.5 model family, and this repository’s accompanying paper/manuscript.
