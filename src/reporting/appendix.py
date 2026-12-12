from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.prompting.templates import export_prompt_templates
from src.utils.io import ensure_dir, write_json, write_text


MATH_TEXT = r"""# Mathematical Formulation

Let $x$ be an Arabic input text and let the latent pragmatic variables be:

- $d$: dialect
- $s_l$: literal sentiment
- $s_i$: intended sentiment
- $e$: emoji role
- $y$: sarcasm label

The model estimates:

$$
P(y, d, s_l, s_i, e \mid x)
$$

Final prediction:

$$
\hat{y} = \arg\max_y P(y \mid x)
$$

Self-consistency:

$$
\hat{P}(y=c \mid x) = \frac{1}{K}\sum_{k=1}^{K}\mathbf{1}[y_k = c]
$$

Predictive entropy:

$$
H(y\mid x) = -\sum_{c \in C}\hat{P}(y=c\mid x)\log \hat{P}(y=c\mid x)
$$

Vote margin:

$$
M(x) = \hat{P}(y=c_1\mid x) - \hat{P}(y=c_2\mid x)
$$

Abstention:

$$
\text{accept}(x)=1 \text{ if } H(y\mid x)\le\tau \text{ else } 0
$$

Coverage:

$$
\text{Coverage}(\tau)=\frac{1}{N}\sum_i \mathbf{1}[H_i \le \tau]
$$

Risk at coverage:

$$
\text{Risk}(\tau)=\frac{\sum_i \mathbf{1}[H_i \le \tau]\mathbf{1}[\hat{y}_i \ne y_i]}{\sum_i \mathbf{1}[H_i \le \tau]}
$$

PEFT objective:

$$
\mathcal{L}_{cls} = - \sum_i \sum_c y_{ic}\log p_\theta(c\mid x_i)
$$

Optional multitask objective:

$$
\mathcal{L}_{total} =
\lambda_1 \mathcal{L}_{sar}
+ \lambda_2 \mathcal{L}_{dialect}
+ \lambda_3 \mathcal{L}_{sentiment}
+ \lambda_4 \mathcal{L}_{structure}
$$
"""


def generate_appendix_report(
    dataset_stats: dict[str, dict],
    extra_notes: list[str] | None = None,
    output_path: str = "outputs/appendix/appendix_report.md",
) -> None:
    ensure_dir("outputs/appendix")
    lines = [
        "# Appendix Report",
        "",
        "## Dataset Statistics",
        "",
    ]
    for name, stats in dataset_stats.items():
        lines.append(f"### {name}")
        for key, value in stats.items():
            lines.append(f"- {key}: {value}")
        lines.append("")
    lines.extend(
        [
            "## Reproducibility Checklist",
            "",
            "- Fixed random seed used where applicable",
            "- Config-driven experiments",
            "- Intermediate predictions saved",
            "- Prompt templates versioned",
            "- Automatic table and figure generation enabled",
            "",
            "## Hardware and Configuration Notes",
            "",
            "- Prompt-only experiments support CPU fallback with warnings",
            "- QLoRA requires GPU for practical runtime",
            "",
            "## Cross-Dataset Label Mapping Notes",
            "",
            "- Binary sarcasm mapping is applied conservatively",
            "- Source schema inspection artifacts are saved under data/processed",
            "",
        ]
    )
    if extra_notes:
        lines.append("## Additional Notes")
        lines.append("")
        lines.extend([f"- {note}" for note in extra_notes])
        lines.append("")
    write_text("\n".join(lines), output_path)
    export_prompt_templates()
    write_text(MATH_TEXT, "outputs/appendix/mathematical_formulation.md")


def save_error_analysis(error_slices: dict[str, list[dict]]) -> None:
    write_json(error_slices, "outputs/appendix/error_analysis_examples.json")
    write_json(error_slices.get("high_uncertainty_cases", []), "outputs/appendix/high_uncertainty_cases.json")

