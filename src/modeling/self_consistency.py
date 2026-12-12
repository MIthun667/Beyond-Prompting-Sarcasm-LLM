from __future__ import annotations

from collections import Counter
from typing import Any

from tqdm import tqdm

from src.modeling.inference import QwenInferenceRunner


def sample_predictions(runner: QwenInferenceRunner, prompts: list[str], k: int) -> list[dict[str, Any]]:
    all_outputs: list[dict[str, Any]] = []
    original_sample = runner.config.do_sample
    original_temp = runner.config.temperature
    runner.config.do_sample = True
    runner.config.temperature = max(runner.config.temperature, 0.7)
    for prompt in tqdm(prompts, desc=f"Self-consistency K={k}", leave=False):
        samples = [runner.generate_one(prompt) for _ in range(k)]
        labels = [sample["pred_label"] for sample in samples]
        counts = Counter(labels)
        all_outputs.append(
            {
                "samples": samples,
                "vote_counts": dict(counts),
                "pred_label": counts.most_common(1)[0][0],
            }
        )
    runner.config.do_sample = original_sample
    runner.config.temperature = original_temp
    return all_outputs

