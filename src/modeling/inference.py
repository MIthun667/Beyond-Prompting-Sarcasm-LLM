from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.prompting.formatter import to_chat_messages
from src.prompting.parser import safe_parse_model_output


@dataclass
class InferenceConfig:
    model_name: str
    max_new_tokens: int = 256
    temperature: float = 0.2
    top_p: float = 0.9
    do_sample: bool = False
    use_4bit: bool = False


class QwenInferenceRunner:
    def __init__(self, config: InferenceConfig) -> None:
        self.config = config
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
            model_kwargs: dict[str, Any] = {"trust_remote_code": True, "device_map": "auto"}
            if config.use_4bit:
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                )
            self.model = AutoModelForCausalLM.from_pretrained(config.model_name, **model_kwargs)
        except OSError as exc:
            raise RuntimeError(
                "Failed to load the requested model 'Qwen/Qwen2.5-3B-Instruct'. "
                "Provide an accessible mirror or a local checkpoint path if the Hub repo is unavailable."
            ) from exc

    def generate_one(self, prompt: str) -> dict[str, Any]:
        messages = to_chat_messages(prompt)
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.config.max_new_tokens,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            do_sample=self.config.do_sample,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        decoded = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        return safe_parse_model_output(decoded)

    def predict_dataframe(self, df: pd.DataFrame, prompt_builder) -> pd.DataFrame:
        records = []
        for row in tqdm(df.to_dict(orient="records"), desc="Running inference", leave=False):
            prompt = prompt_builder(row)
            prediction = self.generate_one(prompt)
            records.append({**row, **prediction})
        return pd.DataFrame(records)
