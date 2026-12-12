from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from datasets import DatasetDict
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from src.prompting.formatter import format_instruction


@dataclass
class PeftConfig:
    model_name: str
    output_dir: str
    num_train_epochs: int
    learning_rate: float
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    gradient_accumulation_steps: int
    warmup_ratio: float
    weight_decay: float
    logging_steps: int
    save_steps: int
    eval_steps: int
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: list[str]
    use_4bit: bool


def _instruction_record(example: dict[str, Any]) -> dict[str, str]:
    label = "SARCASTIC" if int(example["label"]) == 1 else "NOT_SARCASTIC"
    text = format_instruction(example["text"])
    target = f'{{"sarcasm_label":"{label}","confidence_score":1.0}}'
    return {"text": f"{text}\nAnswer: {target}"}


def train_peft(ds: DatasetDict, config: PeftConfig) -> Trainer:
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
    quant_config = None
    if config.use_4bit:
        quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            trust_remote_code=True,
            device_map="auto",
            quantization_config=quant_config,
        )
    except OSError as exc:
        raise RuntimeError(
            "Failed to load the requested model 'Qwen/Qwen2.5-3B-Instruct' for PEFT training. "
            "Use an authenticated or mirrored checkpoint with the same project contract."
        ) from exc
    if config.use_4bit:
        model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    def tokenize_fn(batch: dict[str, list[str]]) -> dict[str, Any]:
        tokenized = tokenizer(batch["text"], truncation=True, padding=False, max_length=1024)
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    tokenized_ds = ds.map(_instruction_record).map(tokenize_fn, batched=True, remove_columns=ds["train"].column_names)

    args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_train_epochs,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_steps=config.eval_steps,
        evaluation_strategy="steps",
        save_strategy="steps",
        report_to=[],
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    return trainer
