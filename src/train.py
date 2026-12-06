"""LoRA (PEFT) fine-tuning pipeline for Vaani (openai/whisper-small -> Romanized Hinglish).

Optimized for free-tier Google Colab T4 GPU (16GB VRAM) with FP16/BF16 mixed precision,
gradient accumulation, SpecAugment, checkpoint resuming, and jiwer WER/CER evaluation.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import jiwer
import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from src.data_prep import (
    DataCollatorSpeechSeq2SeqWithPadding,
    build_feature_mapper,
    configure_whisper_specaugment,
    load_hinglish_datasets,
    normalize_hinglish_text,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("vaani.train")

LORA_PRESETS: Dict[str, List[str]] = {
    # Compact & fast on T4 16GB (matches Section 3 exact spec)
    "default": ["q_proj", "v_proj"],
    # Expanded attention + FFN projection coverage (higher capacity)
    "full": ["q_proj", "v_proj", "k_proj", "out_proj", "fc1", "fc2"],
}


def _make_inputs_require_grad_hook(model: WhisperForConditionalGeneration) -> None:
    """Ensure input gradients flow through Whisper's frozen CNN front-end when
    gradient checkpointing + PEFT LoRA are active together.
    """
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    def _require_grad(_module: Any, _inputs: Any, output: torch.Tensor) -> None:
        if isinstance(output, torch.Tensor):
            output.requires_grad_(True)

    if hasattr(model, "model") and hasattr(model.model, "encoder"):
        model.model.encoder.conv1.register_forward_hook(_require_grad)


def build_whisper_lora_model(
    base_model_id: str = "openai/whisper-small",
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Sequence[str] = ("q_proj", "v_proj"),
    apply_spec_augment: bool = True,
    mask_time_prob: float = 0.05,
    mask_feature_prob: float = 0.04,
    use_gradient_checkpointing: bool = True,
) -> tuple[WhisperProcessor, PeftModel]:
    """Load Whisper-small, configure SpecAugment + Romanized transcription tokens,
    and wrap with PEFT LoRA adapters.
    """
    # Using English/transcribe decoder prompt keeps Whisper anchored in Latin script
    # subwords while LoRA adapts acoustic + lexical mapping to Romanized Hinglish.
    processor = WhisperProcessor.from_pretrained(
        base_model_id,
        language="English",
        task="transcribe",
    )

    model = WhisperForConditionalGeneration.from_pretrained(base_model_id)

    # Clear legacy forced_decoder_ids & suppress_tokens so Romanized Hinglish tokens
    # are never suppressed during generation.
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.config.use_cache = False

    model.generation_config.language = "english"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.generation_config.suppress_tokens = []

    configure_whisper_specaugment(
        model,
        apply_spec_augment=apply_spec_augment,
        mask_time_prob=mask_time_prob,
        mask_feature_prob=mask_feature_prob,
    )

    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable()
        _make_inputs_require_grad_hook(model)

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=list(target_modules),
        lora_dropout=lora_dropout,
        bias="none",
    )

    peft_model = get_peft_model(model, lora_config)
    peft_model.print_trainable_parameters()
    return processor, peft_model


def build_compute_metrics(processor: WhisperProcessor):
    """Build a Seq2SeqTrainer `compute_metrics` callback computing WER and CER via jiwer."""

    def compute_metrics(pred: Any) -> Dict[str, float]:
        pred_ids = pred.predictions
        label_ids = pred.label_ids

        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]

        # Replace -100 ignored index with pad token before decoding
        label_ids = np.where(
            label_ids != -100, label_ids, processor.tokenizer.pad_token_id
        )

        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        norm_preds = [normalize_hinglish_text(p) for p in pred_str]
        norm_labels = [normalize_hinglish_text(l) for l in label_str]

        # Filter out empty references to avoid division-by-zero in jiwer
        valid_pairs = [
            (ref, hyp) for ref, hyp in zip(norm_labels, norm_preds) if ref.strip()
        ]
        if not valid_pairs:
            return {"wer": 100.0, "cer": 100.0}

        refs, hyps = zip(*valid_pairs)
        wer = 100.0 * float(jiwer.wer(list(refs), list(hyps)))
        cer = 100.0 * float(jiwer.cer(list(refs), list(hyps)))
        return {"wer": round(wer, 4), "cer": round(cer, 4)}

    return compute_metrics


def _count_parameters(model: torch.nn.Module) -> Dict[str, Any]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = 100.0 * trainable / total if total else 0.0
    return {
        "trainable_params": int(trainable),
        "total_params": int(total),
        "trainable_percent": round(pct, 4),
    }


def _resolve_eval_strategy_key() -> str:
    """Handle transformers >=4.41 (`eval_strategy`) vs older (`evaluation_strategy`)."""
    params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    return "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"


def train(args: argparse.Namespace) -> Dict[str, Any]:
    """Run end-to-end LoRA fine-tuning of Whisper-small for Romanized Hinglish."""
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    checkpoints_dir = Path(args.checkpoints_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    target_modules = (
        args.target_modules
        if args.target_modules
        else LORA_PRESETS[args.lora_preset]
    )

    use_cuda = torch.cuda.is_available()
    use_bf16 = bool(args.bf16 and use_cuda and torch.cuda.is_bf16_supported())
    use_fp16 = bool(args.fp16 and use_cuda and not use_bf16)

    logger.info("Device: %s | fp16=%s | bf16=%s", "cuda" if use_cuda else "cpu", use_fp16, use_bf16)
    logger.info("Base model: %s | LoRA target_modules=%s (r=%d, alpha=%d)", args.base_model, target_modules, args.lora_r, args.lora_alpha)

    # 1. Load & normalize train/validation datasets (strict split separation)
    raw_datasets = load_hinglish_datasets(
        max_train_samples_per_source=args.max_train_samples_per_source,
        max_eval_samples_per_source=args.max_eval_samples_per_source,
        hf_token=args.hf_token,
        seed=args.seed,
    )
    logger.info(
        "Dataset ready | train=%d | validation=%d",
        len(raw_datasets["train"]),
        len(raw_datasets["validation"]),
    )

    # 2. Initialize Whisper processor & LoRA model
    processor, model = build_whisper_lora_model(
        base_model_id=args.base_model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        apply_spec_augment=not args.disable_spec_augment,
        mask_time_prob=args.mask_time_prob,
        mask_feature_prob=args.mask_feature_prob,
        use_gradient_checkpointing=args.gradient_checkpointing,
    )

    # 3. Featurize train and validation independently (waveform aug only on train)
    train_mapper = build_feature_mapper(
        processor, apply_waveform_aug=args.waveform_aug, seed=args.seed
    )
    eval_mapper = build_feature_mapper(
        processor, apply_waveform_aug=False, seed=args.seed
    )

    train_dataset = raw_datasets["train"].map(
        train_mapper,
        remove_columns=raw_datasets["train"].column_names,
        desc="Extracting Whisper log-Mel features (train)",
    )
    eval_dataset = raw_datasets["validation"].map(
        eval_mapper,
        remove_columns=raw_datasets["validation"].column_names,
        desc="Extracting Whisper log-Mel features (eval)",
    )

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    # 4. Configure Colab-T4 optimized Seq2SeqTrainingArguments
    eval_strategy_key = _resolve_eval_strategy_key()
    training_kwargs: Dict[str, Any] = {
        "output_dir": str(checkpoints_dir),
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.grad_accum_steps,
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "max_steps": args.max_steps,
        "fp16": use_fp16,
        "bf16": use_bf16,
        eval_strategy_key: "steps",
        "eval_steps": args.eval_steps,
        "save_steps": args.save_steps,
        "logging_steps": args.logging_steps,
        "predict_with_generate": True,
        "generation_max_length": 225,
        "load_best_model_at_end": True,
        "metric_for_best_model": "wer",
        "greater_is_better": False,
        "save_total_limit": 3,
        "report_to": ["none"],
        "remove_unused_columns": False,
        "label_names": ["labels"],
        "dataloader_num_workers": 2 if os.name != "nt" else 0,
        "optim": "adamw_torch",
        "lr_scheduler_type": "cosine",
        "seed": args.seed,
    }
    training_args = Seq2SeqTrainingArguments(**training_kwargs)

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=build_compute_metrics(processor),
        processing_class=processor.feature_extractor,
    )

    # 5. Checkpoint resume support
    resume_checkpoint: Optional[str] = None
    if args.resume_from_checkpoint == "auto":
        last_ckpt = get_last_checkpoint(str(checkpoints_dir))
        if last_ckpt:
            logger.info("Resuming training from checkpoint: %s", last_ckpt)
            resume_checkpoint = last_ckpt
    elif args.resume_from_checkpoint and args.resume_from_checkpoint.lower() != "none":
        resume_checkpoint = args.resume_from_checkpoint

    # 6. Train & evaluate
    train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)
    eval_metrics = trainer.evaluate()
    logger.info("Final best validation metrics: %s", eval_metrics)

    # 7. Persist LoRA adapter, processor, and metadata
    model.save_pretrained(str(output_dir))
    processor.save_pretrained(str(output_dir))

    metadata = {
        "project": "Vaani",
        "base_model": args.base_model,
        "lora_config": {
            "r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "target_modules": list(target_modules),
            "bias": "none",
        },
        "spec_augment": {
            "enabled": not args.disable_spec_augment,
            "mask_time_prob": args.mask_time_prob,
            "mask_feature_prob": args.mask_feature_prob,
        },
        "training": {
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "learning_rate": args.learning_rate,
            "warmup_steps": args.warmup_steps,
            "fp16": use_fp16,
            "bf16": use_bf16,
            "train_samples": len(train_dataset),
            "eval_samples": len(eval_dataset),
            "train_runtime_s": round(float(train_result.metrics.get("train_runtime", 0.0)), 2),
        },
        "parameters": _count_parameters(model),
        "best_eval_metrics": {k: float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))},
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    logger.info("Saved LoRA adapter + processor to %s", output_dir.resolve())

    if args.merge_and_save:
        merged_dir = Path(args.merge_and_save)
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged_model = model.merge_and_unload()
        merged_model.save_pretrained(str(merged_dir))
        processor.save_pretrained(str(merged_dir))
        logger.info("Saved merged standalone Whisper weights to %s", merged_dir.resolve())

    return metadata


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune openai/whisper-small with LoRA for Romanized Hinglish ASR."
    )
    parser.add_argument("--base-model", default="openai/whisper-small")
    parser.add_argument("--output-dir", default="artifacts/whisper-small-hinglish-lora")
    parser.add_argument("--checkpoints-dir", default="checkpoints/whisper-small-hinglish-lora")
    parser.add_argument("--merge-and-save", default=None, help="Optional dir to save merged standalone weights.")

    # LoRA settings
    parser.add_argument("--lora-preset", choices=list(LORA_PRESETS.keys()), default="default")
    parser.add_argument("--target-modules", nargs="+", default=None, help="Override LoRA target modules.")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)

    # T4-optimized training hyperparameters
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--eval-steps", type=int, default=250)
    parser.add_argument("--save-steps", type=int, default=250)
    parser.add_argument("--logging-steps", type=int, default=25)
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--no-fp16", dest="fp16", action="store_false")
    parser.add_argument("--bf16", action="store_true", default=False)
    parser.add_argument("--gradient-checkpointing", action="store_true", default=True)
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")

    # Augmentation & data controls
    parser.add_argument("--disable-spec-augment", action="store_true", default=False)
    parser.add_argument("--mask-time-prob", type=float, default=0.05)
    parser.add_argument("--mask-feature-prob", type=float, default=0.04)
    parser.add_argument("--waveform-aug", action="store_true", default=True)
    parser.add_argument("--max-train-samples-per-source", type=int, default=1200)
    parser.add_argument("--max-eval-samples-per-source", type=int, default=200)
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--resume-from-checkpoint", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args(sys.argv[1:]))
