import argparse
import math
import os
import time
from pathlib import Path

import pandas as pd
import torch

from transformers import EarlyStoppingCallback, set_seed
from trl import SFTConfig, SFTTrainer
from trl.trainer.sft_trainer import (DataCollatorForLanguageModeling)

from config import Config
from dataset import load_training_data
from model import (get_device_settings, load_tokenizer, build_training_model)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode", choices=["smoke", "full"], default="smoke"
    )
    parser.add_argument("--model", default=Config.model_name)
    parser.add_argument("--data-dir", type=Path, default=Config.data_dir)
    parser.add_argument("--output-root", type=Path, default=Config.output_root)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--resume-from-checkpoint", default=None)

    parser.add_argument(
        "--local-rank", "--local_rank",
        type=int, default=0
    )

    cli = parser.parse_args()

    cfg = Config(
        model_name=cli.model,
        data_dir=cli.data_dir,
        output_root=cli.output_root
    )

    smoke = cli.mode == "smoke"

    # Device configuration
    local_rank, compute_dtype, use_bf16 = get_device_settings()

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))

    if world_size == 1 and torch.cuda.device_count() > 1:
        raise RuntimeError(
            "Multiple GPUs detected. Run launch.py instead."
        )

    set_seed(cfg.seed)

    # Dynamic gradient accumulation
    grad_accum = max(
        1,
        math.ceil(
            cfg.effective_batch_size /
            (cfg.train_batch_size * world_size)
        )
    )

    effective_batch = (
        cfg.train_batch_size * world_size * grad_accum
    )

    output_dir = cfg.output_root / cli.mode

    max_steps = (
        cli.max_steps if cli.max_steps is not None
        else cfg.smoke_steps if smoke else -1
    )

    eval_steps = 50 if smoke else cfg.eval_steps

    if max_steps > 0:
        eval_steps = min(eval_steps, max_steps)

    if rank == 0:
        print(f"Run mode: {cli.mode}")
        print(f"GPUs: {world_size}")
        print(f"Precision: {compute_dtype}")
        print(f"Gradient accumulation: {grad_accum}")
        print(f"Effective batch size: {effective_batch}")

    # Load tokenizer and dataset
    tokenizer = load_tokenizer(cfg)

    dataset = load_training_data(
        tokenizer, cfg, mode=cli.mode
    )

    # Build QLoRA model
    model = build_training_model(
        cfg, local_rank, compute_dtype
    )

    if rank == 0:
        model.print_trainable_parameters()

    # Dynamic padding and completion-only loss
    collator = DataCollatorForLanguageModeling(
        pad_token_id=tokenizer.pad_token_id,
        completion_only_loss=True,
        pad_to_multiple_of=8
    )

    training_args = SFTConfig(

        output_dir=str(output_dir / "checkpoints"),

        # Training
        num_train_epochs=cfg.num_epochs,
        max_steps=max_steps,
        per_device_train_batch_size=cfg.train_batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        gradient_accumulation_steps=grad_accum,

        # Optimization
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        optim="paged_adamw_8bit",

        # Precision and memory
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },

        # Distributed training
        ddp_find_unused_parameters=False,

        # Dataset
        max_length=cfg.max_length,
        packing=False,
        completion_only_loss=True,
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False,

        # Evaluation and checkpointing
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=cfg.save_total_limit,
        prediction_loss_only=True,

        # Best model selection
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # Logging
        logging_steps=cfg.logging_steps,
        report_to="none",
        seed=cfg.seed,
        data_seed=cfg.seed
    )

    callbacks = []

    if not smoke:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=cfg.early_stopping_patience,
                early_stopping_threshold=cfg.early_stopping_threshold
            )
        )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        processing_class=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=collator,
        callbacks=callbacks
    )

    # Start fine-tuning
    torch.cuda.reset_peak_memory_stats()
    start_time = time.perf_counter()

    trainer.train(
        resume_from_checkpoint=cli.resume_from_checkpoint
    )

    elapsed = time.perf_counter() - start_time

    # Save final adapter
    adapter_dir = output_dir / "adapter"

    trainer.save_model(str(adapter_dir))

    if trainer.is_world_process_zero():

        tokenizer.save_pretrained(str(adapter_dir))

        pd.DataFrame(
            trainer.state.log_history
        ).to_csv(
            output_dir / "training_history.csv",
            index=False
        )

        print(f"Training time: {elapsed / 60:.2f} minutes")
        print(f"Best checkpoint: {trainer.state.best_model_checkpoint}")
        print(f"Best validation loss: {trainer.state.best_metric}")
        print(f"Adapter saved to: {adapter_dir}")


if __name__ == "__main__":
    main()