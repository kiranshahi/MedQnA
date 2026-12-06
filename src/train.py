import argparse
import math
import os
import time
from pathlib import Path

import pandas as pd
import torch

from trl import SFTConfig, SFTTrainer
from transformers import EarlyStoppingCallback, set_seed
from trl.trainer.sft_trainer import (DataCollatorForLanguageModeling)

from config import Config
from dataset import load_training_data
from model import (get_device_settings, load_tokenizer, build_training_model)

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--local-rank", "--local_rank", type=int, default=0, help=argparse.SUPPRESS)

    cli = parser.parse_args()

    cfg = Config()
    output_dir = cfg.output_root

    # GPU configuration
    local_rank, compute_dtype, use_bf16 = get_device_settings()

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))

    if world_size == 1 and torch.cuda.device_count() > 1:
        raise RuntimeError("Multiple GPUs detected. Run launch.py instead.")

    set_seed(cfg.seed)

    # Gradient accumulation
    grad_accum = max(1, math.ceil( cfg.effective_batch_size / (cfg.train_batch_size * world_size)))

    # Load tokenizer and dataset
    tokenizer = load_tokenizer(cfg)
    dataset = load_training_data(tokenizer, cfg)

    # Build QLoRA model
    model = build_training_model(cfg, local_rank, compute_dtype)

    if rank == 0:
        model.print_trainable_parameters()


    collator = DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id, completion_only_loss=True, pad_to_multiple_of=8)

    training_args = SFTConfig(
        output_dir=str(output_dir / "checkpoints"),

        # Training
        num_train_epochs=cfg.num_epochs,
        per_device_train_batch_size=cfg.train_batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        gradient_accumulation_steps=grad_accum,

        # Optimisation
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
        gradient_checkpointing_kwargs={ "use_reentrant": False },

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
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.eval_steps,
        save_total_limit=cfg.save_total_limit,
        prediction_loss_only=True,

        # Best model
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # Logging and reproducibility
        logging_steps=cfg.logging_steps,
        report_to="none",
        seed=cfg.seed,
        data_seed=cfg.seed
    )

    callbacks = [ EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience, early_stopping_threshold=cfg.early_stopping_threshold)]

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        processing_class=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=collator,
        callbacks=callbacks
    )

    # Fine-tuning
    torch.cuda.reset_peak_memory_stats()
    start_time = time.perf_counter()

    trainer.train(resume_from_checkpoint=True if cli.resume else None)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time

    # Save adapter
    adapter_dir = output_dir / "adapter"
    trainer.save_model(str(adapter_dir))

    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(str(adapter_dir))
        pd.DataFrame(trainer.state.log_history).to_csv( output_dir / "training_history.csv", index=False)

        print(f"Training time: {elapsed / 60:.2f} minutes")
        print(f"Best validation loss: {trainer.state.best_metric}")
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")
        print(f"Adapter saved to: {adapter_dir}")

if __name__ == "__main__":
    main()