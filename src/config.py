from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


@dataclass
class Config:
    # Paths
    model_name: str = "Qwen/Qwen3-1.7B"
    data_dir: Path = ROOT_DIR / "data"
    output_root: Path = ROOT_DIR / "outputs"

    # Reproducibility
    seed: int = 42

    # Dataset
    max_length: int = 1024

    # Training
    num_epochs: int = 5
    learning_rate: float = 1e-4
    train_batch_size: int = 2
    eval_batch_size: int = 1
    effective_batch_size: int = 16
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    # Smoke test
    smoke_steps: int = 100
    smoke_train_samples: int = 1600
    smoke_eval_samples: int = 64

    # Early stopping
    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.001

    # Logging and checkpointing
    logging_steps: int = 10
    eval_steps: int = 200
    save_total_limit: int = 2


SYSTEM_PROMPT = (
    "You are a medical information assistant. "
    "Provide clear, factual and concise answers. "
    "Do not invent citations or unsupported facts. "
    "Acknowledge uncertainty when appropriate. "
    "Do not make individual diagnoses or treatment decisions."
)