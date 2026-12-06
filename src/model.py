import os
import torch

from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig)
from peft import (LoraConfig, get_peft_model, prepare_model_for_kbit_training)

from config import Config


def get_device_settings():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    torch.cuda.set_device(local_rank)

    # Use a consistent precision across visible GPUs
    use_bf16 = (all( torch.cuda.get_device_capability(i)[0] >= 8 for i in range(torch.cuda.device_count())) and torch.cuda.is_bf16_supported())

    compute_dtype = (torch.bfloat16 if use_bf16 else torch.float16)

    return local_rank, compute_dtype, use_bf16


def load_tokenizer(cfg: Config):
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=False)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"
    return tokenizer


def load_base_model(cfg, local_rank, compute_dtype):
    quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype)
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, quantization_config=quantization_config, device_map={"": local_rank}, dtype=compute_dtype, attn_implementation="sdpa", trust_remote_code=False)
    return model


def build_training_model(cfg, local_rank, compute_dtype):
    model = load_base_model(cfg, local_rank, compute_dtype)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_config = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, bias="none", task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj"
        ]
    )

    model = get_peft_model(model, lora_config)
    return model