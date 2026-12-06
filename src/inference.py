import argparse
import torch

from peft import PeftModel

from config import Config
from dataset import build_messages
from model import (
    get_device_settings,
    load_tokenizer,
    load_base_model
)


def load_inference_model(cfg, adapter_path):
    local_rank, dtype, _ = get_device_settings()
    tokenizer = load_tokenizer(cfg)
    base_model = load_base_model(cfg, local_rank, dtype)

    model = PeftModel.from_pretrained(base_model, str(adapter_path))

    model.config.use_cache = True
    model.eval()

    return model, tokenizer


@torch.inference_mode()
def generate_answer(model, tokenizer, question):

    prompt_ids = tokenizer.apply_chat_template(
        build_messages(question),
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False
    )

    input_ids = torch.tensor([prompt_ids], device=model.device)

    outputs = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), max_new_tokens=512, do_sample=True, temperature=0.7, top_p=0.8, top_k=20, pad_token_id=tokenizer.pad_token_id)

    generated_ids = outputs[0][input_ids.shape[1]:]

    return tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    ).strip()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--question", required=True)
    parser.add_argument("--model", default=Config.model_name)
    parser.add_argument("--adapter", default="outputs/full/adapter")

    args = parser.parse_args()
    cfg = Config(model_name=args.model)
    model, tokenizer = load_inference_model(cfg, args.adapter)

    print(generate_answer(model, tokenizer, args.question))