import pandas as pd
from datasets import Dataset, DatasetDict

from config import Config, SYSTEM_PROMPT


def load_split(csv_path):
    df = pd.read_csv(csv_path, keep_default_na=False)

    required_columns = {"question", "answer"}

    if not required_columns.issubset(df.columns):
        raise ValueError(f"Missing required columns in {csv_path}")

    df = df[["question", "answer"]].copy()

    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()

    df = df[(df["question"] != "") &(df["answer"] != "")]

    return Dataset.from_pandas(df, preserve_index=False)


def build_messages(question):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]


def tokenize_example(example, tokenizer):
    prompt_ids = tokenizer.apply_chat_template(build_messages(example["question"]), tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False)
    answer_ids = tokenizer(example["answer"], add_special_tokens=False)["input_ids"]
    answer_ids = answer_ids + [tokenizer.eos_token_id]

    return {"input_ids": prompt_ids + answer_ids, "completion_mask": ([0] * len(prompt_ids) + [1] * len(answer_ids))}


def prepare_split(csv_path, tokenizer, cfg):
    dataset = load_split(csv_path)
    original_size = len(dataset)
    dataset = dataset.map(lambda example: tokenize_example(example, tokenizer), remove_columns=dataset.column_names)
    dataset = dataset.filter(lambda example: len(example["input_ids"]) <= cfg.max_length)

    if len(dataset) == 0:
        raise ValueError(f"No valid examples remain in {csv_path}")

    print(f"{csv_path.name}: {len(dataset):,} retained, {original_size - len(dataset):,} over-length samples removed")

    return dataset


def load_training_data(tokenizer, cfg: Config, mode="full"):

    dataset = DatasetDict({
        "train": prepare_split(cfg.data_dir / "train.csv", tokenizer, cfg),
        "validation": prepare_split(cfg.data_dir / "validation.csv", tokenizer, cfg)
    })

    if mode == "smoke":

        for split, limit in [
            ("train", cfg.smoke_train_samples),
            ("validation", cfg.smoke_eval_samples)
        ]:
            subset = dataset[split].shuffle(seed=cfg.seed)
            dataset[split] = subset.select(range(min(limit, len(subset))))

    return dataset