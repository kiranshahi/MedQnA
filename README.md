# MedQnA - Medical Question Answering with Qwen3 and QLoRA
This project explores parameters efficient fine-tuning of a Large Language Model (LLM) for medical question answering. It adapts Qwen3-1.7B using QLoRA and supervised fine-tuning (SFT) on [medical question-answer pairs (MedQuAD) datasets](https://doi.org/10.1186/s12859-019-3119-4).

### Demo

The following demonstration shows the fine-tuned Qwen3-1.7B model answering medical questions through an interactive command-line interface.

![MedQnA Demo](docs/img/MedQA.gif)

### Architecture

```mermaid
flowchart TD
    A[Medical question-answer Dataset] --> B[Validate and clean records]
    B --> C[Qwen chat template and tokenisation]
    C --> D[Completion mask and length filtering]
    E[Qwen3-1.7B base model] --> F[4-bit NF4 quantisation]
    F --> G[LoRA adapters]
    D --> H[Supervised fine-tuning]
    G --> H
    H --> I[Validation loss and early stopping]
    I --> J[Best model adapter]
    J --> K[Load adapter with quantised base model]
    F --> K
    K --> L[Interactive medical Q&A CLI]
```


## Acknowledgements
- [MedQuAD Dataset](https://doi.org/10.1186/s12859-019-3119-4)
- [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)
- [QLoRA paper](https://arxiv.org/abs/2305.14314)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [PEFT](https://github.com/huggingface/peft)
- [TRL](https://github.com/huggingface/trl)
