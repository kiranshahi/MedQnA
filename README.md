# MedQnA - Medical Question Answering with Qwen3 and QLoRA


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
