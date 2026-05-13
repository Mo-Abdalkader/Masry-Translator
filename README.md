# 🇪🇬 Egyptian Arabic ↔ English Fine-Tuning Pipeline

High-Fidelity Domain Adaptation using Qwen 2.5 + Unsloth + QLoRA for Egyptian Colloquial Arabic (Ammiya) Translation.

## 📋 Overview

This project fine-tunes Qwen 2.5 (1.5B/3B Instruct) on bidirectional Egyptian Arabic ↔ English translation, with a focus on:
- Egyptian idioms and proverbs
- Modern slang and colloquial expressions
- Code-switching (Arabic-English mix)

## 🛠️ Stack

| Component | Technology |
|-----------|-------------|
| **Base Model** | Qwen2.5-1.5B-Instruct / Qwen2.5-3B-Instruct |
| **Fine-tuning** | Unsloth + QLoRA |
| **Framework** | TRL (SFTTrainer) |
| **Retrieval** | FAISS + Sentence Transformers |
| **Evaluation** | SacreBLEU, chrF++ |
| **Quantization** | 4-bit NF4, FP16, GGUF Q4_K_M |

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install pip3-autoremove
pip install "unsloth[kaggle-new]"
pip install sacrebleu evaluate bert-score
pip install wandb matplotlib seaborn
pip install arabic-reshaper python-bidi
pip install tqdm scikit-learn
pip install sentence-transformers faiss-cpu langdetect

# Pin versions
pip install transformers==4.56.2
pip install --no-deps trl==0.22.2
```

### 2. Configuration

Set your parameters in the configuration cell:
- `MODEL_NAME`: Base model (unsloth/Qwen2.5-3B-Instruct-bnb-4bit)
- `MAX_SEQ_LENGTH`: 512
- `LORA_R`: 64, `LORA_ALPHA`: 128
- `BATCH_SIZE`: 4, `GRAD_ACCUM`: 16
- `NUM_EPOCHS`: 3, `LR`: 2e-5

### 3. Load Model & Apply LoRA

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    use_rslora=True,
)
```

### 4. Prepare Your Data

Create two JSON files:
- **YouTube data** (~25k noisy pairs): `Dataset 20k samples - General Talking.json`
- **Gold data** (~3k high-quality): `final_dataset.json`

Format:
```json
[{"input": "عربي", "output": "English"}]
```

### 5. Train

```python
from trl import SFTTrainer, SFTConfig

trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
    args=sft_config,
)

trainer.train()
```

### 6. Evaluate

```python
from sacrebleu import corpus_bleu, corpus_chrf

# AR2EN
bleu = corpus_bleu(hypotheses, [references])
chrf = corpus_chrf(hypotheses, [references], word_order=2)
```

### 7. Save Model

```python
# LoRA adapter
model.save_pretrained("lora-adapter")

# Merged FP16
model.save_pretrained_merged("merged-fp16", tokenizer, save_method="merged_16bit")

# GGUF Q4_K_M (llama.cpp compatible)
model.save_pretrained_gguf("gguf", tokenizer, quantization_method="q4_k_m")
```

## 📊 Results

| Direction | BLEU | chrF | chrF++ |
|-----------|------|------|--------|
| **AR→EN** | 56.22 | 69.92 | 69.15 |
| **EN→AR** | 31.64 | 51.38 | 49.34 |

### Vibe Check Examples

| Egyptian Input | Translation |
|---------------|-------------|
| على راسي | On my head |
| فكك مني | Leave me alone |
| ده ابن حلال | He's a good guy |
| عمل deadline وانا مش ready | I set a deadline but I'm not ready |

## 🔑 Key Features

- **Persona Prompt Templates**: Native Egyptian translator prompts for authentic translation
- **FAISS Few-Shot Retrieval**: Dynamic in-context examples at inference
- **NEFTune**: Embedding noise (α=5) for better generalization
- **Bidirectional Training**: Both AR→EN and EN→AR
- **Gold Data Upsampling**: 4x repetition of high-quality proverbs/slang

## 📁 Project Structure

```
├── qwen2-5-1-5b-eg-ar-en.ipynb  # Main notebook
├── README.md                     # This file
├── lora-adapter/                 # Saved LoRA weights
├── merged-fp16/                  # Merged FP16 model
└── gguf/                         # GGUF quantized model
```

## ⚙️ Technical Details

| Parameter | Value |
|-----------|-------|
| LoRA R | 64 |
| LoRA α | 128 |
| Dropout | 0.05 |
| Optimizer | AdamW |
| LR Scheduler | Cosine |
| Warmup | 5% |
| Weight Decay | 0.1 |
| Max Grad Norm | 1.0 |
| Precision | FP16 |

## 📝 License

MIT License

## 🤝 Acknowledgments

- [Unsloth](https://github.com/unslothai/unsloth) for efficient fine-tuning
- [TRL](https://huggingface.co/docs/trl) for trainer infrastructure
- Qwen team for the base model