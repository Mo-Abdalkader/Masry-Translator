# Egyptian Arabic ↔ English Translation (Qwen3-4B)

Fine-tuning Qwen3-4B-Instruct on 277K Egyptian Arabic (Masri) parallel sentences using QLoRA + Unsloth.

---

## Results (18K Test Set)

| Direction | Model | BLEU | chrF++ | TER | ExactMatch |
|-----------|-------|------|--------|-----|------------|
| AR → EN | Baseline | 32.65 | 55.99 | 52.76 | 0.48% |
| AR → EN | **Fine-Tuned (SFT)** | **57.39** | **73.40** | **28.95** | **4.88%** |
| EN → AR | Baseline | 6.40 | 31.52 | 84.68 | 0.01% |
| EN → AR | **Fine-Tuned (SFT)** | **39.53** | **64.32** | **40.68** | **1.42%** |

> **Improvements:** AR→EN +75.8% BLEU | EN→AR +517.7% BLEU (from near-zero to usable)

---

## Quick Start

```bash
pip install "unsloth[kaggle-new]"
pip install sacrebleu rouge-score pandas matplotlib tqdm
```

### Notebooks
| Notebook | Description |
|----------|-------------|
| `notebooks/00_main_evaluation_baseline_vs_finetuned_complete.ipynb` | **Master evaluation** — baseline vs fine-tuned, both directions, 18K samples, plots, qualitative |
| `notebooks/01_training_qwen3_4b_sft.ipynb` | SFT training (3 epochs, 277K samples, LoRA r=16) |
| `notebooks/02_training_qwen3_4b_dpo.ipynb` | DPO on top of SFT LoRA (1 epoch, ~3.8K preference pairs) |

### Model Artifacts (update paths for your environment)
```python
BASE_MODEL = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"
LORA_ADAPTER = "path/to/lora-adapter"  # from training output
TEST_DATA = "path/to/test.jsonl"       # 18K held-out samples
```

---

## Dataset

- **SFT Train:** 277,319 pairs (bidirectional → ~554K examples)
- **Gold/Proverbs:** 3,291 high-quality pairs (upsampled 4×)
- **Test:** 18,000 held-out (9K per direction)
- **DPO Preference:** ~3,800 chosen/rejected pairs
- **Domains:** Daily life, media, tech, sports, finance, health, travel

---

## Sample Outputs

### AR → EN
| Egyptian Input | Baseline | Fine-Tuned | Reference |
|----------------|----------|------------|-----------|
| إزيك يا باشا؟ عامل إيه النهاردة؟ | How are you, boss? How are you today? | **How are you doing, boss? How are things today?** | How are you doing, boss? How are things today? |
| السكراب مفيد لما تكون محتاج حل سريع ورخيص. | The scrapp is helpful... | **The scrapyard is useful when you need a quick and cheap solution.** | The scrapyard is useful when you need a quick, cheap fix. |
| الشوارع بتبقى هادية جداً الصبح في أول يوم العيد الصغير. | The streets remain very crowded... | **The streets are very quiet in the morning on the first day of Eid al-Fitr.** | The streets are very quiet in the morning on the first day of Eid al-Fitr. |

### EN → AR
| English Input | Baseline (Fusha) | Fine-Tuned (Masri) | Reference |
|---------------|------------------|---------------------|-----------|
| How are you doing today? | كيف حالك اليوم؟ | **إزيك؟ عامل إيه النهاردة؟** | إزيك يا باشا؟ عامل إيه النهاردة؟ |
| I want to order a pizza. | أريد أن أطلب بيتزا. | **عاوز أطلب أوردر بيتزا.** | عاوز أطلب أوردر بيتزا ببروني وسط من فضلك. |
| This app keeps freezing. | هذا التطبيق يتجمد باستمرار. | **البرنامج ده بيعلق كتير.** | البرنامج ده مش شغال معايا وبيعلق كتير. |

> **Key difference:** Baseline outputs Modern Standard Arabic (Fusha). Fine-tuned produces authentic Egyptian colloquial (Masri).

---

## Vibe Check (Cultural Fidelity)

| Egyptian Phrase | Fine-Tuned Output | ✅ |
|-----------------|-------------------|---|
| على راسي | On my head / I'd be honored | ✅ |
| فكك مني | Leave me alone | ✅ |
| ده ابن حلال | He's a good guy / stand-up guy | ✅ |
| عمل deadline وانا مش ready | I set a deadline but I'm not ready | ✅ |

---

## Training Config

```yaml
Model: unsloth/Qwen3-4B-Instruct-2507-bnb-4bit
LoRA: r=16, alpha=32, dropout=0.05, rsLoRA, all 7 linear layers
Epochs: 3 (SFT) / 1 (DPO)
LR: 5e-5 (SFT) / 1e-5 (DPO)
Batch: 4 × 8 grad_accum × 2 GPUs = 64 effective
Precision: FP16 (T4 compatible)
NEFTune: α=5
```

---

## Limitations

- ROUGE scores near 0 for EN→AR (Arabic tokenization issue)
- EN→AR still lags AR→EN (asymmetric learning)
- No human evaluation / COMET / BERTScore
- Single seed, no statistical significance testing

---

## License

MIT

---

*Last updated: August 2026*