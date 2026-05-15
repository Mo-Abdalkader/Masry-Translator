"""
Masry-Translator Configuration
===============================
Central configuration for Egyptian Arabic ↔ English translation.
"""

# ── Model ──────────────────────────────────────────────────────────────────
MODEL_NAME = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
MODEL_NAME_1B = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"
MAX_SEQ_LENGTH = 512
DTYPE = None
LOAD_IN_4BIT = True

# ── LoRA ───────────────────────────────────────────────────────────────────
LORA_R = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.05
USE_RSLORA = True
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
]

# ── Training ───────────────────────────────────────────────────────────────
OUTPUT_DIR = "./masry-translator-output"
BATCH_SIZE = 4
GRAD_ACCUM = 16
NUM_EPOCHS = 3
LR = 2e-5
LR_SCHEDULER = "cosine"
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 0.1
LABEL_SMOOTH = 0.0
FP16 = True
BF16 = False
NEFTUNE_NOISE = 5
MAX_GRAD_NORM = 1.0
SEED = 42

# ── Logging & Checkpointing ────────────────────────────────────────────────
LOGGING_STEPS = 10
EVAL_STEPS = 100
SAVE_STEPS = 100
SAVE_LIMIT = 3

# ── Data ───────────────────────────────────────────────────────────────────
UPSAMPLE_GOLD = 4
TRAIN_DIR = "both"  # "ar2en", "en2ar", or "both"

# ── Paths (Update with your data paths) ───────────────────────────────────
YOUTUBE_DATA_PATH = "data/youtube_general_talking.json"
GOLD_DATA_PATH = "data/gold_proverbs_slang.json"

# ── Embedding Retriever ───────────────────────────────────────────────────
EMBEDDER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
FAISS_K = 3