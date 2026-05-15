"""
Utilities for Masry-Translator
==============================
Prompt templates, data loading, and helper functions.
"""

import json
import random
from typing import List, Dict, Optional


SYSTEM_MSG = (
    "You are a native Egyptian translator. "
    "Translate into authentic Egyptian Colloquial Arabic (Ammiya). "
    "Avoid Modern Standard Arabic (Fusha) at all costs. "
    "Use Egyptian idioms, proverbs, and slang where appropriate."
)

SYSTEM_MSG_AR = (
    "أنت مترجم مصري محترف. مهمتك الترجمة إلى العامية المصرية الأصيلة. "
    "تجنب الفصحى تمامًا. استخدم التعبيرات والأمثال المصرية عند الاقتضاء."
)


def load_json(path: str) -> List[Dict]:
    """Load JSON data file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_prompt(
    source: str,
    target: str,
    direction: str,
    tokenizer,
    shots: Optional[List[Dict]] = None,
) -> str:
    """Create translation prompt with optional few-shot examples."""
    if direction == "ar2en":
        system = SYSTEM_MSG
        ar_label, en_label = "عربي", "إنجليزي"
        user_prefix = "ترجم إلى الإنجليزية:\n"
    else:
        system = SYSTEM_MSG_AR
        ar_label, en_label = "English", "Egyptian Arabic"
        user_prefix = "Translate to Egyptian Colloquial Arabic:\n"

    block = ""
    if shots:
        for ex in shots:
            block += f"{ar_label}: {ex['input']}\n{en_label}: {ex['output']}\n"
        block = "أمثلة:\n" + block

    user = f"{block}{user_prefix}{source}"

    msgs = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": target},
    ]

    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)


def build_prompt_dataset(
    data: List[Dict],
    tokenizer,
    direction: str = "both",
) -> List[Dict]:
    """Build prompt-formatted dataset for training."""
    records = []

    for ex in data:
        source = ex.get("input", "").strip()
        target = ex.get("output", "").strip()
        if not source or not target:
            continue

        if direction in ("ar2en", "both"):
            prompt = make_prompt(source, target, "ar2en", tokenizer)
            records.append({"text": prompt, "direction": "ar2en"})

        if direction in ("en2ar", "both"):
            prompt = make_prompt(source, target, "en2ar", tokenizer)
            records.append({"text": prompt, "direction": "en2ar"})

    random.shuffle(records)
    return records


def format_vibe_check(
    src: str,
    result: str,
    direction: str,
    max_len: int = 60,
) -> str:
    """Format a vibe check example for display."""
    arrow = "AR→EN" if direction == "ar2en" else "EN→AR"
    result = result[:max_len] + "..." if len(result) > max_len else result
    return f"  [{arrow}]  {src}\n          ▶  {result}\n"