"""
Data Loader for Masry-Translator
==================================
Handles dataset loading and preprocessing.
"""

import json
import random
from typing import List, Dict, Optional
from datasets import Dataset


class DataLoader:
    def __init__(self, youtube_path: str, gold_path: str, upsample_gold: int = 4):
        self.youtube_path = youtube_path
        self.gold_path = gold_path
        self.upsample_gold = upsample_gold

    def load_data(self) -> List[Dict]:
        """Load and combine YouTube and gold datasets."""
        try:
            youtube = self._load_json(self.youtube_path)
        except FileNotFoundError:
            print(f"⚠️  YouTube data not found at {self.youtube_path}")
            youtube = []

        try:
            gold = self._load_json(self.gold_path)
        except FileNotFoundError:
            print(f"⚠️  Gold data not found at {self.gold_path}")
            gold = []

        # Upsample gold data
        if gold and self.upsample_gold > 1:
            gold = gold * self.upsample_gold

        all_data = youtube + gold
        random.shuffle(all_data)

        print(f"📊 Loaded: {len(youtube)} YouTube, {len(gold)} gold (upsampled)")
        return all_data

    def _load_json(self, path: str) -> List[Dict]:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def to_huggingface_dataset(self, data: List[Dict]) -> Dataset:
        """Convert to HuggingFace Dataset format."""
        return Dataset.from_list(data)


def create_splits(
    data: List[Dict],
    train_ratio: float = 0.9,
    seed: int = 42,
) -> tuple:
    """Split data into train/eval sets."""
    random.seed(seed)
    random.shuffle(data)

    split_idx = int(len(data) * train_ratio)
    train_data = data[:split_idx]
    eval_data = data[split_idx:]

    print(f"📀 Train: {len(train_data)}, Eval: {len(eval_data)}")
    return train_data, eval_data