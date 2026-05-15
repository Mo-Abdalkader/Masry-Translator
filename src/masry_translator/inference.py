"""
Inference Module for Masry-Translator
======================================
Easy-to-use translation interface.
"""

import torch
from unsloth import FastLanguageModel
from peft import PeftModel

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


class Translator:
    def __init__(self, model_path: str, lora_path: str = None):
        self.model_path = model_path
        self.lora_path = lora_path
        self.model = None
        self.tokenizer = None

    def load(self):
        """Load model and tokenizer."""
        from config import MAX_SEQ_LENGTH, DTYPE, LOAD_IN_4BIT

        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.model_path,
            max_seq_length=MAX_SEQ_LENGTH,
            dtype=DTYPE,
            load_in_4bit=LOAD_IN_4BIT,
        )

        if self.lora_path:
            self.model = PeftModel.from_pretrained(self.model, self.lora_path)

        FastLanguageModel.for_inference(self.model)
        print("✅ Model loaded successfully")

    def translate(
        self,
        text: str,
        direction: str = "ar2en",
        temperature: float = 0.7,
        max_new_tokens: int = 256,
    ) -> str:
        """
        Translate text between Egyptian Arabic and English.

        Args:
            text: Text to translate
            direction: "ar2en" or "en2ar"
            temperature: Sampling temperature
            max_new_tokens: Max output tokens

        Returns:
            Translated text
        """
        system = SYSTEM_MSG_AR if direction == "en2ar" else SYSTEM_MSG
        arrow = "→" if direction == "ar2en" else "←"
        lang_label = "إنجليزي" if direction == "ar2en" else "English"

        if direction == "ar2en":
            user = f"ترجم إلى الإنجليزية:\n{text}"
        else:
            user = f"Translate to Egyptian Colloquial Arabic:\n{text}"

        msgs = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        prompt = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )

        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=0.9,
                do_sample=True,
            )

        decoded = self.tokenizer.decode(output[0], skip_special_tokens=True)
        return self._extract_response(decoded)

    def _extract_response(self, text: str) -> str:
        idx = text.rfind("assistant\n")
        return text[idx:].replace("assistant\n", "").strip() if idx != -1 else text


if __name__ == "__main__":
    t = Translator("unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit")
    t.load()
    print(t.translate("صباح الخير", "ar2en"))