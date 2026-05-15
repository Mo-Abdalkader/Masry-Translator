"""
Masry-Translator
=================
Egyptian Arabic ↔ English Translation using Qwen 2.5 + QLoRA.
"""

__version__ = "1.0.0"
__author__ = "Mohamed Abdalkader"

from .inference import Translator

__all__ = ["Translator"]