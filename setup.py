from setuptools import setup, find_packages

setup(
    name="masry-translator",
    version="1.0.0",
    description="Egyptian Arabic ↔ English Translation using Qwen 2.5 + QLoRA",
    author="Mohamed Abdalkader",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "unsloth",
        "transformers>=4.56.2",
        "trl>=0.22.2",
        "peft>=0.13.0",
        "torch>=2.0.0",
        "sacrebleu",
        "sentence-transformers",
        "faiss-cpu",
    ],
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3.9",
    ],
)