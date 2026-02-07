"""Setup script for DPO Training Pipeline."""
from setuptools import setup, find_packages

setup(
    name="dpo-training-pipeline",
    version="0.1.0",
    description="Direct Preference Optimization training pipeline for LLM alignment",
    python_requires=">=3.10",
    packages=find_packages(),
    install_requires=[
        "torch>=2.1.0",
        "transformers>=4.38.0",
        "datasets>=2.16.0",
        "pyyaml>=6.0",
        "numpy>=1.24.0",
        "tqdm>=4.65.0",
    ],
    entry_points={
        "console_scripts": [
            "dpo-train=scripts.train:main",
        ],
    },
)
