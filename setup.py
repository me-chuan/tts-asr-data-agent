from setuptools import find_packages, setup


setup(
    name="tts-asr-data-agent",
    version="0.1.0",
    description="Auditable TTS data generation pipeline for ASR training",
    python_requires=">=3.10",
    packages=find_packages(),
    extras_require={
        "augment": ["audiomentations==0.43.1"],
        "asr-normalizer": ["regex>=2024.0.0"],
    },
    entry_points={"console_scripts": ["tts-asr-pipeline=tts_asr_agent.cli:main"]},
)
