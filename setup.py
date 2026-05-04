from setuptools import setup, find_packages

setup(
    name="chanakya",
    version="1.0.0",
    author="A.S. Rajput",
    author_email="gyanaisystems@gmail.com",
    description="Indian AI Training Library — Train large models with less resources",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "datasets>=2.0.0",
        "tokenizers>=0.13.0",
        "huggingface_hub>=0.15.0",
        "tqdm>=4.0.0",
        "numpy>=1.21.0",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
