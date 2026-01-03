#!/usr/bin/env python
"""Download distilgpt2 to a local folder and run a minimal generation as a smoke test.

This script downloads the tokenizer and model into ./models (relative to repo root) using
transformers' cache_dir argument so the files are stored locally. It then runs a short
generation to verify the model loads correctly.

Usage (from repo root):
  python scripts/download_and_test.py
"""
import sys
from pathlib import Path


def main() -> int:
    try:
        import transformers
        import torch
    except Exception as e:
        print("Missing dependencies. Run `pip install -r requirements.txt`.")
        print("Error:", e)
        return 2

    repo_root = Path(__file__).resolve().parent.parent
    models_dir = repo_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    model_name = "distilgpt2"
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

    print(f"Downloading and caching model '{model_name}' into: {models_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=str(models_dir))
    model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=str(models_dir))

    # Detect CUDA / GPU availability and move model if possible
    use_cuda = False
    try:
        use_cuda = torch.cuda.is_available()
    except Exception:
        use_cuda = False

    if use_cuda:
        # Use the first CUDA device
        device = 0
        try:
            device_name = torch.cuda.get_device_name(0)
        except Exception:
            device_name = "cuda:0"
        print(f"GPU detected: {device_name} (using device {device})")
        try:
            model.to("cuda")
        except Exception:
            # If moving model to cuda fails, fall back to letting pipeline handle device
            print("Warning: failed to move model to CUDA; pipeline will attempt to use GPU if possible.")
    else:
        device = -1
        print("No GPU detected. Using CPU.")

    # Use pipeline for a small generation; pass device to allow GPU use when available
    gen = pipeline("text-generation", model=model, tokenizer=tokenizer, device=device)

    prompt = "Hello, world!"
    print("Running a minimal generation test...")
    out = gen(prompt, max_length=30, num_return_sequences=1)

    generated = out[0]["generated_text"] if isinstance(out, list) and out else str(out)
    print("Generation result:", generated)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
