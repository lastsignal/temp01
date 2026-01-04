# Small LLM test: distilgpt2

This project provides a minimal script to download the `distilgpt2` model from Hugging Face,
query it locally, and optionally refine results using OpenAI's API.

## Overview

The project implements a two-step pipeline:
1. **Step 1**: Query a local distilgpt2 model for fast, on-device inference.
2. **Step 2** (optional): Refine the local result using OpenAI API for higher quality.

Files:
- `scripts/download_and_test.py` — downloads and tests the local model.
- `scripts/query_llm.py` — queries the local distilgpt2 model.
- `scripts/query_with_openai.py` — two-step pipeline (local + OpenAI refinement).
- `tests/test_generate.py` — pytest for the local model.
- `requirements.txt` — Python dependencies.
- `scripts/prompts/` — sample prompt files.

## Quick Start (Windows PowerShell)

1. Ensure Python 3.8+ is installed. Download from https://www.python.org/downloads/ if needed.

2. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

Note on PyTorch: on Windows, for CPU-only use:
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

4. Download and test the local model:

```powershell
python scripts/download_and_test.py
```

5. (Optional) Run the pytest:

```powershell
pytest -q
```

## Step 1: Query Local LLM

Use `scripts/query_llm.py` to query distilgpt2:

```powershell
# From CLI argument
.\.venv\Scripts\python.exe scripts\query_llm.py --prompt "Your question here"

# From a prompt file
.\.venv\Scripts\python.exe scripts\query_llm.py --prompt-file scripts\prompts\food-waste.txt

# From stdin
echo "Your question" | .\.venv\Scripts\python.exe scripts\query_llm.py
```

Options:
- `--prompt / -p` : prompt text
- `--prompt-file / -f` : path to prompt file
- `--max-new-tokens` : max tokens to generate (default: 64)
- `--num-return-sequences` : number of completions (default: 1)
- `--cache-dir` : cache directory (default: ./models)

## Step 2: Two-Step Pipeline (Local LLM + OpenAI)

Use `scripts/query_with_openai.py` to chain local inference with OpenAI refinement:

```powershell
# Set your OpenAI API key
$env:OPENAI_API_KEY = "sk-your-key-here"

# Run the pipeline
.\.venv\Scripts\python.exe scripts\query_with_openai.py --prompt "Your question here"

# Or use a prompt file
.\.venv\Scripts\python.exe scripts\query_with_openai.py --prompt-file scripts\prompts\food-waste.txt
```

**How it works:**
1. Queries the local distilgpt2 model with your prompt.
2. Constructs a refined prompt from: original prompt + local result.
3. Sends the refined prompt to OpenAI API.
4. Returns the final polished result from OpenAI.

**OpenAI Setup:**
- Get an API key from https://platform.openai.com/api-keys
- Set it as an environment variable (recommended):
  ```powershell
  $env:OPENAI_API_KEY = "sk-..."
  ```
- Or pass via CLI:
  ```powershell
  .\.venv\Scripts\python.exe scripts\query_with_openai.py --prompt "..." --api-key "sk-..."
  ```

**Options for `query_with_openai.py`:**
- `--prompt / -p` : prompt text
- `--prompt-file / -f` : path to prompt file
- `--api-key` : OpenAI API key (default: OPENAI_API_KEY env var)
- `--model` : OpenAI model (default: gpt-3.5-turbo; try gpt-4 for better quality)
- `--max-tokens` : max tokens in OpenAI response (default: 256)
- `--local-max-tokens` : max tokens in local model response (default: 64)
- `--cache-dir` : cache directory for local model (default: ./models)

**Example:**
```powershell
$env:OPENAI_API_KEY = "sk-proj-..."
.\.venv\Scripts\python.exe scripts\query_with_openai.py `
  --prompt-file scripts\prompts\food-waste.txt `
  --model gpt-4 `
  --max-tokens 512
```

## Notes

- Models and caches are ignored by `.gitignore` (see `models/` directory).
- Prompts are stored in `scripts/prompts/` and are tracked in git for reusability.
- For CPU-only setup, ensure you install the CPU wheel for PyTorch.
- OpenAI API calls incur charges; review your usage and set cost alerts on https://platform.openai.com/account/billing/overview.

