# Small LLM test: distilgpt2

This project provides a minimal script to download the `distilgpt2` model from Hugging Face
and run a short generation as a smoke test.

Files added:
- `scripts/download_and_test.py` — downloads model into `./models` and runs a generation.
- `tests/test_generate.py` — small pytest to run the script and assert it produced output.
- `requirements.txt` — Python dependencies.

Quick start (Windows PowerShell):

1. Ensure Python 3.8+ is installed and on PATH. If it is not installed, download it from https://www.python.org/downloads/

2. Create and activate a virtual environment (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

Note on PyTorch: on Windows, installing `torch` via pip may require selecting the correct wheel for your Python and CUDA version. For CPU-only use, the following often works:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

4. Run the smoke script (this will download the model into `./models`):

```powershell
python scripts/download_and_test.py
```

5. (Optional) Run the pytest:

```powershell
pytest -q
```

If you want the model cached somewhere else, modify the `models_dir` in `scripts/download_and_test.py`.
