#!/usr/bin/env python
"""Query the local distilgpt2 model with a prompt provided via CLI, file, or stdin.

Usage examples:
  python scripts/query_llm.py --prompt "What's the capital of France?"
  python scripts/query_llm.py --prompt-file scripts/prompts/food-waste.txt
  echo "What's up?" | python scripts/query_llm.py

Options:
  --prompt / -p : prompt string
  --prompt-file / -f : path to a text file containing the prompt
  --max-new-tokens : number of new tokens to generate (default 64)
  --num-return-sequences : how many completions to return (default 1)
  --cache-dir : where to cache model files (default ./models)
"""
import argparse
import sys
import re
from pathlib import Path


def main() -> int:
    try:
        import transformers
        import torch
    except Exception as e:
        print("Missing dependencies. Run `pip install -r requirements.txt`.")
        print("Error:", e)
        return 2

    parser = argparse.ArgumentParser(description="Query local distilgpt2 model")
    parser.add_argument("--prompt", "-p", type=str, help="Prompt text. If omitted, check --prompt-file or read from stdin.")
    parser.add_argument("--prompt-file", "-f", type=str, help="Path to a text file containing the prompt.")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Max new tokens to generate")
    parser.add_argument("--num-return-sequences", type=int, default=1, help="Number of returned sequences")
    parser.add_argument("--cache-dir", type=str, default="models", help="Cache directory for model files")
    args = parser.parse_args()

    # Determine prompt source: file > CLI > stdin
    prompt = None
    if args.prompt_file:
        prompt_path = Path(args.prompt_file)
        if not prompt_path.exists():
            print(f"Error: prompt file not found: {prompt_path}")
            return 1
        try:
            prompt = prompt_path.read_text().strip()
        except Exception as e:
            print(f"Error reading prompt file: {e}")
            return 1
    elif args.prompt:
        prompt = args.prompt.strip()
    else:
        if sys.stdin.isatty():
            print("No prompt provided. Use --prompt, --prompt-file, or pipe text to stdin.")
            return 1
        prompt = sys.stdin.read().strip()

    if not prompt:
        print("Empty prompt.")
        return 1

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    model_name = "distilgpt2"
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

    print(f"Loading tokenizer and model (cache_dir={cache_dir})...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=str(cache_dir))
    model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=str(cache_dir))

    # Ensure tokenizer has a pad token to avoid generation artifacts
    try:
        if getattr(tokenizer, "pad_token_id", None) is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
    except Exception:
        # best-effort; continue even if tokenizer doesn't support setting pad token
        pass

    # Detect CUDA
    use_cuda = False
    try:
        use_cuda = torch.cuda.is_available()
    except Exception:
        use_cuda = False

    if use_cuda:
        device = 0
        try:
            device_name = torch.cuda.get_device_name(0)
        except Exception:
            device_name = "cuda:0"
        print(f"GPU detected: {device_name}")
        try:
            model.to("cuda")
        except Exception:
            print("Warning: failed to move model to CUDA; pipeline may still use GPU.")
    else:
        device = -1
        print("No GPU detected. Using CPU.")

    # Prepare prompt: nudge the model to produce actionable steps when appropriate
    prompt_text = prompt.strip()
    action_starts = ("explain", "list", "answer", "provide", "give", "suggest", "describe")
    if not prompt_text.lower().startswith(action_starts):
        prompt_text = "Answer concisely with actionable steps: " + prompt_text

    # Generation parameters tuned to reduce blank-line outputs and encourage short, useful replies
    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens or 64,
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        num_return_sequences=args.num_return_sequences or 1,
        pad_token_id=getattr(tokenizer, "pad_token_id", None),
        eos_token_id=getattr(tokenizer, "eos_token_id", None),
    )

    # Use direct model.generate so we can decode only the continuation tokens
    print("Generating (model.generate)...")
    try:
        torch_device = torch.device("cuda" if use_cuda else "cpu")
        model.to(torch_device)

        # Tokenize and move inputs to device
        inputs = tokenizer(prompt_text, return_tensors="pt")
        input_ids = inputs["input_ids"].to(torch_device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(torch_device)

        generate_inputs = dict(input_ids=input_ids)
        if attention_mask is not None:
            generate_inputs["attention_mask"] = attention_mask

        # Copy gen kwargs and convert max_new_tokens to max_length for compatibility
        model_gen_kwargs = gen_kwargs.copy()
        requested_new = model_gen_kwargs.pop("max_new_tokens", None) or 64
        input_len = input_ids.shape[1]
        model_gen_kwargs["max_length"] = input_len + int(requested_new)

        outputs_ids = model.generate(**generate_inputs, **model_gen_kwargs)

        # outputs_ids: (num_return_sequences, seq_len)
        outputs = []
        for seq in outputs_ids:
            seq = seq.cpu()
            input_len = input_ids.shape[1]
            if seq.shape[0] > input_len:
                cont_ids = seq[input_len:]
                text = tokenizer.decode(cont_ids, skip_special_tokens=True)
            else:
                # nothing generated beyond prompt; fall back to full decode
                text = tokenizer.decode(seq, skip_special_tokens=True)
            # Collapse repeated blank lines and trim
            text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
            outputs.append(text)

    except Exception as e:
        # If something goes wrong with direct generate, fall back to pipeline to avoid crashing
        print("model.generate failed; falling back to pipeline. Error:", e)
        gen = pipeline("text-generation", model=model, tokenizer=tokenizer, device=device)
        print("Generating (pipeline fallback)...")
        results = gen(prompt_text, **gen_kwargs)
        outputs = []
        for r in results if isinstance(results, list) else [results]:
            text = r.get("generated_text") if isinstance(r, dict) else str(r)
            text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
            outputs.append(text)

    # If outputs are empty, retry with deterministic decoding (greedy) and more tokens
    if all(len(o.strip()) == 0 for o in outputs):
        print("Empty outputs detected — retrying with greedy decoding and more tokens...")
        retry_kwargs = gen_kwargs.copy()
        # remove sampling-only params when switching to greedy decoding to avoid warnings
        for k in ("temperature", "top_k", "top_p"):
            retry_kwargs.pop(k, None)
        retry_kwargs.update(dict(do_sample=False, max_new_tokens=max(120, gen_kwargs.get("max_new_tokens", 64)) ))

        # Try to use model.generate again with greedy settings
        try:
            outputs_ids = model.generate(**generate_inputs, **retry_kwargs)
            outputs = []
            for seq in outputs_ids:
                seq = seq.cpu()
                input_len = input_ids.shape[1]
                if seq.shape[0] > input_len:
                    cont_ids = seq[input_len:]
                    text = tokenizer.decode(cont_ids, skip_special_tokens=True)
                else:
                    text = tokenizer.decode(seq, skip_special_tokens=True)
                text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
                outputs.append(text)
            results = None
        except Exception as e:
            # Fall back to pipeline for retry if model.generate fails or generate_inputs missing
            try:
                gen
            except NameError:
                gen = pipeline("text-generation", model=model, tokenizer=tokenizer, device=device)
            results = gen(prompt_text, **retry_kwargs)
            outputs = []
            for r in results if isinstance(results, list) else [results]:
                text = r.get("generated_text") if isinstance(r, dict) else str(r)
                text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
                outputs.append(text)

    # If still empty, print raw generated_text for debugging to help diagnose why
    if all(len(o.strip()) == 0 for o in outputs):
        print("Warning: all outputs are empty after retry. Raw generated_text dump below:")
        raw = results if isinstance(results, list) else [results]
        for i, r in enumerate(raw, start=1):
            print(f"--- RAW {i} ---")
            if isinstance(r, dict):
                print(repr(r.get("generated_text")))
            else:
                print(repr(str(r)))

    # Print results
    for i, out in enumerate(outputs, start=1):
        print(f"\n--- Result {i} ---\n")
        print(out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
