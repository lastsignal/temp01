#!/usr/bin/env python
"""Two-step LLM query: local distilgpt2 → OpenAI API refinement.

This script implements Step 2 of the project:
1. Query the local distilgpt2 model with an original prompt.
2. Combine the original prompt + local result into a refined prompt.
3. Send the refined prompt to OpenAI API for a second-round answer.
4. Return the final refined result.

Usage examples:
  # Using OPENAI_API_KEY environment variable (recommended):
  export OPENAI_API_KEY="sk-..."
  python scripts/query_with_openai.py --prompt "What's the capital of France?"

  # Using --api-key flag:
  python scripts/query_with_openai.py --prompt "..." --api-key "sk-..."

  # Using a prompt file:
  python scripts/query_with_openai.py --prompt-file scripts/prompts/food-waste.txt

Options:
  --prompt / -p : original prompt text
  --prompt-file / -f : path to a text file containing the prompt
  --api-key : OpenAI API key (defaults to OPENAI_API_KEY env var)
  --model : OpenAI model to use (default: gpt-3.5-turbo)
  --max-tokens : max tokens in OpenAI response (default: 256)
  --cache-dir : where local model files are cached (default: ./models)
  --local-max-tokens : max tokens in local LLM response (default: 64)
"""
import argparse
import os
import sys
from pathlib import Path


def query_local_llm(prompt: str, cache_dir: str, max_tokens: int) -> str:
    """Query the local distilgpt2 model and return the generated text.
    
    Args:
        prompt: The input prompt text.
        cache_dir: Directory where model files are cached.
        max_tokens: Max new tokens to generate.
    
    Returns:
        Generated text from the local model.
    """
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
    except ImportError:
        print("Error: required packages not installed. Run: pip install -r requirements.txt")
        return ""

    model_name = "distilgpt2"
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    print("[Step 1] Querying local distilgpt2 model...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=str(cache_path))
        model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=str(cache_path))

        # Ensure pad token
        if getattr(tokenizer, "pad_token_id", None) is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        # Detect CUDA
        use_cuda = torch.cuda.is_available()
        torch_device = torch.device("cuda" if use_cuda else "cpu")
        model.to(torch_device)

        # Tokenize and generate
        prompt_clean = prompt.strip()
        inputs = tokenizer(prompt_clean, return_tensors="pt").to(torch_device)
        input_ids = inputs["input_ids"]
        input_len = input_ids.shape[1]

        gen_kwargs = {
            "max_length": input_len + max_tokens,
            "do_sample": True,
            "temperature": 0.7,
            "top_k": 50,
            "top_p": 0.95,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }

        outputs_ids = model.generate(**inputs, **gen_kwargs)
        
        # Decode continuation only
        output_seq = outputs_ids[0].cpu()
        if output_seq.shape[0] > input_len:
            cont_ids = output_seq[input_len:]
            local_result = tokenizer.decode(cont_ids, skip_special_tokens=True).strip()
        else:
            local_result = tokenizer.decode(output_seq, skip_special_tokens=True).strip()

        if not local_result:
            # Retry with greedy decoding if empty
            gen_kwargs["do_sample"] = False
            gen_kwargs["max_length"] = input_len + max(max_tokens * 2, 120)
            outputs_ids = model.generate(**inputs, **gen_kwargs)
            output_seq = outputs_ids[0].cpu()
            if output_seq.shape[0] > input_len:
                cont_ids = output_seq[input_len:]
                local_result = tokenizer.decode(cont_ids, skip_special_tokens=True).strip()
            else:
                local_result = tokenizer.decode(output_seq, skip_special_tokens=True).strip()

        print(f"Local result:\n{local_result}\n")
        return local_result

    except Exception as e:
        print(f"Error querying local model: {e}")
        return ""


def query_openai(original_prompt: str, local_result: str, api_key: str, model: str, max_tokens: int) -> str:
    """Query OpenAI API with a refined prompt combining original + local result.
    
    Args:
        original_prompt: The original user prompt.
        local_result: The result from the local model.
        api_key: OpenAI API key.
        model: OpenAI model name (e.g., "gpt-3.5-turbo").
        max_tokens: Max tokens in the response.
    
    Returns:
        Refined result from OpenAI.
    """
    try:
        from openai import OpenAI
    except ImportError:
        print("Error: openai package not installed. Run: pip install -r requirements.txt")
        return ""

    if not api_key:
        print("Error: OpenAI API key not provided. Set OPENAI_API_KEY or use --api-key.")
        return ""

    print("[Step 2] Sending refined prompt to OpenAI API...")

    # Construct refined prompt
    refined_prompt = f"""Original question: {original_prompt}

Initial response from local model: {local_result}

Please review the above and provide a refined, improved, and more detailed answer to the original question. Use the initial response as context but enhance it with better insights, clarity, and completeness."""

    try:
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": refined_prompt,
                }
            ],
            max_tokens=max_tokens,
            temperature=0.7,
        )
        refined_result = response.choices[0].message.content.strip()
        print(f"OpenAI refined result:\n{refined_result}\n")
        return refined_result

    except Exception as e:
        print(f"Error querying OpenAI: {e}")
        return ""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Two-step LLM pipeline: local distilgpt2 → OpenAI refinement"
    )
    parser.add_argument("--prompt", "-p", type=str, help="Original prompt text")
    parser.add_argument("--prompt-file", "-f", type=str, help="Path to prompt file")
    parser.add_argument("--api-key", type=str, help="OpenAI API key (default: OPENAI_API_KEY env var)")
    parser.add_argument("--model", type=str, default="gpt-3.5-turbo", help="OpenAI model (default: gpt-3.5-turbo)")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max tokens in OpenAI response (default: 256)")
    parser.add_argument("--cache-dir", type=str, default="models", help="Cache dir for local model files")
    parser.add_argument("--local-max-tokens", type=int, default=64, help="Max tokens in local LLM response (default: 64)")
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

    # Get OpenAI API key from CLI or environment
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")

    # Step 1: Query local LLM
    local_result = query_local_llm(prompt, args.cache_dir, args.local_max_tokens)

    # Step 2: Query OpenAI with refined prompt
    final_result = query_openai(prompt, local_result, api_key, args.model, args.max_tokens)

    # Print final result
    if final_result:
        print("=" * 60)
        print("FINAL REFINED RESULT")
        print("=" * 60)
        print(final_result)
        return 0
    else:
        print("Failed to generate refined result.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
