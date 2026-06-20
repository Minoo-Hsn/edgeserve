"""Compare AWQ vs GPTQ quantized models on perplexity and latency.

Runs both quantized variants through the same evaluation prompts and
writes a summary CSV to results/.
"""

import argparse
import csv
import logging
import time
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

CONFIG_PATH = "configs/serving_config.yaml"

EVAL_PROMPTS = [
    "Explain the difference between quantization-aware training and post-training quantization.",
    "What are the trade-offs of 4-bit vs 8-bit model quantization for LLM inference?",
    "Describe how activation-aware weight quantization (AWQ) works.",
]


def load_model_and_tokenizer(model_path: str):
    """Load a quantized model and its tokenizer for local evaluation.

    Args:
        model_path: Path to a saved quantized model directory.

    Returns:
        Tuple of (model, tokenizer).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import]

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")
    model.eval()
    return model, tokenizer


def measure_latency(model, tokenizer, prompt: str, max_new_tokens: int = 128) -> dict:
    """Run a single generation and return latency + token count.

    Args:
        model: Loaded causal LM.
        tokenizer: Matching tokenizer.
        prompt: Text prompt to generate from.
        max_new_tokens: Maximum tokens to generate.

    Returns:
        Dict with keys: latency_ms, tokens_generated.
    """
    import torch  # type: ignore[import]

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)
    latency_ms = (time.perf_counter() - t0) * 1000
    tokens = outputs.shape[-1] - inputs["input_ids"].shape[-1]
    return {"latency_ms": round(latency_ms, 2), "tokens_generated": int(tokens)}


def compare(awq_path: str, gptq_path: str, output_dir: str = "results/") -> Path:
    """Evaluate both AWQ and GPTQ models and save a comparison CSV.

    Args:
        awq_path: Path to the AWQ quantized model directory.
        gptq_path: Path to the GPTQ quantized model directory.
        output_dir: Directory to write results CSV.

    Returns:
        Path to the written CSV file.
    """
    rows = []
    for method, path in [("awq", awq_path), ("gptq", gptq_path)]:
        logger.info("Evaluating %s model at %s …", method, path)
        model, tokenizer = load_model_and_tokenizer(path)
        for prompt in EVAL_PROMPTS:
            stats = measure_latency(model, tokenizer, prompt)
            rows.append({"method": method, "prompt": prompt[:60], **stats})
        del model, tokenizer  # free GPU memory before loading the next model

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"quant_compare_{int(time.time())}.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["method", "prompt", "latency_ms", "tokens_generated"])
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Comparison saved to %s", csv_path)
    return csv_path


if __name__ == "__main__":
    # Usage: python -m quantization.compare \
    #            --awq ./models/qwen2.5-7b-awq \
    #            --gptq ./models/qwen2.5-7b-gptq
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Compare AWQ vs GPTQ quantized models.")
    parser.add_argument("--awq", required=True, help="Path to AWQ model directory.")
    parser.add_argument("--gptq", required=True, help="Path to GPTQ model directory.")
    parser.add_argument("--output", default="results/", help="Output directory.")
    args = parser.parse_args()

    compare(args.awq, args.gptq, args.output)
