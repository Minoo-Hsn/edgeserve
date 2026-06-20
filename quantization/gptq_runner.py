"""GPTQ quantization runner using the auto-gptq library.

Quantizes a HuggingFace model to 4-bit using GPTQ and saves the result
to a local directory ready for vLLM serving.
"""

import argparse
import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

CONFIG_PATH = "configs/serving_config.yaml"


def load_gptq_config(config_path: str = CONFIG_PATH) -> dict:
    """Load GPTQ quantization settings from the serving config.

    Args:
        config_path: Path to serving_config.yaml.

    Returns:
        The ``quantization.gptq`` sub-dict.
    """
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)
    return cfg["quantization"]["gptq"]


def quantize(
    model_id: str,
    output_dir: str,
    gptq_cfg: dict,
    calib_dataset: str = "c4",
    num_samples: int = 128,
) -> Path:
    """Quantize a model using GPTQ and save locally.

    Args:
        model_id: HuggingFace model ID or local path.
        output_dir: Directory to write the quantized model.
        gptq_cfg: GPTQ config dict (bits, group_size, act_order).
        calib_dataset: Calibration dataset (default: c4).
        num_samples: Number of calibration samples to use.

    Returns:
        Path to the saved quantized model directory.
    """
    try:
        from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig  # type: ignore[import]
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("Install auto-gptq: pip install auto-gptq") from exc

    logger.info("Loading model %s for GPTQ quantization …", model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    quant_config = BaseQuantizeConfig(
        bits=gptq_cfg["bits"],
        group_size=gptq_cfg["group_size"],
        desc_act=gptq_cfg["act_order"],
    )
    model = AutoGPTQForCausalLM.from_pretrained(model_id, quant_config, device_map="auto")

    logger.info("Loading calibration data (dataset=%s, samples=%d) …", calib_dataset, num_samples)
    from datasets import load_dataset  # type: ignore[import]

    data = load_dataset(calib_dataset, "en", split="train", streaming=True)
    examples = [
        tokenizer(row["text"], return_tensors="pt")
        for _, row in zip(range(num_samples), data)
    ]

    logger.info("Running GPTQ calibration …")
    model.quantize(examples)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_quantized(str(out_path), use_safetensors=True)
    tokenizer.save_pretrained(str(out_path))
    logger.info("GPTQ model saved to %s", out_path)
    return out_path


if __name__ == "__main__":
    # Usage: python -m quantization.gptq_runner --model Qwen/Qwen2.5-7B-Instruct \
    #            --output ./models/qwen2.5-7b-gptq
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="GPTQ quantization runner.")
    parser.add_argument("--model", required=True, help="HuggingFace model ID.")
    parser.add_argument("--output", required=True, help="Output directory.")
    parser.add_argument("--config", default=CONFIG_PATH, help="Config file path.")
    parser.add_argument("--samples", type=int, default=128, help="Calibration samples.")
    args = parser.parse_args()

    gptq_config = load_gptq_config(args.config)
    quantize(args.model, args.output, gptq_config, num_samples=args.samples)
