"""AWQ quantization runner using the autoawq library.

Quantizes a HuggingFace model to 4-bit using Activation-aware Weight
Quantization (AWQ) and saves the result to a local directory.
"""

import argparse
import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

CONFIG_PATH = "configs/serving_config.yaml"


def load_awq_config(config_path: str = CONFIG_PATH) -> dict:
    """Load AWQ quantization settings from the serving config.

    Args:
        config_path: Path to serving_config.yaml.

    Returns:
        The ``quantization.awq`` sub-dict.
    """
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)
    return cfg["quantization"]["awq"]


def quantize(
    model_id: str,
    output_dir: str,
    awq_cfg: dict,
    calib_dataset: str = "pileval",
) -> Path:
    """Quantize a model to AWQ 4-bit and save locally.

    Args:
        model_id: HuggingFace model ID or local path.
        output_dir: Directory to write the quantized model.
        awq_cfg: AWQ config dict (bits, group_size, zero_point).
        calib_dataset: Calibration dataset name (default: pileval).

    Returns:
        Path to the saved quantized model directory.
    """
    try:
        from awq import AutoAWQForCausalLM  # type: ignore[import]
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("Install autoawq: pip install autoawq") from exc

    logger.info("Loading model %s for AWQ quantization …", model_id)
    model = AutoAWQForCausalLM.from_pretrained(model_id, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    quant_config = {
        "zero_point": awq_cfg["zero_point"],
        "q_group_size": awq_cfg["group_size"],
        "w_bit": awq_cfg["bits"],
        "version": "GEMM",
    }
    logger.info("Running AWQ calibration (dataset=%s) …", calib_dataset)
    model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_dataset)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_quantized(str(out_path))
    tokenizer.save_pretrained(str(out_path))
    logger.info("AWQ model saved to %s", out_path)
    return out_path


if __name__ == "__main__":
    # Usage: python -m quantization.awq_runner --model Qwen/Qwen2.5-7B-Instruct \
    #            --output ./models/qwen2.5-7b-awq
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="AWQ quantization runner.")
    parser.add_argument("--model", required=True, help="HuggingFace model ID.")
    parser.add_argument("--output", required=True, help="Output directory.")
    parser.add_argument("--config", default=CONFIG_PATH, help="Config file path.")
    args = parser.parse_args()

    awq_config = load_awq_config(args.config)
    quantize(args.model, args.output, awq_config)
