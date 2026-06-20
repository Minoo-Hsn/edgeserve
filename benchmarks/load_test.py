"""Async load-testing script for the EdgeServe router.

Sends concurrent inference requests at configurable concurrency levels and
writes per-request latency data to a CSV in results/.
"""

import asyncio
import csv
import logging
import time
from pathlib import Path

import httpx
import yaml

logger = logging.getLogger(__name__)

CONFIG_PATH = "configs/serving_config.yaml"
SAMPLE_PROMPT = (
    "Summarize the key differences between edge computing and cloud computing "
    "in three concise bullet points."
)


def load_config(config_path: str = CONFIG_PATH) -> dict:
    """Load the serving config from YAML.

    Args:
        config_path: Path to serving_config.yaml.

    Returns:
        Parsed config dict.
    """
    with open(config_path) as fh:
        return yaml.safe_load(fh)


async def send_request(
    client: httpx.AsyncClient,
    router_url: str,
    prompt: str,
    max_tokens: int = 128,
    deadline_ms: float | None = None,
) -> dict:
    """Send a single inference request and return timing + metadata.

    Args:
        client: Shared async HTTP client.
        router_url: Base URL of the EdgeServe router.
        prompt: Text prompt to send.
        max_tokens: Maximum tokens to generate.
        deadline_ms: Optional latency deadline hint.

    Returns:
        Dict with keys: latency_ms, tier_used, tokens_generated, success.
    """
    payload = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        **({"deadline_ms": deadline_ms} if deadline_ms else {}),
    }
    t0 = time.perf_counter()
    try:
        r = await client.post(f"{router_url}/v1/generate", json=payload, timeout=60.0)
        r.raise_for_status()
        data = r.json()
        return {
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "tier_used": data.get("tier_used", "unknown"),
            "tokens_generated": data.get("tokens_generated", 0),
            "success": True,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "tier_used": "error",
            "tokens_generated": 0,
            "success": False,
            "error": str(exc),
        }


async def run_concurrency_level(
    router_url: str,
    concurrency: int,
    duration_seconds: int,
    prompt: str,
) -> list[dict]:
    """Hammer the router at a fixed concurrency for a fixed duration.

    Args:
        router_url: Base URL of the EdgeServe router.
        concurrency: Number of simultaneous in-flight requests.
        duration_seconds: How long to run the load.
        prompt: Prompt text to use for all requests.

    Returns:
        List of per-request result dicts.
    """
    results: list[dict] = []
    deadline = time.monotonic() + duration_seconds
    semaphore = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient() as client:

        async def _worker() -> None:
            """Single concurrent worker loop."""
            while time.monotonic() < deadline:
                async with semaphore:
                    result = await send_request(client, router_url, prompt)
                    result["concurrency"] = concurrency
                    results.append(result)

        workers = [asyncio.create_task(_worker()) for _ in range(concurrency)]
        await asyncio.gather(*workers)

    return results


def save_results(all_results: list[dict], output_dir: str = "results/") -> Path:
    """Write benchmark results to a timestamped CSV file.

    Args:
        all_results: Flat list of per-request result dicts.
        output_dir: Directory to write the CSV into.

    Returns:
        Path to the written CSV file.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    csv_path = out / f"load_test_{ts}.csv"
    fieldnames = ["concurrency", "latency_ms", "tier_used", "tokens_generated", "success"]
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)
    logger.info("Results saved to %s", csv_path)
    return csv_path


async def main(config_path: str = CONFIG_PATH) -> None:
    """Run the full benchmark suite across all concurrency levels.

    Args:
        config_path: Path to serving_config.yaml.
    """
    cfg = load_config(config_path)
    router_cfg = cfg["router"]
    bench_cfg = cfg["benchmarks"]
    router_url = f"http://{router_cfg['host']}:{router_cfg['port']}"

    all_results: list[dict] = []
    for concurrency in bench_cfg["concurrency_levels"]:
        logger.info("Running concurrency=%d for %ds …", concurrency, bench_cfg["duration_seconds"])
        results = await run_concurrency_level(
            router_url=router_url,
            concurrency=concurrency,
            duration_seconds=bench_cfg["duration_seconds"],
            prompt=SAMPLE_PROMPT,
        )
        all_results.extend(results)
        successes = sum(r["success"] for r in results)
        logger.info("  %d/%d requests succeeded.", successes, len(results))

    save_results(all_results, bench_cfg["output_dir"])


if __name__ == "__main__":
    # Usage: python -m benchmarks.load_test
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
