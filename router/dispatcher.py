"""Async HTTP dispatcher: forwards requests to the selected vLLM tier."""

import asyncio
import logging
import time
from contextlib import asynccontextmanager

import httpx
import yaml

from router.models import InferenceRequest, InferenceResponse
from router.scheduler import SchedulerState, load_qos_config, select_tier

logger = logging.getLogger(__name__)

CONFIG_PATH = "configs/serving_config.yaml"

# Module-level singletons initialised at startup.
_http_client: httpx.AsyncClient | None = None
_scheduler_state: SchedulerState = SchedulerState()
_cfg: dict = {}
_qos: dict = {}


async def _init(config_path: str = CONFIG_PATH) -> None:
    """Initialise the HTTP client and load config.

    Args:
        config_path: Path to serving_config.yaml.
    """
    global _http_client, _cfg, _qos
    with open(config_path) as fh:
        _cfg = yaml.safe_load(fh)
    _qos = _cfg["qos"]
    _http_client = httpx.AsyncClient(timeout=_cfg["tiers"]["cloud"]["timeout_seconds"])
    logger.info("Dispatcher initialised with config %s", config_path)


async def _teardown() -> None:
    """Close the shared HTTP client."""
    if _http_client:
        await _http_client.aclose()


@asynccontextmanager
async def lifespan(_app):
    """FastAPI lifespan: set up and tear down shared resources."""
    await _init()
    yield
    await _teardown()


async def dispatch(request: InferenceRequest) -> InferenceResponse:
    """Route a single inference request to edge or cloud and return the result.

    Args:
        request: Validated ``InferenceRequest`` from the client.

    Returns:
        ``InferenceResponse`` containing generated text and routing metadata.

    Raises:
        httpx.HTTPError: If the selected tier is unreachable and fallback fails.
    """
    assert _http_client is not None, "Dispatcher not initialised; call _init() first."

    estimated_tokens = request.max_tokens or _cfg["tiers"]["edge"]["max_tokens"]
    tier = select_tier(
        request_deadline_ms=request.deadline_ms,
        expected_tokens=estimated_tokens,
        state=_scheduler_state,
        qos=_qos,
    )

    tier_cfg = _cfg["tiers"][tier]
    _scheduler_state.tiers[tier].active_requests += 1
    t0 = time.perf_counter()

    try:
        payload = {
            "model": tier_cfg["model"],
            "prompt": request.prompt,
            "max_tokens": request.max_tokens or tier_cfg["max_tokens"],
            "temperature": request.temperature,
            "stream": False,
        }
        response = await _http_client.post(
            f"{tier_cfg['url']}/v1/completions",
            json=payload,
            timeout=tier_cfg["timeout_seconds"],
        )
        response.raise_for_status()
        data = response.json()
    except httpx.HTTPError as exc:
        # Attempt fallback to the other tier when primary fails.
        if _qos.get("fallback_to_cloud") and tier == "edge":
            logger.warning("Edge failed (%s), falling back to cloud.", exc)
            tier = "cloud"
            tier_cfg = _cfg["tiers"][tier]
            _scheduler_state.tiers[tier].active_requests += 1
            response = await _http_client.post(
                f"{tier_cfg['url']}/v1/completions",
                json={**payload, "model": tier_cfg["model"]},
                timeout=tier_cfg["timeout_seconds"],
            )
            response.raise_for_status()
            data = response.json()
        else:
            raise
    finally:
        _scheduler_state.tiers[tier].active_requests = max(
            0, _scheduler_state.tiers[tier].active_requests - 1
        )

    latency_ms = (time.perf_counter() - t0) * 1000
    choice = data["choices"][0]
    return InferenceResponse(
        text=choice["text"],
        tier_used=tier,
        latency_ms=round(latency_ms, 2),
        tokens_generated=data["usage"]["completion_tokens"],
        model=tier_cfg["model"],
    )


if __name__ == "__main__":
    # Usage example: send a test request through the dispatcher.
    async def _demo() -> None:
        """Run a single demo dispatch."""
        await _init()
        req = InferenceRequest(prompt="Hello, edge!", max_tokens=32, deadline_ms=1000)
        try:
            result = await dispatch(req)
            print(result.model_dump_json(indent=2))
        except Exception as exc:  # noqa: BLE001
            print(f"Dispatch failed (expected in demo without live vLLM): {exc}")
        finally:
            await _teardown()

    asyncio.run(_demo())
