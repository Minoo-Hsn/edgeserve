"""FastAPI application for the EdgeServe QoS router."""

import logging

import httpx
import yaml
from fastapi import FastAPI, HTTPException

from router.dispatcher import dispatch, lifespan
from router.models import HealthResponse, InferenceRequest, InferenceResponse

logger = logging.getLogger(__name__)

app = FastAPI(
    title="EdgeServe Router",
    description="QoS-aware dispatcher for heterogeneous edge-cloud LLM inference.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.post("/v1/generate", response_model=InferenceResponse)
async def generate(request: InferenceRequest) -> InferenceResponse:
    """Accept an inference request and route it to the appropriate tier.

    Args:
        request: Prompt, generation params, and optional latency deadline.

    Returns:
        Generated text along with routing metadata.
    """
    try:
        return await dispatch(request)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/healthz", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Probe liveness of the router and both backend tiers.

    Returns:
        Health status for the router and each tier.
    """
    with open("configs/serving_config.yaml") as fh:
        cfg = yaml.safe_load(fh)

    async def _probe(url: str) -> bool:
        """Probe a single tier's health endpoint."""
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r = await client.get(f"{url}/health")
                return r.status_code == 200
        except Exception:  # noqa: BLE001
            return False

    edge_ok, cloud_ok = await _probe(cfg["tiers"]["edge"]["url"]), await _probe(
        cfg["tiers"]["cloud"]["url"]
    )
    return HealthResponse(
        status="ok" if (edge_ok or cloud_ok) else "degraded",
        edge_healthy=edge_ok,
        cloud_healthy=cloud_ok,
    )


if __name__ == "__main__":
    # Usage example: uvicorn router.api:app --reload
    import uvicorn

    uvicorn.run("router.api:app", host="0.0.0.0", port=8000, reload=True)
