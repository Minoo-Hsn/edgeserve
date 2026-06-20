"""Pydantic request/response models for the EdgeServe router."""

from typing import Optional
from pydantic import BaseModel, Field


class InferenceRequest(BaseModel):
    """Incoming inference request from a client."""

    prompt: str = Field(..., description="Text prompt to complete.")
    max_tokens: Optional[int] = Field(None, description="Max tokens to generate.")
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    deadline_ms: Optional[float] = Field(
        None,
        description="Client-supplied latency deadline in milliseconds.",
    )
    stream: bool = Field(False, description="Whether to stream tokens.")


class TierChoice(str):
    """Which inference tier was selected for a request."""

    EDGE = "edge"
    CLOUD = "cloud"


class InferenceResponse(BaseModel):
    """Response returned to the client after inference."""

    text: str
    tier_used: str
    latency_ms: float
    tokens_generated: int
    model: str


class HealthResponse(BaseModel):
    """Health-check payload."""

    status: str
    edge_healthy: bool
    cloud_healthy: bool
