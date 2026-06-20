"""QoS-aware tier scheduler: decides whether a request goes to edge or cloud."""

import logging
from dataclasses import dataclass, field
from typing import Dict

import yaml

logger = logging.getLogger(__name__)

CONFIG_PATH = "configs/serving_config.yaml"


@dataclass
class TierStats:
    """Live utilisation snapshot for a single tier."""

    active_requests: int = 0
    capacity: int = 100  # logical slots; tuned per deployment


@dataclass
class SchedulerState:
    """Mutable scheduler state shared across all dispatcher calls."""

    tiers: Dict[str, TierStats] = field(
        default_factory=lambda: {"edge": TierStats(), "cloud": TierStats()}
    )


def load_qos_config(config_path: str = CONFIG_PATH) -> dict:
    """Load QoS thresholds from the YAML config file.

    Args:
        config_path: Path to serving_config.yaml.

    Returns:
        The ``qos`` sub-dict from the config.
    """
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)
    return cfg["qos"]


def select_tier(
    request_deadline_ms: float | None,
    expected_tokens: int,
    state: SchedulerState,
    qos: dict,
) -> str:
    """Choose the inference tier for a single request.

    Decision logic (evaluated in order):
    1. If the edge tier is overloaded, overflow to cloud.
    2. If the request has a tight latency deadline, prefer edge.
    3. If the expected token count is large, prefer cloud.
    4. Default to edge.

    Args:
        request_deadline_ms: Client-supplied deadline (None = unconstrained).
        expected_tokens: Estimated output token count.
        state: Current live tier utilisation.
        qos: QoS config dict from ``load_qos_config``.

    Returns:
        ``"edge"`` or ``"cloud"``.
    """
    edge_stats = state.tiers["edge"]
    edge_load = edge_stats.active_requests / max(edge_stats.capacity, 1)

    if edge_load >= qos["edge_load_limit"]:
        logger.debug("Edge overloaded (%.0f%%), routing to cloud.", edge_load * 100)
        return "cloud"

    if request_deadline_ms is not None and request_deadline_ms <= qos["latency_sla_ms"]:
        logger.debug("Tight deadline %.0f ms, routing to edge.", request_deadline_ms)
        return "edge"

    if expected_tokens > qos["token_threshold"]:
        logger.debug("Large token count %d, routing to cloud.", expected_tokens)
        return "cloud"

    return "edge"


if __name__ == "__main__":
    # Usage example: simulate a scheduling decision.
    import json

    qos_cfg = load_qos_config()
    state = SchedulerState()
    state.tiers["edge"].active_requests = 10  # 10 % load

    tier = select_tier(
        request_deadline_ms=1500,
        expected_tokens=100,
        state=state,
        qos=qos_cfg,
    )
    print(json.dumps({"selected_tier": tier, "edge_load": 0.10}))
