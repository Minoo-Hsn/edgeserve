# EdgeServe

Adaptive LLM inference scheduler for heterogeneous edge-cloud tiers using vLLM.

## Architecture

```
Client
  │
  ▼
┌─────────────────────────────┐
│   EdgeServe Router (8000)   │  ← FastAPI + QoS scheduler
└──────────┬──────────────────┘
           │  select tier
    ┌──────┴───────┐
    ▼              ▼
vLLM Edge       vLLM Cloud
(8001)           (8002)
AWQ 4-bit       GPTQ 4-bit
1.5B model      7B model
```

The scheduler routes each request based on three signals (evaluated in order):

1. **Edge overload** — if edge utilisation ≥ `edge_load_limit`, overflow to cloud.
2. **Latency deadline** — if `deadline_ms` ≤ `latency_sla_ms`, prefer the fast edge tier.
3. **Token budget** — if `max_tokens` > `token_threshold`, prefer the high-capacity cloud tier.

## Running locally (no Docker)

### 1. Install dependencies

```bash
cd edgeserve
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

vLLM requires a CUDA-capable GPU. If you only want to test the router logic
without running real models, skip steps 2–3 and point the config URLs at any
OpenAI-compatible stub (e.g. `vllm serve` with a tiny model, or a mock server).

### 2. Start the edge vLLM backend (terminal 1)

```bash
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-1.5B-Instruct-AWQ \
    --quantization awq \
    --port 8001 \
    --max-model-len 2048
```

### 3. Start the cloud vLLM backend (terminal 2)

```bash
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 \
    --quantization gptq \
    --port 8002 \
    --max-model-len 8192
```

### 4. Start the EdgeServe router (terminal 3)

```bash
# From the edgeserve/ directory with .venv active
uvicorn router.api:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Send requests

```bash
# Inference request with a latency deadline
curl -X POST http://localhost:8000/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is edge computing?", "max_tokens": 128, "deadline_ms": 1500}'

# Health check (shows which tiers are reachable)
curl http://localhost:8000/healthz
```

### Tip: no GPU? Use a CPU-only stub

Install `vllm` is GPU-only, but you can point `configs/serving_config.yaml` at
any OpenAI-compatible server (e.g. `llama.cpp` with `--server`, or Ollama with
`OLLAMA_HOST=0.0.0.0`) and the router will work unchanged.

---

## Quick start with Docker

```bash
# 1. Start both vLLM backends + router
docker compose up

# 2. Send a request
curl -X POST http://localhost:8000/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is edge computing?", "max_tokens": 128, "deadline_ms": 1500}'

# 3. Health check
curl http://localhost:8000/healthz
```

## Configuration

All tunables live in `configs/serving_config.yaml` — never hardcode values in source files.

Key sections:

| Section | Purpose |
|---|---|
| `tiers.edge / cloud` | Backend URLs, model IDs, timeouts |
| `qos` | Routing thresholds (SLA, load limit, token budget) |
| `benchmarks` | Concurrency levels, duration, output dir |
| `quantization.awq / gptq` | Bit-width, group size, calibration settings |

## Benchmarking

```bash
# Run load test (requires live router)
python -m benchmarks.load_test

# Plot results
python -m benchmarks.plot_results results/load_test_<timestamp>.csv
```

## Quantization

```bash
# AWQ
python -m quantization.awq_runner \
    --model Qwen/Qwen2.5-7B-Instruct \
    --output ./models/qwen2.5-7b-awq

# GPTQ
python -m quantization.gptq_runner \
    --model Qwen/Qwen2.5-7B-Instruct \
    --output ./models/qwen2.5-7b-gptq

# Compare
python -m quantization.compare \
    --awq ./models/qwen2.5-7b-awq \
    --gptq ./models/qwen2.5-7b-gptq
```

## Kubernetes (future deployment)

Yes — EdgeServe maps cleanly onto Kubernetes. The three processes (router,
vllm-edge, vllm-cloud) each become a `Deployment` + `Service`, and
`serving_config.yaml` becomes a `ConfigMap`.

### Why K8s fits this project

| Need | K8s primitive |
|---|---|
| Run multiple GPU workloads independently | Separate `Deployment` per tier |
| Route external traffic to the router | `Service` type `LoadBalancer` or `Ingress` |
| Keep config out of images | `ConfigMap` mounted at `/app/configs/` |
| Restrict GPU pods to the right nodes | `nodeSelector` / `tolerations` |
| Auto-scale the stateless router | `HorizontalPodAutoscaler` |
| Scale vLLM backends on GPU queue depth | [KEDA](https://keda.sh) `ScaledObject` |

### Sketch of a manifest layout

```
k8s/
├── configmap.yaml          # serving_config.yaml as a ConfigMap
├── router-deployment.yaml  # EdgeServe router (no GPU needed)
├── router-service.yaml     # LoadBalancer on port 80 → 8000
├── vllm-edge-deployment.yaml   # 1.5B AWQ, 1× GPU, nodeSelector: tier=edge
├── vllm-edge-service.yaml      # ClusterIP on 8001
├── vllm-cloud-deployment.yaml  # 7B GPTQ, 1× GPU, nodeSelector: tier=cloud
└── vllm-cloud-service.yaml     # ClusterIP on 8002
```

### Minimal router Deployment example

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: edgeserve-router
spec:
  replicas: 2
  selector:
    matchLabels:
      app: edgeserve-router
  template:
    metadata:
      labels:
        app: edgeserve-router
    spec:
      containers:
        - name: router
          image: edgeserve:latest
          ports:
            - containerPort: 8000
          volumeMounts:
            - name: config
              mountPath: /app/configs
      volumes:
        - name: config
          configMap:
            name: edgeserve-config
---
apiVersion: v1
kind: Service
metadata:
  name: edgeserve-router
spec:
  type: LoadBalancer
  selector:
    app: edgeserve-router
  ports:
    - port: 80
      targetPort: 8000
```

### vLLM backend on a GPU node

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-edge
spec:
  replicas: 1
  selector:
    matchLabels:
      app: vllm-edge
  template:
    metadata:
      labels:
        app: vllm-edge
    spec:
      nodeSelector:
        accelerator: nvidia-gpu
        tier: edge
      containers:
        - name: vllm
          image: vllm/vllm-openai:latest
          args:
            - --model=Qwen/Qwen2.5-1.5B-Instruct-AWQ
            - --quantization=awq
            - --port=8000
          resources:
            limits:
              nvidia.com/gpu: "1"
          ports:
            - containerPort: 8000
```

### Key things to change when migrating

1. **Config URLs** — update `tiers.edge.url` and `tiers.cloud.url` in the
   `ConfigMap` to use Kubernetes `Service` DNS names
   (e.g. `http://vllm-edge:8001`).
2. **Image registry** — push `edgeserve:latest` to a registry your cluster can
   pull from (ECR, GCR, Docker Hub, etc.).
3. **GPU nodes** — label nodes with `accelerator=nvidia-gpu` and
   `tier=edge|cloud`, then add matching `nodeSelector` to each vLLM Deployment.
4. **Secrets** — if models are gated (HuggingFace token), inject via a K8s
   `Secret` mounted as `HF_TOKEN` env var, not in the config file.

---

## Project structure

```
edgeserve/
├── configs/
│   └── serving_config.yaml   # all runtime config
├── router/
│   ├── api.py                # FastAPI app
│   ├── dispatcher.py         # async HTTP dispatcher
│   ├── scheduler.py          # QoS tier-selection logic
│   └── models.py             # Pydantic request/response models
├── benchmarks/
│   ├── load_test.py          # async concurrency load tester
│   └── plot_results.py       # latency + tier-distribution plots
├── quantization/
│   ├── awq_runner.py         # AWQ 4-bit quantization
│   ├── gptq_runner.py        # GPTQ 4-bit quantization
│   └── compare.py            # side-by-side evaluation
├── results/                  # output CSVs and figures (git-ignored)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```
