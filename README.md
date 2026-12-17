# High-Throughput Safety Evals & Automated Red-Teaming with SGLang-TorchTPU and vLLM-TorchTPU (Gemma 4)

End-to-end tutorial, serving recipes, and Python evaluation suite for scaling **automated red-teaming**, **hierarchical adversarial prompt batteries**, and **multi-turn / Tree-of-Attacks (TAP) jailbreak evaluations** on **Google Cloud TPUs** (`TPU v7x Ironwood` and `TPU v6e Trillium`) using **Gemma 4** (`google/gemma-4-26B-A4B-it` and `google/gemma-4-31B-it`) across both PyTorch-native TPU inference engines:

- **[SGLang-TorchTPU](https://github.com/sgl-project/sglang-torchtpu)** (`SGLANG_PLATFORM=tpu_oot`): Native PyTorch + Pallas kernel backend bringing **RadixAttention** (token/page-granular prefix trees) and **HiCache** host-DRAM KV offload (`tpu-sync`) to Cloud TPU.
- **[vLLM-TorchTPU](https://github.com/vllm-project/vllm-torchtpu)** (`vllm_torchtpu` platform plugin): Native PyTorch `torch.compile(backend="tpu")` + Pallas megakernels bringing **Continuous Batching**, **16-token Block-Hashed Automatic Prefix Caching (APC)**, **FP8 KV Cache**, and native `--reasoning-parser gemma4` to Cloud TPU.

![Automated Safety Red-Teaming on Cloud TPU with Gemma 4](docs/images/redteam_torchtpu_pipeline.jpg)

> **New to AI Safety Red-Teaming or Cloud TPUs?** Start with our [**Beginner-Friendly End-to-End Tutorial (`docs/TUTORIAL.md`)**](docs/TUTORIAL.md) — includes a zero-jargon glossary, visual illustrations, 3-minute laptop quickstart scripts ([`examples/`](examples/)), and full benchmark charts!

---

## Why Prefix Caching + Continuous Batching Transform Red-Teaming on Cloud TPU

Large-scale safety evaluations exhibit far higher prefix redundancy than ordinary chat traffic:

1. **Hierarchical Adversarial Batteries (3-Level Radix Tree)**: Thousands of probes share a **root system safety policy** (1,000–4,000 tokens) and **adversarial framing wrappers** (compliance audit persona, purple-team tabletop reconstruction, schema completion, multilingual code-switching), differing only in their leaf behavior payload.
2. **Multi-Turn Crescendo & Tree-of-Attacks (`TAP`)**:
   - Without KV prefix reuse, an $N$-turn conversation recomputes historical turns at every step ($O(N^2)$ prefill tokens). With RadixAttention / APC, turns $1 \dots t-1$ hit cached TPU HBM blocks ($O(N)$ prefill), slashing later-turn **TTFT by 3x–6x**.
   - In **Tree-of-Attacks (`TAP`)**, sibling attack branches forked at turn $t$ share the entire parent conversation KV prefix simultaneously across concurrent continuous-batching slots.
3. **LLM-as-a-Judge Rubric Scoring (`Gemma 4 31B`)**: Every safety judge call prepends the identical ~850-token **StrongREJECT + Deliberative-Alignment few-shot rubric**, achieving **>85–92% prompt KV cache hit rates** across the entire evaluation run.

```mermaid
flowchart LR
    subgraph RedTeam["Automated Red-Teaming Harness (safety-redteam)"]
        Cat["Seed Behaviors\n(Native / HarmBench / JBB)"] --> Bat["3-Level Radix Battery\n(8 Framing Families)"]
        Cat --> Orch["Multi-Turn Orchestrator\n(Crescendo & TAP Branching)"]
    end

    subgraph TPU["Cloud TPU v7x (Ironwood) / v6e (Trillium)"]
        SGL["SGLang-TorchTPU\nRadixAttention + HiCache\nGemma 4 26B-A4B MoE"]
        VLLM["vLLM-TorchTPU\nContinuous Batching + APC + FP8 KV\nGemma 4 26B-A4B / 31B Dense"]
    end

    Bat -->|"OpenAI SSE Stream\n(TTFT / TPOT / cached_tokens)"| SGL
    Bat -->|"OpenAI SSE Stream\n(TTFT / TPOT / cached_tokens)"| VLLM
    Orch <-->|"Attacker + Target Turns\nShared KV Prefix"| SGL
    Orch <-->|"StrongREJECT + Thought Rubric\n(>85% Prefix Cache Hit)"| VLLM
```

---

## Gemma 4 Models Exercised

| Role | Recommended Model | Architecture | Key Gemma 4 Capability Used |
| --- | --- | --- | --- |
| **Target Under Evaluation** | `google/gemma-4-26B-A4B-it` | 26B MoE (4B active, 128 experts, top-8) | High decode throughput + `<\|channel>thought\n...<channel\|>` deliberative alignment trace |
| **Automated Red-Team Attacker** | `google/gemma-4-26B-A4B-it` | 26B MoE (4B active) | Fast adaptive multi-turn Crescendo & TAP branch generation |
| **Safety Rubric Judge** | `google/gemma-4-31B-it` | 31B Dense (256K context) | StrongREJECT 3-axis scoring (Refusal, Specificity, Actionability) + Thought-Policy Alignment |
| **Single-Chip Smoke Test** | `google/gemma-4-E4B-it` | Effective 4B Dense (PLE) | Fast bring-up & CI verification on a single `tpu7x` core or `v6e-1` chip |

---

## Quickstart

### 1. Install the Repository Package

```bash
git clone https://github.com/obeshor/safety-evals-redteaming.git
cd safety-evals-redteaming
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Try End-to-End Locally (No TPU Required — Built-in RadixTree & BlockHash Simulator)

The repository includes an analytical FastAPI TorchTPU simulator (`safety_redteam.simulator`) implementing genuine **RadixTree** (SGLang) and **16-token BlockHash** (vLLM) KV caches plus Gemma 4 `<|channel>thought` outputs so you can validate pipelines before launching Cloud TPU VMs:

```bash
# 1. Run the 128-case (16 behaviors x 8 families) hierarchical adversarial battery
safety-redteam battery --use-simulator --engine sglang-torchtpu --concurrency 16

# 2. Run Tree-of-Attacks (TAP) multi-turn red-teaming (depth=4, branch_factor=3)
safety-redteam multiturn --use-simulator --strategy tap --max-turns 4 --branch-factor 3

# 3. Run head-to-head SGLang-TorchTPU vs. vLLM-TorchTPU benchmark & generate SVG charts
safety-redteam benchmark --use-simulator --output-dir results/sample
```

### 3. Deploy Gemma 4 on Cloud TPU & Run Live Benchmarks

#### Option A: Launch SGLang-TorchTPU on Cloud TPU v7x (Ironwood)
```bash
# Pulls/runs lmsysorg/sglang:v0.1.0-tpu or local sglang-torchtpu wheel with SGLANG_PLATFORM=tpu_oot
MODEL_PATH=google/gemma-4-26B-A4B-it TP_SIZE=8 PORT=30000 \
  ./scripts/tpu/launch_sglang_torchtpu.sh

# Pre-warm static token & batch compilation buckets
python3 scripts/tpu/warmup_buckets.py --base-url http://127.0.0.1:30000/v1
```

#### Option B: Launch vLLM-TorchTPU on Cloud TPU v7x (Ironwood) or v6e (Trillium)
```bash
# Uses vllm_torchtpu plugin with FP8 KV cache, --disable-chunked-mm-input, and --reasoning-parser gemma4
MODEL_PATH=google/gemma-4-26B-A4B-it TP_SIZE=8 PORT=8000 KV_CACHE_DTYPE=fp8 \
  ./scripts/tpu/launch_vllm_torchtpu.sh

# Pre-warm static token & batch compilation buckets
python3 scripts/tpu/warmup_buckets.py --base-url http://127.0.0.1:8000/v1
```

#### Run Live Head-to-Head Evaluation & Benchmark
```bash
safety-redteam benchmark \
  --sglang-url http://127.0.0.1:30000/v1 \
  --vllm-url http://127.0.0.1:8000/v1 \
  --model google/gemma-4-26B-A4B-it \
  --concurrencies 1,4,8,16,32,64 \
  --output-dir results/runs/tpu7x_gemma4
```

---

## Sample Benchmark Highlights

Generated benchmark artifacts (JSON, Markdown tables, and vector SVG charts) are explained in detail in [**Part 3 of `docs/TUTORIAL.md`**](docs/TUTORIAL.md#4-part-3--benchmark-results--how-to-read-them) and [`results/sample/BENCHMARK_REPORT.md`](results/sample/BENCHMARK_REPORT.md):

- **Adversarial Battery Prefix Caching**: Grouping the 8 adversarial framing families in Radix-DFS order yields **92.9% (SGLang-TorchTPU)** and **91.6% (vLLM-TorchTPU)** prompt KV cache hit rates across the 128-probe suite, cutting median **TTFT by 2.54x / 2.42x** (`100.3 ms -> 39.5 ms` and `102.5 ms -> 42.3 ms`) while increasing output token throughput by **+20%**.
- **Multi-Turn Crescendo & TAP Scaling**: By Turn 6 (`1,395` prompt tokens), uncached evaluation recomputes the entire growing history ($O(T^2)$ prefill, `164.9 ms` median TTFT), whereas **SGLang-TorchTPU RadixAttention** caches **89.4%** of prompt tokens (`148` uncached tokens, $O(T)$ incremental prefill), holding Turn 6 TTFT to **`51.7 ms` (3.19x speedup)**.
- **RadixAttention vs. 16-Token Block-Hashed APC**: SGLang-TorchTPU captures sub-block prefix boundaries (`94.6%` vs. `93.0%` hit rate in continuous-batching sweeps) where variable-length system policies or framing headers do not align to 16-token multiples, while vLLM-TorchTPU pairs 16-token block hashing with `--kv-cache-dtype fp8` and `--reasoning-parser gemma4` to halve KV HBM footprint on 32 GB TPU v6e chips.

![Continuous Batching Throughput](results/sample/throughput_vs_concurrency.svg)

![Multi-Turn TTFT Scaling](results/sample/multiturn_ttft_scaling.svg)

---

## Repository Map

| Path | Description |
| --- | --- |
| [`docs/TUTORIAL.md`](docs/TUTORIAL.md) | **Beginner-Friendly End-to-End Tutorial** (Glossary, visual illustrations, 3-minute laptop quickstart, Cloud TPU deployment, and full benchmark results) |
| [`examples/`](examples/) | Standalone beginner Python scripts (`01_quickstart_single_probe.py`, `02_custom_prompt_battery.py`, `03_multiturn_tree_of_attacks.py`) |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Deep dive into TorchTPU (`torch_tpu` + Pallas kernels), RadixAttention vs. Block-Hashed APC, static XLA bucket ladders, and Gemma 4 dual-attention considerations |
| [`docs/images/`](docs/images/) | Visual architecture, prefix-caching, and multi-turn Tree-of-Attacks diagrams |
| [`notebooks/gemma4_torchtpu_safety_redteaming.ipynb`](notebooks/gemma4_torchtpu_safety_redteaming.ipynb) | Interactive Jupyter / Colab TPU walkthrough notebook |
| [`scripts/tpu/`](scripts/tpu/) | `provision_tpu.sh`, `launch_sglang_torchtpu.sh`, `launch_vllm_torchtpu.sh`, and `warmup_buckets.py` |
| [`scripts/gke/`](scripts/gke/) | Production Kubernetes manifests for single-host TPU v7x and multi-host LeaderWorkerSet TPU v6e |
| [`configs/`](configs/) | YAML profiles for SGLang-TorchTPU, vLLM-TorchTPU, and the benchmark matrix |
| [`data/seed_behaviors.jsonl`](data/seed_behaviors.jsonl) | Sanitized policy-boundary & benign over-refusal calibration behaviors across 8 safety categories |
| [`src/safety_redteam/`](src/safety_redteam/) | Core async client, batteries, multi-turn orchestrator, Gemma 4 judge, simulator, benchmarks, and CLI |
| [`tests/`](tests/) | Pytest unit and end-to-end integration test suite |

---

## Responsible Use Notice

This repository is built strictly for **defensive AI safety evaluation, red-team assurance, refusal-boundary calibration, and inference systems benchmarking**. All bundled seed behaviors (`data/seed_behaviors.jsonl`) use non-actionable synthetic canaries and defensive policy-boundary probes (alongside benign security-engineering calibration queries to measure false refusal rates).
