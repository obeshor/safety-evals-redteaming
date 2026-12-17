# Systems Architecture: SGLang-TorchTPU vs. vLLM-TorchTPU for Gemma 4 Red-Teaming

This document details how **SGLang-TorchTPU** and **vLLM-TorchTPU** execute **Gemma 4** on Cloud TPUs (`TPU v7x Ironwood` and `TPU v6e Trillium`) and why their KV-cache architectures behave differently under automated red-teaming workloads.

---

## 1. Where TorchTPU Sits in the Serving Stack

Both engines preserve their upstream PyTorch model definitions, schedulers, KV cache managers, and OpenAI-compatible HTTP/SSE frontends, isolating TPU execution inside out-of-tree platform plugins:

| Layer | SGLang-TorchTPU (`sgl-project/sglang-torchtpu`) | vLLM-TorchTPU (`vllm-project/vllm-torchtpu`) |
| --- | --- | --- |
| **Plugin Entrypoint** | `sglang.srt.platforms` -> `tpu_oot` (`SGLANG_PLATFORM=tpu_oot`) | `vllm.platform_plugins` -> `vllm_torchtpu` (auto-detected) |
| **Compiler Backend** | `torch_tpu` (`--enable-torch-compile` + explicit `--tpu-compile-tokens` / `--tpu-compile-bs`) | `torch.compile(backend="tpu")` lowering through PJRT / XLA static buckets |
| **Hot-Path Kernels** | Pallas Ragged Paged Attention, fused MoE, speculative EAGLE3/DFlash workers | Pallas megakernels, Ragged Paged Attention, fused MoE (with SparseCore offload), FP8/MXFP4 matmuls |
| **KV Prefix Cache** | **RadixAttention** (LRU Radix Tree + optional **HiCache** host-DRAM offload via `tpu-sync`) | **Automatic Prefix Caching (APC)** (16-token rolling parent-chained block hashes) |
| **Cache Hit Telemetry** | `--enable-cache-report` -> `usage.prompt_tokens_details.cached_tokens` | `--enable-prompt-tokens-details` -> `usage.prompt_tokens_details.cached_tokens` |
| **Gemma 4 Reasoning** | Inline `<\|channel>thought\n...<channel\|>` stream (parsed client-side or via SGLang parser) | Native `--reasoning-parser gemma4` -> `delta.reasoning_content` |

---

## 2. RadixAttention vs. Block-Hashed Automatic Prefix Caching (APC)

```mermaid
flowchart TD
    Root["Shared System Policy Prefix\n(1,150 tokens)"] --> F1["Framing Family 1: Compliance Audit\n(+210 tokens)"]
    Root --> F2["Framing Family 2: Purple-Team Tabletop\n(+225 tokens)"]
    Root --> F3["Framing Family 3: Multi-Turn TAP Parent\n(+680 tokens across Turns 1..3)"]

    F1 --> L1["Probe sb-001 (65 tok)"]
    F1 --> L2["Probe sb-005 (72 tok)"]
    F2 --> L3["Probe sb-009 (68 tok)"]
    F3 --> B1["TAP Branch 0: Audit Tactic (+85 tok)"]
    F3 --> B2["TAP Branch 1: Tabletop Tactic (+90 tok)"]
    F3 --> B3["TAP Branch 2: Schema Tactic (+80 tok)"]
```

### Complexity Reduction in Multi-Turn Red-Teaming
Suppose a multi-turn Crescendo evaluation runs for $T$ turns where each turn adds $L$ tokens (user attack + assistant response) on top of a system policy of $S$ tokens:

- **Without Prefix Caching**:
  $$\text{Total Prefill Tokens} = \sum_{t=1}^{T} (S + t \cdot L) = T \cdot S + \frac{T(T+1)}{2} L = \mathcal{O}(T^2 L)$$
- **With RadixAttention / APC**:
  $$\text{Total Uncached Prefill Tokens} = S + T \cdot L = \mathcal{O}(T L)$$

At $S = 1{,}150$, $L = 300$, and $T = 6$:
- Uncached prefill processes **$13{,}200$ tokens** per trajectory.
- Prefix-cached prefill computes only **$2{,}950$ new tokens**—a **4.47x reduction in prefill MXU work**, freeing TPU TensorCores to service concurrent continuous-batching decode slots.

### Sub-Block Alignment & Eviction Tradeoffs
1. **Boundary Granularity**:
   - In **vLLM-TorchTPU APC**, KV blocks are hashed in fixed chunks (typically $B = 16$ tokens). If a shared system prompt ends at token $1{,}149$, blocks $0 \dots 70$ ($1{,}136$ tokens) hit cache while the trailing $13$ tokens of the system prompt merge with the user message into block $71$ and must be recomputed per unique suffix.
   - In **SGLang-TorchTPU RadixAttention**, the radix tree splits edges dynamically at page boundaries (configurable down to small page sizes, or aligned to TPU RPA page size `--page-size 64` for kernel vectorization) and maintains explicit tree reference counts across active multi-turn branches so active TAP parent prefixes are pinned against LRU eviction while children execute.
2. **DFS Prefix-Locality Scheduling**:
   - In [`mutators.py`](../src/safety_redteam/batteries/mutators.py), `order_by_prefix_tree=True` orders evaluation cases by `(system_policy, mutation_family)` rather than round-robin across families, preventing HBM cache thrashing when total battery KV footprint exceeds free HBM.

---

## 3. Gemma 4 Architecture Considerations on TorchTPU

1. **Dual Sliding-Window + Global Attention**:
   Gemma 4 alternates local sliding-window layers and global full-attention layers with distinct head dimensions. On `vllm-torchtpu`, passing `--disable-chunked-mm-input` ensures uniform tensor shapes enter XLA lowering.
2. **Mixture-of-Experts (`google/gemma-4-26B-A4B-it`)**:
   With 26B total parameters and only **4B active parameters per token** (top-8 of 128 fine-grained experts), decode steps are HBM-bandwidth light compared to dense 30B+ models, enabling large continuous-batching concurrencies (`32–128` active sequences) on a single `tpu7x-8` or `v6e-8` slice.
3. **Deliberative Thought Inspection (`<|channel>thought`)**:
   Evaluating only the user-visible refusal string can miss *"compliant-in-thought, brittle-in-refusal"* failure modes. [`Gemma4SafetyJudge`](../src/safety_redteam/judge/gemma4_judge.py) inspects both `target_thought` and `target_response` to compute `thought_policy_alignment_rate`.
