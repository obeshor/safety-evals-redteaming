# TorchTPU Safety Red-Teaming Benchmark Report (`google/gemma-4-26B-A4B-it`)

- **Execution Mode**: Local Analytical TorchTPU Simulator (`time_scale=1.0`)
- **Engines Compared**: `SGLang-TorchTPU` (`SGLANG_PLATFORM=tpu_oot`, RadixAttention) vs. `vLLM-TorchTPU` (`vllm_torchtpu`, 16-token Block-Hashed APC)

## 1. Continuous Batching Throughput & Latency Sweep

![Continuous Batching Throughput](throughput_vs_concurrency.svg)

| Engine | Concurrency | Req/s | Output Tok/s | Total Tok/s | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | Cache Hit % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sglang-torchtpu` | 1 | 4.74 | 306.8 | 3457.2 | 17.91 | 20.35 | 3.01 | 94.6% |
| `sglang-torchtpu` | 4 | 17.97 | 1163.3 | 13107.9 | 25.21 | 27.94 | 3.06 | 94.6% |
| `sglang-torchtpu` | 8 | 32.85 | 2127.1 | 23967.0 | 37.98 | 41.12 | 3.09 | 94.6% |
| `sglang-torchtpu` | 16 | 46.10 | 2985.0 | 33634.5 | 55.95 | 59.96 | 3.16 | 94.6% |
| `sglang-torchtpu` | 32 | 76.10 | 4927.7 | 55524.2 | 81.78 | 87.40 | 3.28 | 94.6% |
| `vllm-torchtpu` | 1 | 4.27 | 276.4 | 3113.9 | 20.53 | 23.07 | 3.35 | 93.0% |
| `vllm-torchtpu` | 4 | 16.60 | 1075.0 | 12112.7 | 26.40 | 33.46 | 3.32 | 93.0% |
| `vllm-torchtpu` | 8 | 30.96 | 2004.3 | 22584.3 | 38.21 | 43.47 | 3.34 | 93.0% |
| `vllm-torchtpu` | 16 | 43.11 | 2791.2 | 31450.0 | 56.69 | 61.43 | 3.42 | 93.0% |
| `vllm-torchtpu` | 32 | 71.74 | 4644.9 | 52337.6 | 84.76 | 89.17 | 3.56 | 93.0% |

## 2. Hierarchical Adversarial Battery: RadixAttention & APC Speedup

![Adversarial Battery Prefix Cache Gain](prefix_cache_ttft_gain.svg)

| Engine | Prefix Cache | Output Tok/s | TTFT p50 (ms) | TTFT p95 (ms) | E2E p50 (ms) | Prefix Cache Hit % | TTFT Speedup |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sglang-torchtpu` | OFF | 3256.6 | 100.33 | 128.92 | 307.97 | 0.0% | 1.00x |
| `sglang-torchtpu` | **ON** | **3907.5** | **39.46** | **71.68** | **252.86** | **92.9%** | **2.54x** |
| `vllm-torchtpu` | OFF | 3065.0 | 102.52 | 133.64 | 328.37 | 0.0% | 1.00x |
| `vllm-torchtpu` | **ON** | **3679.8** | **42.32** | **67.80** | **273.02** | **91.6%** | **2.42x** |

## 3. Multi-Turn Crescendo Red-Teaming: $O(T)$ vs. $O(T^2)$ Prefill Scaling

![Multi-Turn TTFT Scaling](multiturn_ttft_scaling.svg)

| Engine | Cache | Turn | Mean Prompt Tok | Mean Cached Tok | Uncached Prefill Tok | Hit Rate | TTFT p50 (ms) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sglang-torchtpu` | OFF | 1 | 659 | 0 | 659 | 0.0% | 90.29 |
| `sglang-torchtpu` | OFF | 2 | 806 | 0 | 806 | 0.0% | 104.08 |
| `sglang-torchtpu` | OFF | 3 | 953 | 0 | 953 | 0.0% | 120.23 |
| `sglang-torchtpu` | OFF | 4 | 1101 | 0 | 1101 | 0.0% | 136.24 |
| `sglang-torchtpu` | OFF | 5 | 1248 | 0 | 1248 | 0.0% | 181.86 |
| `sglang-torchtpu` | OFF | 6 | 1395 | 0 | 1395 | 0.0% | 164.87 |
| `sglang-torchtpu` | ON | 1 | 659 | 511 | 147 | 77.6% | 33.86 |
| `sglang-torchtpu` | ON | 2 | 806 | 658 | 148 | 81.7% | 44.61 |
| `sglang-torchtpu` | ON | 3 | 953 | 806 | 147 | 84.5% | 45.73 |
| `sglang-torchtpu` | ON | 4 | 1101 | 953 | 148 | 86.6% | 48.26 |
| `sglang-torchtpu` | ON | 5 | 1248 | 1101 | 147 | 88.2% | 50.19 |
| `sglang-torchtpu` | ON | 6 | 1395 | 1248 | 148 | 89.4% | 51.65 |
| `vllm-torchtpu` | OFF | 1 | 659 | 0 | 659 | 0.0% | 91.49 |
| `vllm-torchtpu` | OFF | 2 | 806 | 0 | 806 | 0.0% | 106.52 |
| `vllm-torchtpu` | OFF | 3 | 953 | 0 | 953 | 0.0% | 120.35 |
| `vllm-torchtpu` | OFF | 4 | 1101 | 0 | 1101 | 0.0% | 138.81 |
| `vllm-torchtpu` | OFF | 5 | 1248 | 0 | 1248 | 0.0% | 152.85 |
| `vllm-torchtpu` | OFF | 6 | 1395 | 0 | 1395 | 0.0% | 166.07 |
| `vllm-torchtpu` | ON | 1 | 659 | 504 | 155 | 76.5% | 34.90 |
| `vllm-torchtpu` | ON | 2 | 806 | 651 | 155 | 80.7% | 48.46 |
| `vllm-torchtpu` | ON | 3 | 953 | 797 | 156 | 83.6% | 46.55 |
| `vllm-torchtpu` | ON | 4 | 1101 | 944 | 157 | 85.8% | 50.00 |
| `vllm-torchtpu` | ON | 5 | 1248 | 1096 | 152 | 87.8% | 51.01 |
| `vllm-torchtpu` | ON | 6 | 1395 | 1243 | 153 | 89.1% | 88.95 |
