# vLLM serving benchmark on 2× Tesla T4

![CI](https://github.com/lyftium/vllm-serving-benchmark-t4/actions/workflows/ci.yml/badge.svg)

[Demo / inspection](docs/DEMO.md) · [Benchmark report](BENCHMARK.md) · [Raw results](results.json) · [Kaggle GPU repeats](repeats/kaggle-gpu-awq-headline/awq_headline_repeats.json) · [Flat CSV](benchmark_results.csv) · [Benchmark notebook](notebooks/vllm-serving-benchmark-t4.ipynb) · [Protocol](PROTOCOL.md)

## When does quantization help?

I benchmarked Qwen2.5-1.5B-Instruct on two Tesla T4 GPUs. The faster configuration changed with the number of concurrent sequences.

| Sequences | FP16 tokens/s | AWQ tokens/s | AWQ throughput relative to FP16 | Three later repeats |
|---:|---:|---:|---:|---:|
| 1 | 52.7 | 85.0 | **1.61×** | 1.45–1.52× |
| 128 | 2,485.1 | 1,237.3 | **0.50×** | 0.50–0.51× |

I would benchmark AWQ first for a single interactive request and FP16 first for a busy batch service on this hardware. At 128 sequences a separate 50-prompt check gave FP16 **0.98** exact match and AWQ **0.94**. That sample is too small to establish a general quality gap.

Each original cell is one observation. The three repeats are a separate campaign. The [raw results](results.json) and [repeat measurements](repeats/kaggle-gpu-awq-headline/awq_headline_repeats.json) are available for inspection.

## 1. Method

One Kaggle campaign compared offline continuous batching, online streaming load, AWQ, tensor parallelism, and prefix caching. The notebook, including the offline driver and streaming client, is [`notebooks/vllm-serving-benchmark-t4.ipynb`](notebooks/vllm-serving-benchmark-t4.ipynb). The public [Kaggle notebook](https://www.kaggle.com/code/lyftium/vllm-serving-benchmark-t4) is the recorded entry point. [`results.json`](results.json) is the authoritative record. [`benchmark_results.csv`](benchmark_results.csv) is a flat subset. Ratios quoted below are the strings stored in `derived_observations`, except the online load ratio in §2.2, which is the quotient of the two recorded output rates.

| Axis | Recorded condition |
|---|---|
| Hardware | 2× Tesla T4, compute capability 7.5; `nvidia-smi` 15,360 MiB and driver 580.178.04; `total_mem_gib` 14.56 per GPU |
| Engine | vLLM 0.6.6.post1, V0 (`VLLM_USE_V1=0`) |
| Libraries | torch 2.5.1+cu124 / CUDA 12.4; transformers 4.47.1; xformers 0.0.28.post3 |
| Python | benchmark 3.12.3; notebook kernel 3.13.16 |
| Decode | greedy, `ignore_eos=True`; usually 128 output tokens; GPU memory utilization 0.85; max model length 2048 |
| Seeds | offline prompt seed 0; online prompt seed = concurrency; quality seed 1234 |
| Models | `Qwen/Qwen2.5-0.5B-Instruct` and `Qwen/Qwen2.5-1.5B-Instruct`, fp16 and AWQ |
| Repetitions | one run per configuration; campaign wall time 19.9 min |

Offline runs warm up with one unrelated eight-token request. Each online level sends one unrelated warm-up request first. Each engine configuration runs in a new process. The online client and server share the VM. The quality probe is 25 two-digit additions and 25 uppercase-formatting prompts (n = 50). It is attached to the `max_num_seqs=128` cells where `quality` is true. Tensor-parallel runs disable custom all-reduce and use NCCL over PCIe. The campaign skipped a GPU-memory / KV-cache sweep because these model sizes did not exhaust the KV cache. `failures` is empty.

Schema checks need no GPU:

```bash
python -m venv .venv && . .venv/bin/activate
python -m pip install pytest
pytest -q tests/
```

They check artifact shape. They do not rerun the GPU campaign. To repeat one offline cell after the notebook setup cells, on two T4 GPUs:

```bash
/tmp/vllm-venv/bin/python offline_bench.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --max-num-seqs 128 --num-prompts 128 --max-tokens 128 \
  --gpu-mem 0.85 --max-model-len 2048 \
  --quality --out tmp_batch_mns128.json
```

`offline_bench.py` and `online_client.py` are tracked at the repository root. They are the scripts the notebook writes into `/kaggle/working/`, so the command above resolves once the repository is the working directory. The GPU path keeps the recorded prompts, warm-up, and JSON keys. `python offline_bench.py --help` works without a GPU, and `--dry-run` runs a deterministic CPU mock: its token counts are mock counts, its timing and throughput fields are `null`, and it is not a measurement.

The recorded online levels are closed-loop: every request of a level is submitted at once behind `asyncio.Semaphore(concurrency)`. `online_client.py` keeps that as the default (`--arrival-mode closed-loop`). `--arrival-mode poisson --request-rate R` is an open-loop mode: arrivals are scheduled from seeded `random.expovariate(R)` gaps and sent on schedule regardless of how many requests are still in flight. New runs also report p50 / p95 / p99. The committed `results.json` keeps only the recorded p50 / p95; no p99 was reconstructed for it.

Prefix-cache hit rate was not recorded in the campaign (`experiments.e_prefix_caching` stores throughput and requests/s only), so it stays unmeasured here. For a later run, `--prefix-cache-metrics` reads vLLM `/metrics` Prometheus text (hit and query counters, optionally minus an earlier scrape, or a hit-rate gauge), and the online client also reads `usage.prompt_tokens_details.cached_tokens` when the server reports it. `--shared-prefix-tokens` sets an approximate shared-prefix length for a prefix-length sweep. If the metric is absent the hit rate is `null` with status `pending`.

The original full GPU campaign was not re-run for this publication. A later Kaggle GPU session repeated only the four headline 1.5B AWQ/fp16 offline cells; those raw cells are in [`repeats/kaggle-gpu-awq-headline/`](repeats/kaggle-gpu-awq-headline/). Model names are recorded. Immutable Hugging Face revision hashes are not, so a later upstream weight change is a different artifact. The CSV `commit` value `kaggle-v2` is a campaign label.

## 2. Results

### 2.1 Continuous batching

Qwen2.5-0.5B-Instruct, fp16, TP = 1. Source: `experiments.a_offline_batching.rows`.

| `max_num_seqs` | Requests | Generated tokens | Elapsed (s) | Generated tokens/s |
|---:|---:|---:|---:|---:|
| 1 | 32 | 4,096 | 28.345 | 144.5 |
| 8 | 128 | 16,384 | 16.054 | 1,020.5 |
| 32 | 128 | 16,384 | 6.032 | 2,716.2 |
| 128 | 128 | 16,384 | 3.196 | 5,126.4 |

`derived_observations` records 5,126.4 / 144.5 as 35.5×. The request count is 32 at `max_num_seqs=1` and 128 at `max_num_seqs=128`.

### 2.2 Online fp16 load

Qwen2.5-0.5B-Instruct, TP = 1, 128 output tokens. Source: `experiments.b_online_fp16_0.5B.levels`. The per-level request count is `max(16, 4 × concurrency)`.

| Concurrency | Requests | Output tokens/s | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) | End-to-end p50 / p95 (ms) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 140.9 | 39.02 / 45.2 | 6.85 / 7.24 | 904.57 / 923.89 | 0 |
| 4 | 16 | 530.5 | 74.06 / 77.32 | 7.0 / 7.46 | 962.29 / 973.02 | 0 |
| 16 | 64 | 1,658.0 | 95.69 / 99.53 | 8.9 / 9.47 | 1,233.93 / 1,237.56 | 0 |
| 32 | 128 | 2,535.8 | 147.69 / 164.44 | 11.26 / 12.64 | 1,605.94 / 1,633.39 | 0 |

From concurrency 1 to 32, output throughput goes from 140.9 to 2,535.8 tokens/s. The quotient of those two recorded rates rounds to 17.997×. Over the same step, p50 inter-token latency goes from 6.85 to 11.26 ms, and p95 time to first token goes from 45.2 to 164.44 ms.

### 2.3 AWQ versus fp16

Offline, TP = 1. Source: `experiments.c_quantization_offline`. Exact match is the 50-prompt probe and was run at `max_num_seqs=128` only.

| Model | `max_num_seqs` | fp16 tokens/s | AWQ tokens/s | AWQ / fp16 | fp16 / AWQ exact match |
|---|---:|---:|---:|---:|---:|
| 0.5B | 1 | 144.5 | 165.1 | 1.14× | not measured |
| 0.5B | 128 | 5,126.4 | 3,102.7 | 0.61× | 0.92 / 0.72 |
| 1.5B | 1 | 52.7 | 85.0 | 1.61× | not measured |
| 1.5B | 128 | 2,485.1 | 1,237.3 | 0.50× | 0.98 / 0.94 |

At `max_num_seqs=128`, logged weights are 0.9276 GiB (0.5B fp16) versus 0.4311 GiB (0.5B AWQ), and 2.8875 GiB (1.5B fp16) versus 1.1008 GiB (1.5B AWQ). KV blocks at that setting are 58,121 versus 60,958 (0.5B) and 20,105 versus 24,580 (1.5B). The same 50-prompt probe splits into arithmetic / format exact match: 0.5B fp16 0.92 / 0.92, 0.5B AWQ 0.56 / 0.88, 1.5B fp16 1.0 / 0.96, 1.5B AWQ 1.0 / 0.88.

### 2.4 Tensor parallelism

Qwen2.5-0.5B-Instruct, fp16, offline. Source: `experiments.d_tensor_parallel.offline`.

| `max_num_seqs` | TP = 1 tokens/s | TP = 2 tokens/s | TP = 2 / TP = 1 |
|---:|---:|---:|---:|
| 1 | 144.5 | 153.9 | 1.07× |
| 128 | 5,126.4 | 4,401.9 | 0.86× |

`derived_observations` records TP = 2 as faster at one sequence and slower at 128 sequences on this small model, over PCIe.

### 2.5 Prefix caching

Shared system prefix, Qwen2.5-0.5B-Instruct, 128 requests, 130,390 prompt tokens, 32 output tokens per request. Source: `experiments.e_prefix_caching`.

| Setting | Requests/s | Generated tokens/s |
|---|---:|---:|
| Off | 14.287 | 457.2 |
| On | 23.023 | 736.7 |

`derived_observations` records the request-rate ratio as 1.61×.

`results.json` also stores an online AWQ 0.5B grid and an online TP = 2 slice at concurrency 1 and 16 (`experiments.c_online_awq_0.5B`, `experiments.d_tensor_parallel.online_tp2`). Those cells stay in the JSON, with no summary ratio added here.

### 2.6 Kaggle GPU repeats of the headline 1.5B AWQ cells

A later Kaggle GPU session (`NvidiaTeslaT4`) recorded 2× Tesla T4, the same vLLM 0.6.6.post1 stack, and TP = 1. Source: [`repeats/kaggle-gpu-awq-headline/awq_headline_repeats.json`](repeats/kaggle-gpu-awq-headline/awq_headline_repeats.json). This session is a separate campaign from [`results.json`](results.json). Each of the four cells ran three times. `failures` is empty. Recorded wall time is 13.9 minutes (`total_runtime_min`).

| Repeat | fp16 mns=1 tok/s | AWQ mns=1 tok/s | AWQ / fp16 at 1 | fp16 mns=128 tok/s | AWQ mns=128 tok/s | AWQ / fp16 at 128 | fp16 / AWQ exact match at 128 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 62.5 | 90.5 | 1.45× | 2,589.0 | 1,294.6 | 0.50× | 0.98 / 0.94 |
| 2 | 58.6 | 88.8 | 1.52× | 2,569.2 | 1,303.2 | 0.51× | 0.98 / 0.94 |
| 3 | 58.5 | 89.0 | 1.52× | 2,579.7 | 1,304.7 | 0.51× | 0.98 / 0.94 |

The tokens/s and exact-match values are copied from the saved cells. Each ratio is the quotient of the two saved rates in that row, rounded to two decimals. These repeats do not replace the original 1.61× and 0.50× figures in §2.3.

## 3. Limits

The original campaign is one run per cell: no confidence interval and no multi-seed variance. The later Kaggle GPU repeats cover only the four 1.5B AWQ/fp16 offline cells, three times each. One Kaggle session on two T4 GPUs and small instruct models, on the V0 engine, with synthetic prompts and fixed output lengths. Online measurements share the VM with the server. Model revision hashes were not captured. The CSV is a normalized subset; the JSON holds failures, skips, and the raw cells. Schema tests do not validate GPU performance. These cells are not a customer-cluster capacity plan and not a production SLO. The same campaign does not support a claim about larger models, vision-language models, or multiple nodes.

[Protocol](PROTOCOL.md) · [Reading guide](BENCHMARK.md) · [Detailed inspection](docs/DEMO.md) · [MIT license](LICENSE)
