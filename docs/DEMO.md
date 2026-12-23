# Demo — vLLM T4 benchmark

Each original published cell is one run on small instruct models (Qwen2.5-0.5B and Qwen2.5-1.5B). These figures are exploratory: one measurement per cell, on these two model sizes. Later Kaggle GPU repeats of the four 1.5B AWQ/fp16 cells are saved separately and are not the original `results.json` run.

Inspect the published campaign. The source notebook, including the offline driver and streaming client, is [`notebooks/vllm-serving-benchmark-t4.ipynb`](../notebooks/vllm-serving-benchmark-t4.ipynb). Re-running GPU cells needs a matching Kaggle / 2×T4 environment and [`PROTOCOL.md`](../PROTOCOL.md).

## Prerequisites

- Inspection: Python and `pytest`; no GPU or model download
- Re-run: 2× Tesla T4, vLLM `0.6.6.post1`, isolated benchmark Python 3.12.3 (notebook kernel 3.13.16), and model weights; see [`PROTOCOL.md`](../PROTOCOL.md)

## Quick check

```bash
python -m pip install pytest
pytest -q tests/
```

**Expected:** tests pass.

## Read results

1. [`results.json`](../results.json) — original full campaign + `derived_observations`
2. [`repeats/kaggle-gpu-awq-headline/awq_headline_repeats.json`](../repeats/kaggle-gpu-awq-headline/awq_headline_repeats.json) — later Kaggle GPU repeats of the four 1.5B AWQ/fp16 cells
3. [`benchmark_results.csv`](../benchmark_results.csv) — flat rows from the original campaign
4. [`PROTOCOL.md`](../PROTOCOL.md) — hardware, engine, campaign shape

Quote tok/s, TTFT, and quality only from those files. The source notebook is [`notebooks/vllm-serving-benchmark-t4.ipynb`](../notebooks/vllm-serving-benchmark-t4.ipynb).

## Reproduction gaps

The source notebook is in the repository at [`notebooks/vllm-serving-benchmark-t4.ipynb`](../notebooks/vllm-serving-benchmark-t4.ipynb). It writes the offline driver and streaming client and generates the synthetic throughput prompts, so there is no separate saved prompt corpus. Warm-up is recorded in [`PROTOCOL.md`](../PROTOCOL.md) and in the notebook. Immutable Hugging Face model commit revisions were not captured. CSV `model_revision` holds model names and `commit` holds a campaign label, not a source revision.

## Limitations

- Original campaign: one run per configuration — exploratory
- Later Kaggle GPU repeats: three runs of the four 1.5B AWQ/fp16 cells only
- 2× Tesla T4 Kaggle session — not a customer-cluster SLO
- Do not extrapolate to larger VLMs or multi-node setups
