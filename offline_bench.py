"""Offline throughput / quality benchmark for one vLLM engine config.

Extracted from ``notebooks/vllm-serving-benchmark-t4.ipynb`` (the cell that wrote
``/kaggle/working/offline_bench.py``). The GPU path is unchanged: same prompts,
same warm-up, same sampling parameters and the same JSON keys as the committed
offline cells in ``results.json``.

Runs in its own process so GPU memory is fully released between configs.
Writes a single JSON object to --out.

CPU-only additions (never used by the recorded campaign):
  --dry-run                 deterministic mock engine, no GPU / vLLM / torch needed
  --shared-prefix-tokens N  sweep the shared system-prefix length (approximate tokens)
  --prefix-cache-metrics    attach prefix-cache hit rate parsed from vLLM /metrics text
  --csv-out                 also write one flat row with the benchmark_results.csv columns
"""
import argparse
import csv
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request

os.environ.setdefault("VLLM_USE_V1", "0")

TOPICS = [
    "cache invalidation", "backpressure in message queues", "B-tree indexing",
    "consistent hashing", "rate limiting with token buckets", "database connection pooling",
    "idempotent API design", "retry with exponential backoff", "memory fragmentation",
    "lock-free queues", "write-ahead logging", "vector clocks", "circuit breakers",
    "blue-green deployments", "garbage collection pauses", "TCP congestion control",
    "bloom filters", "leader election", "schema migrations", "load shedding",
    "CPU cache locality", "profiling a slow service", "observability with traces",
    "unit vs integration tests", "floating point rounding errors", "thread pools",
    "event sourcing", "sharding a relational database", "zero-downtime upgrades",
    "numerical stability in softmax", "mixed precision training", "KV caches in transformers",
]
CONTEXTS = [
    "a high-traffic web backend", "an embedded control system", "a data pipeline",
    "a mobile app", "a batch analytics job", "a real-time trading system",
    "a machine learning serving stack", "a distributed key-value store",
]

# Keys written by the notebook's offline_bench.py, in order (results.json offline cells
# add tag / log hints / wall_including_startup_s afterwards, in the notebook).
OFFLINE_RESULT_KEYS = [
    "config", "load_seconds", "num_requests", "prompt_tokens", "generated_tokens",
    "elapsed_seconds", "generated_tokens_per_s", "total_tokens_per_s", "requests_per_s",
    "num_gpu_kv_blocks", "torch_max_memory_allocated_gib_gpu0", "nvidia_smi_after_run",
]
QUALITY_KEYS = ["n", "exact_match", "arith_exact_match", "format_exact_match", "details"]
CSV_COLUMNS = [
    "run_id", "commit", "image_digest", "model_revision", "gpu", "input_tokens",
    "output_tokens", "concurrency", "ttft_p95_ms", "e2e_p95_ms", "tokens_per_second",
    "error_rate", "quality_score", "notes",
]


def make_prompts(n, seed=0):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        topic, ctx = rng.choice(TOPICS), rng.choice(CONTEXTS)
        k = rng.randint(3, 6)
        out.append(
            f"Explain {topic} in the context of {ctx}. "
            f"Give {k} concrete, practical points and one common pitfall."
        )
    return out


def long_system_prompt():
    rules = []
    for i in range(1, 31):
        t = TOPICS[i % len(TOPICS)]
        c = CONTEXTS[i % len(CONTEXTS)]
        rules.append(
            f"Rule {i}: when the question touches {t} in {c}, state assumptions first, "
            f"prefer measurable claims, and mention one failure mode."
        )
    return "You are a careful senior engineer reviewing design questions.\n" + "\n".join(rules)


def shared_prefix_text(target_tokens=None):
    """Shared system prefix. ``None`` returns the recorded 30-rule prefix unchanged.

    With a target, the prefix is grown (extra numbered rules) or trimmed (whole rules,
    then words) so that its whitespace-word count is close to ``target_tokens``.
    This is an approximation in words; the exact token count depends on the tokenizer
    and is recorded as ``prompt_tokens`` by a real run.
    """
    base = long_system_prompt()
    if target_tokens is None:
        return base
    if target_tokens < 0:
        raise ValueError("shared prefix tokens must be >= 0")
    lines = base.split("\n")
    if target_tokens <= len(base.split()):
        while len(lines) > 1 and len("\n".join(lines[:-1]).split()) >= target_tokens:
            lines = lines[:-1]
        text = "\n".join(lines)
        if len(text.split()) > target_tokens:
            text = " ".join(text.split()[:target_tokens])
        return text
    i = 31
    while len("\n".join(lines).split()) < target_tokens:
        t = TOPICS[i % len(TOPICS)]
        c = CONTEXTS[i % len(CONTEXTS)]
        lines.append(
            f"Rule {i}: when the question touches {t} in {c}, state assumptions first, "
            f"prefer measurable claims, and mention one failure mode."
        )
        i += 1
    text = "\n".join(lines)
    if len(text.split()) > target_tokens:
        text = " ".join(text.split()[:target_tokens])
    return text


def quality_set(seed=1234):
    rng = random.Random(seed)
    items = []
    for _ in range(25):
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        items.append((f"What is {a} + {b}? Reply with only the number.", str(a + b), "int"))
    words = ["engine", "valve", "sensor", "gearbox", "turbine", "rotor", "filter", "bearing",
             "piston", "nozzle", "spring", "cable", "switch", "relay", "motor", "pump",
             "shaft", "clutch", "brake", "wheel", "flange", "gasket", "bolt", "frame", "hinge"]
    for w in words:
        items.append((f"Reply with only the word '{w}' in uppercase letters, nothing else.",
                      w.upper(), "word"))
    return items


def score(text, gold, kind):
    if kind == "int":
        m = re.search(r"-?\d+", text)
        return m is not None and m.group(0) == gold
    m = re.search(r"[A-Za-z]+", text)
    return m is not None and m.group(0) == gold


def nvidia_smi_mem():
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        return [{"gpu": int(r.split(",")[0]), "used_mib": int(r.split(",")[1]),
                 "total_mib": int(r.split(",")[2])} for r in q]
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


# --------------------------------------------------------------------------- #
# Prefix-cache hit rate (P2). Pure parsing; no live server required.
# --------------------------------------------------------------------------- #

_PROM_LINE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>[-+0-9.eEnaNIf]+)"
)

# Counter pairs (hits, queries). Names differ across vLLM releases.
_COUNTER_PAIRS = [
    ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"),
    ("vllm:prefix_cache_hits", "vllm:prefix_cache_queries"),
    ("vllm:gpu_prefix_cache_hits_total", "vllm:gpu_prefix_cache_queries_total"),
    ("vllm:gpu_prefix_cache_hits", "vllm:gpu_prefix_cache_queries"),
]
_RATE_GAUGES = [
    "vllm:gpu_prefix_cache_hit_rate",
    "vllm:cpu_prefix_cache_hit_rate",
    "vllm:prefix_cache_hit_rate",
]


def parse_prometheus_text(text):
    """Return {metric_name: summed_value} from Prometheus exposition text."""
    out = {}
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE.match(line)
        if not m:
            continue
        try:
            val = float(m.group("value"))
        except ValueError:
            continue
        out[m.group("name")] = out.get(m.group("name"), 0.0) + val
    return out


def prefix_cache_hit_rate(metrics_text, before_text=None):
    """Prefix-cache hit rate from vLLM ``/metrics`` Prometheus text.

    Prefers counter deltas (hits / queries), optionally against an earlier scrape
    taken before the measured run. Falls back to a hit-rate gauge. ``hit_rate`` is
    ``None`` with ``status='pending'`` when the text carries no prefix-cache metric,
    so an unmeasured rate is never invented.
    """
    after = parse_prometheus_text(metrics_text)
    before = parse_prometheus_text(before_text) if before_text else {}
    for hits_name, queries_name in _COUNTER_PAIRS:
        if hits_name in after and queries_name in after:
            hits = after[hits_name] - before.get(hits_name, 0.0)
            queries = after[queries_name] - before.get(queries_name, 0.0)
            rate = round(hits / queries, 4) if queries > 0 else None
            return {
                "hit_rate": rate,
                "hits": hits,
                "queries": queries,
                "source": "prometheus_counters",
                "metric": f"{hits_name}/{queries_name}",
                "delta_from_before": bool(before_text),
                "status": "measured" if rate is not None else "pending",
            }
    for gauge in _RATE_GAUGES:
        if gauge in after:
            return {
                "hit_rate": round(after[gauge], 4),
                "hits": None,
                "queries": None,
                "source": "prometheus_gauge",
                "metric": gauge,
                "delta_from_before": False,
                "status": "measured",
            }
    return {
        "hit_rate": None, "hits": None, "queries": None, "source": None, "metric": None,
        "delta_from_before": bool(before_text), "status": "pending",
    }


def prefix_cache_hit_rate_from_usage(usages):
    """Hit rate from per-request OpenAI ``usage`` objects.

    Uses ``prompt_tokens_details.cached_tokens`` when the server reports it:
    sum(cached_tokens) / sum(prompt_tokens). If no request reports the field the
    hit rate is ``None`` (pending).
    """
    cached = prompt = 0
    missing = 0
    seen = 0
    for u in usages:
        details = u.get("prompt_tokens_details") if isinstance(u, dict) else None
        c = details.get("cached_tokens") if isinstance(details, dict) else None
        if c is None:
            missing += 1
            continue
        seen += 1
        cached += int(c)
        prompt += int(u.get("prompt_tokens") or 0)
    rate = round(cached / prompt, 4) if seen and prompt > 0 else None
    return {
        "hit_rate": rate,
        "cached_tokens": cached if seen else None,
        "prompt_tokens": prompt if seen else None,
        "requests_with_cached_tokens": seen,
        "requests_without_cached_tokens": missing,
        "source": "usage.prompt_tokens_details.cached_tokens",
        "status": "measured" if rate is not None else "pending",
    }


def _read_metrics_source(src):
    if src.startswith("http://") or src.startswith("https://"):
        with urllib.request.urlopen(src, timeout=30) as r:  # noqa: S310
            return r.read().decode("utf-8", "replace")
    with open(src, encoding="utf-8") as f:
        return f.read()


def attach_prefix_cache(res, a, mock_metrics=None):
    """Attach a ``prefix_cache`` block when prefix options were requested."""
    wanted = a.prefix_cache_metrics or a.shared_prefix_tokens is not None or mock_metrics is not None
    if not wanted:
        return res
    block = {"shared_prefix_tokens_requested": a.shared_prefix_tokens,
             "prefix_caching": bool(a.prefix_caching)}
    if a.prefix_cache_metrics:
        before = _read_metrics_source(a.prefix_cache_metrics_before) if a.prefix_cache_metrics_before else None
        block.update(prefix_cache_hit_rate(_read_metrics_source(a.prefix_cache_metrics), before))
        block["mock"] = False
    elif mock_metrics is not None:
        block.update(prefix_cache_hit_rate(mock_metrics))
        block["mock"] = True
    else:
        block.update({"hit_rate": None, "hits": None, "queries": None, "source": None,
                      "metric": None, "status": "pending", "mock": False})
    res["prefix_cache"] = block
    return res


def write_csv_row(res, path, run_id=None):
    cfg = res["config"]
    q = (res.get("quality") or {}).get("exact_match")
    model = cfg["model"]
    if cfg.get("quantization") == "awq" and not model.endswith("-AWQ"):
        model += "-AWQ"
    row = {
        "run_id": run_id or os.path.splitext(os.path.basename(cfg.get("out") or "offline"))[0],
        "commit": "",
        "image_digest": "",
        "model_revision": model,
        "gpu": "",
        "input_tokens": "" if res.get("prompt_tokens") is None else res["prompt_tokens"],
        "output_tokens": cfg["max_tokens"],
        "concurrency": cfg["max_num_seqs"],
        "ttft_p95_ms": "",
        "e2e_p95_ms": "",
        "tokens_per_second": "" if res.get("generated_tokens_per_s") is None else res["generated_tokens_per_s"],
        "error_rate": 0,
        "quality_score": "" if q is None else q,
        "notes": "dry-run mock; not a measurement" if res.get("dry_run") else "offline Throughput",
    }
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerow(row)


# --------------------------------------------------------------------------- #
# Deterministic CPU mock engine for --dry-run
# --------------------------------------------------------------------------- #

class _MockTokenizer:
    """Regex tokenizer with a fixed chat wrapper."""

    _TOK = re.compile(r"<\|[^|]*\|>|\w+|[^\w\s]")

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs]
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def split(self, text):
        return self._TOK.findall(text)


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class MockLLM:
    """Deterministic stand-in for ``vllm.LLM`` used only by ``--dry-run``.

    When prefix caching is enabled it emulates block-level prefix reuse (block size
    16 tokens) so the prefix-cache plumbing can be exercised on CPU. Its counters
    are mock values, not measurements.
    """

    block_size = 16

    def __init__(self, prefix_caching=False):
        self.tok = _MockTokenizer()
        self.prefix_caching = prefix_caching
        self.cached_blocks = set()
        self.prefix_queries = 0
        self.prefix_hits = 0
        self.llm_engine = _Obj(cache_config=_Obj(num_gpu_blocks=None))

    def get_tokenizer(self):
        return self.tok

    def generate(self, prompts, sp, use_tqdm=False):
        outs = []
        for p in prompts:
            ids = self.tok.split(p)
            if self.prefix_caching:
                for b in range(len(ids) // self.block_size):
                    key = tuple(ids[: (b + 1) * self.block_size])
                    self.prefix_queries += self.block_size
                    if key in self.cached_blocks:
                        self.prefix_hits += self.block_size
                    else:
                        self.cached_blocks.add(key)
            n_out = sp.max_tokens
            text = " ".join(["mock"] * n_out)
            if not getattr(sp, "ignore_eos", False):
                m = re.search(r"What is (\d+) \+ (\d+)\?", p)
                w = re.search(r"word '([A-Za-z]+)' in uppercase", p)
                if m:
                    text = str(int(m.group(1)) + int(m.group(2)))
                elif w:
                    text = w.group(1).upper()
            outs.append(_Obj(prompt_token_ids=list(range(len(ids))),
                             outputs=[_Obj(token_ids=list(range(n_out)), text=text)]))
        return outs

    def metrics_text(self):
        return (
            "# HELP vllm:prefix_cache_queries_total Prefix cache queries.\n"
            "# TYPE vllm:prefix_cache_queries_total counter\n"
            f"vllm:prefix_cache_queries_total{{model_name=\"mock\"}} {self.prefix_queries}\n"
            "# HELP vllm:prefix_cache_hits_total Prefix cache hits.\n"
            "# TYPE vllm:prefix_cache_hits_total counter\n"
            f"vllm:prefix_cache_hits_total{{model_name=\"mock\"}} {self.prefix_hits}\n"
        )


class _SP:
    def __init__(self, temperature=0, max_tokens=16, ignore_eos=False):
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.ignore_eos = ignore_eos


def build_parser():
    p = argparse.ArgumentParser(
        description="Offline vLLM throughput / quality benchmark for one engine config. "
                    "Use --dry-run for a deterministic CPU mock run.")
    p.add_argument("--model", required=True)
    p.add_argument("--quantization", default=None)
    p.add_argument("--dtype", default="half")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--num-prompts", type=int, default=128)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--gpu-mem", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--prefix-caching", action="store_true")
    p.add_argument("--shared-prefix", action="store_true")
    p.add_argument("--quality", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--shared-prefix-tokens", type=int, default=None,
                   help="approximate shared system-prefix length in words (implies --shared-prefix)")
    p.add_argument("--prefix-cache-metrics", default=None,
                   help="vLLM /metrics Prometheus text file or URL scraped after the run")
    p.add_argument("--prefix-cache-metrics-before", default=None,
                   help="optional /metrics scrape taken before the run (counter delta)")
    p.add_argument("--dry-run", action="store_true",
                   help="CPU mock engine: deterministic, no timing, throughput fields are null")
    p.add_argument("--csv-out", default=None,
                   help="also write one row with the benchmark_results.csv columns")
    return p


def _fmt_factory(tok):
    def fmt(user, system=None):
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": user}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return fmt


def _quality_block(items, qouts):
    details = []
    for (q, gold, kind), o in zip(items, qouts):
        text = o.outputs[0].text.strip()
        details.append({"prompt": q, "gold": gold, "output": text[:60],
                        "correct": score(text, gold, kind)})
    return {
        "n": len(details),
        "exact_match": round(sum(d["correct"] for d in details) / len(details), 3),
        "arith_exact_match": round(sum(d["correct"] for d in details[:25]) / 25, 3),
        "format_exact_match": round(sum(d["correct"] for d in details[25:]) / 25, 3),
        "details": details,
    }


def run_dry(a):
    llm = MockLLM(prefix_caching=a.prefix_caching)
    fmt = _fmt_factory(llm.get_tokenizer())
    use_prefix = a.shared_prefix or a.shared_prefix_tokens is not None
    system = shared_prefix_text(a.shared_prefix_tokens) if use_prefix else None
    prompts = [fmt(u, system) for u in make_prompts(a.num_prompts)]
    llm.generate([fmt("Say hello.")], _SP(temperature=0, max_tokens=8), use_tqdm=False)
    outs = llm.generate(prompts, _SP(temperature=0, max_tokens=a.max_tokens, ignore_eos=True), use_tqdm=False)
    res = {
        "config": vars(a),
        "load_seconds": None,
        "num_requests": len(prompts),
        "prompt_tokens": sum(len(o.prompt_token_ids) for o in outs),
        "generated_tokens": sum(len(o.outputs[0].token_ids) for o in outs),
        "elapsed_seconds": None,
        "generated_tokens_per_s": None,
        "total_tokens_per_s": None,
        "requests_per_s": None,
        "num_gpu_kv_blocks": None,
        "torch_max_memory_allocated_gib_gpu0": None,
        "nvidia_smi_after_run": None,
    }
    if a.quality:
        items = quality_set()
        qouts = llm.generate([fmt(q) for q, _, _ in items], _SP(temperature=0, max_tokens=16), use_tqdm=False)
        res["quality"] = _quality_block(items, qouts)
    res["dry_run"] = True
    res["dry_run_note"] = "deterministic CPU mock; token counts are mock counts, timing fields are null"
    mock = llm.metrics_text() if (a.prefix_caching or use_prefix) else None
    attach_prefix_cache(res, a, mock_metrics=mock)
    return res


def run_gpu(a):
    import torch
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm = LLM(
        model=a.model, dtype=a.dtype, quantization=a.quantization,
        tensor_parallel_size=a.tp, max_num_seqs=a.max_num_seqs,
        gpu_memory_utilization=a.gpu_mem, max_model_len=a.max_model_len,
        enable_prefix_caching=a.prefix_caching, disable_custom_all_reduce=True, seed=0,
    )
    load_s = time.perf_counter() - t0
    fmt = _fmt_factory(llm.get_tokenizer())

    use_prefix = a.shared_prefix or a.shared_prefix_tokens is not None
    system = shared_prefix_text(a.shared_prefix_tokens) if use_prefix else None
    prompts = [fmt(u, system) for u in make_prompts(a.num_prompts)]

    llm.generate([fmt("Say hello.")], SamplingParams(temperature=0, max_tokens=8), use_tqdm=False)

    sp = SamplingParams(temperature=0, max_tokens=a.max_tokens, ignore_eos=True)
    t1 = time.perf_counter()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    elapsed = time.perf_counter() - t1
    gen_tokens = sum(len(o.outputs[0].token_ids) for o in outs)
    prompt_tokens = sum(len(o.prompt_token_ids) for o in outs)

    res = {
        "config": vars(a),
        "load_seconds": round(load_s, 2),
        "num_requests": len(prompts),
        "prompt_tokens": prompt_tokens,
        "generated_tokens": gen_tokens,
        "elapsed_seconds": round(elapsed, 3),
        "generated_tokens_per_s": round(gen_tokens / elapsed, 1),
        "total_tokens_per_s": round((gen_tokens + prompt_tokens) / elapsed, 1),
        "requests_per_s": round(len(prompts) / elapsed, 3),
        "num_gpu_kv_blocks": getattr(llm.llm_engine.cache_config, "num_gpu_blocks", None),
        "torch_max_memory_allocated_gib_gpu0": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "nvidia_smi_after_run": nvidia_smi_mem(),
    }

    if a.quality:
        items = quality_set()
        qouts = llm.generate([fmt(q) for q, _, _ in items],
                             SamplingParams(temperature=0, max_tokens=16), use_tqdm=False)
        res["quality"] = _quality_block(items, qouts)
    attach_prefix_cache(res, a)
    return res


def main(argv=None):
    parser = build_parser()
    a = parser.parse_args(argv)
    if a.shared_prefix_tokens is not None and a.shared_prefix_tokens < 0:
        parser.error("--shared-prefix-tokens must be >= 0")
    if a.prefix_cache_metrics_before and not a.prefix_cache_metrics:
        parser.error("--prefix-cache-metrics-before requires --prefix-cache-metrics")
    res = run_dry(a) if a.dry_run else run_gpu(a)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    if a.csv_out:
        write_csv_row(res, a.csv_out)
    print(json.dumps({k: v for k, v in res.items() if k != "quality"}))
    return res


if __name__ == "__main__":
    main()
    sys.exit(0)
