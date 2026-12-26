"""Streaming load generator for a running vLLM OpenAI-compatible server.

Extracted from ``notebooks/vllm-serving-benchmark-t4.ipynb`` (the cell that wrote
``/kaggle/working/online_client.py``).

Measures per-request TTFT, inter-token latency (ITL), time per output token
(TPOT) and end-to-end latency at several concurrency levels.

Arrival modes
-------------
* ``closed-loop`` (default, the recorded campaign): every request of a level is
  submitted at once and an ``asyncio.Semaphore(concurrency)`` keeps at most
  ``concurrency`` requests in flight. A new request starts only when one finishes.
* ``poisson`` (open loop, ``--request-rate``): request *i* is scheduled at a
  pre-computed arrival time (cumulative ``random.expovariate(rate)`` gaps from a
  seeded RNG) and is sent at that time regardless of how many requests are still
  in flight. No semaphore gates the send, so queueing shows up in TTFT.

Latency summaries report p50 / p95 / p99. The committed campaign JSON only has
p50 / p95; p99 is added for new runs only.
"""
import argparse
import asyncio
import json
import random
import statistics
import sys
import time

from offline_bench import (
    CSV_COLUMNS,
    make_prompts,
    prefix_cache_hit_rate,
    prefix_cache_hit_rate_from_usage,
    shared_prefix_text,
)

PERCENTILES = (0.5, 0.95, 0.99)


def pct(xs, q):
    """Linear-interpolated percentile (same definition as the recorded campaign)."""
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo), 2)


def summarize_ms(xs, with_mean=False):
    out = {"p50": pct(xs, .5), "p95": pct(xs, .95), "p99": pct(xs, .99)}
    if with_mean:
        out["mean"] = round(statistics.mean(xs), 2) if xs else None
    return out


def poisson_arrival_offsets(n, rate, seed):
    """Open-loop arrival offsets in seconds: offset[0] = 0, then cumulative Exp(rate) gaps.

    Deterministic for a given (n, rate, seed). Independent of any concurrency limit.
    """
    if rate is None or rate <= 0:
        raise ValueError("request rate must be > 0")
    rng = random.Random(seed)
    offsets = []
    t = 0.0
    for _ in range(n):
        offsets.append(t)
        t += rng.expovariate(rate)
    return offsets


def build_messages(prompt, system=None):
    return ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}]


async def one_request(client, url, model, prompt, max_tokens, system=None):
    payload = {
        "model": model, "messages": build_messages(prompt, system),
        "max_tokens": max_tokens, "temperature": 0, "stream": True,
        "ignore_eos": True, "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    first = last = None
    itls, chunks, usage_tokens, usage = [], 0, None, None
    async with client.stream("POST", url, json=payload) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data.strip() == "[DONE]":
                break
            j = json.loads(data)
            if j.get("usage"):
                usage = j["usage"]
                usage_tokens = usage.get("completion_tokens")
            ch = j.get("choices") or []
            if ch and ch[0].get("delta", {}).get("content"):
                now = time.perf_counter()
                if first is None:
                    first = now
                else:
                    itls.append(now - last)
                last = now
                chunks += 1
    end = time.perf_counter()
    tokens = usage_tokens or chunks
    if first is None:
        first = end
    return {"ttft": first - t0, "e2e": end - t0, "itls": itls, "tokens": tokens,
            "tpot": (end - first) / max(tokens - 1, 1), "usage": usage,
            "sent_at": t0}


class _Tracker:
    def __init__(self):
        self.in_flight = 0
        self.peak = 0
        self.starts = []

    def enter(self):
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        self.starts.append(time.perf_counter())

    def leave(self):
        self.in_flight -= 1


async def _closed_loop(request_fn, prompts, concurrency, system, tracker):
    sem = asyncio.Semaphore(concurrency)

    async def guarded(pr):
        async with sem:
            tracker.enter()
            try:
                return await request_fn(pr, system)
            except Exception as e:  # noqa: BLE001
                return {"error": repr(e)}
            finally:
                tracker.leave()

    return await asyncio.gather(*(guarded(pr) for pr in prompts))


async def _poisson(request_fn, prompts, offsets, system, tracker):
    t0 = time.perf_counter()

    async def scheduled(pr, offset):
        target = t0 + offset
        delay = target - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        sent = time.perf_counter()
        tracker.enter()
        try:
            res = await request_fn(pr, system)
        except Exception as e:  # noqa: BLE001
            res = {"error": repr(e)}
        finally:
            tracker.leave()
        res["scheduled_offset_s"] = offset
        res["arrival_lag_s"] = max(0.0, sent - target)
        return res

    # Every request is its own task; nothing waits on a concurrency slot.
    return await asyncio.gather(*(scheduled(pr, off) for pr, off in zip(prompts, offsets)))


def _http_request_fn(client, url, model, max_tokens):
    async def request_fn(prompt, system):
        return await one_request(client, url, model, prompt, max_tokens, system)
    return request_fn


async def run_level(url, model, concurrency, n_requests, max_tokens, *, arrival_mode="closed-loop",
                    request_rate=None, arrival_seed=0, system=None, request_fn=None, warmup=True,
                    client_factory=None):
    """Run one load level. ``request_fn(prompt, system)`` can be injected for CPU tests."""
    if arrival_mode not in ("closed-loop", "poisson"):
        raise ValueError(f"unknown arrival mode {arrival_mode!r}")
    if arrival_mode == "poisson" and (request_rate is None or request_rate <= 0):
        raise ValueError("poisson arrival mode requires --request-rate > 0")
    prompt_seed = concurrency if arrival_mode == "closed-loop" else arrival_seed
    prompts = make_prompts(n_requests, seed=prompt_seed)
    tracker = _Tracker()

    async def _run(fn):
        if warmup:
            try:
                await fn("Say hello.", None)
            except Exception:  # noqa: BLE001
                pass
        t0 = time.perf_counter()
        if arrival_mode == "closed-loop":
            rs = await _closed_loop(fn, prompts, concurrency, system, tracker)
        else:
            offsets = poisson_arrival_offsets(n_requests, request_rate, arrival_seed)
            rs = await _poisson(fn, prompts, offsets, system, tracker)
        return rs, time.perf_counter() - t0

    if request_fn is None:
        import httpx  # lazy: CPU unit tests do not need httpx

        limit = concurrency if arrival_mode == "closed-loop" else max(n_requests, concurrency)
        limits = httpx.Limits(max_connections=limit + 4, max_keepalive_connections=limit + 4)
        factory = client_factory or (lambda: httpx.AsyncClient(timeout=None, limits=limits))
        async with factory() as client:
            rs, wall = await _run(_http_request_fn(client, url, model, max_tokens))
    else:
        rs, wall = await _run(request_fn)

    return summarize_level(rs, wall, concurrency, n_requests, arrival_mode, request_rate,
                           arrival_seed, tracker)


def summarize_level(rs, wall, concurrency, n_requests, arrival_mode, request_rate, arrival_seed, tracker):
    ok = [r for r in rs if "error" not in r]

    def ms(xs):
        return [round(x * 1000, 2) for x in xs]

    ttft = ms([r["ttft"] for r in ok])
    e2e = ms([r["e2e"] for r in ok])
    tpot = ms([r["tpot"] for r in ok])
    itl = ms([x for r in ok for x in r["itls"]])
    out_tokens = sum(r["tokens"] for r in ok)
    level = {
        "concurrency": concurrency if arrival_mode == "closed-loop" else None,
        "num_requests": n_requests, "errors": len(rs) - len(ok),
        "wall_seconds": round(wall, 3), "output_tokens": out_tokens,
        "output_tokens_per_s": round(out_tokens / wall, 1) if wall > 0 else None,
        "requests_per_s": round(len(ok) / wall, 3) if wall > 0 else None,
        "ttft_ms": summarize_ms(ttft, with_mean=True),
        "itl_ms": summarize_ms(itl),
        "tpot_ms": summarize_ms(tpot),
        "e2e_ms": summarize_ms(e2e),
        "first_error": next((r["error"] for r in rs if "error" in r), None),
        "arrival_mode": arrival_mode,
        "peak_in_flight": tracker.peak,
    }
    if arrival_mode == "closed-loop":
        level["concurrency"] = concurrency
    else:
        level["concurrency"] = None
        level["request_rate"] = request_rate
        level["arrival_seed"] = arrival_seed
        lags = ms([r["arrival_lag_s"] for r in rs if "arrival_lag_s" in r])
        level["arrival_lag_ms"] = summarize_ms(lags)
        # Latency counted from the scheduled arrival (includes client-side delay).
        level["ttft_from_schedule_ms"] = summarize_ms(
            ms([r["ttft"] + r.get("arrival_lag_s", 0.0) for r in ok]))
    usages = [r.get("usage") for r in ok]
    if any(isinstance(u, dict) and isinstance(u.get("prompt_tokens_details"), dict)
           and u["prompt_tokens_details"].get("cached_tokens") is not None for u in usages):
        level["prefix_cache_from_usage"] = prefix_cache_hit_rate_from_usage(usages)
    return level


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def build_parser():
    p = argparse.ArgumentParser(
        description="Streaming load generator for a vLLM OpenAI-compatible server. "
                    "Default is the recorded closed-loop concurrency grid; "
                    "--arrival-mode poisson --request-rate R runs an open-loop Poisson load.")
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--levels", default="1,4,16,32",
                   help="closed-loop concurrency levels (ignored in poisson mode)")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--out", required=True)
    p.add_argument("--arrival-mode", choices=["closed-loop", "poisson"], default="closed-loop")
    p.add_argument("--request-rate", default=None,
                   help="poisson mode: offered requests/s, one level or a comma grid (e.g. 1,2,4,8)")
    p.add_argument("--arrival-seed", type=int, default=0)
    p.add_argument("--num-requests", type=int, default=None,
                   help="requests per level (default: max(16, 4 x concurrency) closed-loop, 64 poisson)")
    p.add_argument("--shared-prefix", action="store_true")
    p.add_argument("--shared-prefix-tokens", type=int, default=None,
                   help="approximate shared system-prefix length in words (implies --shared-prefix)")
    p.add_argument("--prefix-cache-metrics", default=None,
                   help="vLLM /metrics Prometheus text file scraped after the run")
    p.add_argument("--prefix-cache-metrics-before", default=None,
                   help="optional /metrics scrape taken before the run (counter delta)")
    p.add_argument("--csv-out", default=None,
                   help="also write one row per level with the benchmark_results.csv columns")
    return p


def write_levels_csv(doc, path):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for lv in doc["levels"]:
            mode = lv.get("arrival_mode", "closed-loop")
            label = f"c{lv['concurrency']}" if mode == "closed-loop" else f"poisson_r{lv['request_rate']}"
            w.writerow({
                "run_id": f"online_{label}", "commit": "", "image_digest": "",
                "model_revision": doc["model"], "gpu": "", "input_tokens": "",
                "output_tokens": doc["max_tokens"],
                "concurrency": "" if lv["concurrency"] is None else lv["concurrency"],
                "ttft_p95_ms": lv["ttft_ms"]["p95"], "e2e_p95_ms": lv["e2e_ms"]["p95"],
                "tokens_per_second": lv["output_tokens_per_s"],
                "error_rate": round(lv["errors"] / lv["num_requests"], 4) if lv["num_requests"] else "",
                "quality_score": "",
                "notes": f"online serving; arrival_mode={mode}",
            })


def main(argv=None):
    parser = build_parser()
    a = parser.parse_args(argv)
    url = f"http://127.0.0.1:{a.port}/v1/chat/completions"
    use_prefix = a.shared_prefix or a.shared_prefix_tokens is not None
    system = shared_prefix_text(a.shared_prefix_tokens) if use_prefix else None
    results = []
    if a.arrival_mode == "closed-loop":
        for c in [int(x) for x in a.levels.split(",")]:
            n = a.num_requests if a.num_requests is not None else max(16, 4 * c)
            r = asyncio.run(run_level(url, a.model, c, n, a.max_tokens, system=system))
            print(json.dumps({k: r[k] for k in ("concurrency", "output_tokens_per_s", "ttft_ms", "itl_ms", "errors")}))
            results.append(r)
    else:
        if not a.request_rate:
            parser.error("--arrival-mode poisson requires --request-rate")
        n = a.num_requests if a.num_requests is not None else 64
        for rate in [float(x) for x in a.request_rate.split(",")]:
            r = asyncio.run(run_level(url, a.model, 0, n, a.max_tokens, arrival_mode="poisson",
                                      request_rate=rate, arrival_seed=a.arrival_seed, system=system))
            print(json.dumps({k: r[k] for k in ("request_rate", "output_tokens_per_s", "ttft_ms", "itl_ms", "errors")}))
            results.append(r)
    doc = {"model": a.model, "max_tokens": a.max_tokens, "levels": results}
    if a.arrival_mode != "closed-loop":
        doc["arrival_mode"] = a.arrival_mode
    if a.prefix_cache_metrics:
        before = _read(a.prefix_cache_metrics_before) if a.prefix_cache_metrics_before else None
        doc["prefix_cache"] = prefix_cache_hit_rate(_read(a.prefix_cache_metrics), before)
    elif use_prefix:
        doc["prefix_cache"] = {"hit_rate": None, "status": "pending", "source": None}
    if use_prefix:
        doc["shared_prefix_tokens_requested"] = a.shared_prefix_tokens
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=2)
    if a.csv_out:
        write_levels_csv(doc, a.csv_out)
    return doc


if __name__ == "__main__":
    main()
    sys.exit(0)
