"""Arrival-mode tests for online_client.py (CPU only, injected request function)."""

from __future__ import annotations

import asyncio
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import online_client as oc  # noqa: E402


def _mock(service_s: float, record: list | None = None):
    async def request_fn(prompt, system):
        t0 = __import__("time").perf_counter()
        await asyncio.sleep(service_s)
        if record is not None:
            record.append((prompt, system))
        return {"ttft": 0.001, "e2e": service_s, "itls": [0.001, 0.001], "tokens": 4,
                "tpot": service_s / 3, "usage": None, "sent_at": t0}
    return request_fn


def test_poisson_offsets_are_deterministic_and_match_expovariate():
    a = oc.poisson_arrival_offsets(50, 4.0, seed=7)
    b = oc.poisson_arrival_offsets(50, 4.0, seed=7)
    c = oc.poisson_arrival_offsets(50, 4.0, seed=8)
    assert a == b
    assert a != c
    assert a[0] == 0.0
    assert all(y >= x for x, y in zip(a, a[1:]))
    rng = random.Random(7)
    t = 0.0
    expected = []
    for _ in range(50):
        expected.append(t)
        t += rng.expovariate(4.0)
    assert a == expected


def test_poisson_interarrival_mean_is_close_to_inverse_rate():
    offs = oc.poisson_arrival_offsets(20000, 5.0, seed=1)
    gaps = [y - x for x, y in zip(offs, offs[1:])]
    assert abs(statistics.mean(gaps) - 0.2) < 0.01


def test_poisson_offsets_reject_non_positive_rate():
    for bad in (0, -1, None):
        try:
            oc.poisson_arrival_offsets(3, bad, 0)
        except ValueError:
            pass
        else:
            raise AssertionError(f"rate {bad!r} accepted")


def test_closed_loop_caps_in_flight_at_concurrency():
    level = asyncio.run(oc.run_level("", "m", 3, 12, 8, request_fn=_mock(0.02), warmup=False))
    assert level["arrival_mode"] == "closed-loop"
    assert level["concurrency"] == 3
    assert level["peak_in_flight"] == 3
    assert level["errors"] == 0
    assert level["num_requests"] == 12


def test_poisson_is_open_loop_and_not_capped_by_concurrency():
    # Offered load well above what one request's service time can absorb:
    # an open loop must let in-flight requests exceed the closed-loop cap.
    level = asyncio.run(oc.run_level(
        "", "m", 1, 20, 8, arrival_mode="poisson", request_rate=200.0, arrival_seed=3,
        request_fn=_mock(0.15), warmup=False))
    assert level["arrival_mode"] == "poisson"
    assert level["concurrency"] is None
    assert level["request_rate"] == 200.0
    assert level["peak_in_flight"] > 1
    assert level["errors"] == 0
    assert "arrival_lag_ms" in level


def test_poisson_send_times_follow_schedule():
    starts = []

    async def request_fn(prompt, system):
        starts.append(__import__("time").perf_counter())
        await asyncio.sleep(0.05)
        return {"ttft": 0.001, "e2e": 0.05, "itls": [], "tokens": 2, "tpot": 0.05, "usage": None}

    rate, n, seed = 20.0, 10, 11
    level = asyncio.run(oc.run_level("", "m", 1, n, 8, arrival_mode="poisson", request_rate=rate,
                                     arrival_seed=seed, request_fn=request_fn, warmup=False))
    offs = oc.poisson_arrival_offsets(n, rate, seed)
    base = starts[0] - offs[0]
    observed = [s - base for s in starts]
    # Sends happen at the scheduled time (small scheduler tolerance), even while earlier
    # requests are still running.
    assert max(abs(o - e) for o, e in zip(observed, offs)) < 0.05
    assert level["peak_in_flight"] >= 1


def test_poisson_requires_request_rate():
    try:
        asyncio.run(oc.run_level("", "m", 1, 2, 8, arrival_mode="poisson", request_fn=_mock(0.0),
                                 warmup=False))
    except ValueError:
        pass
    else:
        raise AssertionError("poisson without request rate accepted")


def test_shared_prefix_is_passed_as_system_message():
    seen = []
    system = oc.shared_prefix_text(64)
    asyncio.run(oc.run_level("", "m", 2, 4, 8, system=system, request_fn=_mock(0.0, seen), warmup=False))
    assert seen and all(s == system for _, s in seen)
    assert oc.build_messages("hi", system)[0] == {"role": "system", "content": system}
    assert oc.build_messages("hi") == [{"role": "user", "content": "hi"}]


def test_usage_cached_tokens_feed_prefix_hit_rate():
    async def request_fn(prompt, system):
        return {"ttft": 0.001, "e2e": 0.01, "itls": [], "tokens": 2, "tpot": 0.01,
                "usage": {"prompt_tokens": 100, "completion_tokens": 2,
                          "prompt_tokens_details": {"cached_tokens": 75}}}

    level = asyncio.run(oc.run_level("", "m", 2, 4, 8, request_fn=request_fn, warmup=False))
    assert level["prefix_cache_from_usage"]["hit_rate"] == 0.75


def test_level_summaries_include_p99():
    level = asyncio.run(oc.run_level("", "m", 2, 8, 8, request_fn=_mock(0.0), warmup=False))
    for key in ("ttft_ms", "itl_ms", "tpot_ms", "e2e_ms"):
        assert set(level[key]) >= {"p50", "p95", "p99"}, key
    assert level["ttft_ms"]["p99"] >= level["ttft_ms"]["p95"] >= level["ttft_ms"]["p50"]


def test_cli_help_lists_arrival_modes():
    import subprocess
    out = subprocess.run([sys.executable, str(ROOT / "online_client.py"), "--help"],
                         capture_output=True, text=True, check=True).stdout
    assert "--arrival-mode" in out and "poisson" in out and "--request-rate" in out
