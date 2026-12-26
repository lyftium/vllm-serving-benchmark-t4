"""Standalone offline_bench.py: CLI, deterministic dry-run, schema parity, prefix cache."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import offline_bench as ob  # noqa: E402

SCRIPT = ROOT / "offline_bench.py"


def _run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=ROOT)


def _recorded_offline_cells():
    exp = json.loads((ROOT / "results.json").read_text())["experiments"]
    cells = list(exp["a_offline_batching"]["rows"])
    for size in exp["c_quantization_offline"].values():
        cells.extend(size.values())
    cells.extend(exp["d_tensor_parallel"]["offline"].values())
    cells.extend(exp["e_prefix_caching"].values())
    return cells


def test_help_exits_zero_and_lists_recorded_flags():
    r = _run("--help")
    assert r.returncode == 0
    for flag in ("--model", "--max-num-seqs", "--num-prompts", "--max-tokens", "--gpu-mem",
                 "--max-model-len", "--quality", "--out", "--dry-run", "--shared-prefix-tokens",
                 "--prefix-cache-metrics"):
        assert flag in r.stdout, flag


def test_dry_run_is_deterministic_and_matches_recorded_schema(tmp_path):
    outs = []
    for name in ("a.json", "b.json"):
        r = _run("--model", "Qwen/Qwen2.5-0.5B-Instruct", "--max-num-seqs", "128", "--num-prompts", "128",
                 "--max-tokens", "128", "--gpu-mem", "0.85", "--max-model-len", "2048", "--quality",
                 "--dry-run", "--out", str(tmp_path / name))
        assert r.returncode == 0, r.stderr
        outs.append(json.loads((tmp_path / name).read_text()))
    a, b = outs
    a["config"].pop("out")
    b["config"].pop("out")
    assert a == b
    assert list(a)[: len(ob.OFFLINE_RESULT_KEYS)] == ob.OFFLINE_RESULT_KEYS
    recorded = _recorded_offline_cells()
    assert recorded
    for cell in recorded:
        for key in ob.OFFLINE_RESULT_KEYS:
            assert key in cell, key
    rec_cfg = recorded[0]["config"]
    assert set(rec_cfg) <= set(a["config"]) | {"out"}
    assert a["num_requests"] == 128
    assert a["generated_tokens"] == 128 * 128
    assert list(a["quality"]) == ob.QUALITY_KEYS
    assert a["quality"]["n"] == 50


def test_dry_run_does_not_invent_timing_or_throughput(tmp_path):
    r = _run("--model", "m", "--dry-run", "--out", str(tmp_path / "d.json"))
    assert r.returncode == 0, r.stderr
    d = json.loads((tmp_path / "d.json").read_text())
    assert d["dry_run"] is True
    for key in ("load_seconds", "elapsed_seconds", "generated_tokens_per_s", "total_tokens_per_s",
                "requests_per_s", "num_gpu_kv_blocks", "torch_max_memory_allocated_gib_gpu0"):
        assert d[key] is None, key


def test_dry_run_csv_uses_committed_csv_columns(tmp_path):
    r = _run("--model", "m", "--dry-run", "--out", str(tmp_path / "d.json"), "--csv-out", str(tmp_path / "d.csv"))
    assert r.returncode == 0, r.stderr
    with (ROOT / "benchmark_results.csv").open(newline="") as f:
        committed = next(csv.reader(f))
    with (tmp_path / "d.csv").open(newline="") as f:
        header = next(csv.reader(f))
        f.seek(0)
        rows = list(csv.DictReader(f))
    assert header == committed == ob.CSV_COLUMNS
    assert rows[0]["tokens_per_second"] == ""
    assert "not a measurement" in rows[0]["notes"]


def test_prompts_match_notebook_source():
    nb = json.loads((ROOT / "notebooks" / "vllm-serving-benchmark-t4.ipynb").read_text())
    cell = next("".join(c["source"]) for c in nb["cells"]
                if "".join(c["source"]).startswith("%%writefile /kaggle/working/offline_bench.py"))
    ns: dict = {"random": __import__("random")}
    body = cell.split("\n", 1)[1]
    start = body.index("TOPICS = [")
    end = body.index("def quality_set")
    exec(body[start:end], ns)  # noqa: S102 - trusted in-repo notebook source
    assert ns["make_prompts"](16, seed=0) == ob.make_prompts(16, seed=0)
    assert ns["long_system_prompt"]() == ob.long_system_prompt()
    assert ob.shared_prefix_text(None) == ob.long_system_prompt()


def test_shared_prefix_tokens_sweep_changes_length():
    short = len(ob.shared_prefix_text(64).split())
    base = len(ob.long_system_prompt().split())
    long_ = len(ob.shared_prefix_text(base + 400).split())
    assert short <= 64
    assert long_ >= base + 300


def test_prefix_cache_counters_gauge_and_delta():
    before = """
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{model_name="m"} 100
vllm:prefix_cache_queries_total{model_name="m"} 400
"""
    after = """
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{model_name="m"} 340
vllm:prefix_cache_queries_total{model_name="m"} 800
vllm:num_requests_running{model_name="m"} 2
"""
    total = ob.prefix_cache_hit_rate(after)
    assert total["hit_rate"] == round(340 / 800, 4)
    delta = ob.prefix_cache_hit_rate(after, before)
    assert delta["hits"] == 240 and delta["queries"] == 400
    assert delta["hit_rate"] == 0.6
    assert delta["delta_from_before"] is True
    gauge = ob.prefix_cache_hit_rate("vllm:gpu_prefix_cache_hit_rate 0.42\n")
    assert gauge["hit_rate"] == 0.42 and gauge["source"] == "prometheus_gauge"
    multi = ob.prefix_cache_hit_rate(
        'vllm:gpu_prefix_cache_hits{gpu="0"} 3\nvllm:gpu_prefix_cache_hits{gpu="1"} 1\n'
        'vllm:gpu_prefix_cache_queries{gpu="0"} 5\nvllm:gpu_prefix_cache_queries{gpu="1"} 5\n')
    assert multi["hit_rate"] == 0.4


def test_prefix_cache_missing_metric_is_pending_not_invented():
    r = ob.prefix_cache_hit_rate("# HELP vllm:num_requests_running x\nvllm:num_requests_running 1\n")
    assert r["hit_rate"] is None and r["status"] == "pending"
    z = ob.prefix_cache_hit_rate("vllm:prefix_cache_hits_total 0\nvllm:prefix_cache_queries_total 0\n")
    assert z["hit_rate"] is None and z["status"] == "pending"


def test_prefix_cache_from_usage():
    usages = [
        {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 80}},
        {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 20}},
        {"prompt_tokens": 50},
    ]
    r = ob.prefix_cache_hit_rate_from_usage(usages)
    assert r["hit_rate"] == 0.5
    assert r["requests_without_cached_tokens"] == 1
    none = ob.prefix_cache_hit_rate_from_usage([{"prompt_tokens": 10}])
    assert none["hit_rate"] is None and none["status"] == "pending"


def test_dry_run_prefix_metrics_file_and_mock_counters(tmp_path):
    metrics = tmp_path / "metrics.txt"
    metrics.write_text("vllm:prefix_cache_hits_total 30\nvllm:prefix_cache_queries_total 120\n")
    r = _run("--model", "m", "--dry-run", "--shared-prefix", "--prefix-caching",
             "--prefix-cache-metrics", str(metrics), "--out", str(tmp_path / "p.json"))
    assert r.returncode == 0, r.stderr
    d = json.loads((tmp_path / "p.json").read_text())
    assert d["prefix_cache"]["hit_rate"] == 0.25
    assert d["prefix_cache"]["mock"] is False

    r = _run("--model", "m", "--dry-run", "--shared-prefix-tokens", "512", "--prefix-caching",
             "--out", str(tmp_path / "q.json"))
    assert r.returncode == 0, r.stderr
    q = json.loads((tmp_path / "q.json").read_text())["prefix_cache"]
    assert q["mock"] is True
    assert q["shared_prefix_tokens_requested"] == 512
    assert q["hit_rate"] is not None and 0.0 < q["hit_rate"] <= 1.0

    r = _run("--model", "m", "--dry-run", "--shared-prefix-tokens", "512", "--out", str(tmp_path / "r.json"))
    assert r.returncode == 0, r.stderr
    off = json.loads((tmp_path / "r.json").read_text())["prefix_cache"]
    assert off["prefix_caching"] is False
    assert off["hit_rate"] in (None, 0.0)
