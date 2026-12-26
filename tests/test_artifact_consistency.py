"""Cross-artifact consistency: CSV <-> results.json <-> README / BENCHMARK tables.

These checks read committed artefacts only. They do not rerun the GPU campaign and
they do not add any figure that is not already recorded.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import online_client as oc  # noqa: E402

RESULTS = json.loads((ROOT / "results.json").read_text())
EXP = RESULTS["experiments"]
README = (ROOT / "README.md").read_text()
BENCHMARK = (ROOT / "BENCHMARK.md").read_text()


def _csv_rows():
    with (ROOT / "benchmark_results.csv").open(newline="") as f:
        return {r["run_id"]: r for r in csv.DictReader(f)}


def _num(text: str) -> float:
    return float(text.replace(",", "").replace("**", "").replace("×", "").strip())


def _tables(md: str):
    """Yield markdown tables as lists of cell lists (header first)."""
    tables, cur = [], []
    for line in md.splitlines():
        if line.strip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c) for c in cells):
                continue
            cur.append(cells)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    return tables


def _table_after(md: str, heading: str):
    idx = md.index(heading)
    return _tables(md[idx:])[0]


def _online_level(exp_key: str, conc: int):
    return next(lv for lv in EXP[exp_key]["levels"] if lv["concurrency"] == conc)


def _offline_by_tag():
    out = {}
    for r in EXP["a_offline_batching"]["rows"]:
        out[r["tag"]] = r
    for size in EXP["c_quantization_offline"].values():
        for r in size.values():
            out[r["tag"]] = r
    for r in EXP["d_tensor_parallel"]["offline"].values():
        out[r["tag"]] = r
    for r in EXP["e_prefix_caching"].values():
        out[r["tag"]] = r
    return out


def _csv_expected():
    """run_id -> (json record, kind)."""
    tags = _offline_by_tag()
    exp = {}
    for c in (1, 4, 16, 32):
        exp[f"online_fp16_c{c}"] = (_online_level("b_online_fp16_0.5B", c), "online")
        exp[f"online_awq_c{c}"] = (_online_level("c_online_awq_0.5B", c), "online")
    for m in (1, 8, 32, 128):
        exp[f"offline_batch_mns{m}"] = (tags[f"batch_mns{m}"], "offline")
    exp["offline_quant_fp16_mns128"] = (EXP["c_quantization_offline"]["0.5B"]["fp16_mns128"], "offline")
    exp["offline_quant_awq_mns128"] = (EXP["c_quantization_offline"]["0.5B"]["awq_mns128"], "offline")
    tp = EXP["d_tensor_parallel"]["offline"]
    for k in ("tp1_mns128", "tp2_mns128", "tp1_mns1", "tp2_mns1"):
        exp[f"offline_{k}"] = (tp[k], "offline")
    exp["prefix_off"] = (EXP["e_prefix_caching"]["off"], "offline")
    exp["prefix_on"] = (EXP["e_prefix_caching"]["on"], "offline")
    return exp


def test_every_csv_row_matches_results_json():
    rows = _csv_rows()
    expected = _csv_expected()
    assert set(rows) == set(expected), (set(rows) ^ set(expected))
    for run_id, (rec, kind) in expected.items():
        row = rows[run_id]
        if kind == "online":
            assert float(row["tokens_per_second"]) == rec["output_tokens_per_s"], run_id
            assert float(row["ttft_p95_ms"]) == rec["ttft_ms"]["p95"], run_id
            assert float(row["e2e_p95_ms"]) == rec["e2e_ms"]["p95"], run_id
            assert int(row["concurrency"]) == rec["concurrency"], run_id
            assert float(row["error_rate"]) == rec["errors"] / rec["num_requests"], run_id
        else:
            cfg = rec["config"]
            assert float(row["tokens_per_second"]) == rec["generated_tokens_per_s"], run_id
            assert int(row["input_tokens"]) == rec["prompt_tokens"], run_id
            assert int(row["output_tokens"]) == cfg["max_tokens"], run_id
            assert int(row["concurrency"]) == cfg["max_num_seqs"], run_id
            assert row["ttft_p95_ms"] == "" and row["e2e_p95_ms"] == "", run_id
            m = re.search(r"elapsed_s=([\d.]+)", row["notes"])
            if m:
                assert float(m.group(1)) == rec["elapsed_seconds"], run_id
            m = re.search(r"req/s=([\d.]+)", row["notes"])
            if m:
                assert float(m.group(1)) == rec["requests_per_s"], run_id
        q = (rec.get("quality") or {}).get("exact_match")
        if row["quality_score"]:
            assert float(row["quality_score"]) == q, run_id


def test_readme_headline_table_matches_results_and_repeats():
    q = EXP["c_quantization_offline"]["1.5B"]
    table = _tables(README)[0]
    assert table[0][0] == "Sequences"
    by_seq = {int(r[0]): r for r in table[1:]}
    for mns, key_fp, key_awq in ((1, "fp16_mns1", "awq_mns1"), (128, "fp16_mns128", "awq_mns128")):
        row = by_seq[mns]
        fp, awq = q[key_fp]["generated_tokens_per_s"], q[key_awq]["generated_tokens_per_s"]
        assert _num(row[1]) == fp and _num(row[2]) == awq
        assert _num(row[3]) == round(awq / fp, 2)
    repeats = json.loads((ROOT / "repeats/kaggle-gpu-awq-headline/awq_headline_repeats.json").read_text())
    ratios = {1: [], 128: []}
    cells = {(c["repeat"], c["cell"] if "cell" in c else c.get("tag")): c for c in repeats["cells"]}
    for c in repeats["cells"]:
        name = json.dumps(c)
        _ = name
    # ratio range per max_num_seqs, computed from saved repeat cells
    grouped = {}
    for c in repeats["cells"]:
        label = c.get("cell") or c.get("tag") or c.get("name") or ""
        grouped.setdefault(c["repeat"], {})[label] = c["result"]["generated_tokens_per_s"]
    _ = cells
    for rep, vals in grouped.items():
        for mns in (1, 128):
            fp = next(v for k, v in vals.items() if "fp16" in k and k.endswith(f"mns{mns}"))
            awq = next(v for k, v in vals.items() if "awq" in k and k.endswith(f"mns{mns}"))
            ratios[mns].append(round(awq / fp, 2))
    for mns in (1, 128):
        lo, hi = min(ratios[mns]), max(ratios[mns])
        text = by_seq[mns][4]
        assert f"{lo:.2f}" in text and f"{hi:.2f}" in text, (mns, text, ratios[mns])


def test_readme_batching_table_matches_json():
    table = _table_after(README, "### 2.1 Continuous batching")
    rows = {r["config"]["max_num_seqs"]: r for r in EXP["a_offline_batching"]["rows"]}
    for cells in table[1:]:
        r = rows[int(cells[0])]
        assert _num(cells[1]) == r["num_requests"]
        assert _num(cells[2]) == r["generated_tokens"]
        assert _num(cells[3]) == r["elapsed_seconds"]
        assert _num(cells[4]) == r["generated_tokens_per_s"]


def test_readme_online_table_matches_json():
    table = _table_after(README, "### 2.2 Online fp16 load")
    for cells in table[1:]:
        lv = _online_level("b_online_fp16_0.5B", int(cells[0]))
        assert _num(cells[1]) == lv["num_requests"]
        assert lv["num_requests"] == max(16, 4 * lv["concurrency"])
        assert _num(cells[2]) == lv["output_tokens_per_s"]
        for col, key in ((3, "ttft_ms"), (4, "itl_ms"), (5, "e2e_ms")):
            p50, p95 = [_num(x) for x in cells[col].split("/")]
            assert p50 == lv[key]["p50"], (cells, key)
            assert p95 == lv[key]["p95"], (cells, key)
        assert int(cells[6]) == lv["errors"]


def test_readme_quant_tp_prefix_tables_match_json():
    q = EXP["c_quantization_offline"]
    for cells in _table_after(README, "### 2.3 AWQ versus fp16")[1:]:
        size, mns = cells[0], int(cells[1])
        fp = q[size][f"fp16_mns{mns}"]
        awq = q[size][f"awq_mns{mns}"]
        assert _num(cells[2]) == fp["generated_tokens_per_s"]
        assert _num(cells[3]) == awq["generated_tokens_per_s"]
        assert _num(cells[4]) == round(awq["generated_tokens_per_s"] / fp["generated_tokens_per_s"], 2)
        if "not measured" in cells[5]:
            assert "quality" not in fp and "quality" not in awq
        else:
            a, b = [_num(x) for x in cells[5].split("/")]
            assert a == fp["quality"]["exact_match"] and b == awq["quality"]["exact_match"]

    tp = EXP["d_tensor_parallel"]["offline"]
    for cells in _table_after(README, "### 2.4 Tensor parallelism")[1:]:
        mns = int(cells[0])
        t1, t2 = tp[f"tp1_mns{mns}"]["generated_tokens_per_s"], tp[f"tp2_mns{mns}"]["generated_tokens_per_s"]
        assert _num(cells[1]) == t1 and _num(cells[2]) == t2
        assert _num(cells[3]) == round(t2 / t1, 2)

    pc = EXP["e_prefix_caching"]
    for cells in _table_after(README, "### 2.5 Prefix caching")[1:]:
        rec = pc[cells[0].lower()]
        assert _num(cells[1]) == rec["requests_per_s"]
        assert _num(cells[2]) == rec["generated_tokens_per_s"]
    assert "hit rate" not in json.dumps(pc)  # recorded campaign did not measure prefix-cache hit rate


def test_benchmark_md_tables_match_json():
    rows = {r["config"]["max_num_seqs"]: r for r in EXP["a_offline_batching"]["rows"]}
    for cells in _table_after(BENCHMARK, "### Continuous batching")[1:]:
        r = rows[int(cells[0])]
        assert [_num(cells[i]) for i in (1, 2, 3, 4)] == [
            r["num_requests"], r["generated_tokens"], r["elapsed_seconds"], r["generated_tokens_per_s"]]
    for cells in _table_after(BENCHMARK, "### Online fp16 serving")[1:]:
        lv = _online_level("b_online_fp16_0.5B", int(cells[0]))
        assert _num(cells[2]) == lv["output_tokens_per_s"]
        for col, key in ((3, "ttft_ms"), (4, "itl_ms"), (5, "e2e_ms")):
            p50, p95 = [_num(x) for x in cells[col].split("/")]
            assert (p50, p95) == (lv[key]["p50"], lv[key]["p95"])
    for cells in _table_after(BENCHMARK, "### Prefix caching")[1:]:
        rec = EXP["e_prefix_caching"][cells[0].lower()]
        assert _num(cells[1]) == rec["num_requests"]
        assert _num(cells[2]) == rec["prompt_tokens"]
        assert _num(cells[4]) == rec["requests_per_s"]
        assert _num(cells[5]) == rec["generated_tokens_per_s"]


def test_derived_observations_ratios_are_recomputable():
    obs = "\n".join(RESULTS["derived_observations"])
    rows = {r["config"]["max_num_seqs"]: r for r in EXP["a_offline_batching"]["rows"]}
    ratio = rows[128]["generated_tokens_per_s"] / rows[1]["generated_tokens_per_s"]
    assert f"{ratio:.1f}x" in obs
    q = EXP["c_quantization_offline"]
    for size in ("0.5B", "1.5B"):
        for mns in (1, 128):
            r = q[size][f"awq_mns{mns}"]["generated_tokens_per_s"] / q[size][f"fp16_mns{mns}"]["generated_tokens_per_s"]
            assert f"{size} mns{mns}: AWQ/fp16 throughput ratio = {r:.2f}" in obs
    pc = EXP["e_prefix_caching"]
    r = pc["on"]["requests_per_s"] / pc["off"]["requests_per_s"]
    assert f"{r:.2f}x" in obs
    lv = {x["concurrency"]: x for x in EXP["b_online_fp16_0.5B"]["levels"]}
    online = lv[32]["output_tokens_per_s"] / lv[1]["output_tokens_per_s"]
    assert f"{online:.3f}×" in README


_PATH_RE = re.compile(r"(?<![\w/.-])((?:[\w.-]+/)*[\w.-]+\.(?:py|md|json|csv|ipynb|yml|yaml|sh))(?![\w])")


def test_every_repo_file_cited_in_docs_exists():
    missing = []
    cited = set()
    for doc in ("README.md", "BENCHMARK.md", "PROTOCOL.md", "docs/DEMO.md"):
        text = (ROOT / doc).read_text()
        for m in _PATH_RE.finditer(text):
            path = m.group(1)
            if path.startswith(("http", "tmp_")) or "/kaggle/" in path:
                continue
            cited.add(path)
            if not (ROOT / path).exists() and not (ROOT / Path(doc).parent / path).exists():
                missing.append((doc, path))
    assert {"offline_bench.py", "online_client.py", "results.json", "benchmark_results.csv"} <= cited
    assert not missing, missing


def test_percentile_p99_linear_interpolation():
    xs = list(range(1, 101))
    assert oc.pct(xs, 0.99) == 99.01
    assert oc.pct(xs, 0.5) == 50.5
    assert oc.pct([], 0.99) is None
    assert oc.pct([7.0], 0.99) == 7.0
    s = oc.summarize_ms([1.0, 2.0, 3.0, 100.0])
    assert s["p99"] >= s["p95"] >= s["p50"]
    assert s["p99"] == oc.pct([1.0, 2.0, 3.0, 100.0], 0.99)


def test_committed_online_levels_have_no_backfilled_p99():
    # p99 was not recorded by the campaign; it must stay absent rather than be reconstructed.
    for key in ("b_online_fp16_0.5B", "c_online_awq_0.5B"):
        for lv in EXP[key]["levels"]:
            for metric in ("ttft_ms", "itl_ms", "tpot_ms", "e2e_ms"):
                assert "p99" not in lv[metric], (key, metric)
    for lv in EXP["d_tensor_parallel"]["online_tp2"]["levels"]:
        assert "p99" not in lv["ttft_ms"]
