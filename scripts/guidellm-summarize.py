#!/usr/bin/env python3
"""Summarize GuideLLM benchmark JSON reports (lives on fishtank for reuse)."""
import json
import sys


def get(d, *path):
    cur = d
    for p in path:
        if not isinstance(cur, dict):
            return {}
        cur = cur.get(p, {})
    return cur if isinstance(cur, dict) else {}


def fmt(name, d, scale=1000.0, unit="ms"):
    if not d or not d.get("mean") and d.get("mean") != 0:
        return f"    {name}: n/a"
    p = d.get("percentiles", {})
    return (
        f"    {name}: mean {d['mean']*scale:.1f} p50 {d.get('median',0)*scale:.1f} "
        f"p95 {p.get('p95',0)*scale:.1f} p99 {p.get('p99',0)*scale:.1f} {unit} (n={d.get('count',0)})"
    )


for path in sys.argv[1:]:
    r = json.load(open(path))
    print(f"### {path}")
    for b in r["benchmarks"]:
        cfg = b["config"]
        made = b["scheduler_metrics"]["requests_made"]
        metrics = b["metrics"]
        print(f"== {cfg.get('id_','?')}  requests: {made}")
        print(fmt("TTFT ", get(metrics, "time_to_first_token_ms", "successful"), scale=1.0, unit="ms"))
        print(fmt("ITL  ", get(metrics, "inter_token_latency_ms", "successful"), scale=1.0, unit="ms"))
        print(fmt("TPOT ", get(metrics, "time_per_output_token_ms", "successful"), scale=1.0, unit="ms"))
        print(fmt("QWait", get(metrics, "request_dispatch_delay", "successful"), unit="s"))
        thr = get(metrics, "output_tokens_per_second", "successful")
        rps = get(metrics, "requests_per_second", "successful")
        conc = get(metrics, "request_concurrency", "successful")
        ptok = get(metrics, "prompt_token_count", "successful")
        otok = get(metrics, "output_token_count", "successful")
        if ptok:
            print(f"    prompt tok: mean {ptok.get('mean',0):.0f} p50 {ptok.get('median',0):.0f} max {ptok.get('max',0):.0f}")
        if otok:
            print(f"    output tok: mean {otok.get('mean',0):.0f} p50 {otok.get('median',0):.0f}")
        if thr:
            print(f"    output tok/s: mean {thr.get('mean',0):.1f} p50 {thr.get('median',0):.1f} max {thr.get('max',0):.1f}")
        if rps:
            print(f"    req/s: mean {rps.get('mean',0):.2f}")
        if conc:
            print(f"    concurrency: mean {conc.get('mean',0):.2f}")
    print()
