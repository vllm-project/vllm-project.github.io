"""Summarize completed HTTP runs and the separate opt-in scheduler trace.

Usage: python serving_summary.py --serving serving-results.json \
    --trace serving-trace --output serving-summary.json
The trace directory contains its own serving-results.json and *-trace/*.jsonl.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics


def percentile(values, q):
    values = sorted(values)
    position = (len(values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def distribution(values):
    assert values and all(math.isfinite(v) and v >= 0 for v in values)
    return {
        "count": len(values),
        "min": min(values),
        "p50": statistics.median(values),
        "p99": percentile(values, 0.99),
        "max": max(values),
    }


def read_report(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["completed"]
    for leg in report["legs"]:
        assert len(leg["requests"]) == len(report["workload"])
        assert len(leg["warmup"]) == 4
        assert len({r["index"] for r in leg["requests"]}) == len(report["workload"])
        for row in leg["requests"] + leg["warmup"]:
            assert row["status"] == 200 and row["image_data_urls"] == 1
            assert not row["error"]
    return report


def summarize_http(path):
    report = read_report(path)
    result = []
    for leg in report["legs"]:
        requests = leg["requests"]
        stages = [r["image_metadata"][0]["stage_durations"] for r in requests]
        result.append(
            {
                "name": leg["name"],
                "requests_per_second": len(requests)
                * 1000
                / leg["measurement_window_ms"],
                "measurement_window_s": leg["measurement_window_ms"] / 1000,
                "e2e_s": distribution([r["e2e_ms"] / 1000 for r in requests]),
                "by_resolution": {
                    str(size): distribution(
                        [r["e2e_ms"] / 1000 for r in requests if r["height"] == size]
                    )
                    for size in sorted({r["height"] for r in requests})
                },
                "stage_fields_native_units": {
                    key: distribution([s[key] for s in stages]) for key in stages[0]
                },
                "peak_reserved_gib_max": max(
                    r["image_metadata"][0]["peak_memory_mb"] for r in requests
                )
                / 1024,
            }
        )
    return result


def summarize_trace(directory):
    report = read_report(directory / "serving-results.json")
    result = []
    for leg in report["legs"]:
        request_by_id = {r["response_id"]: r for r in leg["requests"]}
        events = sorted(
            [
                json.loads(line)
                for path in (directory / f"{leg['name']}-trace").glob("*.jsonl")
                for line in path.read_text(encoding="utf-8").splitlines()
            ],
            key=lambda e: e["time"],
        )
        assert sum(e["event"] == "observer_installed" for e in events) == 2
        first = {}
        schedules, plans = [], []
        current = None
        counts = Counter()
        midflight_new = []
        for event in events:
            if event["event"] == "schedule":
                members = event["members"]
                # The engine appends one suffix to the HTTP response ID.
                ids = [m["request_id"].rsplit("-", 1)[0] for m in members]
                current = event if any(rid in request_by_id for rid in ids) else None
                if current is None:
                    continue
                assert all(rid in request_by_id for rid in ids), "warmup overlap"
                schedules.append(event)
                for member, rid in zip(members, ids):
                    counts[rid] += 1
                    if rid not in first:
                        assert member["current_step"] == 0
                        first[rid] = member
                        if any(m["current_step"] > 0 for m in members):
                            midflight_new.append(rid)
            elif event["event"] == "plan" and current is not None:
                plans.append(event)
        assert set(first) == set(request_by_id)
        assert all(
            counts[rid] == r["num_inference_steps"] for rid, r in request_by_id.items()
        )
        assert all(
            m["packed"] == leg["enabled"] for e in schedules for m in e["members"]
        )
        assert len(plans) == (2 * len(schedules) if leg["enabled"] else 0)
        result.append(
            {
                "name": leg["name"],
                "covered_requests": len(first),
                "scheduled_request_steps": sum(counts.values()),
                "schedule_calls": len(schedules),
                "batch_size_histogram": {
                    str(size): count
                    for size, count in sorted(
                        Counter(len(e["members"]) for e in schedules).items()
                    )
                },
                "mean_batch_size_per_step": sum(counts.values()) / len(schedules),
                "mixed_resolution_calls": sum(
                    len({(m["height"], m["width"]) for m in e["members"]}) > 1
                    for e in schedules
                ),
                "calls_with_waiting_requests": sum(
                    bool(e["waiting"]) for e in schedules
                ),
                "new_requests_joining_inflight": len(midflight_new),
                "scheduler_queue_wait_ms": distribution(
                    [m["queue_wait_ms"] for m in first.values()]
                ),
                "per_request": [
                    {
                        "index": request_by_id[rid]["index"],
                        **member,
                        "joined_inflight": rid in midflight_new,
                    }
                    for rid, member in first.items()
                ],
                "plan_calls": len(plans),
                "plan_hits": sum(p["hit"] for p in plans),
                "plan_rebuilds": sum(not p["hit"] for p in plans),
                "plan_by_cfg": {
                    branch: {
                        "calls": sum(p["cfg_branch"] == branch for p in plans),
                        "hits": sum(
                            p["cfg_branch"] == branch and p["hit"] for p in plans
                        ),
                    }
                    for branch in sorted({p["cfg_branch"] for p in plans})
                },
            }
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--serving", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {}
    if args.serving:
        result["http"] = summarize_http(args.serving)
    if args.trace:
        result["trace"] = summarize_trace(args.trace)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
