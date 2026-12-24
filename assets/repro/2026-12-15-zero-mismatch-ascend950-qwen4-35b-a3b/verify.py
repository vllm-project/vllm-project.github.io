"""Recompute Qwen4 blog aggregates from the included exports. Standard library only."""
from pathlib import Path
from statistics import mean
from math import isclose, isfinite
import csv
import json

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" if (HERE / "data" / "metrics.csv").exists() else HERE


def check(condition, label):
    if not condition:
        raise ValueError(label)


def close(x, y, label, tol=0.00000051):
    check(isclose(x, y, abs_tol=tol, rel_tol=0), f"{label} {x} != {y}")


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_gsm8k():
    rows = read("gsm8k.csv")
    check(len(rows) == 200, "Expected two GSM8K runs")
    for arm, hits, valid, bad, gap, last20, step, throughput in [
        ("Native + R3", 263, 92307, 53566, 0.005983, 0.55000, 37.352, 5.877),
        ("Aligned", 396, 88359, 0, 0.0, 0.69375, 37.208, 5.804),
    ]:
        run = [r for r in rows if r["arm"] == arm]
        check([int(r["log_step"]) for r in run] == list(range(1, 101)), arm + " step order")
        for r in run:
            close(8 * float(r["reward"]), int(r["correct"]), "binary reward")
            check(0 <= int(r["mismatch_tokens"]) <= int(r["response_tokens"]), "count")
            check(int(r["actor_mismatch_tokens"]) == 0, "actor mismatch")
            if arm == "Aligned":
                check(float(r["logpdiff_mean"]) == 0, "nonzero aligned gap")
        if arm == "Native + R3":
            check(run[-1]["reward_source"] == "rescored_saved_responses", "reward source")
            check(run[-1]["correct"] == "4" and not run[-1]["step_s"], "checkpoint step")
        check(sum(int(r["correct"]) for r in run) == hits, "correct answers")
        check(sum(int(r["response_tokens"]) for r in run) == valid, "valid tokens")
        check(sum(int(r["mismatch_tokens"]) for r in run) == bad, "mismatches")
        weighted = sum(float(r["logpdiff_mean"]) * int(r["response_tokens"]) for r in run)
        close(weighted / valid, gap, "token-weighted gap")
        close(mean(float(r["reward"]) for r in run[-20:]), last20, "final 20 steps")
        timed = run[1:99]
        close(mean(float(r["step_s"]) for r in timed), step, "step time", 0.00051)
        close(mean(float(r["perf_tokens_per_s_per_npu"]) for r in timed),
              throughput, "throughput", 0.00051)
        print("GSM8K", arm, hits, "/ 800 correct. Mean seconds per step", step)


def main():
    check_gsm8k()
    audit = json.loads((DATA / "audit.json").read_text(encoding="utf-8"))["arms"]
    rows = read("metrics.csv")
    base, aligned = "Native + R3", "Aligned"
    check(len(rows) == 100 and set(audit) == {base, aligned}, "Unexpected experiment arms")
    rewards = {}
    for arm in (base, aligned):
        records = [r for r in rows if r["arm"] == arm]
        check([int(r["step"]) for r in records] == list(range(1, 51)), arm + " steps")
        ref = audit[arm]
        diffs = [float(r["rollout_logprob_diff_mean"]) for r in records]
        check(all(isfinite(x) and x >= 0 for x in diffs), arm + " logprob difference")
        close(mean(diffs), 0 if arm == aligned else 0.008612, arm + " mean")
        counts = []
        for key in ("rollout_vs_old", "old_vs_actor"):
            bits = [int(r[key + "_bit_mismatches"]) for r in records]
            check(all(x >= 0 for x in bits) and sum(bits) == ref[key], arm + key)
            if arm == base and key == "rollout_vs_old":
                check((min(bits), max(bits)) == (47576, 111128), "Mismatch range")
            counts.append(sum(bits))
        if arm == aligned:
            check(max(diffs) == 0 and counts == [0, 0], "Non-zero discrepancy")
        else:
            check(counts == [4097640, 0], "Baseline count")
            close(100 * counts[0] / ref["valid_tokens"], 63.32, "Mismatch %", 0.005)
        check(ref["valid_tokens"] == (6357616 if arm == aligned else 6470834), "Token summary")
        check(ref["checked_policy_versions"] == 51 and ref["workers"] == 8, "Policy summary")
        print(arm, "rollout vs old / old vs actor", counts, "mean", format(mean(diffs), ".6f"))
        rewards[arm] = [float(r["critic_reward"]) for r in records]
        close(mean(rewards[arm]), -0.1015 if arm == base else -0.0570, "mean reward")
        close(mean(rewards[arm][25:]), 0.0630 if arm == base else 0.1160, "late reward")
        timing = ref["wall_seconds_per_step"]
        check(set(timing) == {"rollout_gen_s", "actor_update_s", "step_s", "old_policy", "publish"}, "Timing columns")
        for key, value in timing.items():
            if key in records[0]:
                measured = mean(float(r[key]) for r in records[1:])
                close(measured, value, key, 0.00051)
                print(" ", key, format(measured, ".3f"))
            else:
                print(" ", key, value, "(reported aggregate only)")
    for start, expected in [(0, 0.0445), (25, 0.0530), (40, 0.0525)]:
        delta = mean(rewards[aligned][start:]) - mean(rewards[base][start:])
        close(delta, expected, "reward delta")
        print("Reward delta", start + 1, "to 50", format(delta, "+.4f"))
    check(sum(a > b for a, b in zip(rewards[aligned][-10:], rewards[base][-10:])) == 8, "Final 10")
    fixed = read("rollout.csv")
    expected = {(1024, 2048, 32): 3.38, (1024, 2048, 64): 1.90,
                (8192, 1024, 1): 9.13, (8192, 1024, 32): 12.86, (8192, 1024, 64): 14.37}
    for r in fixed:
        case = tuple(int(r[k]) for k in ("input_tokens", "output_tokens", "concurrency"))
        loss = 100 * (1 - float(r["aligned_tokens_per_s"]) / float(r["native_tokens_per_s"]))
        close(loss, float(r["loss_pct"]), "reported percentage", 0.000001)
        close(loss, expected.pop(case), "loss %", 0.005)
        print("Fixed-length loss", case, format(loss, ".2f") + "%")
    check(not expected, "Missing fixed length cases")
    stages = read("rollout-stages-v33.csv")
    check(len(stages) == 5, "Number of stages")
    for i, r in enumerate(stages):
        rate = int(r["output_tokens"]) / float(r["generation_s"])
        close(rate, [1631.54, 481.98, 710.17, 1587.36, 1657.51][i], "rate", 0.005)
        check(int(r["steps"]) == 2, "Short run")
        if i:
            check(int(r["rollout_vs_old_mismatches"]) == int(r["old_vs_actor_mismatches"]) == 0, "Bit mismatch")
        close(rate, float(r["tokens_per_s"]), "reported throughput")
        close((rate / float(stages[0]["tokens_per_s"]) - 1) * 100,
              float(r["change_vs_native_pct"]), "native rate change")
        if i > 1:
            close((rate / float(stages[i-1]["tokens_per_s"]) - 1) * 100,
                  float(r["change_vs_previous_pct"]), "stage rate change")
        print(r["variant"], format(rate, ".2f"), "token/s")
    print("PASS. Verified the exported aggregates. Raw FP32 tensors are outside the scope of this check.")


if __name__ == "__main__":
    main()
