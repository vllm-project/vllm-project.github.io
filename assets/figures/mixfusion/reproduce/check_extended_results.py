"""Check completeness and the quantitative claims made from the added data.

This validates recorded evidence; it does not mark failed quality cases as passes.
"""

import ast
import json
import math
from pathlib import Path

from serving_summary import summarize_http, summarize_trace

ROOT = Path(__file__).resolve().parent


def read(name):
    result = json.loads((ROOT / name).read_text(encoding="utf-8"))
    assert result["completed"], name
    return result


def zero(errors):
    return all(e["max_abs"] == e["rmse"] == e["relative_rmse"] == 0 for e in errors)


for script in ROOT.rglob("*.py"):
    ast.parse(script.read_text(encoding="utf-8"), filename=str(script))

quality = read("quality-results.json")
assert len(quality["scenarios"]) == 8
for scenario in quality["scenarios"]:
    assert len(scenario["trajectory"]) == 20
    assert len(scenario["images"]) == 12
    assert all(
        h == scenario["initial_latent_sha256"]
        for h in scenario["arm_initial_hashes"].values()
    )
    for image in scenario["images"]:
        assert -1 <= image["ssim"] <= 1
        assert image["meets_prior_25db_gate"] == (
            image["exactly_equal"] or image["psnr_db"] >= 25
        )
        if image["exactly_equal"]:
            assert image["psnr_db"] is None and image["ssim"] == 1
for layout, candidate, reference, passes in [
    ("mixed", "mixfusion", "dense", 14),
    ("homogeneous", "mixfusion", "dense", 13),
    ("homogeneous", "singleton", "dense", 15),
    ("homogeneous", "mixfusion", "singleton", 13),
    ("mixed", "singleton", "dense", 16),
]:
    images = [
        i
        for s in quality["scenarios"]
        if s["name"] == layout
        for i in s["images"]
        if (i["candidate"], i["reference"]) == (candidate, reference)
    ]
    assert len(images) == 16
    assert sum(i["meets_prior_25db_gate"] for i in images) == passes

localize = read("localize-results.json")
assert len(localize["scenarios"]) == 2
for scenario in localize["scenarios"]:
    for run in scenario["runs"][1:]:
        assert len(run["blocks"]) == 120
        assert {(b["cfg_branch"], b["block"]) for b in run["blocks"]} == {
            (branch, block) for branch in range(2) for block in range(60)
        }
        assert all(
            zero(b["image_input_error"]) for b in run["blocks"] if b["block"] == 0
        )
        for module in run["first_block_modules"]:
            if module["module"] in ("img_mod", "img_norm1", "image_qkv", "text_qkv"):
                assert all(zero(errors) for errors in module["output_errors"])

attention = read("attention-results.json")
assert len(attention["scenarios"]) == 4
for scenario in attention["scenarios"]:
    if scenario["name"] == "matched_qk_rope":
        assert all(zero(e) for e in scenario["post_qk_rope_error"].values())
    if scenario["cfg_branch"] == 0:
        assert zero(scenario["identical_qkv_varlen_vs_dense"])
    else:
        assert all(
            0 < e["relative_rmse"] < 0.002
            for e in scenario["identical_qkv_varlen_vs_dense"]
        )

projection = read("projection-results.json")
assert len(projection["scenarios"]) == 8
for scenario in projection["scenarios"]:
    if scenario["name"] == "matched_qk_rope" and scenario["cfg_branch"] == 0:
        assert zero(scenario["input_error"])
        assert not zero(scenario["original_output_error"])
        assert zero(scenario["both_contiguous_output_error"])

turnover = read("turnover-results.json")
assert len(turnover["scenarios"]) == 54
for scenario in turnover["scenarios"]:
    hits = [c["hit"] for c in scenario["calls"]]
    expected = {
        "repeat": [True, True],
        "replace_values_same_layout": [True, True],
        "change_one_text_length": [False, True],
        "swap_equal_latent_shapes": [False, True],
    }
    assert hits == expected.get(scenario["name"], [False, False])
    assert len(scenario["actual_build_host_ms"]) == 2 - sum(hits)

for filename in (
    "compile-results.json",
    "compile-dense-results.json",
    "compile-mixfusion-results.json",
):
    compiled = read(filename)
    assert not compiled["production_denoise_graph"]["engaged"]
    assert "recompile limit" in json.dumps(compiled).lower()

http = summarize_http(ROOT / "serving-results.json")
trace = summarize_trace(ROOT / "serving-trace")
summary = json.loads((ROOT / "serving-summary.json").read_text(encoding="utf-8"))
assert summary == {"http": http, "trace": trace}
assert len(http) == 4 and all(s["e2e_s"]["count"] == 32 for s in http)
assert all(math.isfinite(s["requests_per_second"]) for s in http)
assert [s["scheduled_request_steps"] for s in trace] == [300, 300]
assert [s["schedule_calls"] for s in trace] == [245, 93]
assert [s["mixed_resolution_calls"] for s in trace] == [0, 77]
assert trace[1]["plan_hits"] == 142 and trace[1]["plan_rebuilds"] == 44
assert trace[1]["new_requests_joining_inflight"] == 11
unprofiled = summarize_http(ROOT / "serving-unprofiled-results.json")
assert len(unprofiled) == 4 and all(s["e2e_s"]["count"] == 32 for s in unprofiled)
assert not read("serving-unprofiled-results.json")["pipeline_profiler"]
assert read("serving-results.json")["pipeline_profiler"]
assert json.loads(
    (ROOT / "serving-unprofiled-summary.json").read_text(encoding="utf-8")
) == {"http": unprofiled}
print(
    "Passed: evidence completeness, paired states, unchanged quality gate counts, numerical replays, cache turnover, compiler fallback, all HTTP responses and trace coverage."
)
