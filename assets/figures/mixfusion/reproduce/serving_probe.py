"""Loopback-only matched-cap HTTP experiment under a GPU reservation.

Launches only its own child servers; always terminates its own process group.
Use the same isolated PYTHONPATH/LD_LIBRARY_PATH as model_probe.py.
"""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import time

import aiohttp

PROMPTS = [
    "A red ceramic teapot on a wooden table in soft sunlight.",
    "A portrait of a small brown dog wearing a blue scarf, detailed fur, studio light.",
    "A tranquil mountain lake at sunrise with pine trees and a wooden pier.",
    "A street market at night, colorful fruit stalls, warm lanterns, wet cobblestones.",
]


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--trace-only", action="store_true")
    parser.add_argument("--without-pipeline-profiler", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    workload = []
    for size, steps, count in [
        (512, 20, 5),
        (768, 20, 10),
        (1024, 25, 14),
        (1536, 35, 3),
    ]:
        workload.extend(
            {"height": size, "width": size, "num_inference_steps": steps}
            for _ in range(count)
        )
    random.Random(42).shuffle(workload)
    if args.trace_only:
        workload = [
            {"height": s, "width": s, "num_inference_steps": n}
            for s, n in [(512, 20), (1536, 35), (768, 20), (1024, 25)]
            for _ in range(3)
        ]
        random.Random(42).shuffle(workload)
    for i, item in enumerate(workload):
        item.update(index=i, prompt=PROMPTS[i % 4], seed=6711 + i)
    report = {
        "source_sha": "f56cd7103dfbded4c39e1ffb5404b484fed376fa",
        "batch_cap": 4,
        "client_concurrency": 4,
        "pipeline_profiler": not args.without_pipeline_profiler,
        "workload": workload,
        "legs": [],
        "completed": False,
    }

    def save():
        (args.output / "serving-results.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )

    async def replay(session, url, items, leg, warmup=False):
        semaphore = asyncio.Semaphore(4)
        started = time.perf_counter()

        async def request(item):
            submitted = time.perf_counter()
            async with semaphore:
                dispatched = time.perf_counter()
                payload = {
                    "model": "mixfusion-blog",
                    "messages": [{"role": "user", "content": item["prompt"]}],
                    "extra_body": {
                        "height": item["height"],
                        "width": item["width"],
                        "num_inference_steps": item["num_inference_steps"],
                        "seed": item["seed"],
                        "negative_prompt": "blurry, low quality, distorted",
                        "true_cfg_scale": 4.0,
                        "return_stage_metrics": True,
                    },
                }
                row = {
                    **item,
                    "dispatch_offset_ms": (dispatched - started) * 1000,
                    "client_wait_ms": (dispatched - submitted) * 1000,
                }
                try:
                    async with session.post(
                        url + "/v1/chat/completions", json=payload
                    ) as response:
                        body = await response.read()
                        result = json.loads(body)
                        row.update(
                            status=response.status,
                            e2e_ms=(time.perf_counter() - dispatched) * 1000,
                            response_bytes=len(body),
                            response_sha256=hashlib.sha256(body).hexdigest(),
                            metrics=result.get("metrics"),
                            usage=result.get("usage"),
                            image_data_urls=body.count(b"data:image/"),
                            choice_count=len(result.get("choices", [])),
                            error=result.get("error"),
                        )
                        row["response_id"] = result.get("id")
                        row["image_metadata"] = [
                            {
                                k: v
                                for k, v in item.items()
                                if k not in ("image_url", "url")
                            }
                            for choice in result.get("choices", [])
                            for item in (choice.get("message", {}).get("content") or [])
                            if isinstance(item, dict)
                        ]
                        if response.status != 200 or not result.get("choices"):
                            row["error_body"] = body[:4000].decode(errors="replace")
                except Exception as exc:
                    row.update(
                        status=0,
                        error=f"{type(exc).__name__}: {exc}",
                        e2e_ms=(time.perf_counter() - dispatched) * 1000,
                    )
                leg["warmup" if warmup else "requests"].append(row)
                save()
                print(
                    "HTTP",
                    leg["name"],
                    "warmup" if warmup else "measure",
                    item["index"],
                    row["status"],
                    round(row["e2e_ms"]),
                    flush=True,
                )

        await asyncio.gather(*(request(item) for item in items))
        return (time.perf_counter() - started) * 1000

    legs = (
        [(0, False)]
        if args.smoke_only
        else [(0, False), (0, True), (1, True), (1, False)]
    )
    if args.trace_only:
        legs = [(0, False), (0, True)]
    for round_id, enabled in legs:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        name = f"round{round_id}-{'mixfusion' if enabled else 'dense'}"
        command = [
            sys.executable,
            "-m",
            "vllm_omni.entrypoints.cli.main",
            "serve",
            args.model,
            "--omni",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--served-model-name",
            "mixfusion-blog",
            "--max-num-seqs",
            "4",
            "--step-execution",
            "--enforce-eager",
            "--dtype",
            "bfloat16",
            "--diffusion-attention-backend",
            "FLASH_ATTN",
        ]
        if not args.without_pipeline_profiler:
            command.append("--enable-diffusion-pipeline-profiler")
        if enabled:
            command.append("--enable-mixfusion")
        leg = {
            "name": name,
            "round": round_id,
            "enabled": enabled,
            "command": command,
            "requests": [],
            "warmup": [],
        }
        report["legs"].append(leg)
        save()
        log = open(args.output / f"{name}.log", "w")
        server_env = os.environ.copy()
        if args.trace_only:
            trace_dir = args.output / f"{name}-trace"
            trace_dir.mkdir(parents=True, exist_ok=True)
            server_env["MIXFUSION_BLOG_TRACE_DIR"] = str(trace_dir)
            server_env["PYTHONPATH"] = (
                str(Path(__file__).parent / "observer")
                + os.pathsep
                + server_env.get("PYTHONPATH", "")
            )
        server = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=server_env,
        )
        startup = time.perf_counter()
        url = f"http://127.0.0.1:{port}"
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=600)
            ) as session:
                ready = False
                for _ in range(600):
                    if server.poll() is not None:
                        break
                    try:
                        async with session.get(
                            url + "/health", timeout=aiohttp.ClientTimeout(total=2)
                        ) as response:
                            if response.status == 200:
                                ready = True
                                break
                    except (aiohttp.ClientError, asyncio.TimeoutError):
                        pass
                    await asyncio.sleep(1)
                leg["startup_ms"] = (time.perf_counter() - startup) * 1000
                if not ready:
                    leg["startup_error"] = (
                        f"Server did not become healthy; exit={server.poll()}"
                    )
                    save()
                    raise RuntimeError(leg["startup_error"])
                warm = [{**workload[i], "num_inference_steps": 2} for i in range(4)]
                await replay(session, url, warm, leg, warmup=True)
                if any(
                    r["status"] != 200 or not r["image_data_urls"]
                    for r in leg["warmup"]
                ):
                    raise RuntimeError(
                        "Warmup did not return four images; inspect saved responses"
                    )
                if not args.smoke_only:
                    leg["measurement_window_ms"] = await replay(
                        session, url, workload, leg
                    )
                async with session.get(url + "/metrics") as response:
                    (args.output / f"{name}-prometheus.txt").write_text(
                        await response.text()
                    )
                save()
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait(timeout=10)
            leg["server_exit"] = server.returncode
            log.close()
            save()
    report["completed"] = True
    save()


if __name__ == "__main__":
    asyncio.run(main())
