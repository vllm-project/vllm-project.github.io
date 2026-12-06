"""Opt-in import observer for the separate 12-request serving trace.

No eager vLLM imports and no engine file edits. Every spawned Python process
receives this directory on PYTHONPATH only in --trace-only child servers.
"""

import functools
import importlib.abc
import importlib.machinery
import json
import os
import sys
import time

TRACE = os.environ.get("MIXFUSION_BLOG_TRACE_DIR")


def emit(kind, **payload):
    if not TRACE:
        return
    row = {"event": kind, "pid": os.getpid(), "time": time.perf_counter(), **payload}
    with open(os.path.join(TRACE, f"{os.getpid()}.jsonl"), "a") as out:
        out.write(json.dumps(row) + "\n")


def install(module):
    if module.__name__.endswith("base_scheduler"):
        original = module.BaseScheduler.schedule

        @functools.wraps(original)
        def schedule(self):
            result = original(self)
            admissions = []
            for rid in result.scheduled_request_ids:
                req = self._request_states[rid].req
                sp = req.sampling_params
                admissions.append(
                    {
                        "request_id": rid,
                        "height": sp.height,
                        "width": sp.width,
                        "steps": sp.num_inference_steps,
                        "queue_wait_ms": req.scheduler_queue_wait_ms,
                        "current_step": getattr(
                            self._request_progress.get(rid), "current_step", None
                        )
                        if hasattr(self, "_request_progress")
                        else None,
                        "packed": req.mixfusion_info is not None,
                    }
                )
            if admissions:
                emit("schedule", members=admissions, waiting=list(self._waiting))
            return result

        module.BaseScheduler.schedule = schedule
    else:
        original = module.ChunkedJointAdapter.pack_inputs

        @functools.wraps(original)
        def pack(self, module, bound, *, adapter_state):
            start = time.perf_counter()
            result = original(self, module, bound, adapter_state=adapter_state)
            emit(
                "plan",
                hit=adapter_state is not None and result.plan is adapter_state[1],
                cfg_branch=getattr(module, "cfg_branch", None),
                key=result.adapter_state[0],
                inclusive_host_ms=(time.perf_counter() - start) * 1000,
            )
            return result

        module.ChunkedJointAdapter.pack_inputs = pack
    emit("observer_installed", module=module.__name__)


class Loader:
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        return (
            self.loader.create_module(spec)
            if hasattr(self.loader, "create_module")
            else None
        )

    def exec_module(self, module):
        self.loader.exec_module(module)
        install(module)

    def __getattr__(self, key):
        return getattr(self.loader, key)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in (
            "vllm_omni.diffusion.sched.base_scheduler",
            "vllm_omni.diffusion.mixfusion.chunked",
        ):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec and spec.loader:
            spec.loader = Loader(spec.loader)
        return spec


if TRACE:
    sys.meta_path.insert(0, Finder())
