---
layout: post
title: "Testing Async KV-Offload Lifecycles on Pure CPU: Catching Pin Leaks, Double-Frees, and Preemption Races in Under 2 Seconds"
author: "Tong Liu"
date: 2026-12-18
summary: "How vLLM PR #74929 and kv-lifecycle-conformance catch zero-hit pin leaks, refused-handle DMA hazards, preemption hash leaks, and late-callback double-frees on pure CPU in under 2 seconds."
image: /assets/figures/pure-cpu-kv-offload-conformance/hero.png
social_image: /assets/figures/pure-cpu-kv-offload-conformance/hero.png
tags:
  - kv-cache
  - prefix-caching
  - offloading
  - testing
  - vllm-v1
math: true
---

![Async KV-offload lifecycle state machine and five-invariant pure-CPU conformance harness](/assets/figures/pure-cpu-kv-offload-conformance/hero.png)

**Companion RFC & Harness:** [vLLM RFC #74139](https://github.com/vllm-project/vllm/issues/74139) · [vLLM PR #74929](https://github.com/vllm-project/vllm/pull/74929) · [`TongLiu678/kv-lifecycle-conformance`](https://github.com/TongLiu678/kv-lifecycle-conformance) · [5-Engine Survey](https://tongliu678.github.io/posts/kv-offload-lifecycle-bugs/)

> **TL;DR:** When LLM serving engines offload KV caches across GPU HBM, CPU DRAM, local storage, and RDMA/NIXL peers, the hardest production bugs rarely live in attention or quantization kernels. They live in the **asynchronous scheduler–worker lifecycle state machine**—and multi-GPU end-to-end CI almost never triggers the exact timing windows that expose them. By pairing real `Scheduler` and `BlockPool` state transitions with thin backend adapters and five explicit invariants (**I1–I5**), we can catch pin leaks, double-frees, refused-handle DMA hazards, and preemption hash leaks on **pure CPU with zero model weights in under 2 seconds** (and `57.6 ms` across 100 randomized seeds in the standalone conformance harness).

---

## 1. The Hardest KV-Offload Bugs Don't Live in CUDA Kernels

Modern LLM inference engines rely on multi-tier KV-cache offloading (`GPU HBM <-> host DRAM <-> NVMe / L2 / object store <-> remote P2P / NIXL peers`) to sustain long contexts, multi-turn agent histories, and disaggregated prefill/decode (PD) pools.

Once those tiers become asynchronous, every block and transfer handle participates in a concurrent state machine spanning the scheduler, prefix cache pool, offloading connector, and transport worker. The diagram includes optional hold transitions from the standalone reference model; these are not APIs available in current vLLM `main`.

```text
  [Free] ──allocate_and_hash──> [Allocated / Uncomputed]
    ▲                                   │
    │                      pin / hold / prepare_store
    │                                   ▼
    │                        [In-Flight Async DMA] ──reset() / abort()──> [Draining / Tainted]
    │                           │            │                                     │
    └────unpin / release_hold───┴──complete──┴──────late / duplicate callback──────┘
                        (idempotent; ref_cnt >= 0; zero leaks)
```

In practice, production regressions along these edges are notoriously expensive to catch with standard GPU integration tests:

1. **Exact single-step interleavings are required.** A bug might only fire when a higher-priority request exhausts the block pool in the *same* scheduling step that a lower-priority request hashed new blocks, or when `reset_prefix_cache()` lands between an async store submission and a late worker completion.
2. **Failures are often silent or delayed.** A leaked read lock or staged transfer handle doesn't crash on step 1—it quietly pins memory until TTL expiry or slow capacity exhaustion. Worse, serving an uncomputed GPU block after priority preemption returns HTTP 200 OK with subtly corrupted tokens.
3. **GPU CI budgets discourage adversarial fuzzing.** Nobody wants to run 100 randomized seeds of abort/reset/epoch-switch interleavings across multi-GPU runners when each seed spins up model weights.

Over the past few weeks of investigating and fixing lifecycle bugs across **vLLM**, **LMCache**, **NVIDIA NIXL**, **Dynamo**, **SGLang**, and **Mooncake**, the same four failure classes kept reappearing across completely different codebases.

---

## 2. Four Real Failure Modes From Production Codepaths

### Case A — Zero-Hit Fallback & Staged Plan / Read-Lock Leaks

Async KV lookup paths routinely stage a plan, acquire read locks on prefix chunks, or pin host/L2 buffers before the scheduler confirms whether any blocks will actually be used. If the lookup later resolves to **zero usable hits**, or if an SDK session terminates before consuming its staged locks, any missing cleanup on the fallback branch leaks capacity.

```text
  Scheduler / SDK              Connector / Storage Manager
  ───────────────              ───────────────────────────
  lookup_and_plan() ─────────> stage pending plan + acquire read locks
  (later: 0 usable hits
   or early session end)
  drop_or_zero_hit() ──X       [BUG] prior pending commit / read lock never released!
                               └─> blocks stay pinned until TTL or pool stalls
```

This pattern surfaced independently in multiple engines:
- **vLLM ([PR #73351](https://github.com/vllm-project/vllm/pull/73351), merged):** When a lookup returned zero hits or `update_state_after_alloc` dropped hits, a prior pending commit remained un-released; consolidating `_release_plan` on those fallback paths closed the leak.
- **LMCache ([PR #7235](https://github.com/LMCache/LMCache/pull/7235), merged; [PR #7405](https://github.com/LMCache/LMCache/pull/7405), open):** Eviction/deletion paths had to skip read-locked keys in `NativeConnectorL2Adapter.delete` (`#7235`), while the SDK path needed explicit release of unused lookup read locks before ending a session (`#7405`). Even in CacheBlend unified lookup ([`LMCache#7495`](https://github.com/LMCache/LMCache/pull/7495), open), a concurrent `SessionManager.remove(rid)` right around `record_prefetch_result(...)` required a post-handoff session liveness re-check so prefix locks wouldn't be orphaned.

**Lesson:** Zero-hit and early-abort branches are first-class state transitions, not "no-op" fallbacks. Every staged plan or read lock must observe a conservation law on exit.

---

### Case B — Async Submission Failure & Refused Handle Release

Error handling around async DMA / RDMA submission (`NIXL`, `Mooncake`, `ObjectStore`) has a subtle two-sided trap:

1. **If you fail to release handles on exception**, every failed `submit_transfer()` leaks a transport handle and keeps source blocks pinned indefinitely.
2. **If you blindly deregister memory when `release_xfer_handle()` fails**, you create a **DMA use-after-free** hazard: NIXL may have already accepted the write before `transfer()` raised, and it refuses `release_xfer_handle()` precisely because the transfer is still active!

```text
  Sender Worker                       NIXL Agent / Transport
  ─────────────                       ──────────────────────
  initialize_xfer() ────────────────> allocates xfer_handle
  transfer(xfer_handle) ────────────> [transfer started in NIC/backend, then raises!]
  except NixlError:
    release_xfer_handle() ──────────> REFUSED (transfer still active!)
    [BUG A] drop handle & return ───> handle leaked forever
    [BUG B] deregister_memory() ────> DMA writes into freed / reused buffer!
    [FIX]   retain in inflight ─────> keep buffer alive until poll confirms DONE/ERR,
                                      then release_xfer_handle() & complete future
```

We ran into both sides of this trap across the stack:
- **vLLM ([PR #73333](https://github.com/vllm-project/vllm/pull/73333), merged):** When `submit_transfer` raised an exception, NIXL `OBJ` handles were leaked and the transfer job wasn't marked failed cleanly.
- **NVIDIA NIXL ([PR #2919](https://github.com/ai-dynamo/nixl/pull/2919), merged; [PR #2973](https://github.com/ai-dynamo/nixl/pull/2973), open) & Dynamo ([PR #21198](https://github.com/ai-dynamo/dynamo/pull/21198), open):** In `NixlWriteEmbeddingSender`, if `transfer()` raises after NIXL accepts the write and `release_xfer_handle` is refused, the handle must stay in `inflight_transfers`—deferring buffer deregistration and future completion until polling confirms the transfer has reached `"DONE"` or `"ERR"` and release succeeds. Likewise, if `get_xfer_descs()` fails after registration refcounts are incremented, the registration must roll back cleanly while preserving the original exception.

**Lesson:** Exception recovery must distinguish between *"the transport never started"* and *"the transport refused release because work is still in flight."*

---

### Case C — Same-Step Priority Preemption & Uncomputed Cached Hashes

Most memory bugs fail loudly with an `AssertionError` or CUDA illegal memory access. Under `SchedulingPolicy.PRIORITY` in vLLM, we uncovered a silent data-corruption race that returned 200 OK while leaking uncomputed KV blocks across requests:

```text
  Scheduler.schedule() (same step, SchedulingPolicy.PRIORITY)
  ───────────────────────────────────────────────────────────
  1. Low-priority Req A: allocate_slots()
       └─> coordinator.cache_blocks() inserts block_hash(A) -> Block #9
           (Block #9 GPU memory still holds STALE / UNCOMPUTED data!)
  2. High-priority Req B (later in self.running): needs blocks, pool exhausted
       └─> Preempts Req A (which is in scheduled_running_reqs):
             • Removes Req A from scheduled_running_reqs
             • Calls _preempt_request(Req A) -> free_blocks()
             • Forward pass NEVER runs for Req A!
  3. BlockPool.free_blocks()
       └─> Block #9 still has block_hash != None -> appended to TAIL of free_block_queue
       └─> Req B pops unhashed blocks from HEAD; Block #9 survives cached!
  4. Subsequent Req C with matching prefix
       └─> Prefix cache HIT on Block #9 -> reads uncomputed GPU KV memory!
```

- **vLLM ([PR #73405](https://github.com/vllm-project/vllm/pull/73405), merged):** Independently reproduced on NVIDIA H200, this fix enforces a rollback invariant whenever a request in `scheduled_running_reqs` is preempted before execution: all newly hashed uncomputed full blocks (and previously partial blocks completed in the same step) must be evicted from `BlockPool.cached_block_hash_to_block` before freeing. (See the dedicated postmortem: [*Anatomy of a Silent KV-Cache Leak in vLLM Priority Preemption*](https://tongliu678.github.io/posts/vllm-priority-preemption-kv-leak/).)
- **Hybrid Mamba Preemption Boundary ([vLLM PR #75456](https://github.com/vllm-project/vllm/pull/75456), open):** Even when preemption offloading is built cleanly on top of `BlockPool.get_cached_block`, mixing recurrent Mamba states with attention blocks requires strict length guards (`storable_chunks(group, state, boundary) >= required_chunks`) before indexing `group_state.block_ids` or `request.block_hashes` under preemption/reload interleavings.

**Lesson:** Hashing a block before its forward pass runs is only safe if every pre-forward preemption path atomically rolls back those uncomputed hashes.

---

### Case D — `reset()` / `abort()` vs. Late & Duplicate Worker Callbacks

When a client aborts or an evaluation harness calls `reset_prefix_cache(reset_connector=True)`, the scheduler cannot assume asynchronous workers have stopped emitting completions for pre-reset jobs:

The following illustrative reference-model sequence includes the historical delayed-free hold design, not a claim that current vLLM implements `unpin_with_hold`:

```text
  Scheduler / BlockPool                Async Offload Worker
  ─────────────────────                ────────────────────
  1. unpin_with_hold(B) ─────────────> async DMA reading Block B
     (Block B is held; reuse permitted)
  2. reset_prefix_cache() ───────────> clears pool & resets generation
  3. [LATE / DUPLICATE CALLBACK] <──── stale store/load completion for B!
     └─> [BUG 1] decrements ref_cnt twice -> ref_cnt < 0 (double-free!)
     └─> [BUG 2] held block also touched (ref_cnt > 0) -> capacity double-subtracted!
     └─> [BUG 3] P2P server close drops pending store results without flushing!
```

Production cases and a historical reference-model regression illustrate this class:
- **Reset & shared reader pin races ([vLLM #73380](https://github.com/vllm-project/vllm/pull/73380) & [PR #74239](https://github.com/vllm-project/vllm/pull/74239), open):** Late or duplicate worker completion reports arriving after `reset()` can double-free blocks or corrupt shared reader pins unless completion generations are fenced and unpin/release transitions are idempotent.
- **Historical capacity double-subtraction model ([vLLM #73380 review](https://github.com/vllm-project/vllm/pull/73380#issuecomment-7624155399)):** If a model allows a block held for an in-flight copy (`held`) to be re-touched (`ref_cnt > 0`, moving back to `in_use`) before the hold finishes, accounting must not subtract it from both sets. This remains a useful reference-model regression, not a reproduced production bug on current `main`.
- **Teardown flush on P2P offload ([vLLM PR #73298](https://github.com/vllm-project/vllm/pull/73298), merged December 29, 2026):** Closing or abort-draining a P2P server role must flush pending store completions (preserving `StoreResult.success`) rather than stranding peer block state.

---

## 3. Turning Ad-Hoc Bugfixes Into a 5-Invariant Contract (`I1–I5`)

Writing a bespoke mock unit test after every production bug is reactive and leaves adjacent connectors untested. Instead, [vLLM RFC #74139](https://github.com/vllm-project/vllm/issues/74139) distills these failure classes into **five backend-agnostic invariants (`I1–I5`)** that any KV-offloading manager or connector must satisfy:

| ID | Invariant | Exact Contract & What It Catches |
|---|---|---|
| **I1** | **Zero-Hit & Exception Conservation** | Zero-hit fallbacks and submission errors release 100% of staged plans, pins, locks, and handles (`pending_plans == 0`, `leaked_handles == 0`). Catches `vLLM #73351`, `#73333`, `LMCache #7405`, `Mooncake #6308`. |
| **I2** | **Subset-Safe Capacity Accounting** | $1 + \text{in\_use} + \text{held} + \text{free} = \text{total\_blocks}$ and $\text{free} \ge 0$, $\text{min\_ref\_cnt} \ge 0$ hold after *every* operation—even when `held` blocks are simultaneously re-touched ($\text{ref\_cnt} > 0$). |
| **I3** | **Reset / Abort & Preemption Idempotency** | Late or duplicate callbacks after `reset()` never drive `ref_cnt < 0`; same-step priority preemption leaves `uncomputed_cached_hashes == 0`. Catches `vLLM #73405`, `#74239`, `#73380`. |
| **I4** | **Epoch-Taint Monotonicity** | A request crossing weight epochs during online RL sync (`v1 -> unversioned -> v1`) remains tainted until `num_computed_tokens == 0`. Catches cross-version KV contamination (`vLLM #73499` review). |
| **I5** | **Quiesce-Complete Randomized Fuzzing** | Multi-seed randomized sequences of allocate, touch, hold, zero-hit, store failure, late/duplicate callbacks, preemption, epoch switch, and `reset()` assert `I2`/`I3` per step and full quiescence after a zero-token step. |

A quick note on **I2** that came directly out of open community review: in `vLLM` (where block `0` is the sentinel null block), `@RobertLucian` [flagged on RFC #74139 / PR #74929](https://github.com/vllm-project/vllm/issues/74139#issuecomment-7787914455) that capacity accounting with copy-in-flight holds must explicitly track the `held` term:

$$1 + \text{in\_use} + \text{held} + \text{free} = \text{total\_blocks}$$

The `I2` identity is shared across RFC `#74139`, PR `#74929`, and `kv-lifecycle-conformance`: `held` counts only copy-held blocks not already counted in `in_use`. Phase 1 exercises the existing `unpin_blocks(..., on_reuse=...)` path with `held=0`; the standalone model retains the generalized hold accounting. [PR #73356 was closed without merging on December 24](https://github.com/vllm-project/vllm/pull/73356#issuecomment-8038314018), after the proposed hold freed no additional capacity, cost a prefix hit, and a reuse-mid-copy path could not be reproduced on `main`. Phase 2 does not depend on that withdrawn API. [PR #73380](https://github.com/vllm-project/vllm/pull/73380) separately tracks copy-path fixes while retaining the existing pin-until-copy-completion lifecycle.

---

## 4. Inside the `< 2s` Pure-CPU Conformance Harness

### Why Real `Scheduler` + `BlockPool` Beats Mocking the Scheduler

Most unit tests mock away the scheduler and test connector methods in isolation. That hides the exact bugs we care about—because `I1`–`I4` live at the **boundary** between `Scheduler`, `BlockPool`, and the connector.

In [`vLLM PR #74929`](https://github.com/vllm-project/vllm/pull/74929) (Phase 1 pure-CPU conformance harness under `tests/v1/kv_connector/unit/`), we run **real `Scheduler` + `BlockPool` instances** on CPU against thin backend adapters (`OffloadingConnector` with `MockOffloadingSpec`, plus `MultiConnector` with two async stub children) in under 2 seconds. Phase 1 covers `I1`, `I2`, `I3`, and `I5`; `I4` is covered by the standalone reference model.

To make the contract portable across repositories (`LMCache`, `Mooncake`, `NIXL`, `SGLang`, or custom research prototypes) with **zero dependencies**, [`TongLiu678/kv-lifecycle-conformance`](https://github.com/TongLiu678/kv-lifecycle-conformance) factors out the exact same protocol (`KVLifecycleAdapter`) and state snapshot (`PoolSnapshot`):

```python
@dataclass(frozen=True)
class PoolSnapshot:
    """Point-in-time accounting snapshot of a KV block pool and offload manager."""
    total_blocks: int
    in_use: int
    held: int
    free: int
    min_ref_cnt: int
    pending_plans: int
    leaked_handles: int
    active_transfers: int
    uncomputed_cached_hashes: int


class KVLifecycleAdapter(Protocol):
    def snapshot(self) -> PoolSnapshot: ...
    def allocate_and_hash(self, req_id: str, num_blocks: int) -> list[int]: ...
    def mark_computed(self, req_id: str) -> None: ...
    def touch_block(self, req_id: str, block_id: int) -> bool: ...
    def unpin_with_hold(self, req_id: str) -> list[int]: ...
    def release_hold(self, block_id: int) -> None: ...
    def lookup_and_commit(self, req_id: str, num_keys: int) -> bool: ...
    def drop_or_zero_hit(self, req_id: str) -> None: ...
    def prepare_store(
        self, req_id: str, block_ids: list[int], *, fail_on_submit: bool = False
    ) -> int | None: ...
    def complete_transfer(self, transfer_id: int, *, success: bool = True) -> None: ...
    def preempt_request(self, req_id: str) -> None: ...
    def finish_request(self, req_id: str) -> None: ...
    def reset(self) -> None: ...
    def switch_weight_epoch(self, epoch: str | None) -> None: ...
    def advance_prefill(self, req_id: str, tokens: int) -> EpochStatus: ...
    def zero_token_step(self) -> None: ...
```

### Live Output: Reference vs. Fault Models & Phase 2 Adapters

Running `PYTHONPATH=src python -m kv_lifecycle.cli` executes 100 randomized seeds × 120 operations against the reference manager and fault models on a laptop CPU:

```text
KV Offload Lifecycle Conformance Suite (I1–I5, Pure CPU)
========================================================================
[reference] ReferenceKVManager           | PASS           |   57.6 ms | 100 seeds x 120 ops
[fault]     zero-hit-pin-leak            | CAUGHT (I1)    |    0.0 ms | vLLM #73351 / LMCache #7405
[fault]     submit-exception-leak        | CAUGHT (I1)    |    0.0 ms | vLLM #73333 / Mooncake #6308
[fault]     hold-double-subtract         | CAUGHT (I2)    |    0.1 ms | vLLM #73380 review
[fault]     reset-late-callback          | CAUGHT (I3)    |    0.1 ms | vLLM #73380 / #74239
[fault]     same-step-preemption-hash    | CAUGHT (I3)    |    0.1 ms | vLLM #73405
[fault]     non-sticky-epoch-taint       | CAUGHT (I4)    |    0.1 ms | vLLM #73499 review
```

Beyond the baseline fault models, `kv_lifecycle.adapters` now includes three Phase 2 cross-engine reference adapters (`MooncakeConnectorAdapter`, `LMCacheL2Adapter`, and `HybridMambaOffloadAdapter`) alongside regression fault models aligned with `Mooncake#6308`, `LMCache#7548`, and `vLLM#75456`, all verified in a single pure-CPU `pytest` run (`0.34 s` total suite runtime).

### Roadmap: From Phase 1 (`#74929`) to Phase 2

```text
  Phase 1 (vLLM PR #74929 — CPU-only, < 2s)
  ├── Real Scheduler + BlockPool + OffloadingConnector (MockOffloadingSpec)
  ├── MultiConnector with two async stub children (partial completion & abort)
  └── 50-seed x 60-op randomized BlockPool.unpin_blocks(..., on_reuse=...) fuzz loop

  Phase 2 (vLLM RFC #74139)
  ├── Standalone adapters live in kv-lifecycle-conformance (Mooncake, LMCache L2, Hybrid Mamba)
  ├── Expand multi-group hybrid and disk failure coverage using the existing pin lifecycle
  ├── NixlConnector (pull-mode): per-sender DONE tracking & lease-expiry housekeeping races
  └── Hybrid Mamba preemption offload scenarios in vLLM CI (with @guan404ming / vLLM #75456)
```

---

## 5. Cross-Engine Lessons & Call for Phase 2 Collaborators

Even though `vLLM`, `LMCache`, `SGLang`, `Mooncake`, and `Dynamo/NIXL` implement very different data planes (CPU DRAM, POSIX/FS, 3FS, SeaweedFS, UCX/RDMA), their **control-plane state transitions are structurally isomorphic**. When we translated the same read-lock deletion invariants into [`LMCache#7548`](https://github.com/LMCache/LMCache/pull/7548) (`MockL2Adapter.delete` + `FSL2Adapter` post-close cleanup), a single parameterized L2 conformance suite immediately surfaced bugs that backend-specific unit tests had missed.

If you maintain or build a KV-cache connector, storage backend, or RL weight-sync integration:

1. **Try the 30-second standalone sandbox:** Clone [`TongLiu678/kv-lifecycle-conformance`](https://github.com/TongLiu678/kv-lifecycle-conformance), run `pytest -v` or `kv-conformance`, or wrap your own state machine in `KVLifecycleAdapter` to fuzz it under `I1–I5`.
2. **Join Phase 2 in vLLM:** Review or chime in on [vLLM RFC #74139](https://github.com/vllm-project/vllm/issues/74139) and [PR #74929](https://github.com/vllm-project/vllm/pull/74929). Once Phase 1 lands, we are looking to expand vLLM-side Phase 2 coverage across `NixlConnector`, `LMCacheConnectorV1`, and Hybrid Mamba preemption offloading.

For a broader cross-engine taxonomy spanning SGLang HiCache restorable-prefix intersection (`#55857`) and EIC RPC error handling (`#56886`), see the companion survey: [*Five Lifecycle Bug Classes in LLM KV Offloading*](https://tongliu678.github.io/posts/kv-offload-lifecycle-bugs/).

---

*Note on methodology & verification: PR citations reflect public upstream commits and discussions from the December 18, 2026 draft, with #73298 and the #73356/Phase 2 roadmap updated on January 2, 2027; timing figures (`57.6 ms` for 100 seeds × 120 ops in `kv-lifecycle.cli`; `0.34 s` for the 13-test Phase 2 `pytest` suite) were measured locally on CPU. AI coding assistants assisted with drafting and refactoring parts of the conformance tests and prose; all invariants, failure analyses, and code were reviewed and verified by the author.*
