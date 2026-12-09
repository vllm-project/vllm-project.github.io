---
layout: post
title: "vLLM Sleep Now Gives the Trainer the Whole GPU, Leaving Just 3 MiB"
date: 2026-12-07 09:00:00 +0000
author: "Zhixin Huo (Alibaba Cloud), Nils Matteson (Inferact), NVIDIA Team, Ao Shen (Inferact), and Pengrong Xie (SJTU) (alphabetical order)"
summary: "A sleeping vLLM engine now leaves 3 MiB per GPU, down from 16,730 MiB, with sleep in 3–6 s and wake in 4–7 s after the first cycle and accuracy unchanged. Built with NVIDIA and Alibaba Cloud."
image: /assets/figures/2026-12-07-sleep-whole-gpu/hero.png
social_image: /assets/figures/2026-12-07-sleep-whole-gpu/hero.png
tags:
  - reinforcement-learning
  - performance
  - deepseek
---
In colocated RL, vLLM sleeps between rollouts so the trainer can use the GPUs. Anything vLLM leaves on a GPU while asleep is memory the trainer doesn't get. Together with NVIDIA and Alibaba Cloud, we took one setup, DeepSeek-V4.1-Flash with DP4EP4 on a GB300 node (driver 610), from **16,730 MiB** on the busiest GPU during a level-1 sleep (level 1 keeps the weights in host memory and drops the KV cache) down to **3 MiB**. After the first cycle, sleep takes 3–6 s and wake 4–7 s, and accuracy doesn't change.

<iframe class="vllm-embed" src="/assets/interactive_pages/sleep-whole-gpu-memory-steps.html" title="GPU memory per GPU while the engine sleeps" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 640px; border: 0; overflow: hidden;"></iframe>

*Figure 1: GPU memory per GPU while asleep, DeepSeek-V4.1-Flash DP4EP4. Each row builds on the row above.*

**What is in vLLM today.** Merged on main: no CUDA contexts in API servers ([vllm#67756](https://github.com/vllm-project/vllm/pull/67756)), `cudaHostAlloc` backups ([vllm#72037](https://github.com/vllm-project/vllm/pull/72037)), the graph pool release ([vllm#59909](https://github.com/vllm-project/vllm/pull/59909)), NCCL suspend (`--enable-nccl-comm-suspend`) and `CUDACheckpointExecutor` for single-node TP ([vllm#64186](https://github.com/vllm-project/vllm/pull/64186)). Still open in vLLM: locking the backups and worker memory ([vllm#72093](https://github.com/vllm-project/vllm/pull/72093), [vllm#67898](https://github.com/vllm-project/vllm/pull/67898)), pinned staging ([vllm#67899](https://github.com/vllm-project/vllm/pull/67899)) and NUMA binding for the executor ([vllm#67900](https://github.com/vllm-project/vllm/pull/67900)). Checkpoint with DP + EP, which the DeepSeek runs below use, and the other setups in [Step 4](#step-4-beyond-single-node-tp-with-nvidia) need patches from our fork (aoshen02/vllm) and NCCL PRs that are still open. [Try it](#try-it) shows what runs on main.

## What this buys

The trainer gets every byte back. We trained a 46B dense model (Qwen3 architecture, 64 layers, hidden size 6,144) on the same four GPUs with FSDP2 and sequence length 8,192:

| vLLM asleep, per GPU | Micro-batch | Tokens/s per GPU |
|---|---|---:|
| 16.3 GiB (nightly) | 1 | 3,041 |
| 12.6 GiB (part of Step 1) | 2 | 3,235 |
| 4.8 GiB (after Step 1) | 2 | 3,236 |
| 3–129 MiB (after Step 2) | 2 | 3,257 |

Micro-batch 2 fits once vLLM keeps 12.6 GiB or less, which is worth 6–7%. Freeing more adds under 1%.

Waking is also much faster than restarting. A restart loads the weights again (135–175 s) and recaptures 118 CUDA graphs (79–118 s, 9 GiB per GPU). After the first cycle, a wake takes 2–7 s in the tables below and keeps the graphs; the first wake with checkpoint took up to 17.1 s.

We also ran whole colocated RL steps on a smaller model: Qwen3-8B on vLLM TP4 and a 4-rank PyTorch trainer on the same GPUs. Sleep took 1.7 s, wake 2.2–3.0 s, and vLLM's log-probabilities after each weight sync matched the trainer's.

## Step 1: release what vLLM owns (→ 4,887 MiB)

Two vLLM fixes free the first 3,779 MiB on the busiest GPU, 3,410 MiB of it CUDA contexts that sat on GPU0 only: API servers no longer create CUDA contexts ([vllm#67756](https://github.com/vllm-project/vllm/pull/67756)), and the host weight backups are allocated with `cudaHostAlloc` and locked ([vllm#72037](https://github.com/vllm-project/vllm/pull/72037), [vllm#72093](https://github.com/vllm-project/vllm/pull/72093)). Level-1 sleep already discards the workspace and moves the runtime state to host, so three things still sit on each GPU. Figure 2 goes through them one by one. The last one, 4,887 MiB of CUDA context, graph executables and driver state, can only be freed by a checkpoint or a restart.

<iframe class="vllm-embed" src="/assets/interactive_pages/sleep-whole-gpu-step1.html" title="What stays on the GPU during a level-1 sleep" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 440px; border: 0; overflow: hidden;"></iframe>

*Figure 2: One GPU while asleep, by component.*

The weights stay backed up on the host. Level 2 would drop them too, and the trainer would send them back on every wake.

## Step 2: checkpoint each worker (4,887 → 3 MiB)

The CUDA driver can checkpoint a process: it copies the process's remaining GPU memory to host RAM and later puts it back at the same addresses, so captured graphs keep working. vLLM's `CUDACheckpointExecutor` does this for every worker after a normal level-1 sleep. @AlanFokCo (Alibaba Cloud) built it ([vllm#64186](https://github.com/vllm-project/vllm/pull/64186)) on our single-GPU prototype ([vllm#56373](https://github.com/vllm-project/vllm/pull/56373)).

There is one catch. A checkpoint can't contain anything that points into another process, GPU or NIC, such as memory imported from another GPU or buffers registered with a NIC. We call these links. The merged executor avoids them by turning off custom all-reduce, NVLS and symmetric memory. We keep custom all-reduce and NVLS: we release the links before Checkpoint, keep their addresses reserved, and rebuild them after Restore (Figure 3). Cross-node NCCL symmetric memory still has to stay off ([Limits](#limits-and-next-steps)).

<iframe class="vllm-embed" src="/assets/interactive_pages/sleep-whole-gpu-ckpt.html" title="Checkpoint and restore of one worker" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 420px; border: 0; overflow: hidden;"></iframe>

*Figure 3: Checkpoint and restore of one worker.*

Each GPU then shows 3 MiB in `nvidia-smi`, but no process owns it. The workers hold no GPU memory. The 3 MiB (2.5 MiB measured) is the state that UVM, the part of NVIDIA's driver that manages memory shared between CPU and GPU, keeps for that GPU, and it is there as long as any process on the host has initialized CUDA, here vLLM's checkpoint helper. An idle GPU reads 0. Many GPUs showed about 128 MiB more (24 of 28 in our first runs); Step 3 removes it.

## Step 3: remove the 128 MiB residue (→ 3 MiB on every GPU)

The extra 128 MiB belongs to NVIDIA's UVM driver. It appears when the GPU keeps reading the same pageable (not pinned) host memory. [Why some GPUs keep 128 MiB](#why-some-gpus-keep-128-mib) explains the mechanism. Three changes remove it:

- **Pinned staging.** The weight loaders reused pageable CPU buffers for every layer. [vllm#67899](https://github.com/vllm-project/vllm/pull/67899) stages those copies through pinned memory. GPUs with the residue went from 24 of 28 to 6 of 40.
- **A NUMA memory policy on the workers**, which binds each worker's memory to its NUMA node. On two nodes with little host memory pressure it removed the rest: 0 of 88 GPUs had the residue with a policy, against 5 of 24 without (second table under [Results](#results)). On the two nodes with the most pressure, strict binding still left it on 3 of 40 GPUs (first table under [Results](#results)). vLLM's automatic binding sets a soft policy for the checkpoint executor once [vllm#67900](https://github.com/vllm-project/vllm/pull/67900) lands ([Try it](#try-it)).
- **A driver setting.** Loading `nvidia_uvm` with `uvm_disable_sam_migration=1`, which stops the driver from moving ordinary host memory into GPU memory, removes it completely, even under heavy host memory pressure (3 MiB in all 132 GPU samples, 33 sleeps on two nodes). It needs a module reload on each host, so vLLM can't do it for you.

## Step 4: beyond single-node TP, with NVIDIA

The merged executor covers single-node TP with custom all-reduce off. We also needed DP+EP, cross-node IB and RoCE, MNNVL (NVLink across the nodes of an NVL72 rack), NVLS (NVLink SHARP collectives), custom all-reduce and driver 580. Each broke checkpoint in its own way. We cut every failure down to a small CUDA driver program, worked through them with NVIDIA's CUDA and NCCL engineers, and fixed most by releasing and rebuilding the resource in the library that owns it.

One is a driver bug: after Restore, a process loses its subscription to IMEX, the NVIDIA service that brokers FABRIC memory (GPU memory shared across nodes over MNNVL), and can't allocate or import FABRIC memory ([NVIDIA/cuda-checkpoint#64](https://github.com/NVIDIA/cuda-checkpoint/issues/64)). Driver r620, now generally available, fixes it and supports MNNVL checkpoint. On 610, an unofficial `LD_PRELOAD` shim ([cuda-ckpt-fabric-restore](https://github.com/aoshen02/cuda-ckpt-fabric-restore)) works around it.

NCCL now handles its part itself. Its dev branch adds `ncclCommSuspend(comm, NCCL_SUSPEND_GPU)` ([commit](https://github.com/NVIDIA/nccl/commit/314a8723de1559a1b75e5296ad5c347ffd2ad1b9)), which releases peer mappings before Checkpoint and rebuilds them at the same addresses afterwards. NVIDIA ran DeepSeek-V4 TP4 with it. NVLS, MNNVL with FABRIC handles and GIN (GPU-initiated networking) aren't covered yet.

<iframe class="vllm-embed" src="/assets/interactive_pages/sleep-whole-gpu-partners.html" title="Where each fix lives" loading="lazy" scrolling="no" style="display: block; width: 100%; height: 760px; border: 0; overflow: hidden;"></iframe>

*Figure 4: Where each fix lives and its status.*

### What runs with checkpoint

With the patches below, only driver limits remain:

✅ tested end to end in vLLM · 🧪 tested with a driver API or NCCL program only · ❌ blocked in the driver · – not tested

| | Driver 580 | Driver 610 |
|---|---|---|
| Single-node TP | ✅ | ✅ |
| DP + EP | ✅ | ✅ |
| Cross-node IB / RoCE | 🧪 | ✅ RoCE |
| MNNVL | ❌ | ✅ with the IMEX shim |
| NVLS | ❌ | ✅ prototype |
| Custom all-reduce | – | ✅ |

Patches, all open. On our vLLM fork: [aoshen02/vllm#216](https://github.com/aoshen02/vllm/pull/216) (DP + EP, cross-node IB), [aoshen02/vllm#215](https://github.com/aoshen02/vllm/pull/215) (copy-stage deadline that fits large models), [aoshen02/vllm#220](https://github.com/aoshen02/vllm/pull/220) (custom all-reduce), [aoshen02/vllm#239](https://github.com/aoshen02/vllm/pull/239) (NVLink multicast buffers, fused all-reduce/mHC), [aoshen02/vllm#221](https://github.com/aoshen02/vllm/pull/221) (driver 580) and [aoshen02/vllm#222](https://github.com/aoshen02/vllm/pull/222) (Engram all-to-all with DP). In NCCL: [NVIDIA/nccl#2530](https://github.com/NVIDIA/nccl/pull/2530) (IB/GDR), [NVIDIA/nccl#2533–#2536](https://github.com/NVIDIA/nccl/pulls?q=is%3Apr+author%3Aaoshen02) (MNNVL, peer imports, driver 580) and [NVIDIA/nccl#2537](https://github.com/NVIDIA/nccl/pull/2537) (NVLS), some of which `NCCL_SUSPEND_GPU` may replace. On driver 610, MNNVL also needs the IMEX shim above.

### For library authors

DeepEP, NVSHMEM, PyTorch SymmetricMemory and KV connectors that register memory with NICs need the same release-and-rebuild hooks. Driver error codes are vague, so this table only lists what we saw:

| Error | Seen with | What cleared it |
|---|---|---|
| Checkpoint 304 (610) / 999 (r615) | Legacy `cudaIpc` export | Free it, or share cuMem memory by file descriptor |
| Checkpoint hangs | NVLink multicast object | Release before checkpoint, rebuild after |
| Checkpoint 2 (out of memory) | A communicator that was never suspended | Suspend every communicator |
| Restore 2 (out of memory) | Imported FABRIC handle | Release the import before checkpoint |
| Restore 1 (610) / 801 (580) | Mapped peer memory import | Release before checkpoint |
| Restore 801 (580) | Pinned host memory | Unregister around checkpoint |
| FABRIC 800 after restore | IMEX subscription lost (driver bug) | Driver 620, or the IMEX shim on 610 |
| FABRIC re-import 400 after restore | Importing the same FABRIC memory again | Nothing yet |

## Results

DeepSeek-V4.1-Flash, DP4EP4 on one GB300 node, three sleep/wake cycles per run, gsm8k (1,319 questions) before the first sleep and after every wake. Sleep and wake times are per cycle (first / second / third, or first / later for the multi-run rows). `--numa-bind` is vLLM's flag for strict NUMA binding of the workers. These runs predate locking worker memory at startup ([vllm#67898](https://github.com/vllm-project/vllm/pull/67898)), so their first wakes show the slow-first-wake problem it addresses. Software: the vLLM nightly image `vllm/vllm-openai:nightly-153dc046` with our changes from [aoshen02/vllm:blog-validation-fin9](https://github.com/aoshen02/vllm/tree/blog-validation-fin9) (143e7db7d), NVIDIA driver 610.43.02, Linux 6.14.0-1013-nvidia-64k (64 KiB pages).

| Setup | Asleep, per GPU | Sleep (s) | Wake (s) | gsm8k before → after wakes |
|---|---:|---|---|---|
| Nightly, level 1 | 16,730 MiB (first sleep) | 6.9 (first cycle) | 145 (first cycle) | 0.908 → 0.906 / 0.903 / 0.897 |
| + Step 1 | 4,887 MiB | 8.5 / 2.0 / 1.8 | 4.4 / 2.3 / 2.2 | 0.912 → 0.911 / 0.904 / 0.904 |
| + Step 2 (checkpoint) | **3 MiB** (125–129 on some GPUs) | 9.9 / 4.1 / 4.3 | 5.6 / 6.1 / 6.2 | 0.904 → 0.896 / 0.908 / 0.908 |
| + Step 3: pinned staging, 10 runs | **3 MiB** (129 on 6 of 40 GPUs) | 10.8–14.7 / 3.6–5.6 | 4.9–14.0 / 4.6–6.7 | 0.894–0.913 |
| + Step 3: pinned staging and `--numa-bind`, 10 runs | **3 MiB** (129 on 3 of 40 GPUs) | 9.8–10.9 / 3.1–4.1 | 4.7–13.5 / 4.4–6.5 | 0.895–0.912 |

For the nightly we show the memory and times of the first cycle only. Its 145 s wake is the [slow first wake](#slow-first-wake) at its worst: the nightly keeps the host weight backups in pageable memory registered with `cudaHostRegister`, nothing locks them, and after reclaim has aged them, copying the 80 GiB of weights back to the GPU is slow. The locked `cudaHostAlloc` backups of Step 1 remove this. The `--numa-bind` runs that kept 129 MiB ran on the two nodes with the most host memory pressure.

On two more nodes, with little host memory pressure, we alternated three NUMA policies run by run (gsm8k on 200 questions). Strict (`--numa-bind`) takes memory only from the worker's own node; soft, vLLM's automatic binding, prefers that node but can spill over.

| NUMA policy | Runs | Asleep, per GPU | Sleep (s) | Wake (s) | gsm8k |
|---|---:|---:|---|---|---|
| none | 6 | **3 MiB** (129 on 5 of 24 GPUs) | 9.9–15.3 / 4.1–5.6 | 5.6–16.6 / 5.1–6.6 | 0.865–0.910 |
| strict, `--numa-bind` | 14 | **3 MiB** (all 56 GPUs) | 10.0–15.1 / 3.1–3.8 | 4.8–17.1 / 4.6–6.2 | 0.860–0.920 |
| soft, automatic | 8 | **3 MiB** (all 32 GPUs) | 11.5–13.6 / 3.4–4.3 | 4.7–6.5 / 4.9–6.8 | 0.855–0.910 |

On the full 1,319 questions, gsm8k moves by about ±0.01–0.02 between runs of the same engine, with or without sleep (one standard error is 0.008). The 200-question runs vary by about ±0.04, with or without a NUMA policy. We read all of these as unchanged.

Other setups, with checkpoint:

| Driver | Setup | Asleep, per GPU | gsm8k before → after wakes |
|---|---|---:|---|
| 610 | DP8EP8, 2 nodes, MNNVL | 3–129 MiB | 0.904 → 0.900 / 0.905 / 0.906 |
| 610 | DP8EP8, 2 nodes, RoCE | 3–129 MiB | 0.898 → 0.908 / 0.901 / 0.903 |
| 580 | TP4 | 3 MiB | 0.904 → 0.908 / 0.897 / 0.904 |
| 580 | DP4EP4 | 3 MiB | 0.898 → 0.901 / 0.898 / 0.895 |

**Speed.** Turning off custom all-reduce, as the merged executor requires, makes TP4 decode 41% slower at concurrency 1 (6.02 vs 4.26 ms per token). [aoshen02/vllm#220](https://github.com/aoshen02/vllm/pull/220) brings custom all-reduce back (5.03 ms), and [aoshen02/vllm#239](https://github.com/aoshen02/vllm/pull/239) keeps the fused all-reduce/mHC kernel too, matching the default (4.20 ms).

### A second model on main: MiniMax-M3.1-Flash

We also ran the merged executor on a second model: MiniMax-M3.1-Flash with TP4 on one GB300 node (driver 610.43.02), using the vLLM nightly `3d7020db` with three changes. `--disable-custom-all-reduce` now also turns off MiniMax's fused MoE-finalize kernel, whose NVLink multicast buffer otherwise makes Checkpoint hang ([vllm#71959](https://github.com/vllm-project/vllm/pull/71959), merged). We added the locked `cudaHostAlloc` backups from Step 1 ([vllm#72037](https://github.com/vllm-project/vllm/pull/72037), merged after that nightly, and [vllm#72093](https://github.com/vllm-project/vllm/pull/72093)). A fix in the sparse-attention warmup stops every worker from opening a CUDA context on GPU 0 ([vllm-project/MSA#54](https://github.com/vllm-project/MSA/pull/54), open). We used a BF16 KV cache instead of NVFP4, whose prefill needs a newer CUDA toolkit than that image ships.

| Setup | Asleep, per GPU | Sleep (s) | Wake to first token (s) |
|---|---:|---|---|
| Nightly + the three changes | 3 MiB on one GPU, 127–129 MiB on three | 3.1–3.7 | 4.3–6.0 |
| + [vllm#67898](https://github.com/vllm-project/vllm/pull/67898), [vllm#67900](https://github.com/vllm-project/vllm/pull/67900), [aoshen02/vllm#215](https://github.com/aoshen02/vllm/pull/215) | **3 MiB** on every GPU | 2.6–3.1 | 4.2–4.4 |

Each row is five sleep/wake cycles with requests arriving at 0.5 per second. A normal start took 270–350 s on these nodes. After every wake, eight prompts gave the same tokens, chosen-token log-probabilities and top-5 tokens as before the first sleep, and KV cache capacity did not change. Every Checkpoint and Restore finished in 0.9–2.0 s per worker, well inside main's 30 s deadline. Turning off the fused finalize kernel costs 5.8–6.1% output throughput at concurrency 1, 8 and 32, on top of custom all-reduce being off. On main, a client that disconnects while the engine is asleep stops the engine, and [vllm#71958](https://github.com/vllm-project/vllm/pull/71958) fixes that.

### Where sleep and wake time goes

Per rank, cycles 2–3 of the checkpoint run above:

| Phase | Time (s) | What it does |
|---|---:|---|
| **Sleep** | **4.1–4.3** | |
| Weight copy to host | 0.75–1.26 | 80 GiB |
| Unmap, release KV cache and graph pool, suspend NCCL | 0.6–0.8 | |
| Checkpoint | 1.8–2.2 | Copies 4.8 GiB and tears down the context |
| **Wake** | **6.1–6.2** | |
| Restore | 2.2–3.0 | Rebuilds the context and copies 4.8 GiB back |
| Map weight memory | 0.9–1.2 | 532 `cuMemMap`/`cuMemSetAccess` calls |
| Weight copy to GPU | 0.5–1.1 | |
| Resume NCCL | 1.1–1.9 | Re-registers communicator buffers |

The first sleep takes 5–12 s longer because it allocates and locks the host backups (86 GB, or 80 GiB, per GPU). Restore spends most of its time revisiting, page by page, the host memory the worker registered with the GPU (`cudaHostRegister`/`cudaHostAlloc`), so it grows with how much host memory is registered, not with how much it copies. With NUMA binding, the weight copies take 0.4–0.5 s each way instead of 0.5–1.3 s.

The first wake is sometimes slow: up to 17.1 s in the tables above, against 4.4–6.8 s for later wakes with checkpoint. [Slow first wake](#slow-first-wake) explains why.

## Why: on Grace the GPU uses the CPU's page tables

On Grace, the GPU reads host memory through the CPU's own page tables. The kernel changes those entries all the time: NUMA balancing briefly makes them inaccessible to see who touches a page, and reclaim clears their access flag to find pages nobody uses, which is called aging. No data moves, but the GPU side has to catch up. Both remaining problems, the 128 MiB residue and the slow first wake, come from this, and every fix keeps the kernel away from the workers' memory.

### Why some GPUs keep 128 MiB

When the GPU touches an entry that NUMA balancing or aging has just changed, it faults. The UVM driver treats this like any fault on pageable memory and may move the page into GPU memory. For that it takes 128 MiB of GPU memory at once (64 × 2 MiB) and keeps it until the process exits. A NUMA memory policy removes the NUMA-balancing trigger, because the kernel skips NUMA balancing for any process that has one; under heavy host memory pressure, aging can still trigger it. Driver 580 never shows the residue: it always puts faulting pages in CPU memory.

### Slow first wake

The first sleep allocates hundreds of GB of host memory. On a node that is short on memory, reclaim then ages the worker's registered host memory. On wake, Restore walks all of it. For every aged page the kernel sets the access flag again and flushes the TLB (the cache of page-table entries). On Grace each flush also waits for an invalidation in the SMMU, which translates the GPU's accesses to host memory, and in the GPU. In a test program, aging 16 GiB of registered memory took Restore from 0.41 s to 2.43 s.

Three things decide whether it happens:

- **Swap.** Reclaim only ages memory it could move to swap. On a node whose swap was already full, the first wake was never slow. To get the same effect for one container, give it no swap: `docker run --memory X --memory-swap X`.
- **When you lock.** Locking (`mlock`) keeps pages in RAM, and locked pages aren't aged, but locking a page that has already aged doesn't undo it. [vllm#67898](https://github.com/vllm-project/vllm/pull/67898) locks each worker's memory right at startup.
- **Strict binding.** It takes memory only from the worker's own node, so reclaim happens there; soft binding can spill over. Strict binding makes things worse: 8 of 14 strict runs had a slow first wake, against 0 of 8 with soft binding.

## Try it

For 3 MiB on every GPU and a fast first wake, apply [vllm#72093](https://github.com/vllm-project/vllm/pull/72093), [vllm#67898](https://github.com/vllm-project/vllm/pull/67898), [vllm#67899](https://github.com/vllm-project/vllm/pull/67899) and [vllm#67900](https://github.com/vllm-project/vllm/pull/67900), plus the patches for your setup from [Step 4](#what-runs-with-checkpoint). Set `VLLM_WORKER_MULTIPROC_METHOD=spawn` so vLLM binds the workers to their NUMA node, and in Docker add `--cap-add SYS_NICE` and `--ulimit memlock=-1`. The log should show `numactl --cpunodebind=N --preferred=N`. If the host has swap, also run the container without it (`--memory X --memory-swap X`). Under heavy host memory pressure, load `nvidia_uvm` with `uvm_disable_sam_migration=1` as well.

What runs on main today is single-node TP without expert parallelism, on driver 610. Large models may hit main's 30 s Restore deadline (see [aoshen02/vllm#215](https://github.com/aoshen02/vllm/pull/215)). The executor checks the NCCL and all-reduce settings below at startup and names any that are missing; NVLS stays off until [NVIDIA/nccl#2537](https://github.com/NVIDIA/nccl/pull/2537) lands:

```bash
export VLLM_SERVER_DEV_MODE=1 NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0 \
  NCCL_CUMEM_ENABLE=1 NCCL_CUMEM_HOST_ENABLE=0 VLLM_USE_NCCL_SYMM_MEM=0 \
  VLLM_ALLREDUCE_USE_SYMM_MEM=0 VLLM_ALLREDUCE_USE_FLASHINFER=0 \
  VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0 VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm
vllm serve deepseek-ai/DeepSeek-V4.1-Flash --tensor-parallel-size 4 \
  --enable-sleep-mode --enable-nccl-comm-suspend --disable-custom-all-reduce \
  --distributed-executor-backend vllm.v1.executor.cuda_checkpoint_executor.CUDACheckpointExecutor
```

Then, from another shell once the server is up:

```bash
curl -X POST 'localhost:8000/sleep?level=1'
curl -X POST 'localhost:8000/wake_up'
```

## Limits and next steps

- **Driver limits.** After Restore, a process can't import the same FABRIC memory from another node again (error 400), and FABRIC memory mapped with peer access fails to restore, so cross-node NCCL symmetric memory has to stay off.
- **Scope.** This is an in-place sleep on the same host, not migration. NCCL plans support for CRIU (Checkpoint/Restore In Userspace) and resuming on another node.
- **Residue without the driver setting.** Under heavy host memory pressure, a NUMA policy alone can still leave 128 MiB on a GPU.
- **Rare slow first wake.** With worker memory locked at startup, 2 of 32 runs on four nodes still had a slow first wake, and we haven't found which pages aged first. Running without swap avoids aging altogether.
- **Next.** Land the vLLM PRs, move the NCCL side to `NCCL_SUSPEND_GPU` and run DP8EP8 over IB on driver 580.

## Acknowledgments

Thanks to [@penguin-wwy](https://github.com/penguin-wwy) (Wizard Intelligence Learning Lab, WILL) for opening the original issue ([vllm#59055](https://github.com/vllm-project/vllm/issues/59055)) and to the vLLM maintainers for reviews.

## Appendix: details

**Runtime state.** It stays offloaded (438 MiB host per GPU) because it mixes scratch buffers with constants built at startup. Of it, 168 MiB never changes and 247 MiB are per-step index buffers that padded CUDA-graph rows read, so dropping them would need zeroing on wake and a change in every attention backend, for at most 247 MiB of host memory.

**Where the 128 MiB residue comes from.** We found the loader copies by intercepting `cudaMemcpyAsync`: routed-expert shards that `copy_` stages and the MXFP8 scale loader's `repeat_interleave` built pageable CPU temporaries that the allocator handed back at the same address for every layer. After pinned staging, the rest came from small pageable tensors in the worker's `malloc` heap: each worker took about 7,700 GPU faults on pageable memory during startup, and on the GPUs with the residue one of them took the 128 MiB. The exact amount, 125–129 MiB, is the 2.5 MiB of driver state plus 2 MiB for each unused chunk of the batch. Clearing the access bit on a test buffer (`madvise(MADV_COLD)`) reproduces it on 24 of 24 GPUs; moving its pages to the other NUMA node does not (0 of 24). Locking memory from process start does not help (2 of 8 GPUs), because NUMA balancing also scans locked memory. On two other heavily pressured nodes (630–670 GB of page cache), unbound workers left it on 5 of 24 GPUs, strict binding on 0 of 24 and soft binding on 1 of 24. With `uvm_disable_sam_migration=1`, a test program left it on 0 of 16 GPUs against 15 of 16, and the full setup was at 3 MiB in all 33 sleeps on two nodes, with no change in gsm8k or timing.

**Why driver 580 has no residue.** Both drivers run Grace memory in CDMM mode, where the driver manages GPU memory instead of giving it to Linux as a NUMA node. In driver 580, UVM's fault path always picks the nearest CPU node for a faulting page (`uvm_ats_faults.c`); driver 610 can pick GPU memory.

**Slow first wake, measured.** Without locking either the host backups or worker memory, the first wake took 18–24 s with checkpoint and 145 s on the nightly. Sampling the driver's checkpoint threads with bpftrace at 499 Hz, two slow runs (16.9 and 15.9 s) spent about 10 s on the CPU, 66 % of the extra samples in the flag-reset and TLB-flush path (none in fast runs). In the 16 GiB test, invalidations went from 17.8 thousand to 280 thousand, about one per 64 KiB page. The same aging pass with swappiness 0, which is how the kernel behaves with full swap, left Restore at 0.42 s. The never-slow node had its 8 GB of swap full; the slow node had 7.6 GB free; no worker page was ever swapped out. Locking first and aging second gave 0.40 s; aging first and locking second gave 2.45 s. The first version of vllm#67898 locked at the first sleep and left 3 of 28 first wakes slow; locking at startup (`mlockall(MCL_CURRENT | MCL_FUTURE | MCL_ONFAULT)`, which also covers the checkpoint image) gave 4 of 4 fast runs on the slow node. Strict binding kept `numa_miss` near 0, so all reclaim happened on one node.

**Where Restore's time goes.** Each restore takes about 9 million minor page faults per worker (107.2 million per run of four workers and three restores, within 0.1 % across six traced runs), each re-establishing the page-table state of a page that is already present, at under 1 µs. 69 % fall in the two tables of DeepSeek-V4.1's Engram memory module, kept in host memory in `/dev/shm` (94 GiB, registered with `cudaHostRegister`) and 30 % in `cudaHostAlloc` buffers such as the weight backups.

**Decode speed with checkpoint.** Time per output token (TPOT) at concurrency 1, driver 610, checkpoint vs default: 4.20 vs 4.26 ms for TP4 with custom all-reduce and fused all-reduce/mHC (aoshen02/vllm#239); prototypes: 5.60 vs 5.60 ms for TP4 with NVLS, and 7.15 vs 7.13 ms for DP4EP4 with Engram's peer exchange kept on (a separate prototype; aoshen02/vllm#222 turns it off). With custom all-reduce off, TP4 takes 6.02 ms.

**Automatic NUMA binding.** It did not engage at first for three reasons: Docker's default seccomp profile blocks `get_mempolicy` and `set_mempolicy` (`--cap-add SYS_NICE` allows them), it needs the `spawn` start method, and it only accepted the `mp` and `uni` executor names, which [vllm#67900](https://github.com/vllm-project/vllm/pull/67900) extends to their subclasses. Otherwise vLLM logs "Automatic NUMA binding unavailable on this host" and starts unbound. Without vllm#67900, `--numa-bind` gives the same 3 MiB with strict binding, with more slow first wakes when host memory is tight.

<script>
(function () {
  // Resize embedded interactive figures to their content height (they post it when framed).
  window.addEventListener('message', function (event) {
    var d = event.data;
    if (!d || d.type !== 'vllm-embed-resize' || typeof d.height !== 'number') return;
    var frames = document.querySelectorAll('iframe.vllm-embed');
    for (var i = 0; i < frames.length; i++) {
      if (frames[i].contentWindow === event.source) {
        frames[i].style.height = Math.ceil(d.height) + 'px';
      }
    }
  });
})();
</script>
