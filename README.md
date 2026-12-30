# Erick Murillo

**Blackwell (`SM120`/`SM121`) TileLang & CUDA Kernel Engineer** · Multi-node ConnectX-7 RoCE Inference · 0-ULP Verification

I debug GPU compiler passes, optimize quantized/speculative-decoding kernels, and publish unconfounded multi-node benchmarks on an in-house **4× NVIDIA GB10 lab** (3-node ConnectX-7 RoCE triangle + 1 dedicated build/test node).

---

## Upstream Contributions

| Status | Repository / Ref | Summary |
|---|---|---|
| **Merged PR** | [`JordiPosthumus/ExamReflex#1`](https://github.com/JordiPosthumus/ExamReflex/pull/1) | Merged + `README.md` contributor credit: fixed PyTorch Boundary-30 DPO KL cache/train length mismatch (`160`/`106`/`138`/`426` pairs) and K2-vs-K3 divergence, `TinyERC5` `mm1_` keying (`226` unique rows) & step-120 export, plus lossless chunked FP32 `log_softmax`. |
| Open PR | [`vllm-project/vllm#79120`](https://github.com/vllm-project/vllm/pull/79120) | Routed Qwen4 NVFP4 KV attention to FlashInfer `cake_qsa_nvfp4` on SM12x (GB10/SM121; pairs with `flashinfer#11567`): **`2.88×`** KV capacity vs. BF16 / **`1.62×`** vs. FP8 at 4 GiB, `-6%` 38K TTFT, `93.2%` GSM8K (250, matches Triton), DCO green. |
| Open PR | [`flashinfer-ai/flashinfer#11567`](https://github.com/flashinfer-ai/flashinfer/pull/11567) | Enabled native GB10 `sm_121a` support for NVFP4 KV-cache attention (`cake_qsa_nvfp4`): registered the arch and fixed 22 `__CUDA_ARCH__ == 1200` guards that silently dropped SM121 to the SM80 path. Qwen4-35B-A3B decode attention **`1.25×–2.61×`** faster than BF16 KV and **`1.41×–3.54×`** faster than FP8 KV (`rows=1..64`, cos `0.9955` vs BF16; `71` passed on GB10). |
| Open PR | [`flashinfer-ai/flashinfer#11566`](https://github.com/flashinfer-ai/flashinfer/pull/11566) | Host-side 16B `output` alignment check in CUTLASS fused MoE (misaligned views previously poisoned the CUDA context) + SM12x NVFP4 CUDA-graph regression test for `#2776`; confirmed `#2776` no longer reproduces on GB10 (`92/92` tactics, all `51` vLLM graph sizes bit-exact, `compute-sanitizer` clean). |
| Open PR | [`vllm-project/vllm#78913`](https://github.com/vllm-project/vllm/pull/78913) | Startup (non-profiling, main + speculator groups) and `FlashInferImpl.forward` guard warning when NVFP4 KV pools exceed FlashInfer XQA's 32-bit scale-factor page offset limit (`vllm#77946` / `flashinfer#11310`), printing the exact safe `--kv-cache-memory-bytes` cap. |
| Open PR | [`flashinfer-ai/flashinfer#11556`](https://github.com/flashinfer-ai/flashinfer/pull/11556) | Extended `_heuristic_func_bmm_fp8` on SM12x (`#9557`) to prefer `cuBLAS` over `cutlass_sm12x` for large unaligned-`N` FP8 weights at `M=3..32`: **`3.28×–4.23×`** faster on GB10 `SM121` LM-head shapes (`128320×4096`, `202048×6656`) while keeping aligned-`N` (`151936×5120`) on `cutlass_sm12x` (`14–24%` faster); `61` autotuner tests pass on GB10, CodeRabbit Minimal risk. |
| Open PR | [`sgl-project/sglang#62534`](https://github.com/sgl-project/sglang/pull/62534) | Guarded `safe_next_a/b` and `safe_norm_a/b` in `sparse_gqa_prefill_sm120.cuh` to match Triton `#56346`, eliminating `NaN`s on empty/all-masked rows and leading all-`-1` blocks (`30/30` byte-exact vs. both Triton references, `0` extra regs / `0` spills; independently verified on real SM120 RTX PRO 4000). |
| Open PR | [`flashinfer-ai/flashinfer#11441`](https://github.com/flashinfer-ai/flashinfer/pull/11441) | Handled non-finite scores and ragged bounds in `sm120_dsa_indexer` (`34304eb5`, fixes `#11429`): independently verified on RTX PRO 6000 Blackwell (`sm_120`, CUDA 13.2 & 13.4) with **`405/405` passed** and `-1.4%` to `+0.8%` vs. `main` at `9K–40K` keys (`397 passed, 8 deselected` on GB10 `sm_121a`, `REG:168`/`64` `STACK:0`, CodeRabbit Low risk). |
| Open PR | [`tile-ai/tilelang#5505`](https://github.com/tile-ai/tilelang/pull/5505) | Declined warp specialization in `ProducerConsumerWarpSpecialized` when versioned shared buffers escape `T.Pipelined` (pre/post-loop) or conflict in `num_stages` (fixes `#5386`; `sm_90`/`sm_100`/`sm_120`/`sm_121` compile clean, live GB10 `max_abs_diff = 0.015625`, `122/124` transform tests pass; 2 existing 128/144 KiB tests exceed GB10's 101 KiB smem cap). |
| Open PR | [`tile-ai/tilelang#5482`](https://github.com/tile-ai/tilelang/pull/5482) | Declined producer-less/consumer-less pipelines in `RoleBasedScheduler::FinalizePipeline()` (fixes `#5460`; `46` auto_schedule + `79/79` materialize_ws pass; GB10 `max_abs_diff = 0.000010`). |
| Open PR | [`tile-ai/tilelang#5475`](https://github.com/tile-ai/tilelang/pull/5475) | Fixed `int64 vs. int32` `TypeError` in `LowerHopperIntrin`, `LowerSharedBarrier`, and `LowerSharedTmem` election guards under `tl.config_index_bitwidth` + `tl.disable_shuffle_elect=True` across `sm_90`/`sm_90a`/`sm_100a`/`sm_120` (fixes `#5455`; GB10 CUDA 13.4 `max_abs_diff = 0.0`). |
| Open PR | [`tile-ai/tilelang#5369`](https://github.com/tile-ai/tilelang/pull/5369) | Added `"memory"` clobbers to 16 of 17 barrier/fence inline `asm volatile` wrappers in `barrier.h` with two-phase `mbarrier` handoff regression tests (SM90+ gated; `5/5` passed on GB10). |
| Open PR | [`christopherowen/spark-ds41f#1541`](https://github.com/christopherowen/spark-ds41f/pull/1541) | Added ARM64 `dsb sy` full-system drain after `CTRL_ROWS_SEQ` `stlr`, GPU slow-poll `nanosleep` + `fence.acq_rel.sys` + pre-trap `fence.sc.sys` re-check, and post-trap diagnostic tag (fixes `#1531`; stdlib `unittest` + ARM64 `gcc -Wall -Wextra` clean, `20,000`-step GB10 stress run `failed=0`). |
| Open PR | [`christopherowen/spark-ds41f#1529`](https://github.com/christopherowen/spark-ds41f/pull/1529) | Isolated a 2-file (`+289/-13`) exact per-tile top-2 fix in the MXFP8 DSpark Markov draft head: **`+1.8%–2.4%`** on prose `c1–c4`, **`+0.58%`** 10-pt agg tok/s (`+0.83%` w/ 1M Engram), `+9.10` unweighted 10-pt pct-sum (`0-ULP`, zero new flags). |
| Merged Credit | `christopherowen/spark-ds41f` (`36c413a2c`) | Co-authored credit for `doctor --download` resilience (`#1430`) and TP3 16K prefill enablement (`#1452`). |
| Issue / RCA | [`christopherowen/Sonar#2`](https://github.com/christopherowen/Sonar/issues/2) | Root-caused chunk-boundary false-positive batch-invariance failures from dual-reasoning SSE payloads (`sonar/matrix.py:526-544`). |

---

## Recent Engineering Receipt: Why the Boring Control Arm Wins

While optimizing DeepSeek-V4.1-Flash-1214 (`tp3-triangle`, 3× GB10 over ConnectX-7 RoCE, `KV 4.91 GiB`, `dgx-spark-memory-saver 0.4.2`, `TinyERC4`), a full 5,200-line top-2 speculative tree stack looked like a clear win over an older baseline (`+4.01%` 8-pt sum). Running an unconfounded 4-arm control flipped the conclusion:

- Full 5,200-line tree stack (`v3e`, `TREE=1`): `3,651.7` agg tok/s (`+6.29` unweighted 10-pt pct-sum)
- Same branch w/ tree off (`off491`, `TREE=0`): `3,659.5` agg tok/s (`+9.40` unweighted 10-pt pct-sum)
- Standalone 289-line MXFP8 per-tile top-2 commit (`e120a7d28`): `3,655.5` agg tok/s (**`+0.58%`**, **`+1.8%–2.4%`** prose `c1–c4`, `+9.10` unweighted 10-pt pct-sum) at `+3.3–3.7 µs/call`, `0-ULP`
- Sizing the Engram host cache `262K → 1M` (`+0.40 GiB`/rank) on the same PCIe Gen4 NVMe nodes cut decode NVMe read wait by **`-80%`** (`~21.4 s → ~4.2 s`/node), reaching **`3,664.6` agg tok/s** (`10/10` points green)

We archived the 5,200-line branch and opened the clean 2-file PR ([`#1529`](https://github.com/christopherowen/spark-ds41f/pull/1529)) instead.

---

## Featured Lab Repositories

- **[`erickmsoftware/vllm-spark-tp`](https://github.com/erickmsoftware/vllm-spark-tp)** (`v0.4.0`) — Zero-copy `N`-node (`TP=2/3/4`) ConnectX-7 UMA RDMA collectives (`vec128`, shard-only `ReduceScatter`, selective CQ, 1-hop dual-port `N=3` switchless triangle, `dlopen("libibverbs.so.1")` ABI shim) + non-power-of-two Flex-TP (`TP=3/5/6/7`) virtual head/`lcm(pad, tp)` vocab padding plugins for vLLM on Blackwell `GB10` (`SM121`). **Verified on real GB10 hardware (`211/211` live CUDA+UMA+ABI+vLLM tests green, `0-ULP` FP32-ref verified).** **Live 200G RoCEv2 (`v0.4.0`):** `TP=2` `4 KiB` **`9.81` vs `52.50 µs` (`5.35×`, crossover `>4 MiB`)**; `TP=3` switchless triangle `4 KiB` **`11.07` vs `80.03 µs` (`7.23×`, crossover `>2 MiB`)**, `1 MiB/rank` shard-only `ReduceScatter` **`2.95×` faster** than full-buffer. **Live upstream `vLLM 0.35.0rc1` `Qwen/Qwen3-8B-FP8` `vllm serve` E2E (exact greedy match):** `TP=3` **`+6.8%` decode at `c=1`** (`63.07` vs `59.08` tok/s/user) / **`+3.1%` at `c=16`**; `TP=2` **`+3.2%` at `c=1`** / **`+2.2%` at `c=16`**.
- **[`erickmsoftware/sm121-lab`](https://github.com/erickmsoftware/sm121-lab)** — Reproducible Blackwell `SM120`/`SM121` (GB10) STREAM, dense GEMM, CUDA Graph overhead, `/proc/diskstats` NVMe stall profiler, and `0-ULP` determinism harnesses with committed GB10 baseline JSON (`221.86 GiB/s` STREAM, `102.59 TFLOPS` BF16 GEMM, `3.89×` CUDA Graph launch speedup) + [NVFP4 KV-cache case study](https://github.com/erickmsoftware/sm121-lab/blob/main/case-studies/fp4-kv-gb10.md) (`2.88×` KV capacity vs BF16, `93.2%` GSM8K).

---

## Hardware Testbed & Methodology

- **Cluster:** 3× ASUS Ascent GX10 (`GB10` / `SM121`, switchless ConnectX-7 RoCE fabric, PCIe Gen4 NVMe)
- **Build & Verification Node:** 4th dedicated `GB10` (`SM121`, CUDA 13.4) for isolated compiler builds & regression tests without disturbing serving runs
- **Focus Areas:** TileLang/CUDA compiler passes, MXFP8/MXFP4 kernels, speculative decoding, NVMe KV/Engram offload, CUDA graph capture, switchless RoCE
- **Standard:** Unconfounded A/B controls, raw benchmark logs, and `0-ULP` determinism verification before any performance claim

---

## Consulting: Remote Inference Profiling & Optimization

Remote, asynchronous work delivered through a private Git repository for teams serving their own models, especially with vLLM on `SM120`/`SM121` GPUs.

| Service | Price | Deliverables |
|---|---|---|
| **Profiling audit** (1 model, 1 GPU; 3–5 days) | From **$900** | Profile and a ranked list of optimization opportunities |
| **Optimization sprint** (1–2 weeks) | From **$2,700** for 1 week; from **$4,500** for 2 weeks | Fixes, before/after end-to-end benchmarks, correctness checks, raw logs and patches ready for upstream submission |
| **Async support retainer** (up to 8 h/month) | From **$720/month** | Written answers, checks after software updates and small fixes to delivered changes |

See the [full offer and terms](offer.md), or the case study [NVFP4 KV cache on NVIDIA GB10](https://github.com/erickmsoftware/sm121-lab/blob/main/case-studies/fp4-kv-gb10.md). To get in touch, use [**GitHub Discussions**](https://github.com/erickmsoftware/erickmsoftware/discussions) or [**LinkedIn**](https://www.linkedin.com/in/erickmsoftware/).

---



GitHub Sponsors onboarding is currently underway (`FUNDING.yml` is already configured across `erickmsoftware` repositories and will activate automatically once published).

- **Goal:** Open `SM120`/`SM121` testbed upgrade (3× PCIe Gen5 NVMe for reproducible 1M-context offload studies) + dedicated weekly upstream kernel PRs.
- **Reach out** for team sponsorships, hardware loans, or fixed-scope 1–2 week `SM120`/`SM121` profiling & `0-ULP` kernel sprints via [**GitHub Discussions**](https://github.com/erickmsoftware/erickmsoftware/discussions) or [**LinkedIn**](https://www.linkedin.com/in/erickmsoftware/).
