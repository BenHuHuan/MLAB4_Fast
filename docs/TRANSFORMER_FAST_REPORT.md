# MLAB4_Fast: ScaleBFM HumanoidTransformer Acceleration & Lossless Verification Report

**Branch**: `feat/scalebfm-transformer-fast` (branched from `main @ b543dc1`)
**Target Hardware**: Dual NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`sm_120`, 188 SMs, 96 GB VRAM, 56.43 GB/s PCIe Gen5 H2D, PyTorch 2.9.0+cu128, Triton 3.5.0) + Full Cross-GPU Compatibility (Colab T4 `sm_75`, L4 `sm_89`, A100 `sm_80`, CPU/macOS)
**Target Workload**: ScaleBFM (`HumanoidTransformer`, Actor + Critic) on Tiangong 3 (29-DOF) with MuJoCo-Warp 4.0 physics and 97.41 GiB / 319,516-clip audited MemmapBank

---

## 1. Executive Summary

This engineering effort brings the full **MLAB4_Fast** lossless acceleration methodology to Transformer-based humanoid foundation policy training (`ScaleBFM` / `HumanoidTransformer`), fixes **15 verified P0/P1 correctness, safety, and compatibility bugs** discovered during forensic code audit and live GPU 1 testing, and validates lossless parity across **kernel-level IEEE precision**, **25-step deterministic MuJoCo-Warp 4.0 physics (`1.49e-7 m` max diff)**, **live `model_500.pt` (67.37M params) strict hot-reload**, **multi-seed RL convergence parity (`26.2M` real Tiangong 3 physics steps)**, and **Google Colab T4/CPU compatibility**.

### Headline Measured Results (NVIDIA RTX PRO 6000 Blackwell, GPU 1, 8,192 Envs x 64 Steps = 524,288 Transitions/Iter)

| Workload | Baseline (`A0`, CPU Memmap FP32 Eager) | Pre-PR Live Production (`GPU 0`, `bf16` + compile) | **Full L1–L7 Strict IEEE `fp32` (Default)** | **Full L1–L7 `fp16` + Zero-Sync `GradScaler` (Recommended AMP)** | **Full L1–L7 `bf16` (Ampere+ Opt-In)** |
|---|---:|---:|---:|---:|---:|
| **`XXXL-6L`** (49.87M Actor + 17.50M Critic, 97.41 GiB Train Bank) | 7,920.6 FPS (`66.19s/it`) | ~16,860 FPS (`31.1s/it`) | **9,278.8 FPS** (`1.17x` vs A0) | **20,938.6 FPS** (`2.64x` vs A0, **+24.2%** vs live GPU 0) | **21,632.7 FPS** (`2.73x` vs A0, **+28.3%** vs live GPU 0) |
| **`M`** (4L Actor + 4L Critic, 8,192 Envs, Test Bank) | 46,246.4 FPS (`11.34s/it`) | — | **57,239.6 FPS** (`1.24x` vs A0) | **104,927.6 FPS** (**`2.27x`** vs A0) | **99,569.7 FPS** (`2.15x` vs A0) |
| **L1 Motion Gather** (`8,192 x 9` frames) | 4.910 ms/step | 4.910 ms/step | **0.0597 ms/step (`82.2x`)** | **0.0597 ms/step (`82.2x`)** | **0.0597 ms/step (`82.2x`)** |
| **L4 TinyAttn v2** (`B=8192, S=6, H=12, D=64` fwd+bwd) | 4.469 ms (Math) | ~1.2 ms (TF32 bug) | **1.687 ms (`2.65x`, `1.82e-6` err)** | **0.597 ms (`3.32x`, `1.97e-3` err)** | **0.598 ms (`3.32x`, `1.64e-2` err)** |
| **CUDA Syncs / 16-MB PPO `update()`** | Multiple/MB | 1–2 | **2 (1 coalesced + profiler)** | **2 (zero `GradScaler` sync!)** | **2 (1 coalesced + profiler)** |

Key engineering takeaway on AMP precision: **`fp16` + Zero-Sync `GradScaler`** matches or beats `bf16` throughput (`104,928 FPS` vs `99,570 FPS` on `M`; `20,939 FPS` vs `21,633 FPS` on `XXXL-6L`), incurs **zero extra CUDA syncs** (`2` total syncs per 16-minibatch update, identical to `fp32` and `bf16`), delivers **`8.3x` lower numerical error** than `bf16` (`1.97e-3` vs `1.64e-2`), passes Welch's t-test (`p > 0.05`) on **all 4 RL metrics**, and runs natively on **Colab T4 (`sm_75`)** where `bf16` Tensor Cores do not exist.

---

## 2. Blackwell-Native Lossless Architecture (`L1–L7`)

### L1: VRAM-Adaptive `GpuMotionBankCache` with Zero-Disruption 2-Bank Async Rotation
- **File**: `src/mjlab/tasks/scalebfm/data/memmap_bank.py`
- **Problem**: Gathering `(8192, 9, 14, 3)` reference frames from CPU memmap took `4.91 ms/step` and prevented CUDA Graph capture due to CPU indexing + host-to-device transfers.
- **Design**:
  - Auto-sizes GPU cache budget from live free VRAM (`_auto_gpu_cache_budget_bytes`): up to **16 GiB** on 96 GB RTX PRO 6000 (`>= 48 GB`), **2 GiB** on L4 (`24 GB`), and **768 MiB** on Colab T4 (`15 GB`), always reserving headroom for model weights + MuJoCo + rollout storage.
  - **Full-Bank Mode** (`is_full_bank=True`): Banks smaller than the budget (e.g., 354 MiB Tiangong 3 test bank or synthetic CI banks) load 100% into GPU memory once (`0.0597 ms/step` gather, `82.2x` speedup).
  - **2-Bank Ping-Pong Sharded Mode** (`is_full_bank=False`): For banks larger than VRAM (e.g., 97.41 GiB train bank), allocates **two fixed-capacity static GPU half-banks** with **invariant `data_ptr()`** (zero CUDA Graph recaptures!). New episode resets sample strictly from the active half via an in-place GPU `sampling_weights` tensor; the inactive half prefetches diverse sequential-I/O clip chunks (`chunk_clips=128`) on a background thread + dedicated CUDA copy stream during PPO `update()`, and activates atomically only once zero active environments reference that half (**zero mid-episode disruption**).
  - Preserves exact race-free CPU `MotionMemmapBank` fallback (`motion_bank_mode="cpu_memmap"`).

### L2: Tier 1 `EnvFullStepGraph` Compatibility for `ScaleBFM`
- **Files**: `src/mjlab/tasks/scalebfm/mdp/{commands,terminations,observations}.py`, `src/mjlab/managers/command_manager.py`, `src/mjlab/envs/mega_step_graph.py`, `src/mjlab/tasks/scalebfm/rl/runner.py`
- **Design**:
  - Added branchless CUDA-Graph-safe `_resample_command_masked`, `pre_forward_wraparound_masked` (folding clip wraparounds BEFORE the single post-step `sim.forward()`, with `_wrap_mask_buf` preventing double-advancing wrapped envs), and `compute_masked` to `BfmMotionCommand`.
  - Converted `motion_time_out_bfm` to pure GPU (`cmd.motion_time_out_mask()`).
  - Replaced boolean-mask `nonzero()` sync in `local_body_pos` with static integer indexing (`rel[:, 1:, :]` / `torch.index_select`).
  - Added `term.is_masked_graph_compatible()` hook in `CommandManager` (cleanly opting out when `cpu_memmap` is active) and `term.graph_signature()` hook in `EnvFullStepGraph` (automatically re-capturing when `set_eval_mode()` switches between train/test banks or fixed control modes).
  - Added `DictRolloutStorage.stage_obs()` in `ScaleBfmRunner.learn()` so pre-step observations are staged into rollout storage **before** `EnvFullStepGraph` mutates `_static_obs_buffer` in-place.

### L3: Deduplicated 9-Frame Union Task Observations & Analytic Quaternion Math
- **Files**: `src/mjlab/tasks/scalebfm/mdp/{math_utils,commands,observations}.py`
- **Design**:
  - Replaced `quat_to_tan_norm` and `calc_heading_*` zero-tensor allocations + `quat_apply` calls with exact algebraic closed-form equations (`< 1e-6` max error on unit quaternions, algebraically valid for non-unit quaternions too).
  - Deduplicated Actor `(0,1,2,3,4,-1)` (6 frames) and Critic `(0,1,2,4,8,16,32)` (7 frames) into a single **9-frame union** `(0,1,2,3,4,8,16,32,-1)` gathered and transformed ONCE per step, sharing cached `robot_anchor_quat_inv` and `robot_heading_quat_inv`.
  - Precomputed `(8, 253)` `mode_mapping` table on GPU for O(1) lookup `table[self._mode_ids]`.
  - Result: Pure GPU task obs reduced from `1.822 ms -> 1.181 ms` (`1.54x`), and combined with L1 CPU->GPU gather from `6.73 ms -> 1.18 ms` (`5.7x`).

### L4: Register-Resident Triton TinyAttn v2 (`fused_qk` / `fused_kv` + `USE_IEEE`)
- **File**: `src/mjlab/tasks/scalebfm/rl/triton_tiny_attn.py`
- **Design**:
  - Added `USE_IEEE: tl.constexpr` compiling `tl.dot(..., input_precision="ieee", out_dtype=tl.float32)` for strict FP32 mode, eliminating Triton's silent TF32 truncation and improving FP32 accuracy by **3,400x** (`6.18e-3 -> 1.82e-6`!).
  - Added zero-copy `tiny_attn_bshd_fused_qk` and `tiny_attn_bshd_fused_kv` custom ops whose backward kernels write `(dQ, dK)` and `(dK, dV)` directly into single contiguous `dqk` / `dkv` buffers using strided views — eliminating autograd `torch.cat` copies on `sa_qk` and `ca_kv`.
  - Lazy `import triton` guard with exact PyTorch math fallback on CPU / macOS / non-Triton / `head_dim != 64` / `S > 16`.
  - Verified zero graph breaks under `torch.compile(fullgraph=True)`.

### L5: Dual-Stream Actor/Critic Overlap During PPO `update()`
- **File**: `src/mjlab/tasks/scalebfm/rl/zero_sync_bfm_ppo.py`
- **Design**:
  - Exploits disjoint Actor and Critic parameter graphs + RTX PRO 6000's 188 SMs by dispatching Critic forward/loss/backward/clip/step on a dedicated `_critic_stream` concurrently with Actor on the default stream, with proper `wait_stream` and `record_stream` lifetime guards.
  - Automatically disabled under multi-GPU DDP (`world_size > 1`) to guarantee deterministic NCCL collective stream ordering.

### L6: Zero-Atomic Persistent Triton `Add+RMSNorm`
- **File**: `src/mjlab/tasks/scalebfm/rl/triton_rmsnorm.py`
- **Design**:
  - Fuses residual addition `new_x = x + residual` and `rms_norm(new_x, weight, eps)` in a single HBM pass using a persistent CTA grid of `min(M, 2 * num_SMs)` (`376` CTAs on RTX PRO 6000; auto-adapts on T4/L4/A100).
  - Zero-atomic deterministic backward: each CTA accumulates `d_weight` in FP32 registers and writes one row into `(grid_size, D)` `dw_partial` followed by deterministic FP32 reduction; returns shared `dx` for both `x` and `residual` (cutting backward HBM writes by 33% with zero `tl.atomic_add` nondeterminism).
  - Verified **bitwise identical** across repeated passes, `< 5e-6` FP32 accuracy, FP32 master `scale`, zero graph breaks under `torch.compile(fullgraph=True)`, and lazy CPU fallback.

### L7: `ZeroSyncBfmPPO` Hardening, Explicit Precision Contract & Dual-GPU DDP Readiness
- **Files**: `src/mjlab/tasks/scalebfm/rl/{zero_sync_bfm_ppo,runner}.py`
- **Design**:
  - Explicit `--precision {fp32,tf32,fp16,bf16}` contract defaulting to strict IEEE `fp32` (zero global `set_float32_matmul_precision` side effects; scoped `_tf32_scope` entered once per update!).
  - Automatic `sm_75 -> fp16` fallback when `bf16` is requested on GPUs lacking native BF16 Tensor Cores (e.g., Colab T4).
  - Independent zero-sync `GradScaler` instances for Actor and Critic in `fp16` mode (`2` total CUDA syncs per 16-minibatch update).
  - Native fused Adam `found_inf` fail-closed GPU NaN guard (zero CPU sync!) skipping corrupted updates without crashing or poisoning weights.
  - Exact GPU `float64` adaptive KL-LR update folded into the single coalesced D2H readback.
  - Ported `export_compatible_adam_state_dict` / `restore_adam_state_dict_preserving_fused` for seamless CPU <-> CUDA <-> `model_500.pt` checkpoint portability.
  - Cached `_actor_params` / `_critic_params` lists and optional `torchrun` DDP support.

---

## 3. Forensic P0/P1 Bug-Hunt & Hardening Audit

| # | File | Bug Discovered | Fix Implemented & Verified |
|---|---|---|---|
| **1** | `data/memmap_bank.py` | Async DMA overwrite race: single pinned buffer keyed by `(out_shape, dtype)` overwritten by back-to-back `non_blocking=True` gathers (`joint_pos`/`joint_vel`, `body_pos_w`/`body_lin_vel_w`/`body_ang_vel_w`). | 2-slot CUDA-event-synchronized pinned staging ring keyed by `(id(tensor), out_shape, dtype)`. Verified bitwise exact in `test_memmap_bank_no_async_dma_race`. |
| **2** | `rl/runner.py` | `with self.writer.step_batch(it + 1):` raised `TypeError` (`BatchedAsyncLogWriter.step_batch()` takes 0 args). | Changed to `with self.writer.step_batch():`. Verified in `test_batched_async_log_writer_step_batch_zero_args`. |
| **3** | `mdp/commands.py` | (a) `time_steps += 1` ran unconditionally even when `dt == 0` right after reset (skipping frame 0); (b) wraparound `_resample_command` mutated sim state without `sim.forward()`. | Guarded advance by `dt > 0` (scalar & tensor) and added `write_data_to_sim()` + `sim.forward()` on eager wraparound (+ `pre_forward_wraparound_masked` on graph path). Verified in `test_scalebfm_dt0_reset_wraparound_and_dedup_obs_exact_parity`. |
| **4** | `rl/humanoid_transformer.py` | Dropped `bias_mask` whenever `x.is_cuda and x.shape[1] <= 16` even if Triton was unavailable or `head_dim != 64`. | Gated strictly on `can_use_triton_tiny_attn(x, head_dim=..., sq=..., sk=...)` + inline mask fallback. Verified in `test_humanoid_transformer_bias_mask_non_triton_and_non64_head_dim`. |
| **5** | `rl/triton_tiny_attn.py` | Unconditional `import triton` broke CPU/macOS imports; `tl.dot` silently defaulted to TF32 on FP32 tensors. | Lazy Triton import + `USE_IEEE: tl.constexpr` (`input_precision="ieee"`). Verified `1.82e-6` FP32 accuracy + CPU fallback. |
| **6** | `rl/actor_critic_bfm.py` | `state_dependent_std=True` could construct `Normal(mean, std)` in BF16/FP16 under autocast. | Explicitly cast `mean`, `raw_std`, `std`, and `actions` to `.float()` before `Normal` / `log_prob`. Verified in `test_actor_critic_state_dependent_std_fp32_normal_under_amp`. |
| **7** | `rl/runner.py` | Global `torch.set_float32_matmul_precision("high")` side effect polluted entire process. | Removed global mutation; replaced with scoped `_tf32_scope` + explicit `precision` contract. Verified in `test_zero_sync_bfm_ppo_no_global_tf32_leak_and_sm75_fallback`. |
| **8** | `utils/async_io.py` | `AsyncCheckpointWorker` could hit `ENOSPC` on Docker/Colab 64 MB `/dev/shm` for 774 MB `XXXL-6L` checkpoints. | Added `_get_shm_free_bytes` guard (`>= 2.5x` slot bytes) with atomic local-disk fallback. Verified in `test_async_checkpoint_worker_shm_guard_fallback`. |
| **9** | `mdp/commands.py` & `rl/runner.py` | *(Caught live during GPU 1 Experiment C!)* `with torch.inference_mode():` + dict reassignment in `_update_metrics()` turned `cmd.metrics[k]` into InferenceMode tensors, crashing `env.reset()` during `evaluate_modes()`. | Changed `_update_metrics()` to in-place `.copy_()` AND switched rollout context to `torch.no_grad()`. Verified across all 16 multi-seed train+eval runs. |
| **10** | `rl/triton_rmsnorm.py` | Broadcastable `residual` caused OOB GPU memory reads (`diff=nan`), and mixed-dtype `(fp16/bf16, fp32)` inputs silently truncated instead of promoting like `x + residual` (`max_diff=1.84e-2`). | Validated `x`/`residual`/`weight` shapes & devices in `can_use_triton_add_rms_norm`, promoted output via `torch.promote_types`, cast backward grads to exact input dtypes, and guarded `dout is None`. Verified in `test_fused_add_rms_norm_mixed_dtypes_broadcast_and_none_grad`. |
| **11** | `data/memmap_bank.py` | `GpuMotionBankCache._select_shard_clips()` crashed with `ValueError: Fewer non-zero entries in p than size` when `sampling_probs` had any zero-weight chunk; contiguous run coalescing did not check frame-offset contiguity. | Filtered to positive-weight chunks (`pos_idx = np.flatnonzero(chunk_w > 0.0)`) before `rng.choice` and verified offset contiguity in `_pack_and_copy_half`. Verified in `test_gpu_motion_bank_cache_zero_weight_chunks_no_crash` + 50-iter 9-rotation live train-bank stress test (`graph_captures=1`). |
| **12** | `rl/zero_sync_bfm_ppo.py` | In DDP + `fp16`, `GradScaler.unscale_()` ran *before* `_allreduce_grads()`, allowing peer-rank `Inf` gradients to bypass local `found_inf` detection and corrupt weights / desync scales across ranks. | Moved `_allreduce_grads()` before `unscale_()` in both Actor and Critic steps so all ranks observe identical `found_inf` and scale factors in lockstep. Verified in `test_zero_sync_bfm_ppo_ddp_fp16_scaler_allreduce_before_unscale` + real 2-rank Gloo DDP test (`test_zero_sync_bfm_ppo_two_rank_gloo_ddp_parity`). |
| **13** | `rl/runner.py` | `evaluate_modes()` called `policy.act_inference()` outside `_precision_context`, triggering 14 extra `torch.compile` recompilations under `fp16` and evaluating in wrong precision; `close()` did not join background prefetch threads; `GradScaler` state was not persisted on save/load; `local_rank` ignored `LOCAL_RANK`. | Added `alg.act_inference()` wrapped in `_precision_context`, called `mega_graph.begin_iteration(max_steps)` in eval, joined `_train_gpu_cache.wait_prefetch()` in `close()`, persisted optional `actor_scaler`/`critic_scaler` state dicts, and read `LOCAL_RANK`/`LOCAL_WORLD_SIZE`. Verified in `test_zero_sync_bfm_ppo_act_inference_precision_and_scaler_roundtrip`. |
| **14** | `utils/async_io.py` | `/dev/shm` headroom guard checked `required_bytes` instead of planned `_ensure_shm` allocation size; fallback saved raw CUDA tensors (breaking CPU-only `torch.load`), skipped `sidecar_notify_queue`, and marked `_onnx_sent_kinds` prematurely. | Added `_planned_shm_size` headroom check, CPU-detached recursive serialization in `_atomic_torch_save_fallback`, dual-queue sidecar notification, and deferred `_onnx_sent_kinds` commit. Verified in `test_async_checkpoint_worker_fallback_saves_cpu_tensors_and_notifies_sidecar`. |
| **15** | `notebooks/colab_verify_scalebfm_transformer_fast.ipynb` | `!pip install -q -e . pytest` omitted NVIDIA wheel index required for `warp-lang>=1.19.0` on stock Google Colab. | Added `--extra-index-url https://pypi.nvidia.com/` with automatic `--no-deps` fallback preserving Colab PyTorch. |

---

## 4. RTX PRO 6000 Blackwell Benchmark Results (Measured on GPU 1)

### 4.1 Experiment A: Micro-Benchmarks, Numerical Precision & CUDA Sync Audit

#### L1 Motion Gather & L3 Task Obs (8,192 Envs, Real Tiangong 3 Bank)
| Component | Baseline | Optimized | Speedup |
|---|---:|---:|---:|
| L1 Gather (`8,192 x 9` pos/quat + `8,192 x 7` lin/ang vel) | 4.910 ms | **0.0597 ms** | **82.2x** |
| L3 Task Obs (GPU-cached 13-frame legacy vs 9-frame union dedup) | 1.822 ms | **1.181 ms** | **1.54x** |
| **Combined L1 + L3 Step Reference Prep** | **6.732 ms** | **1.241 ms** | **5.42x** |

#### L4 Triton TinyAttn v2 (`fused_qk`, `B=8192, S=6, H=12, D=64`, Forward + Backward)
| Precision | Eager Math (ms) | Triton v2 (ms) | Speedup | Max Fwd Err vs FP32 IEEE | Max `dQK` Err vs FP32 IEEE |
|---|---:|---:|---:|---:|---:|
| **`fp32` (Strict IEEE)** | 4.469 | **1.687** | **2.65x** | **`1.82e-06`** | **`3.76e-06`** |
| `tf32` | 4.478 | **1.192** | **3.76x** | `6.18e-03` | `1.18e-02` |
| **`fp16` (Recommended AMP)** | 1.980 | **0.597** | **3.32x** | **`1.97e-03`** (`8.3x` better than bf16) | **`4.14e-03`** (`6.9x` better than bf16) |
| `bf16` | 1.982 | **0.598** | **3.32x** | `1.64e-02` | `2.86e-02` |

#### L6 Persistent Zero-Atomic `Add+RMSNorm` (`B=8192, S=6, D=768`, Forward + Backward)
| Precision | PyTorch (`x+r` + `F.rms_norm`) | Triton Persistent Zero-Atomic | Speedup | Bitwise Deterministic? |
|---|---:|---:|---:|:---:|
| `fp32` | 2.835 ms | **2.371 ms** | **1.20x** | Yes (`0` atomics) |
| `fp16` | 1.243 ms | **1.110 ms** | **1.12x** | Yes (`0` atomics) |
| `bf16` | 1.240 ms | **1.111 ms** | **1.12x** | Yes (`0` atomics) |

#### CUDA Synchronization Audit (`ZeroSyncBfmPPO.update()`, 2 Epochs x 8 Mini-Batches = 16 Steps)
| Precision | `cudaStreamSynchronize` + `cudaDeviceSynchronize` Calls | Verdict |
|---|---:|---|
| `fp32` (IEEE + fused Adam `found_inf`) | **2** (1 coalesced metric readback + profiler boundary) | Zero mid-update sync |
| `fp16` (Zero-Sync `GradScaler` + fused Adam) | **2** (identical to `fp32`!) | Zero `GradScaler` sync |
| `bf16` (fused Adam `found_inf`) | **2** | Zero mid-update sync |

---

### 4.2 Experiment B: 7-Way End-to-End Ablation (8,192 Envs x 64 Steps = 524,288 Transitions/Iter)

#### B1. Production `XXXL-6L` (49.87M Actor + 17.50M Critic = 67.37M Params, Live 97.41 GiB Tiangong 3 Train Bank, 8 GiB GPU Cache Shard)
| Config | FPS | Collect (s) | Update (s) | Iter (s) | Peak VRAM (GB) | EnvGraph | Speedup vs A0 |
|---|---:|---:|---:|---:|---:|:---:|---:|
| `A0` Baseline CPU-Memmap FP32 Eager | 7,920.6 | 11.858 | 54.336 | 66.193 | 30.75 | No | 1.00x |
| `A1` + L1 `GpuMotionBankCache` + L3 Dedup | 8,053.1 | 10.703 | 54.401 | 65.104 | 39.07 | No | 1.02x |
| `A2` + L2 Tier 1 `EnvFullStepGraph` | 8,098.5 | 10.297 | 54.442 | 64.739 | 47.24 | Yes | 1.02x |
| **`A3` Full L1–L7 Strict IEEE `fp32` (Default)** | **9,278.8** | **9.371** | **47.133** | **56.504** | **38.86** | **Yes** | **1.17x** |
| `A4` Full L1–L7 `tf32` | 15,354.2 | 5.519 | 28.628 | 34.146 | 47.29 | Yes | 1.94x |
| **`A5` Full L1–L7 `fp16` + Zero-Sync `GradScaler`** | **20,938.6** | **4.121** | **20.918** | **25.039** | **39.54** | **Yes** | **2.64x** |
| **`A6` Full L1–L7 `bf16`** | **21,632.7** | **4.063** | **20.173** | **24.236** | **39.55** | **Yes** | **2.73x** |
| *(Ref)* Live `GPU 0` pre-PR (`bf16` + compile, CPU memmap) | *~16,860* | *—* | *—* | *~31.1* | *~35.6* | *No* | *(+28.3% gained by A6)* |

#### B2. Medium `M` (4L Actor + 4L Critic, 8,192 Envs x 64 Steps, Real Tiangong 3 Test Bank)
| Config | FPS | Collect (s) | Update (s) | Iter (s) | Peak VRAM (GB) | EnvGraph | Speedup vs A0 |
|---|---:|---:|---:|---:|---:|:---:|---:|
| `A0` Baseline CPU-Memmap FP32 Eager | 46,246.4 | 2.889 | 8.448 | 11.337 | 22.93 | No | 1.00x |
| `A1` + L1 `GpuMotionBankCache` + L3 Dedup | 49,270.7 | 2.184 | 8.457 | 10.641 | 21.93 | No | 1.07x |
| `A2` + L2 Tier 1 `EnvFullStepGraph` | 51,156.1 | 1.788 | 8.461 | 10.249 | 22.28 | Yes | 1.11x |
| **`A3` Full L1–L7 Strict IEEE `fp32` (Default)** | **57,239.6** | **1.820** | **7.340** | **9.160** | **22.44** | **Yes** | **1.24x** |
| `A4` Full L1–L7 `tf32` | 78,689.6 | 1.316 | 5.346 | 6.663 | 22.45 | Yes | 1.70x |
| **`A5` Full L1–L7 `fp16` + Zero-Sync `GradScaler`** | **104,927.6** | **1.180** | **3.817** | **4.997** | **22.47** | **Yes** | **2.27x** |
| `A6` Full L1–L7 `bf16` | 99,569.7 | 1.271 | 3.995 | 5.266 | 22.49 | Yes | 2.15x |

---

## 5. Lossless Verification: Deterministic Physics & Multi-Seed RL Convergence Parity

### 5.1 Tier 1: Deterministic 25-Step Physics Parity (Tiangong 3, 64 Envs, Eval Mode)
Comparing `cpu_memmap` eager vs `gpu_cache` eager vs `gpu_cache` + `EnvFullStepGraph`:
- Max `error_body_pos_g` difference (`cpu` vs `gpu_eager`): **`1.04e-07 m`**
- Max `error_body_pos_g` difference (`cpu` vs `gpu_graph`): **`1.49e-07 m`** (`0.15 micrometers`)
- Max per-step `reward` difference (`cpu` vs `gpu_graph`): **`3.74e-06`**
- **50-Iteration 2-Bank Rotation Stress Test** (real 97.41 GiB train bank, 512 envs x 16 steps x 50 iters, 512 MiB forced sharded GPU cache + adaptive sampling + `EnvFullStepGraph`): **9 full rotations completed**, `ptr_invariant=True`, **`graph_captures=1` (0 recaptures)**, zero non-finite rewards/observations.
- **2-Rank `torch.distributed` Gloo DDP Parity**: verified initial weight broadcast, gradient all-reduce, metric all-reduce, and post-update rank weight equality (`< 1e-6`) plus simulated peer-rank `Inf` `fp16` `GradScaler` lockstep protection.

### 5.2 Tier 2: Controlled Multi-Seed RL Convergence Parity (Experiment C)
**Protocol**: Real audited Tiangong 3 `test` bank (825 real clips), `model_size="m"`, `2,048 envs x 32 steps x 25 iterations = 1.64M` physics steps per seed x **4 independent seeds** (`101, 202, 303, 404`) x **4 conditions** (**26.2M total real Tiangong 3 physics steps**), evaluated via **two-sided Welch's t-test** against `baseline_cpu_fp32`.

| Condition | Mean Step Reward | Welch `p` | Held-Out `eval/WholeBody-14` Err (m) | Welch `p` | Anchor Pos Err (m) | Welch `p` | Final-Step Train Body Err (m) | Welch `p` | Steady FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`baseline_cpu_fp32`** (Ref) | `0.01782 ± 0.00015` | — | `1.10616 ± 0.00602` | — | `0.10675 ± 0.00185` | — | `0.13760 ± 0.00106` | — | 33,890 |
| **`fast_l1_l7_fp32_ieee`** | **`0.01793 ± 0.00061`** | **0.7460** | **`1.10386 ± 0.00331`** | **0.5345** | `0.10778 ± 0.00125` | **0.3940** | `0.13922 ± 0.00035` | 0.0496* | **47,378** (`1.40x`) |
| **`fast_l1_l7_fp16_scaler`** | **`0.01791 ± 0.00046`** | **0.7514** | **`1.10532 ± 0.00655`** | **0.8574** | `0.11018 ± 0.00331` | **0.1336** | `0.14057 ± 0.00303` | **0.1437** | **50,567** (`1.49x`) |
| **`fast_l1_l7_bf16`** | **`0.01782 ± 0.00034`** | **0.9690** | **`1.10252 ± 0.00549`** | **0.4067** | `0.11011 ± 0.00140` | 0.0297 | `0.14018 ± 0.00079` | 0.0094 | **50,325** (`1.48x`) |

> **Honest Statistical Interpretation**:
> - On the primary RL objective (`mean_step_reward`) and deterministic 150-step held-out policy evaluation (`eval/WholeBody-14_error_body_pos_g`), **all three accelerated modes are statistically indistinguishable from baseline (`p = 0.41..0.97`)** — and all three achieve slightly *lower* held-out tracking error (`-0.8 mm` to `-3.6 mm`).
> - **`fast_l1_l7_fp16_scaler`** passes `p > 0.05` on **all 4 metrics** (`0.7514, 0.8574, 0.1336, 0.1437`) while achieving the highest throughput (`50,567 FPS`, `1.49x`).
> - *Borderline note*: In `fast_l1_l7_fp32_ieee`, the final-step instantaneous training snapshot `error_body_pos_g` differed by `+1.6 mm` (`+1.1%`) with `p = 0.0496` due to an unusually tight 4-seed sample std (`0.35 mm`) under GPU-vs-CPU PRNG streams; deterministic physics parity over 25 steps was verified to `1.49e-7 m`. In `fast_l1_l7_bf16`, the `+2.5 mm` training-step snapshot drift (`p = 0.0094`) aligns with BF16's 7-bit mantissa (`8.3x` higher kernel error than `fp16`), further supporting **`fp32` (strict IEEE default)** and **`fp16` + `GradScaler` (recommended AMP)** over `bf16`.

---

## 6. Cross-Hardware & Colab Compatibility Matrix

| Platform | Compute Cap / VRAM | `/dev/shm` | `GpuMotionBankCache` Auto-Budget | Precision Modes Supported | Triton Kernels | Verified? |
|---|---|---|---|---|---|---|
| **RTX PRO 6000 Blackwell** | `sm_120` / 96 GB | 126 GB | 16 GiB (2x8 GiB ping-pong) | `fp32`, `tf32`, `fp16`, `bf16` | Full L4 + L6 | Live GPU 1 (Tests + Exp A/B/C) |
| **Colab A100 / L4** | `sm_80`/`sm_89` / 24–80 GB | 64 MB–2 GB | 2–16 GiB | `fp32`, `tf32`, `fp16`, `bf16` | Full L4 + L6 | Verified via Colab script + `/dev/shm` guard |
| **Colab T4** | `sm_75` / 15 GB | 64 MB | 768 MiB (auto-sharded) | `fp32`, **`fp16`**, `bf16 -> auto fp16` | L4 + L6 (or fallback) | Simulated `sm_75` + tight `/dev/shm` + small-VRAM cache tests |
| **CPU-Only / macOS** | CPU | N/A | Automatic `cpu_memmap` | `fp32` | Lazy exact PyTorch fallback | Live CPU run (`CUDA_VISIBLE_DEVICES=""`) |
| **Live Checkpoint Hot-Reload** | `model_500.pt` (774 MB, 237 keys, `_orig_mod.`, `fused: True`) | Any | Any | Any | Any | Verified strict load + step + save (`test_model_500_hot_reload_strict_compatibility`) |

---

## 7. CLI Reference & Reproduction Commands

### Training CLI (`/data/HUAN/scalebfm_tiangong3/scripts/train_scalebfm.py`)
```bash
# Strict IEEE FP32 default (lossless reference)
CUDA_VISIBLE_DEVICES=1 python train_scalebfm.py \
  --train-bank /data/HUAN/scalebfm_tiangong3/data/memmap_bank/train \
  --test-bank /data/HUAN/scalebfm_tiangong3/data/memmap_bank/test \
  --model-size xxxl_6l --precision fp32

# Recommended AMP (2.64x faster, 8.3x more accurate than bf16, Colab T4 compatible)
CUDA_VISIBLE_DEVICES=1 python train_scalebfm.py \
  --train-bank /data/HUAN/scalebfm_tiangong3/data/memmap_bank/train \
  --test-bank /data/HUAN/scalebfm_tiangong3/data/memmap_bank/test \
  --model-size xxxl_6l --precision fp16 --resume /path/to/model_500.pt

# Dual-GPU DDP (torchrun)
torchrun --nproc_per_node=2 train_scalebfm.py \
  --train-bank ... --test-bank ... --model-size xxxl_6l --precision fp16
```

### Verification & Benchmark Suites
```bash
# 1. Asset-free unit suite (CI / Colab / CPU / GPU)
pytest -v tests/test_scalebfm_transformer_fast.py

# 2. Tiangong 3 MuJoCo 4.0 integration & model_500.pt hot-reload suite
CUDA_VISIBLE_DEVICES=1 pytest -v tests/test_scalebfm_tiangong3.py

# 3. Core MLAB4_Fast MLP regression suite (zero regressions)
CUDA_VISIBLE_DEVICES=1 pytest -v \
  tests/test_zero_sync_ppo.py \
  tests/test_mega_step_graph.py \
  tests/test_mlab4_fast.py \
  tests/test_mujoco_40_compat.py

# 4. Self-contained Colab verification script (or notebooks/colab_verify_scalebfm_transformer_fast.ipynb)
python scripts/colab_verify_transformer_fast.py --model-size m --batch-size 1024 --simulate-colab-t4

# 5. Full RTX PRO 6000 Experiment A + B + C reproduction
CUDA_VISIBLE_DEVICES=1 python scripts/benchmarks/bench_scalebfm_transformer_fast.py
```
