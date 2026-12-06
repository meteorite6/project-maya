<p align="center"><img src="assets/maya-logo.png" width="112" alt="Maya logo"></p>

<h1 align="center">Project Maya — <code>ds4-perf</code></h1>

<p align="center">
  <b>DeepSeek-V4.1-Flash (748 B) single-GPU &amp; Windows/Blackwell performance fork of <a href="https://github.com/mw00/project-maya">Project Maya</a></b><br>
  <code>sm_80+</code> / Blackwell FP16 Tensor Core prefill · Windows WDDM &amp; Direct I/O 4-tier cache pipeline · ExpertStore deadlock fix · 3-tier launch presets
</p>

<p align="center">
  <a href="docs/DS4_TIERS.md"><b>3-Tier Launch Presets (EN / 中文)</b></a> ·
  <a href="docs/presets/">JSON Configs</a> ·
  <a href="docs/WINDOWS.md">Windows Build</a> ·
  <a href="docs/SETTINGS.md">Settings</a> ·
  <a href="https://github.com/meteorite6/project-maya/blob/main/README.md">Upstream README (<code>main</code>)</a>
</p>

> **Upstream attribution:** This repository is a performance-focused fork of [**Project Maya (`mw00/project-maya`)**](https://github.com/mw00/project-maya), created and led by **Peasant Smith** ([@mw00](https://github.com/mw00)) and co-maintained with **[@needmorevram](https://github.com/needmorevram)**. All multi-model engines, serving dashboard, APIs, and core infrastructure belong to upstream Project Maya; this default `ds4-perf` branch concentrates on deep `maya-ds4` (**DeepSeek-V4.1-Flash-1017**) kernel, memory-hierarchy, and Windows WDDM optimizations while keeping [`main`](https://github.com/meteorite6/project-maya/tree/main) cleanly synced with upstream.

---

## What `ds4-perf` Adds Over Upstream `maya-ds4`

### 1. Blackwell (`sm_120`) & `sm_80+` FP16 Tensor Core Prefill (`DS4_GEMM_F16=1`)
Exact-greedy-parity lossless prefill acceleration (opt-in via `DS4_GEMM_F16=1` on `sm_80+` GPUs, largest gains on Blackwell `sm_120`, zero decode regression):
- **MMA Expert Kernels (`src/ds4/ds4_iq.cu`)**: `set_mma_sm120_kernel` using `cp.async.cg`, XOR-swizzled shared memory, `ldmatrix.x4`, FP16-accum `mma.sync.m16n8k16`, warp-cooperative `IQ1_S` / `IQ2_XXS` dequantization, interleaved gate/up staging, and direct packed FP16 `y16` down-projection output.
- **FP16 Sparse Attention & Kernel Fusion (`src/ds4/ds4_kernels.cu`, `src/ds4/ds4_model.cu`)**: `sparse_attn_f16` (FP16-accum MMA, fused inverse-RoPE + FP8 rounding), `rope_q_f16_inplace`, `moe_combine_f16`, fused `swiglu_h16_to_h16` / `swiglu_h16_pair_to_h16`, pre-dequantized FP16 attention & shared-expert GEMMs, vectorized `hc_post_inplace`, fused `hc_post_and_mix` across Attn → MoE and MoE → next Attn, dual `x16` writes in `hc_pre_norm`, and exact FP32 router GEMM.

### 2. Windows WDDM, Direct I/O & 4-Tier Heterogeneous Cache Pipeline
Designed specifically to eliminate Windows WDDM stalls and host-memory bottlenecks on single-GPU high-RAM workstations (`src/ds4/ds4_model.cu`, `src/ds4/ds4_store.hpp`, `src/ds4/ds4_os.hpp`):
- **WDDM Copy-Engine Serialization Fix**: Replaces tiny compute-stream H2D `cudaMemcpyAsync` calls (`bc_dev`, `vs_dev`) with constant-parameter SM kernels (`write_bc64_kernel`, `write_vs512_kernel`).
- **Windows Overlapped Direct I/O & `DS4_NO_VIEW=1`**: Unbuffered overlapped `pread_direct` / `open_direct_par` plus unmapping file views after model load so streaming experts never pollute the NTFS file cache.
- **64 GB Windows Pin Cap & Hybrid Pinned/Unpinned RAM Store**: Caps default Windows `DS4_STORE_PIN_GB` at 64 GB when budget exceeds 64 GB to avoid the ~76–78 GB WDDM CUDA-pin cliff, using a dedicated 6-thread `mem_io` queue for the unpinned RAM tier with 3-state `has_layer` tracking (`pinned` / `unpinned` / `absent`).
- **Continuous Multi-Layer SSD Prefetch & 4-Tier Virtual Slots**: `flow_pre_init` / `flow_pre_fill` background prefetch queue ordered across **pinned RAM → prefetched → unpinned RAM → SSD**, merged contiguous `flow_copy` H2D transfers, event-based `bounds_ev` synchronization instead of full-stream syncs, async `warm_after` D2H, and skipping PCIe DMA for unpicked speculative experts.
- **`ExpertStore` Deadlock Fix & Size-Class Bucketing**: Multi-size-class bucketing plus runtime deferred pin/unpin (`set_runtime_mode` / `drain_gpu_work`) eliminating `cudaHostUnregister` deadlocks under RAM pressure.

### 3. Routing Controls, Drafting & Engine Enhancements
- **Fine-Grained Expert Skip Controls**: `MAYA_DS4_DISK_SKIP_TO`, `MAYA_DS4_SKIP_KEEP_MIN`, and `MAYA_DS4_SKIP_TOPP` for bounded low-weight / top-p expert skipping.
- **DSpark / MTP RAM Priority**: `DS4_DRAFT_RAM=1` prioritizes drafter experts in RAM and skips unnecessary MTP GPU pinning.
- **Rank-2 Subspace Ablation**: Per-layer orthogonal rank-2 subspace ablation (`ablate_subspace` GGUF support in `src/ds4/ds4_ablate.hpp`).
- **Additional Engine Improvements**: Contiguous CPU thread-pool chunking (`src/ds4/ds4_pool.hpp`), `Q5_K` `mv_rows_kernel` & hoisted MIN activation sums, F32 / split-MLP vision (`mmproj`) tensor acceptance, and strict `DS4_PROF=0` handling.

---

## Ready-to-Use 3-Tier Presets (Tier A / B / C)

See **[docs/DS4_TIERS.md](docs/DS4_TIERS.md)** for full English & Chinese instructions and hardware scaling tables, and [`docs/presets/`](docs/presets/) for ready-to-edit JSON templates:

| Tier | Policy | Preset File | Best For |
|---|---|---|---|
| **Tier A — Lossless** | All 6 routed experts computed, zero skipping | [`ds4-tier-a-lossless.json`](docs/presets/ds4-tier-a-lossless.json) | Strict bit-for-bit trunk parity |
| **Tier B — Balanced (Recommended)** | Skips ultra-low-weight cold experts from layer 4+, hard floor `>= 3` experts/token | [`ds4-tier-b-balanced.json`](docs/presets/ds4-tier-b-balanced.json) | Daily driver: near-lossless quality with major speedup |
| **Tier C — Turbo** | Aggressive low-weight + top-p skipping from layer 2+, floor `>= 2` experts/token | [`ds4-tier-c-turbo.json`](docs/presets/ds4-tier-c-turbo.json) | Maximum throughput |

> [!IMPORTANT]
> **Hardware Baseline Note:** The default JSON presets are tuned on **Windows (WDDM) + 96 GB RAM + 16 GB VRAM NVIDIA Blackwell (`RTX 5070 Ti`, `sm_120`) + 8-core CPU**.
> If your RAM is not 96 GB (e.g., 32 GB or 64 GB), **you must adjust `--ssd-cache` and `DS4_STORE_PIN_GB`**; if your GPU is `< sm_80` (RTX 20 / V100 / Pascal), set `DS4_GEMM_F16=0`. Full scaling tables are in [docs/DS4_TIERS.md](docs/DS4_TIERS.md#hardware-adaptation-guide-ram--vram--gpu-arch).

---

## Quick Start

### 1. Clone & Build

**Windows (Native — not WSL2):**
```powershell
git clone https://github.com/meteorite6/project-maya.git
cd project-maya
.\START-MAYA.bat --check
.\START-MAYA.bat --setup --models-dir "D:\Maya-models"
```
See [docs/WINDOWS.md](docs/WINDOWS.md) for CUDA Toolkit, Visual Studio Build Tools, and Windows page-file prerequisites.

**Linux:**
```sh
git clone https://github.com/meteorite6/project-maya.git
cd project-maya
./setup.sh
```

### 2. Run `maya-ds4` with Tier A / B / C Presets
Follow the PowerShell / JSON preset examples in **[docs/DS4_TIERS.md](docs/DS4_TIERS.md#quick-start-powershell--tier-b-balanced-example)** (tested with `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` `UD-IQ1_S` / `UD-IQ1_M` + [`MicaQuant/DeepSeek-V4.1-Flash-1017-DSpark-MRE`](https://huggingface.co/MicaQuant/DeepSeek-V4.1-Flash-1017-DSpark-MRE)).

---

## Upstream Contributions & Repository Branches

Clean, self-contained slices of this work are being upstreamed to [`mw00/project-maya`](https://github.com/mw00/project-maya):

| Branch | Upstream PR | Summary |
|---|---|---|
| `ds4-perf` *(default)* | — | Full DeepSeek-V4.1-Flash performance & Windows/Blackwell build + 3-tier presets |
| `main` | — | Clean mirror tracking `mw00/project-maya:main` |
| `pr/ds4-vision-f32-and-prof-env` | [#1560](https://github.com/mw00/project-maya/pull/1560) | Accept F32 / split-MLP vision tensors (`mmproj`) and respect `DS4_PROF=0` |
| `pr/ds4-fix-lane-times-poisoning` | [#1561](https://github.com/mw00/project-maya/pull/1561) | Prevent `--ppl` / profile-run failures from poisoning `lane-times.txt` |
| `pr/ds4-avx512-iq1-iq2-fast` | [#1562](https://github.com/mw00/project-maya/pull/1562) | Bit-exact AVX-512 VNNI fused gate/up and down CPU-lane rows for `IQ1_S`, `IQ1_M`, `IQ2_XXS` |
| `pr/ds4-ablate-rank2-subspace` | [#1563](https://github.com/mw00/project-maya/pull/1563) | Rank-2 per-layer orthogonal subspace ablation (`ablate_subspace`) |
| `pr/ds4-skip-controls` | [#1564](https://github.com/mw00/project-maya/pull/1564) | Add `MAYA_DS4_DISK_SKIP_TO`, `MAYA_DS4_SKIP_KEEP_MIN`, and `MAYA_DS4_SKIP_TOPP` |

---

## 中文概览

本仓库的默认分支 **`ds4-perf`** 是基于上游 [**Project Maya (`mw00/project-maya`)**](https://github.com/mw00/project-maya) 面向 **DeepSeek-V4.1-Flash (748B)** 深度打磨的单卡与 Windows / Blackwell 性能优化分支（原上游 `main` 分支保持干净同步，完整原版说明见 [main 分支 README](https://github.com/meteorite6/project-maya/blob/main/README.md)）：

- **Blackwell (`sm_120`) / `sm_80+` FP16 Tensor Core Prefill 加速**（`DS4_GEMM_F16=1`，无损贪心对齐）：包含 `set_mma_sm120_kernel`、`sparse_attn_f16`、Fused SwiGLU 与 `hc_post_and_mix` 等融合内核。
- **Windows WDDM 与四级异构缓存流水线**：绕过 WDDM 跨流 Copy Engine 串行化、实现 Windows 重叠无缓冲 Direct I/O 与 `DS4_NO_VIEW=1`、64 GB WDDM 锁页上限规避 + 6 线程 `mem_io` 非锁页拷贝队列、跨层连续 SSD 预取及 `ExpertStore` 高压防死锁修复。
- **三档即用预设（Tier A 无损 / Tier B 均衡推荐 / Tier C 极速）**：完整中文参数与不同内存/显存/显卡架构的适配对照表请直接查看 **[docs/DS4_TIERS.md](docs/DS4_TIERS.md#中文适配说明)**。

---

## Credits & License

- **Upstream Project Maya**: Created and led by **Peasant Smith** ([@mw00](https://github.com/mw00)), co-maintained with **[@needmorevram](https://github.com/needmorevram)**, and contributors to [`mw00/project-maya`](https://github.com/mw00/project-maya). If Project Maya helps you run frontier models locally, consider supporting the upstream maintainers on [GitHub Sponsors](https://github.com/sponsors/mw00).
- **Foundations**: Built on [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp), [Strata](https://github.com/Niko1221/Strata), and [exllamav3](https://github.com/turboderp-org/exllamav3). See the [full upstream Credits & License section](https://github.com/meteorite6/project-maya/blob/main/README.md#credits-and-license) and [docs/README.md](docs/README.md) for all model and third-party licenses.
- **License**: Released under the [MIT License](LICENSE).
