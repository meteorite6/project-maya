<p align="center"><img src="assets/maya-logo.png" width="112" alt="Maya logo"></p>

<h1 align="center">Project Maya — <code>ds4-perf</code></h1>

<p align="center">
  <b>DeepSeek-V4.1-Flash (748 B) single-GPU &amp; Windows/Blackwell performance fork of <a href="https://github.com/mw00/project-maya">Project Maya</a></b><br>
  Strict FP32-accum lossless prefill (<code>DS4_FAT_ROWS=32</code> + int8 TC indexer) · Windows IOCP &amp; adaptive live-RAM/WDDM PIN guard · Bit-exact AVX-512 VNNI CPU-lane kernels · 3-tier launch presets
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

### 1. Strict Lossless Prefill Pipeline (FP32 Accumulation)
All 3 default presets run **100% strict lossless FP32 accumulation** (`DS4_GEMM_F16=0`, `DS4_DENSE_FP8=0`, `DS4_ATTN_FP8=0`, `DS4_IQ_FP8=0`, `DS4_YOCO_CONE=0`), verified at `max_abs = 0.000000e+00` in fixed-order parity tests against the pre-optimization baseline (set `MAYA_DS4_LANE_PARITY=1` if you also need strict cross-run 0-ULP determinism independent of async prefetch order and fused reduction order):
- **Busy-Expert Tensor Core GEMMs (`DS4_FAT_ROWS=32`) & Int8 Tensor Core Indexer (`DS4_INDEX_TC=1`)**: Lowers the FP16-weight/FP32-accum busy-expert GEMM threshold to 32 rows and accelerates Lightning Indexer scoring on int8 Tensor Cores with exact accumulation.
- **Medium & Long Prompt Ring Borrowing + Prefetch (`DS4_BORROW_RING=128`, `T >= 256`)**: Extends `borrow_begin`, `flow_pre_init`, and `ram_cap` down to medium prompts (`256–1023` tokens), eliminating ring starvation on short/medium turns (+10%–14% prefill speedup) while keeping full `128`-slot ring borrowing for `8K–32K+` prompts (**2.54×–2.60× faster 32K prefill**).
- **Fused FP32 `hc_post_and_mix` Kernel (`src/ds4/ds4_kernels.cu`)**: Vectorized `hc_post_inplace_vec4_kernel` (matching reference FMA order) and fused FP32 `hc_post_and_mix_kernel` (automatically bypassed when `MAYA_DS4_LANE_PARITY=1`).
- *(Optional experimental lower-precision paths such as `DS4_GEMM_F16=1`, `DS4_IQ_FP8=1`, `DS4_DENSE_FP8=1`, and `DS4_ATTN_FP8=1` remain available opt-in for users who explicitly prefer speed over strict FP32 accumulation, and are disabled in all default presets.)*

### 2. Windows WDDM, IOCP Direct I/O & Adaptive Live-RAM / PIN Guard
Designed to eliminate Windows WDDM stalls, paging cliffs, and host-memory bottlenecks on single-GPU high-RAM workstations (`src/ds4/ds4_model.cu`, `src/ds4/ds4_store.hpp`, `src/ds4/ds4_os.hpp`, `src/ds4/ds4_pool.hpp`):
- **Adaptive Live-RAM & WDDM PIN Guard (`DS4_RAM_HEADROOM_GB=9`, `DS4_PIN_HEADROOM_GB=9`)**: Dynamically clamps `--ssd-cache` and CUDA-pinned host RAM to live free physical RAM (up to a 75% Windows WDDM pin ceiling, pinning ~71.5 GB of a 73.1–73.7 GB RAM store on 96 GB systems while leaving ~8.5 GB free physical RAM — zero paging, ~320 ms lent-expert pinning instead of 4.8 s stalls).
- **Windows IOCP Async Direct I/O & RAM/NVMe Decoupling (`DS4_IO_IOCP=1`)**: Overlapped unbuffered IOCP queue (`DS4_IO_QD=24`, `DS4_IO_QD_PRE=16`, `DS4_STAGE_SLOTS=64`, `DS4_PRE_SLOTS=128`, `DS4_PRE_Q=0.85`) decoupled from RAM staging, plus `DS4_NO_VIEW=1` unmapping file views after load so streaming never pollutes the NTFS page cache.
- **Compact VRAM Staging (`DS4_RING_MB=32`, `DS4_W16_MB=36`)**: Reclaims ~96–288 MB permanent VRAM so more hot routed experts fit directly in VRAM (672 experts vs 633–646 on 16 GB VRAM).
- **WDDM Copy-Engine Serialization Fix & `ExpertStore` Deadlock Fix**: Replaces tiny compute-stream H2D copies (`bc_dev`, `vs_dev`) with SM kernels (`write_bc64_kernel`, `write_vs512_kernel`), and uses size-class bucketing + deferred runtime pin/unpin (`set_runtime_mode` / `drain_gpu_work`) to prevent `cudaHostUnregister` deadlocks under RAM pressure.

### 3. Decode Throughput & Scheduler Optimizations
- **Bit-Exact AVX-512 VNNI CPU-Lane Kernels (`src/kernels/cpu/iq1v_rows.cpp`, `src/ds4/ds4_iq_cpu.cpp`)**: Fused gate/up and down CPU-lane kernels for `IQ1_S`, `IQ1_M`, and `IQ2_XXS` using hardware F16C, single-instruction `_mm512_dpbusd_epi32`, `/fp:strict` / `-ffp-contract=off` exact accumulation, and software prefetching (+15%–32% decode speedup on AVX-512 CPUs such as Zen 5).
- **Zero-Copy Pinned-Only PCIe Filtering (`has_pinned()` / `lane_streamable()`)**: Keeps unpinned RAM-store experts on the fast warm CPU lane instead of triggering slow host-to-host copies or poisoning PCIe lane timing.
- **Disk-Miss Poisoning Guard & Symmetric Decode-Window Retiming (`DS4_WIN_CPU_SLOPE=0.15`)**: Prevents NVMe misses from poisoning `ab[1]` or `lane_note`, and retimes the CPU lane symmetrically with the PCIe stream lane inside speculative verify windows so concurrent DDR5 load never skews the CPU/PCIe split.
- **Routing Controls, Drafting & Engine Enhancements**: `MAYA_DS4_DISK_SKIP_TO`, `MAYA_DS4_SKIP_KEEP_MIN`, `MAYA_DS4_SKIP_TOPP`, `DS4_DRAFT_RAM=1`, rank-2 subspace ablation (`ablate_subspace`), contiguous CPU pool chunking, `Q5_K` `mv_rows_kernel`, F32 / split-MLP vision (`mmproj`) support, and strict `DS4_PROF=0` handling.

---

## Verified Strict-Lossless Quality & Performance

Measured on **Windows 11 · Ryzen 7 9700X (8C/16T, AVX-512) · 96 GB DDR5 · RTX 5070 Ti 16 GB (`sm_120`) · NVMe** with `DeepSeek-V4.1-Flash-1017-UD-IQ1_S` + `DSpark-MRE-IQ2_XXS`:

- **Numerical Parity**: `--dump-logits` (16.8M FP32 logits) vs pre-optimization baseline → **`max_abs = 0.000000e+00`** (bit-exact).
- **5-Domain Perplexity (`quant_quality/v1`)**: Prefill `3.0501` (baseline) vs `3.0559` (current); Decode `8.8517` vs `8.8433`.
- **49-Question Benchmark + 32K Needle-in-a-Haystack**:
  - Pre-opt baseline (lossless): `42/49`, 32K needle `2/2`, 32K prefill `34.03 s` (`960.3 tok/s`), avg decode `23.71 tok/s`
  - **Current Tier A (strict lossless)**: `40/49` *(45/49 char-exact with baseline)*, 32K needle `2/2`, 32K prefill **`13.41 s` (`2,436.9 tok/s`, `2.54×`)**, avg decode **`26.84 tok/s`**
  - **Current Tier C (Turbo, FP32-acc)**: `41/49`, 32K needle `2/2`, 32K prefill **`13.10 s` (`2,494.9 tok/s`, `2.60×`)**, avg decode **`49.62 tok/s` (`2.09×`)**
- **Real-World Multi-Length Sweep (Tier C, Strict FP32-Acc)**: `477` tok prefill `1.85 s`, `1,640` tok `2.76 s` (`595 tok/s`), `6,612` tok `4.70 s` (`1,406 tok/s`), `9,931` tok `6.11–6.30 s` (`1,578–1,626 tok/s`), steady decode `38–48 tok/s` (`53–60 ms/step`) on technical/structured prompts and `~29 tok/s` (`54.9 ms/step`, rock-steady over 3,600+ tokens) on open-ended `temp=1.0` long thinking.

---

## Ready-to-Use 3-Tier Presets (Tier A / B / C)

See **[docs/DS4_TIERS.md](docs/DS4_TIERS.md)** for full English & Chinese instructions and hardware scaling tables, and [`docs/presets/`](docs/presets/) for ready-to-edit JSON templates:

| Tier | Policy | Preset File | Best For |
|---|---|---|---|
| **Tier A — Lossless** | All 6 routed experts computed, zero skipping, strict FP32 acc | [`ds4-tier-a-lossless.json`](docs/presets/ds4-tier-a-lossless.json) | Full-precision lossless trunk math (`+ MAYA_DS4_LANE_PARITY=1` for 0-ULP determinism) |
| **Tier B — Balanced (Recommended)** | Skips ultra-low-weight cold experts from layer 4+, hard floor `>= 3` experts/token | [`ds4-tier-b-balanced.json`](docs/presets/ds4-tier-b-balanced.json) | Daily driver: near-lossless quality with major speedup |
| **Tier C — Turbo** | Aggressive low-weight + top-p skipping from layer 2+, floor `>= 2` experts/token | [`ds4-tier-c-turbo.json`](docs/presets/ds4-tier-c-turbo.json) | Maximum throughput with strict FP32 precision |

> [!IMPORTANT]
> **Hardware Baseline Note:** The default JSON presets are tuned on **Windows (WDDM) + 96 GB RAM + 16 GB VRAM NVIDIA Blackwell (`RTX 5070 Ti`, `sm_120`) + 8-core AVX-512 CPU**.
> Adaptive RAM/PIN guard (`DS4_RAM_HEADROOM_GB=9`, `DS4_PIN_HEADROOM_GB=9`) automatically clamps cache & pinned RAM safely on any RAM size, though you should still set `--ssd-cache` near your RAM budget and `--cpu-threads` to your physical core count. Full scaling tables are in [docs/DS4_TIERS.md](docs/DS4_TIERS.md#hardware-adaptation-guide-ram--vram--gpu-arch).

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

| Branch | Upstream PR | Status | Summary |
|---|---|---|---|
| `ds4-perf` *(default)* | — | Synced to upstream `v1.2.16` | Full DeepSeek-V4.1-Flash performance & Windows/Blackwell build, zero-overhead 512K context (`DS4_BORROW_ALL`), and 3-tier presets |
| `main` | — | Mirror | Clean mirror tracking `mw00/project-maya:main` |
| `pr/ds4-vision-f32-and-prof-env` | [#1560](https://github.com/mw00/project-maya/pull/1560) | Merged (`v1.2.10`) | Accept F32 / split-MLP vision tensors (`mmproj`) and respect `DS4_PROF=0` |
| `pr/ds4-fix-lane-times-poisoning` | [#1561](https://github.com/mw00/project-maya/pull/1561) | Merged (`v1.2.10`) | Prevent `--ppl` / profile-run failures from poisoning `lane-times.txt` |
| `pr/ds4-lane-timing-and-store-fixes` | [#1580](https://github.com/mw00/project-maya/pull/1580) | Merged (`v1.2.10`) | Fix lane retiming bias/miss poisoning, shrink lock-held `anon_free`, and null residency guard |
| `pr/ds4-avx512-iq1-iq2-fast` | [#1562](https://github.com/mw00/project-maya/pull/1562) | Merged (`v1.2.12`) | Bit-exact AVX-512 VNNI fused gate/up and down CPU-lane rows for `IQ1_S`, `IQ1_M`, `IQ2_XXS` |
| `pr/ds4-skip-controls` | [#1564](https://github.com/mw00/project-maya/pull/1564) | Merged (`v1.2.12`) | Add `MAYA_DS4_DISK_SKIP_TO`, `MAYA_DS4_SKIP_KEEP_MIN`, and `MAYA_DS4_SKIP_TOPP` |
| `pr/ds4-ablate-rank2-subspace` | [#1563](https://github.com/mw00/project-maya/pull/1563) | Open | Rank-2 per-layer orthogonal subspace ablation (`ablate_subspace`) |
| `pr/spec-suffix-drafter-dynamic` | [#1715](https://github.com/mw00/project-maya/pull/1715) | Open | Compact dynamic grow/shrink `SuffixDrafter` allocation |
| `pr/ds4-store-classes-and-pin` | [#1716](https://github.com/mw00/project-maya/pull/1716) | Open | Per-layer `ExpertStore` size classes and opt-in `DS4_STORE_PIN` zero-copy RAM store |
| `pr/ds4-win-direct-io-iocp-wddm` | [#1717](https://github.com/mw00/project-maya/pull/1717) | Open | Windows overlapped direct I/O, opt-in IOCP `IoQueue`, `Pool` chunking, and WDDM small-H2D kernels |
| `pr/iq1v-iq1s-dpbusd-speedup` | [#1719](https://github.com/mw00/project-maya/pull/1719) | Open | Restore AVX-512 VNNI `dpbusd` + `vpshufb` speed on `IQ1_S` CPU-lane rows (~1.9×–2.3× faster, bit-exact) |
| `pr/ds4-iq-args-pad-graphs` | [#1720](https://github.com/mw00/project-maya/pull/1720) | Open | Eliminate implicit padding bytes in `iq::Args` and `iq::MvJob` for deterministic `MAYA_DS4_GRAPHS` audits |

---

## 中文概览

本仓库的默认分支 **`ds4-perf`** 已同步至上游 [**Project Maya (`mw00/project-maya`)**](https://github.com/mw00/project-maya) **`v1.2.16`**，面向 **DeepSeek-V4.1-Flash (748B)** 深度打磨单卡与 Windows / Blackwell 性能优化（原上游 `main` 分支保持干净同步，完整原版说明见 [main 分支 README](https://github.com/meteorite6/project-maya/blob/main/README.md)）：

- **100% 严格无损 Prefill 加速（全 FP32 累加）**：`DS4_FAT_ROWS=32` 热门专家 Tensor Core GEMM、`DS4_INDEX_TC=1` int8 Tensor Core 索引器、`DS4_BORROW_RING=128` 与中短提示词（`256–1023` tok）环借用/预取，以及 FP32 `hc_post_and_mix` 融合内核（需要跨运行 0-ULP 逐位复现时开启 `MAYA_DS4_LANE_PARITY=1` 即可自动切换确定性归约与 `acc64` 累加），32K Prefill 提速 **2.54×–2.60×**（`34.0s → 13.1–13.4s`）。
- **Windows IOCP 异步直读与自适应内存/锁页保护**：`DS4_IO_IOCP=1` 解耦 RAM/NVMe 流水线、`DS4_NO_VIEW=1` 绕过 NTFS 页缓存、自适应实时 RAM & WDDM PIN guard（96 GB 内存自动稳定锁页 ~71.5 GB 并保留 ~8.5 GB 物理内存余量，杜绝换页与锁页卡顿）、精简显存暂存区（`DS4_RING_MB=32`, `DS4_W16_MB=36`，16 GB 显存多驻留至 672 个专家）及 `ExpertStore` 防死锁修复。
- **Decode 协同加速与调度修复**：逐位无损 AVX-512 VNNI `IQ1_S`/`IQ1_M`/`IQ2_XXS` CPU 核（F16C + `_mm512_dpbusd_epi32`）、仅对已锁页专家启用 PCIe 零拷贝流式传输、防止磁盘 miss 污染 `lane_note`/`ab[1]`，以及投机解码窗口内 CPU/Stream 对称重测（`DS4_WIN_CPU_SLOPE=0.15`）。
- **三档即用预设（Tier A 无损 / Tier B 均衡推荐 / Tier C 极速）**：完整中文参数与不同内存/显存/显卡架构的适配对照表请直接查看 **[docs/DS4_TIERS.md](docs/DS4_TIERS.md#中文适配说明)**。

---

## Credits & License

- **Upstream Project Maya**: Created and led by **Peasant Smith** ([@mw00](https://github.com/mw00)), co-maintained with **[@needmorevram](https://github.com/needmorevram)**, and contributors to [`mw00/project-maya`](https://github.com/mw00/project-maya). If Project Maya helps you run frontier models locally, consider supporting the upstream maintainers on [GitHub Sponsors](https://github.com/sponsors/mw00).
- **Foundations**: Built on [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp), [Strata](https://github.com/Niko1221/Strata), and [exllamav3](https://github.com/turboderp-org/exllamav3). See the [full upstream Credits & License section](https://github.com/meteorite6/project-maya/blob/main/README.md#credits-and-license) and [docs/README.md](docs/README.md) for all model and third-party licenses.
- **License**: Released under the [MIT License](LICENSE).
