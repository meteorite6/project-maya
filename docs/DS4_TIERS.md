# DeepSeek-V4.1-Flash Single-GPU Windows Presets (Tier A / B / C)

Ready-to-use **Tier A (Lossless)**, **Tier B (Balanced — Recommended)**, and **Tier C (Turbo)** launch presets for `maya-ds4` on the **`ds4-perf`** branch, updated with the prefill pipeline & FP16 Tensor Core optimizations, paired with:

- **Trunk GGUF**: [`unsloth/DeepSeek-V4.1-Flash-1017-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (`UD-IQ1_S` for 64 GB+ RAM; `UD-IQ1_M` for 96 GB+ RAM) + Engram tables
- **Speculative Drafter**: [`MicaQuant/DeepSeek-V4.1-Flash-1017-DSpark-MRE`](https://huggingface.co/MicaQuant/DeepSeek-V4.1-Flash-1017-DSpark-MRE) (`DSpark-MRE-IQ2_XXS.gguf`, 4.26 GB, 2.39 bpw hybrid)

Ready-to-edit JSON config templates live in [`docs/presets/`](presets/):
- [`ds4-tier-a-lossless.json`](presets/ds4-tier-a-lossless.json) — **Tier A (Lossless)**
- [`ds4-tier-b-balanced.json`](presets/ds4-tier-b-balanced.json) — **Tier B (Balanced, Recommended)**
- [`ds4-tier-c-turbo.json`](presets/ds4-tier-c-turbo.json) — **Tier C (Turbo)**

> [!IMPORTANT]
> **Hardware Baseline & Compatibility (Not Plug-and-Play for Every Machine!)**
>
> The default JSON presets are tuned and verified on:
> - **OS**: Windows (WDDM)
> - **System RAM**: **96 GB** (`--ssd-cache 82`, `DS4_STORE_PIN_GB=64`, `DS4_STORE_GROW_GB=5`, `DS4_STORE_FLOOR_GB=4`)
> - **GPU**: **16 GB VRAM NVIDIA Blackwell (`RTX 5070 Ti`, `sm_120`)** (`DS4_GEMM_F16=1`, `--prefill-chunk 8192`, `DS4_RING_MB=256`, `DS4_W16_MB=96`)
> - **CPU**: 8 physical cores (`--cpu-threads 8`)
>
> The Tier A / B / C routing & prefill pipeline flags are general, **but RAM cache size (`--ssd-cache`, `DS4_STORE_PIN_GB`), VRAM buffers (`--prefill-chunk`, `DS4_RING_MB`, `DS4_W16_MB`, `DS4_DRAFT_VRAM`), and `DS4_GEMM_F16=1` (`sm_80+` only) must be adjusted if your hardware differs** — see the scaling tables below before launching.

---

## Tier Comparison

| Tier | Expert Routing Policy | Key Env Overrides | When to Use |
|---|---|---|---|
| **Tier A — Lossless** | All 6 routed experts computed (`--experts 6`, zero skipping) | `MAYA_DS4_DSPARK_CUM=0.18` (no skip vars) | Strictest bit-for-bit trunk parity |
| **Tier B — Balanced (Recommended)** | Skips only ultra-low-weight cold experts from layer 4+, **hard floor of >= 3 top experts per token** | `MAYA_DS4_DSPARK_CUM=0.18`<br>`MAYA_DS4_DISK_SKIP_FROM=4`<br>`MAYA_DS4_DISK_SKIP_W=0.25`<br>`MAYA_DS4_RAM_SKIP_W=0.16`<br>`MAYA_DS4_SKIP_KEEP_MIN=3` | Daily default: near-lossless PPL with major speed gain |
| **Tier C — Turbo** | Aggressive low-weight & top-p expert skipping from layer 2+, **floor of >= 2 top experts** | `MAYA_DS4_DSPARK_CUM=0.16`<br>`MAYA_DS4_DISK_SKIP_FROM=2`<br>`MAYA_DS4_DISK_SKIP_W=0.30`<br>`MAYA_DS4_RAM_SKIP_W=0.19`<br>`MAYA_DS4_SKIP_KEEP_MIN=2`<br>`MAYA_DS4_SKIP_TOPP=0.50` | Maximum throughput when slight edge-case tradeoff is acceptable |

---

## Hardware Adaptation Guide (RAM / VRAM / GPU Arch)

### 1. System RAM (`--ssd-cache` & `DS4_STORE_PIN_GB`) — **96 GB RAM Specific by Default**

On Windows (WDDM), total CUDA-pinned host RAM hits a cliff around ~76–78 GB on 96 GB systems. The preset's `--ssd-cache 82` + `DS4_STORE_PIN_GB=64` keeps 64 GB CUDA-pinned and uses the remaining ~18 GB as unpinned RAM store (fed by the dedicated 6-thread `mem_io` queue), leaving ~14 GB headroom for Windows and staging arenas.

| System RAM | Recommended `--ssd-cache` | `DS4_STORE_PIN_GB` (Windows) | Notes |
|---|---:|---:|---|
| **32 GB RAM** | `16`–`20` | unset (or `16`) | Heavy SSD streaming; fast NVMe required |
| **64 GB RAM** | `40`–`48` | unset (or `40`–`44`) | Comfortable for `UD-IQ1_S`; do **not** keep `82` |
| **96 GB RAM (Preset Default)** | **`82`** | **`64`** | Verified baseline for `UD-IQ1_S` (also viable for `UD-IQ1_M`) |
| **128 GB+ RAM** | `96`–`112` | `64` (raise only after testing your WDDM pin limit) | On Linux, `DS4_STORE_PIN_GB` can be unset / raised freely |

### 2. GPU Architecture (`DS4_GEMM_F16=1`)
- **`sm_80+` (RTX 30 / 40 / 50 series — Ampere / Ada / Hopper / Blackwell)**: Keep `DS4_GEMM_F16=1`. This is **off by default in code** and enables the new FP16 Tensor Core MMA kernels (`set_mma_sm120_kernel`, `sparse_attn_f16`, and FP16 attention/shared-expert GEMMs), with the biggest speedups on **Blackwell (`sm_120`)**.
- **Pre-Ampere (`< sm_80`, e.g., RTX 20 / V100 / Pascal)**: Set `DS4_GEMM_F16=0` (or keep `DS4_IQ_MMA_SM120=0`), because `set_mma_sm120_kernel` requires `sm_80+`.

### 3. GPU VRAM (`--prefill-chunk`, `DS4_RING_MB`, `DS4_W16_MB`, `DS4_DRAFT_VRAM`)
- **16 GB VRAM (Preset Default, tested on RTX 5070 Ti 16 GB)**: Defaults work as-is (`--prefill-chunk 8192`, `DS4_RING_MB=256`, `DS4_W16_MB=96`, `MAYA_VRAM_LATE_MB=512`, `DS4_DRAFT_VRAM=32,24,16`).
- **12 GB VRAM**: Lower `--prefill-chunk` to `2048`–`4096`, `--max-context` to `32768`, `DS4_RING_MB=64`–`128`, `MAYA_VRAM_LATE_MB=256`, unset `DS4_W16_MB` (let auto-sizing choose), and lower `DS4_DRAFT_VRAM` (e.g., `16,12,8` or `8,8,8`).
- **24–32 GB VRAM (e.g., RTX 4090 / 5090)**: Defaults work out of the box; you can raise `DS4_DRAFT_VRAM` or unset it to let Maya place more experts directly in VRAM.

### 4. CPU Cores
- **`--cpu-threads`**: Set to your physical core count (e.g., `8` for an 8-core Ryzen 7 9700X).

---

## Shared Base Launch Flags & Optimization Env Vars

All three tiers share the same updated `ds4-perf` prefill + Windows single-GPU baseline:

### CLI Arguments
```text
--pack <PATH_TO_DS4_PACK>
--max-context 65536
--prefill-chunk 8192
--reserve-mib 768
--ssd-cache 82
--ssd-policy lfu
--cpu-threads 8
--dspark on
--dspark-conf 0.12
--suffix-draft 3
--vision on
```

### Shared Environment Variables
```env
DS4_PROF=0
DS4_MARKOV_Q8=1
DS4_HEAD_COLS=16
DS4_DRAFT_VRAM=32,24,16
DS4_DRAFT_RAM=1
DS4_COPY_GB=0
DS4_RING_MB=256
DS4_WARM_GB=0.0
DS4_STORE_PIN=1
DS4_STORE_PIN_GB=64
DS4_STORE_UNBUFFERED=1
DS4_NO_VIEW=1
DS4_STORE_AHEAD=0
DS4_STORE_GROW_GB=5
DS4_STORE_FLOOR_GB=4
DS4_DRAFT_COST=0
MAYA_VRAM_LATE_MB=512
DS4_HC_FUSE=2
DS4_HC_MSN=1
DS4_DECODE_TRIM=7
DS4_KV_ONE=1
DS4_FIN_FOLD=1
DS4_ROUTE_FUSE=2
DS4_ROUTE_WARP=1
DS4_PUB_FOLD=0
DS4_X_EARLY=1
DS4_Q8MV_TC=2
DS4_W16_MB=96
DS4_GEMM_F16=1
DS4_YOCO_CONE=1
DS4_BORROW_RING=128
```

---

## Quick Start (PowerShell — Tier B Balanced Example)

> Adjust `--ssd-cache` / `DS4_STORE_PIN_GB` if you do **not** have 96 GB RAM, and `--cpu-threads` for your CPU core count.

```powershell
$env:DS4_PROF="0"; $env:DS4_MARKOV_Q8="1"; $env:DS4_HEAD_COLS="16"
$env:DS4_DRAFT_VRAM="32,24,16"; $env:DS4_DRAFT_RAM="1"
$env:DS4_COPY_GB="0"; $env:DS4_RING_MB="256"; $env:DS4_WARM_GB="0.0"
$env:DS4_STORE_PIN="1"; $env:DS4_STORE_PIN_GB="64"
$env:DS4_STORE_UNBUFFERED="1"; $env:DS4_NO_VIEW="1"
$env:DS4_STORE_AHEAD="0"; $env:DS4_STORE_GROW_GB="5"; $env:DS4_STORE_FLOOR_GB="4"
$env:DS4_DRAFT_COST="0"; $env:MAYA_VRAM_LATE_MB="512"
$env:DS4_HC_FUSE="2"; $env:DS4_HC_MSN="1"; $env:DS4_DECODE_TRIM="7"
$env:DS4_KV_ONE="1"; $env:DS4_FIN_FOLD="1"; $env:DS4_ROUTE_FUSE="2"
$env:DS4_ROUTE_WARP="1"; $env:DS4_PUB_FOLD="0"; $env:DS4_X_EARLY="1"
$env:DS4_Q8MV_TC="2"; $env:DS4_W16_MB="96"; $env:DS4_GEMM_F16="1"
$env:DS4_YOCO_CONE="1"; $env:DS4_BORROW_RING="128"

# Tier B (Balanced — Recommended)
$env:MAYA_DS4_DSPARK_CUM="0.18"
$env:MAYA_DS4_DISK_SKIP_FROM="4"
$env:MAYA_DS4_DISK_SKIP_W="0.25"
$env:MAYA_DS4_RAM_SKIP_W="0.16"
$env:MAYA_DS4_SKIP_KEEP_MIN="3"

.\build\maya-ds4.exe --pack <PATH_TO_DS4_PACK> --max-context 65536 --prefill-chunk 8192 `
  --reserve-mib 768 --ssd-cache 82 --ssd-policy lfu --cpu-threads 8 `
  --dspark on --dspark-conf 0.12 --suffix-draft 3 --vision on --serve
```

---

## 中文适配说明

这组三档（Tier A 无损 / Tier B 均衡推荐 / Tier C 极速）默认预设已同步 `ds4-perf` 分支最新的 **prefill 流水线与 FP16 Tensor Core 优化**（包含 `DS4_GEMM_F16=1`、`DS4_YOCO_CONE=1`、`--prefill-chunk 8192`、`DS4_RING_MB=256`、`DS4_W16_MB=96`、`DS4_BORROW_RING=128` 等），**但并非所有机器都能零修改直接照搬**：

- **默认实测基准机**：Windows + **96 GB 内存** + **16 GB 显存 Blackwell 显卡（RTX 5070 Ti，`sm_120`）** + 8 核 CPU。
- **内存不是 96 GB 必须改 `--ssd-cache`（最关键）**：
  - 默认 `--ssd-cache 82` + `DS4_STORE_PIN_GB=64` 是按 **96 GB 内存 + Windows WDDM 约 76–78 GB CUDA 锁页上限**调校的（64 GB 锁页 + 18 GB 非锁页内存缓存 + 约 14 GB 系统余量）。
  - **64 GB 内存**：务必把 `--ssd-cache` 降到 `40`–`48`（`DS4_STORE_PIN_GB` 可删掉或设为 `40`–`44`）。
  - **32 GB 内存**：`--ssd-cache` 降到 `16`–`20`（`DS4_STORE_PIN_GB` 可删掉或设为 `16`）。
  - **128 GB+ 内存**：`--ssd-cache` 可提到 `96`–`112`（Windows 下建议仍留意 WDDM 锁页上限；Linux 无 64 GB 限制）。
- **显卡架构要求**：`DS4_GEMM_F16=1`（默认在代码里是关闭的，必须显式开启才能触发新内核）需要 **`sm_80+`（RTX 30 / 40 / 50 系列）**，在 Blackwell (`sm_120`) 收益最大；老卡（RTX 20 / V100 等 `< sm_80`）请设为 `DS4_GEMM_F16=0`。
- **显存适配**：默认参数已在 **16 GB 显存**跑通；**12 GB 显存**建议把 `--prefill-chunk` 降到 `2048`–`4096`、`--max-context` 降到 `32768`、`DS4_RING_MB=64`–`128`、`MAYA_VRAM_LATE_MB=256`、删掉 `DS4_W16_MB` 并调低 `DS4_DRAFT_VRAM`；**24–32 GB 显存**可直接使用，也可调高或删掉 `DS4_DRAFT_VRAM` 让更多草稿专家常驻显存。
- **CPU 线程数**：`--cpu-threads` 按自己 CPU 的物理核心数填写。
