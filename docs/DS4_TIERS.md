# DeepSeek-V4.1-Flash Single-GPU Windows Presets (Tier A / B / C)

Ready-to-use **Tier A (Lossless)**, **Tier B (Balanced — Recommended)**, and **Tier C (Turbo)** launch presets for `maya-ds4` on the **`ds4-perf`** branch — all using **100% strict lossless FP32 accumulation** (`DS4_GEMM_F16=0`, `DS4_YOCO_CONE=0`, `DS4_IQ_FP8=0`, `DS4_DENSE_FP8=0`, `DS4_ATTN_FP8=0`) with the IOCP direct-I/O prefill pipeline, adaptive RAM/WDDM PIN guard, compact VRAM staging, int8 TC indexer, and bit-exact AVX-512 VNNI CPU kernels, paired with:

- **Trunk GGUF**: [`unsloth/DeepSeek-V4.1-Flash-1017-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (`UD-IQ1_S` for 64 GB+ RAM; `UD-IQ1_M` for 96 GB+ RAM) + Engram tables
- **Speculative Drafter**: [`MicaQuant/DeepSeek-V4.1-Flash-1017-DSpark-MRE`](https://huggingface.co/MicaQuant/DeepSeek-V4.1-Flash-1017-DSpark-MRE) (`DSpark-MRE-IQ2_XXS.gguf`, 4.26 GB, 2.39 bpw hybrid)

Ready-to-edit JSON config templates live in [`docs/presets/`](presets/):
- [`ds4-tier-a-lossless.json`](presets/ds4-tier-a-lossless.json) — **Tier A (Lossless)**
- [`ds4-tier-b-balanced.json`](presets/ds4-tier-b-balanced.json) — **Tier B (Balanced, Recommended)**
- [`ds4-tier-c-turbo.json`](presets/ds4-tier-c-turbo.json) — **Tier C (Turbo)**

> [!IMPORTANT]
> **Hardware Baseline & Compatibility**
>
> The default JSON presets are tuned and verified on:
> - **OS**: Windows 11 (WDDM)
> - **System RAM**: **96 GB DDR5** (`--ssd-cache 82` clamped dynamically by `DS4_RAM_HEADROOM_GB=9` / `DS4_PIN_HEADROOM_GB=9` to ~73–74 GB RAM store with ~71.5 GB CUDA-pinned and ~8.5 GB free physical RAM)
> - **GPU**: **16 GB VRAM NVIDIA Blackwell (`RTX 5070 Ti`, `sm_120`)** (`--prefill-chunk 8192`, `DS4_RING_MB=32`, `DS4_W16_MB=36`, `DS4_FAT_ROWS=32`, `DS4_INDEX_TC=1`, `DS4_BORROW_RING=128`)
> - **CPU**: 8 physical cores with AVX-512 VNNI (`--cpu-threads 8`, `DS4_WIN_CPU_SLOPE=0.15`)
>
> Because adaptive RAM/PIN guard is enabled (`DS4_RAM_HEADROOM_GB=9`, `DS4_PIN_HEADROOM_GB=9`), the engine will not silently over-allocate RAM or trigger WDDM pin cliffs. Still, adjust `--ssd-cache`, VRAM buffers (for 12 GB cards), and `--cpu-threads` to match your hardware using the tables below.

---

## Tier Comparison

| Tier | Expert Routing Policy | Key Env Overrides | When to Use |
|---|---|---|---|
| **Tier A — Lossless** | All 6 routed experts computed (`--experts 6`, zero skipping, strict FP32 acc) | `MAYA_DS4_DSPARK_CUM=0.18` (no skip vars) | Full-precision lossless trunk math (add `MAYA_DS4_LANE_PARITY=1` if you also need strict cross-run 0-ULP determinism) |
| **Tier B — Balanced (Recommended)** | Skips only ultra-low-weight cold experts from layer 4+, **hard floor of >= 3 top experts per token** | `MAYA_DS4_DSPARK_CUM=0.18`<br>`MAYA_DS4_DISK_SKIP_FROM=4`<br>`MAYA_DS4_DISK_SKIP_W=0.25`<br>`MAYA_DS4_RAM_SKIP_W=0.16`<br>`MAYA_DS4_SKIP_KEEP_MIN=3` | Daily default: near-lossless PPL with major speed gain |
| **Tier C — Turbo** | Aggressive low-weight & top-p expert skipping from layer 2+, **floor of >= 2 top experts** | `MAYA_DS4_DSPARK_CUM=0.16`<br>`MAYA_DS4_DISK_SKIP_FROM=2`<br>`MAYA_DS4_DISK_SKIP_W=0.30`<br>`MAYA_DS4_RAM_SKIP_W=0.19`<br>`MAYA_DS4_SKIP_KEEP_MIN=2`<br>`MAYA_DS4_SKIP_TOPP=0.50` | Maximum throughput while keeping strict FP32 math |

---

## Hardware Adaptation Guide (RAM / VRAM / GPU Arch)

### 1. System RAM (`--ssd-cache` & Adaptive RAM / PIN Guard)

With `DS4_STORE_PIN=1`, `DS4_RAM_HEADROOM_GB=9`, and `DS4_PIN_HEADROOM_GB=9` (and `DS4_STORE_PIN_GB` **unset**), `maya-ds4` queries live available physical RAM at startup, clamps `--ssd-cache` to leave 9 GB headroom after post-load allocations, and caps Windows WDDM CUDA pinning at 75% of total RAM (~71.5 GB on 96 GB systems) so you get maximum zero-copy coverage without hitting WDDM pin stalls or paging.

| System RAM | Recommended `--ssd-cache` | `DS4_RAM_HEADROOM_GB` / `DS4_PIN_HEADROOM_GB` | Notes |
|---|---:|---:|---|
| **32 GB RAM** | `16`–`20` | `6` / `6` | Heavy NVMe streaming; fast PCIe Gen4/Gen5 SSD required |
| **64 GB RAM** | `44`–`50` | `8` / `8` | Comfortable for `UD-IQ1_S`; adaptive guard clamps safely |
| **96 GB RAM (Preset Default)** | **`82`** | **`9` / `9`** | Auto-clamps to ~73–74 GB RAM store (~71.5 GB pinned, ~8.5 GB free) |
| **128 GB+ RAM** | `96`–`114` | `9` / `9` | Holds nearly all routed experts in RAM; Linux has no WDDM pin ceiling |

### 2. GPU Architecture & Strict Precision
- **Default (`DS4_GEMM_F16=0`, `DS4_IQ_FP8=0`, `DS4_DENSE_FP8=0`, `DS4_ATTN_FP8=0`, `DS4_YOCO_CONE=0`)**: Works on all CUDA GPUs with **strict FP32 accumulation** (`DS4_FAT_ROWS=32` + `DS4_INDEX_TC=1` give 2.5×+ prefill speedup with lossless FP32 math; add `MAYA_DS4_LANE_PARITY=1` when you need strict cross-run 0-ULP bit-for-bit reproducibility independent of async prefetch order).
- **Optional experimental lower-precision prefill**: Only if you explicitly want extra prefill speed at the cost of FP16/FP8 accumulation drift on `sm_80+` / Blackwell `sm_120`, you can experiment with `DS4_GEMM_F16=1` or FP8 flags (off by default in all presets).

### 3. GPU VRAM (`--prefill-chunk`, `DS4_RING_MB`, `DS4_W16_MB`, `DS4_DRAFT_VRAM`)
- **16 GB VRAM (Preset Default, tested on RTX 5070 Ti 16 GB)**: Defaults work as-is (`--prefill-chunk 8192`, `DS4_RING_MB=32`, `DS4_W16_MB=36`, `DS4_BORROW_RING=128`, `MAYA_VRAM_LATE_MB=512`, `DS4_DRAFT_VRAM=32,24,16` → **672 routed experts in VRAM**, ~840 MiB free).
- **12 GB VRAM**: Lower `--prefill-chunk` to `2048`–`4096`, `--max-context` to `32768`, `DS4_BORROW_RING=64`, `MAYA_VRAM_LATE_MB=256`, and lower `DS4_DRAFT_VRAM` (e.g., `16,12,8` or `8,8,8`).
- **24–32 GB VRAM (e.g., RTX 4090 / 5090)**: Defaults work out of the box; you can raise or unset `DS4_DRAFT_VRAM` so more drafter and trunk experts stay permanently in VRAM.

### 4. CPU Cores & Decode Scheduler
- **`--cpu-threads`**: Set to your physical core count (e.g., `8` for an 8-core Ryzen 7 9700X).
- **`DS4_WIN_CPU_SLOPE=0.15`**: Balances multi-token verify-window CPU vs PCIe streaming split alongside symmetric `lane_note` retiming.

---

## Shared Base Launch Flags & Optimization Env Vars

All three tiers share the same strict-lossless `ds4-perf` baseline:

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
DS4_COPY_GB=0
DS4_RING_MB=32
DS4_W16_MB=36
DS4_WARM_GB=0.0
DS4_STORE_PIN=1
DS4_STORE_UNBUFFERED=1
DS4_NO_VIEW=1
DS4_STORE_AHEAD=0
DS4_STORE_GROW_GB=8
DS4_STORE_FLOOR_GB=6
DS4_RAM_HEADROOM_GB=9
DS4_PIN_HEADROOM_GB=9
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
DS4_GEMM_F16=0
DS4_YOCO_CONE=0
DS4_DENSE_FP8=0
DS4_ATTN_FP8=0
DS4_IQ_FP8=0
DS4_FAT_ROWS=32
DS4_INDEX_TC=1
DS4_BORROW_RING=128
DS4_IO_IOCP=1
DS4_IO_QD=24
DS4_IO_QD_PRE=16
DS4_STAGE_SLOTS=64
DS4_PRE_SLOTS=128
DS4_PRE_Q=0.85
DS4_STREAM_TOKEN_AB=0
DS4_WIN_CPU_SLOPE=0.15
DS4_CPU_FLOW=0
MAYA_DS4_LANE_LPT=0
```
*(Note: `DS4_COPY_GB=0` keeps RAM free for `--ssd-cache`; `DS4_DRAFT_RAM=1` only prioritizes MTP experts when `DS4_COPY_GB > 0`.)*

---

## Quick Start (PowerShell — Tier B Balanced Example)

> Adjust `--ssd-cache` if you do **not** have 96 GB RAM, and `--cpu-threads` for your CPU physical core count.

```powershell
$env:DS4_PROF="0"; $env:DS4_MARKOV_Q8="1"; $env:DS4_HEAD_COLS="16"
$env:DS4_DRAFT_VRAM="32,24,16"
$env:DS4_COPY_GB="0"; $env:DS4_RING_MB="32"; $env:DS4_W16_MB="36"; $env:DS4_WARM_GB="0.0"
$env:DS4_STORE_PIN="1"; $env:DS4_STORE_UNBUFFERED="1"; $env:DS4_NO_VIEW="1"
$env:DS4_STORE_AHEAD="0"; $env:DS4_STORE_GROW_GB="8"; $env:DS4_STORE_FLOOR_GB="6"
$env:DS4_RAM_HEADROOM_GB="9"; $env:DS4_PIN_HEADROOM_GB="9"
$env:DS4_DRAFT_COST="0"; $env:MAYA_VRAM_LATE_MB="512"
$env:DS4_HC_FUSE="2"; $env:DS4_HC_MSN="1"; $env:DS4_DECODE_TRIM="7"
$env:DS4_KV_ONE="1"; $env:DS4_FIN_FOLD="1"; $env:DS4_ROUTE_FUSE="2"
$env:DS4_ROUTE_WARP="1"; $env:DS4_PUB_FOLD="0"; $env:DS4_X_EARLY="1"
$env:DS4_Q8MV_TC="2"; $env:DS4_GEMM_F16="0"; $env:DS4_YOCO_CONE="0"
$env:DS4_DENSE_FP8="0"; $env:DS4_ATTN_FP8="0"; $env:DS4_IQ_FP8="0"
$env:DS4_FAT_ROWS="32"; $env:DS4_INDEX_TC="1"; $env:DS4_BORROW_RING="128"
$env:DS4_IO_IOCP="1"; $env:DS4_IO_QD="24"; $env:DS4_IO_QD_PRE="16"
$env:DS4_STAGE_SLOTS="64"; $env:DS4_PRE_SLOTS="128"; $env:DS4_PRE_Q="0.85"
$env:DS4_STREAM_TOKEN_AB="0"; $env:DS4_WIN_CPU_SLOPE="0.15"
$env:DS4_CPU_FLOW="0"; $env:MAYA_DS4_LANE_LPT="0"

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

这组三档（Tier A 无损 / Tier B 均衡推荐 / Tier C 极速）默认预设已全部切换为 **100% 严格无损 FP32 累加精度**（`DS4_GEMM_F16=0`、`DS4_YOCO_CONE=0`、`DS4_IQ_FP8=0`、`DS4_DENSE_FP8=0`、`DS4_ATTN_FP8=0`），并启用了 `ds4-perf` 最新全套优化（`DS4_FAT_ROWS=32`、`DS4_INDEX_TC=1`、`DS4_IO_IOCP=1`、自适应 RAM/PIN 保护、`DS4_RING_MB=32` / `DS4_W16_MB=36` 显存回收、`DS4_WIN_CPU_SLOPE=0.15` 对称重测，以及逐位无损 AVX-512 VNNI CPU 核）：

- **默认实测基准机**：Windows 11 + **96 GB DDR5** + **16 GB 显存 Blackwell（RTX 5070 Ti，`sm_120`）** + 8 核 AVX-512 CPU（Ryzen 7 9700X）。
- **内存适配（自适应保护已开启，不再需要手填 `DS4_STORE_PIN_GB`）**：
  - 预设开启了 `DS4_RAM_HEADROOM_GB=9` 与 `DS4_PIN_HEADROOM_GB=9`：96 GB 内存下会自动把 `--ssd-cache 82` 安全限幅到约 **73–74 GB**，并将 Windows CUDA 锁页自动定在 **71.5 GB**（75% 上限），启动后保留约 **8.5 GB** 可用物理内存，避免换页和 WDDM 锁页卡顿。
  - **64 GB 内存**：建议 `--ssd-cache 48`，`DS4_RAM_HEADROOM_GB=8`、`DS4_PIN_HEADROOM_GB=8`。
  - **32 GB 内存**：建议 `--ssd-cache 18`，`DS4_RAM_HEADROOM_GB=6`、`DS4_PIN_HEADROOM_GB=6`。
  - **128 GB+ 内存**：`--ssd-cache` 可提到 `96`–`114`。
- **显存适配**：
  - **16 GB 显存**可直接套用默认参数（`DS4_RING_MB=32`、`DS4_W16_MB=36` 相比早期预设省出近 288 MB 显存，可驻留 **672** 个路由专家）。
  - **12 GB 显存**建议把 `--prefill-chunk` 降到 `2048`–`4096`、`--max-context` 降到 `32768`、`DS4_BORROW_RING=64`、`MAYA_VRAM_LATE_MB=256`，并把 `DS4_DRAFT_VRAM` 调低到 `16,12,8` 或 `8,8,8`。
  - **24–32 GB 显存**可直接使用，也可调高或删除 `DS4_DRAFT_VRAM` 让更多草稿与主干专家常驻显存。
- **CPU 线程数**：`--cpu-threads` 按物理核心数填写（例如 8 核填 `8`）。
