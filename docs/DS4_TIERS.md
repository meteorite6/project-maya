# DeepSeek-V4.1-Flash Single-GPU Windows Presets (Tier A / B / C)

Ready-to-use **Tier A (Lossless)**, **Tier B (Balanced — Recommended)**, and **Tier C (Turbo)** launch presets for `maya-ds4` on the `win-opt-clean` branch, paired with:

- **Trunk GGUF**: [`unsloth/DeepSeek-V4.1-Flash-1017-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (`UD-IQ1_S` for 64 GB+ RAM; `UD-IQ1_M` for 96 GB+ RAM) + Engram tables
- **Speculative Drafter**: [`MicaQuant/DeepSeek-V4.1-Flash-1017-DSpark-MRE`](https://huggingface.co/MicaQuant/DeepSeek-V4.1-Flash-1017-DSpark-MRE) (`DSpark-MRE-IQ2_XXS.gguf`, 4.26 GB, 2.39 bpw hybrid)

Ready-to-edit JSON config templates live in [`docs/presets/`](presets/):
- [`ds4-tier-a-lossless.json`](presets/ds4-tier-a-lossless.json) — **Tier A (Lossless)**
- [`ds4-tier-b-balanced.json`](presets/ds4-tier-b-balanced.json) — **Tier B (Balanced, Recommended)**
- [`ds4-tier-c-turbo.json`](presets/ds4-tier-c-turbo.json) — **Tier C (Turbo)**

---

## Tier Comparison

| Tier | Expert Routing Policy | Key Env Overrides | When to Use |
|---|---|---|---|
| **Tier A — Lossless** | All 6 routed experts computed (`--experts 6`, zero skipping) | `MAYA_DS4_DSPARK_CUM=0.18` (no skip vars) | Strictest bit-for-bit trunk parity |
| **Tier B — Balanced (Recommended)** | Skips only ultra-low-weight cold experts from layer 4+, **hard floor of >= 3 top experts per token** | `MAYA_DS4_DSPARK_CUM=0.18`<br>`MAYA_DS4_DISK_SKIP_FROM=4`<br>`MAYA_DS4_DISK_SKIP_W=0.25`<br>`MAYA_DS4_RAM_SKIP_W=0.16`<br>`MAYA_DS4_SKIP_KEEP_MIN=3` | Daily default: near-lossless PPL with major speed gain |
| **Tier C — Turbo** | Aggressive low-weight & top-p expert skipping from layer 2+, **floor of >= 2 top experts** | `MAYA_DS4_DSPARK_CUM=0.16`<br>`MAYA_DS4_DISK_SKIP_FROM=2`<br>`MAYA_DS4_DISK_SKIP_W=0.30`<br>`MAYA_DS4_RAM_SKIP_W=0.19`<br>`MAYA_DS4_SKIP_KEEP_MIN=2`<br>`MAYA_DS4_SKIP_TOPP=0.50` | Maximum throughput when slight edge-case tradeoff is acceptable |

---

## Shared Base Launch Flags & Optimization Env Vars

All three tiers share the same Windows / single-GPU optimization baseline:

### CLI Arguments
```text
--pack <PATH_TO_DS4_PACK>
--max-context 65536
--prefill-chunk 2048
--reserve-mib 768
--ssd-cache 64
--ssd-policy lfu
--cpu-threads 8
--dspark on
--dspark-conf 0.12
--suffix-draft 3
--vision on
```

> **RAM / VRAM tuning tips**:
> - **64 GB RAM**: reduce `--ssd-cache` from `64` to `32`–`40` and `DS4_STORE_FLOOR_GB` to `8`–`10`.
> - **96 GB+ RAM**: `--ssd-cache 64` works comfortably with `UD-IQ1_S`, and you can also try `UD-IQ1_M`.
> - **12 GB VRAM**: lower `DS4_DRAFT_VRAM` (e.g. `16,12,8`); **24–32 GB VRAM**: raise `DS4_DRAFT_VRAM` or leave unset to let Maya place more experts in VRAM.
> - **`--cpu-threads`**: set to your physical core count (e.g. `8` for an 8-core Ryzen 7 9700X).

### Shared Environment Variables
```env
DS4_PROF=0
DS4_MARKOV_Q8=1
DS4_HEAD_COLS=16
DS4_DRAFT_VRAM=32,24,16
DS4_DRAFT_RAM=1
DS4_COPY_GB=0
DS4_RING_MB=64
DS4_WARM_GB=0.0
DS4_STORE_PIN=1
DS4_STORE_UNBUFFERED=1
DS4_NO_VIEW=1
DS4_STORE_AHEAD=0
DS4_STORE_GROW_GB=16
DS4_STORE_FLOOR_GB=14
DS4_DRAFT_COST=0
MAYA_VRAM_LATE_MB=256
DS4_HC_FUSE=2
DS4_HC_MSN=1
DS4_DECODE_TRIM=7
DS4_KV_ONE=1
DS4_FIN_FOLD=1
DS4_ROUTE_FUSE=2
DS4_ROUTE_WARP=1
DS4_PUB_FOLD=1
DS4_X_EARLY=1
DS4_Q8MV_TC=2
```

---

## Quick Start (PowerShell — Tier B Balanced Example)

```powershell
$env:DS4_PROF="0"; $env:DS4_MARKOV_Q8="1"; $env:DS4_HEAD_COLS="16"
$env:DS4_DRAFT_VRAM="32,24,16"; $env:DS4_DRAFT_RAM="1"
$env:DS4_COPY_GB="0"; $env:DS4_RING_MB="64"; $env:DS4_WARM_GB="0.0"
$env:DS4_STORE_PIN="1"; $env:DS4_STORE_UNBUFFERED="1"; $env:DS4_NO_VIEW="1"
$env:DS4_STORE_AHEAD="0"; $env:DS4_STORE_GROW_GB="16"; $env:DS4_STORE_FLOOR_GB="14"
$env:DS4_DRAFT_COST="0"; $env:MAYA_VRAM_LATE_MB="256"
$env:DS4_HC_FUSE="2"; $env:DS4_HC_MSN="1"; $env:DS4_DECODE_TRIM="7"
$env:DS4_KV_ONE="1"; $env:DS4_FIN_FOLD="1"; $env:DS4_ROUTE_FUSE="2"
$env:DS4_ROUTE_WARP="1"; $env:DS4_PUB_FOLD="1"; $env:DS4_X_EARLY="1"; $env:DS4_Q8MV_TC="2"

# Tier B (Balanced — Recommended)
$env:MAYA_DS4_DSPARK_CUM="0.18"
$env:MAYA_DS4_DISK_SKIP_FROM="4"
$env:MAYA_DS4_DISK_SKIP_W="0.25"
$env:MAYA_DS4_RAM_SKIP_W="0.16"
$env:MAYA_DS4_SKIP_KEEP_MIN="3"

.\build\maya-ds4.exe --pack <PATH_TO_DS4_PACK> --max-context 65536 --prefill-chunk 2048 `
  --reserve-mib 768 --ssd-cache 64 --ssd-policy lfu --cpu-threads 8 `
  --dspark on --dspark-conf 0.12 --suffix-draft 3 --vision on --serve
```
