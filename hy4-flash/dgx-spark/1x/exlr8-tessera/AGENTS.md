# Agent Notes
- Native Tessera (`tesserax`) CUDA binary recipe for 1x DGX Spark GB10 (requires PR #1514 + PR #1515 / `v0.4.18+`).
- Keep EXLR8 `k4` + FP8 KV (`1,048,576`) + DFly2 (`--mtp 5`) + native vision flags synchronized with `kindling.json`.
- For extra OS headroom or multi-slot non-MTP serving on 1x Spark, pass `--manifest bit350-v3` (78.93 GB weights).
