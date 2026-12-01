# Agent Notes
- Native Tessera (`tesserax`) CUDA binary recipe (requires PR #1514 + PR #1515 / `v0.4.18+`).
- Keep EXLR8 `bit350-v3` + FP8 KV (`1,048,576`) + DFly2 (`--mtp 5`) + native vision flags synchronized with `kindling.json`.
- Requires ~84 GB host RAM or local NVMe mmap for the 63.5B Engram table alongside the 96 GB GPU.
