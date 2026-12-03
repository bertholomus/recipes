# Agent Notes
- Native Tessera (`tesserax`) CUDA binary recipe (requires `kindlingai/tessera` `main` `a3bbeebd+` / `v0.5.1+`, including PRs #1741, #1742, #1743, #1612, #1694).
- Zero environment variables required: DFly2 sliding-window ring, stateful host-tier guard, FP8 GroupIndex cache, and continuous-batching `BatchDfly` are all built in.
- Keep EXLR8 `bit350-v3` + `mxfp8` + `bf16` compute + `3M` INT4 KV (`--kv-cache-tokens 3145728 --slots 4 --max-batch-rows 1024`) + DFly2 (`--mtp 5 --spec-len 5`) synchronized with `kindling.json`.
- Requires ~84 GB host RAM or local NVMe mmap for the 63.5B Engram table alongside the 96 GB GPU.
