# Agent Notes
- Native Tessera (`tesserax`) CUDA binary recipe for 1x DGX Spark GB10 (requires `kindlingai/tessera` `main` `a3bbeebd+` / `v0.5.1+`, including PRs #1741, #1742, #1743, #1612, #1694).
- Zero environment variables required: DFly2 sliding-window ring, stateful host-tier guard, FP8 GroupIndex cache, and continuous-batching `BatchDfly` are all built in.
- Keep EXLR8 `k4` + `mxfp8` + `bf16` compute + `5M` INT4 KV (`--kv-cache-tokens 5242880 --slots 5`) + DFly2 (`--mtp 5 --spec-len 5`) synchronized with `kindling.json`.
- For extra OS headroom on 1x Spark, pass `--manifest bit350-v3` (78.93 GB weights) or `--kv-cache-tokens 4194304 --slots 4`.
