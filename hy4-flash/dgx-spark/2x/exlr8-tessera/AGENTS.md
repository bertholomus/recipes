# Agent Notes
- Native Tessera (`tesserax`) TP=2 CUDA binary recipe for 2x DGX Spark GB10 over RoCEv2 (`--moe tp --sums arx`, requires `kindlingai/tessera` `main` `a3bbeebd+` / `v0.5.1+`, including PRs #1741, #1742, #1743, #1612, #1694).
- Zero environment variables required: DFly2 sliding-window ring, stateful host-tier guard, FP8 GroupIndex cache, and continuous-batching `BatchDfly` are all built in.
- Keep EXLR8 `k4` + `mxfp8` + `bf16` compute + `11x1M` INT4 KV (`--slots 11 --kv-cache-tokens 11534336 --mtp 5 --spec-len 5`) synchronized with `kindling.json`.
- 12x1M (`12,582,912`) was silicon-verified at `122/123 GiB` per rank; the recipe defaults to `11x1M` (`11,534,336`) to keep ~6.5 GiB OS headroom per Spark.
