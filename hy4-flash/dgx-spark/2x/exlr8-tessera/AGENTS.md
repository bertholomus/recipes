# Agent Notes
- Native Tessera (`tesserax`) TP=2 CUDA binary recipe for 2x DGX Spark GB10 over RoCEv2 (`--moe tp --sums arx`, requires PR #1514 + PR #1515 + PR #1517 / `v0.4.18+`).
- Keep EXLR8 `k4` + `4x1M` FP8 KV (`--slots 4 --kv-cache-tokens 4194304`) synchronized with `kindling.json`.
- Note: MLA latent KV is replicated per rank (`8.9 GB` per 1M slot per Spark); `4x1M` leaves `~30 GiB` free RAM per Spark.
