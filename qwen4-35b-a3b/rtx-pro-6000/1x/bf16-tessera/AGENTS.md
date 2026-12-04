# Agent Notes
- Native Tessera (`tesserax`) CUDA binary recipe (requires `kindlingai/tessera` `main` `6068d7c6+` / `v0.5.6+`, including PRs #1842, #1844, #1845, #1851, #1852, #1853, #1854).
- Zero environment variables required: load-time MXFP8 dense repacking, warp-cooperative BF16 MoE decode (`cuda_picked_bf16_gu/dec`), TC grouped BF16 MoE prefill (`picked_bf16`), BF16 TC QSA block scoring, stateful DeltaNet prefix reuse, sharded PLE mmap loading, and `tokenizer-compat/` fallback are all built in.
- Keep `Qwen/Qwen4-35B-A3B` BF16 + `--weight-dtype mxfp8` + `--dtype :operand=bf16` + `1.5M` FP8 KV (`--kv-cache-tokens 1572864 --slots 8 --max-batch-rows 1024 --reuse-prefix`) synchronized with `kindling.json` and `recipe.toml`.
- Keep the checkpoint on local NVMe with >= 64 GB free host RAM so the 38.2 GiB sharded PLE n-gram table stays warm in page cache.
