# Qwen4-35B-A3B on 1× DGX Spark (Tessera · BF16)

![Recipe Card](docs/card.png)

Native single-Spark CUDA inference for **Qwen4-35B-A3B** — 35B-A3B MoE backbone (256 experts, 8 routed + 1 shared), 20B sharded PLE n-gram embedding table (mmap-backed from NVMe), native BF16 vision tower (3D M-RoPE), and native 1,048,576-token hybrid Gated DeltaNet + Qwen Sparse Attention context — on **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** from official BF16 weights with load-time MXFP8 dense repacking, **2M (`2× 1M`) pooled FP8 KV** (`8` slots), and stateful prefix reuse using [Tessera](https://github.com/kindlingai/tessera) (**zero env vars required**).

## Results

Measured 2026-12-03 on 1× NVIDIA DGX Spark (GB10, 128 GB unified / 123 GiB usable, `sm_121a`, local NVMe) using `bench.py --effort off` on `kindlingai/tessera` `main` (`6068d7c6`):

- **Decode (`C=1`):** **`42.8 tok/s`** code, **`42.2 tok/s`** prose, **`43.1 tok/s`** structured, **`44.9 tok/s`** counting (`236–244 ms` TTFT).
- **Continuous-Batched Concurrency (`0` failed):** **`43.0 tok/s`** (`C=1`), **`58.0 tok/s`** (`C=2`), **`71.8 tok/s`** (`C=4`), **`89.9 tok/s`** (`C=8`, `788 ms` p50 TTFT).
- **Cold & Cached Prefill:** **`1,559 tok/s`** at 8K (`5.26 s` cold / **`0.24 s`** cached), **`1,731 tok/s`** at 32K (`18.90 s` cold / **`0.27 s`** cached), **`1,719 tok/s`** at 128K (`76.13 s` cold / **`0.43 s`** cached); post-prefill decode **`34.4 / 26.2 / 16.6 tok/s`**.
- **Memory & Verification:** **`97–98 / 123 GiB`** unified RAM (**`25 GiB` available** for OS and PLE page cache) with full **`2M` (`2,097,152`) FP8 KV** (`8` slots) + vision-bf16 loaded; `40.9 s` warm-cache boot via `recipe.toml`; **128K Needle PASS (`131,318` tok)**, **Count-200 PASS (3/3)**, **Stateful Prefix Cache PASS (`438/439`)**, multimodal vision verified.

## Quickstart

1. Install **Tessera** (`kindlingai/tessera` `main` `6068d7c6+` / `v0.5.6+`):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Download the pinned BF16 weights ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)):

```bash
hf download Qwen/Qwen4-35B-A3B \
  --revision c06f0c19d9411aba77f8d5948f69ae825c7161cb \
  --local-dir ./Qwen4-35B-A3B
```

3. Start the OpenAI-compatible server (or pass `--recipe . --model ./Qwen4-35B-A3B`):

```bash
tesserax --model ./Qwen4-35B-A3B serve \
  --host 0.0.0.0 --port 8100 \
  --weight-dtype mxfp8 \
  --dtype :operand=bf16 \
  --kv-dtype fp8 \
  --max-model-len 1048576 \
  --kv-cache-tokens 2097152 \
  --slots 8 \
  --max-batch-rows 1024 \
  --reuse-prefix \
  --served-model-name qwen4-35b-a3b
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** (`sm_121a`)
- **~115 GB** free local NVMe for the official BF16 checkpoint (`105.84 GiB`, including the 38.2 GiB mmap-backed sharded PLE table)
- **Tessera** (`kindlingai/tessera` `main` `6068d7c6+` / `v0.5.6+`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears & LM head while keeping routed BF16 MoE experts exact |
| `--dtype` | `:operand=bf16` | BF16 Blackwell Tensor Core activations (enables TC grouped MoE prefill and BF16 TC QSA block scoring) |
| `--kv-dtype` | `fp8` | FP8 KV cache for the 10 Qwen Sparse Attention layers (`~12 GiB` per 1M tokens) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `2097152` | `2× 1M` pooled FP8 KV capacity leaving `~25 GiB` unified RAM free for OS + PLE page cache |
| `--slots` | `8` | 8 concurrent continuous-batched slots |
| `--max-batch-rows` | `1024` | Prefill chunk size matching optimal grouped BF16 MoE throughput |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`0.43 s` cached 128K TTFT) |

## Other sizes

- Running on a 96 GB workstation GPU? See the [1× RTX PRO 6000 Tessera recipe](../../../rtx-pro-6000/1x/bf16-tessera/README.md) (`1.5M` FP8 KV, `146.2 tok/s` code, `489.8 tok/s` at `C=8`).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`6068d7c6b4a72dde8712a7511f1f92b8e9c5324b` / `v0.5.6+`, includes PRs [#1842](https://github.com/kindlingai/tessera/pull/1842), [#1844](https://github.com/kindlingai/tessera/pull/1844), [#1845](https://github.com/kindlingai/tessera/pull/1845), [#1851](https://github.com/kindlingai/tessera/pull/1851), [#1852](https://github.com/kindlingai/tessera/pull/1852), [#1853](https://github.com/kindlingai/tessera/pull/1853), [#1854](https://github.com/kindlingai/tessera/pull/1854))
- Weights: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
