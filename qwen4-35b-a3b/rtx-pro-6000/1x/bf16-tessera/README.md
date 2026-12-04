# Qwen4-35B-A3B on 1× RTX PRO 6000 Blackwell (Tessera · BF16)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Qwen4-35B-A3B** — 35B-A3B MoE backbone (256 experts, 8 routed + 1 shared), 20B sharded PLE n-gram embedding table (mmap-backed in host RAM / NVMe), native BF16 vision tower (3D M-RoPE), and native 1,048,576-token hybrid Gated DeltaNet + Qwen Sparse Attention context — on **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** from official BF16 weights with load-time MXFP8 dense repacking, **1.5M pooled FP8 KV** (`8` slots), and stateful prefix reuse using [Tessera](https://github.com/kindlingai/tessera) (**zero env vars required**).

## Results

Measured 2026-12-03 on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `sm_120a`, 128 GB host RAM, local NVMe) using `bench.py --effort off` on `kindlingai/tessera` `main` (`6068d7c6`):

- **Decode (`C=1`, warm PLE page cache):** **`146.2 tok/s`** code, **`145.4 tok/s`** prose, **`146.6 tok/s`** structured, **`146.4 tok/s`** counting (`54–55 ms` TTFT, `0–1%` spread).
- **Continuous-Batched Concurrency (`0` failed):** **`145.7 tok/s`** (`C=1`), **`228.5 tok/s`** (`C=2`), **`298.5 tok/s`** (`C=4`), **`489.8 tok/s`** (`C=8`, `156 ms` p50 / `170 ms` p90 TTFT).
- **Cold & Cached Prefill:** **`8,043 tok/s`** at 8K (`1.02 s` cold / **`0.06 s`** cached), **`6,926 tok/s`** at 32K (`4.74 s` cold / **`0.08 s`** cached), **`7,475 tok/s`** at 128K (`17.53 s` cold / **`0.19 s`** cached); post-prefill decode **`83.4 / 51.5 / 29.0 tok/s`**.
- **Memory & Headroom:** **`84,362–86,280 / 97,887 MiB`** live VRAM (**`10.7–12.7 GiB`** free headroom) with **`1.5M` (`1,572,864`) FP8 KV** (`8` slots) + vision-bf16 loaded; `62.0 s` boot via `recipe.toml`.
- **Quality & Correctness:** **GSM8K `98.4%` (`246/250`)**, **HumanEval `92.1%` (`151/164`)**, **128K Needle PASS (`130,834` tok)**, **Count-200 PASS (3/3)**, **Stateful Prefix Cache PASS (`477/478`)**, **`0` suspect**, multimodal vision verified.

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
  --kv-cache-tokens 1572864 \
  --slots 8 \
  --max-batch-rows 1024 \
  --reuse-prefix \
  --served-model-name qwen4-35b-a3b
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** (`sm_120a`)
- **~64–128 GB** host RAM + local NVMe (the 38.2 GiB sharded PLE n-gram table is mmap-backed from disk into host page cache; warm host RAM eliminates NVMe page-fault variance during decode)
- **~115 GB** free local NVMe for the official BF16 checkpoint (`105.84 GiB`)
- **Tessera** (`kindlingai/tessera` `main` `6068d7c6+` / `v0.5.6+`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--weight-dtype` | `mxfp8` | Load-time MXFP8 repacking of 2D dense linears & LM head while keeping routed BF16 MoE experts exact |
| `--dtype` | `:operand=bf16` | BF16 Blackwell Tensor Core activations (enables TC grouped MoE prefill and BF16 TC QSA block scoring) |
| `--kv-dtype` | `fp8` | FP8 KV cache for the 10 Qwen Sparse Attention layers (`~12 GiB` per 1M tokens) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `1572864` | `1.5M` pooled FP8 KV capacity inside the default 90% VRAM auto-budget (`~10.7–12.7 GiB` free headroom) |
| `--slots` | `8` | 8 concurrent continuous-batched slots |
| `--max-batch-rows` | `1024` | Prefill chunk size matching optimal grouped BF16 MoE throughput |
| `--reuse-prefix` | enabled | Restores shared prompt prefixes across slots on stateful DeltaNet layers (`0.19 s` cached 128K TTFT) |

## Other sizes

- Running on a DGX Spark (128 GB unified memory)? See the [1× DGX Spark Tessera recipe](../../../dgx-spark/1x/bf16-tessera/README.md) (`2× 1M` FP8 KV, `42.8 tok/s` code, `89.9 tok/s` at `C=8`).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`6068d7c6b4a72dde8712a7511f1f92b8e9c5324b` / `v0.5.6+`, includes PRs [#1842](https://github.com/kindlingai/tessera/pull/1842), [#1844](https://github.com/kindlingai/tessera/pull/1844), [#1845](https://github.com/kindlingai/tessera/pull/1845), [#1851](https://github.com/kindlingai/tessera/pull/1851), [#1852](https://github.com/kindlingai/tessera/pull/1852), [#1853](https://github.com/kindlingai/tessera/pull/1853), [#1854](https://github.com/kindlingai/tessera/pull/1854))
- Weights: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Apache-2.0 license in [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
