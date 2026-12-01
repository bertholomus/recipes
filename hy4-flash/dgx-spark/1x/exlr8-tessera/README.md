# Hy4-flash on 1× DGX Spark (Tessera · EXLR8 k4)

![Recipe Card](docs/card.png)

Native single-Spark CUDA inference for **Tencent Hy4-flash (220B-A12B)** — 155.5B MoE backbone (all-K4 EXLR8), 63.5B Engram table, 0.43B native BF16 vision tower, and 0.85B built-in **DFly2** speculative drafter — on **1× NVIDIA DGX Spark (GB10, 128 GB)** at full **1M (`1,048,576`) context** using [Tessera](https://github.com/kindlingai/tessera).

## Results

Measured 2026-12-01 on 1× NVIDIA DGX Spark (GB10, 128 GB unified, `sm_121`) using `bench.py --effort no_think`:

- **Decode (`C=1`, DFly2 `k=5`, all-K4):** **`38.9 tok/s`** code, **`17.7 tok/s`** prose, **`48.1 tok/s`** structured, **`53.6 tok/s`** counting (`TTFT ~325 ms`).
- **Cold Prefill:** **`496 tok/s`** at 8K (`16.59 s`), **`380 tok/s`** at 32K (`86.30 s`), **`174 tok/s`** at 128K (`752.17 s`).
- **Memory & Boot:** **`18.3 s`** model load; **`6.2 GiB`** available after boot and **`4.0 GiB`** lowest `MemAvailable` post-128K prefill (`0` suspect replies).

## Quickstart

1. Install **Tessera** (`v0.4.18+`, or build `kindlingai/tessera` with PR [#1514](https://github.com/kindlingai/tessera/pull/1514) and PR [#1515](https://github.com/kindlingai/tessera/pull/1515)):

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Download the pinned EXLR8 weights ([kindlingai/Hy4-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Hy4-flash-exlr8-k2-k3-k4)):

```bash
hf download kindlingai/Hy4-flash-exlr8-k2-k3-k4 \
  --revision e423a8517d2ea804d40bece8ec4929e6ff7f73b9 \
  --local-dir ./Hy4-flash-exlr8
```

3. Start the OpenAI-compatible server:

```bash
tesserax --model ./Hy4-flash-exlr8 serve \
  --host 0.0.0.0 --port 8100 \
  --manifest k4 \
  --kv-dtype fp8 \
  --max-model-len 1048576 \
  --kv-cache-tokens 1048576 \
  --slots 1 \
  --mtp 5 \
  --served-model-name hy4-flash
```

## What you need

- **1× NVIDIA DGX Spark (GB10, 128 GB unified memory)** (`sm_121`)
- **~175 GB** free local NVMe for `dense` + `index` + `k4` + `engram` (or ~252 GB for the full pack)
- **Tessera** (`kindlingai/tessera` with PR #1514 + PR #1515 / `v0.4.18+`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | All-K4 routed & shared + BF16 dense (`88.21 GB`; optional `--manifest bit350-v3` saves `9.3 GB`) |
| `--kv-dtype` | `fp8` | FP8 MLA latent KV cache (`8.90 GB` for 1M tokens) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `1048576` | 1M pooled FP8 KV capacity |
| `--slots` | `1` | Single 1M slot (DFly2 speculative path) |
| `--mtp` | `5` | Built-in 0.85B DFly2 speculative drafter (k=5) |

## Other sizes

- Running on a 96 GB workstation GPU? See the [1× RTX PRO 6000 Tessera recipe](../../../rtx-pro-6000/1x/exlr8-tessera/README.md) (`161.5 tok/s` code).
- Running across two DGX Sparks? See the [2× DGX Spark TP=2 Tessera recipe](../../2x/exlr8-tessera/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`5a8e9123ad371dba2371ad363d090c15666e21ad`) + PR [#1514](https://github.com/kindlingai/tessera/pull/1514) + PR [#1515](https://github.com/kindlingai/tessera/pull/1515) (`v0.4.18+`)
- Weights: [kindlingai/Hy4-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Hy4-flash-exlr8-k2-k3-k4) (`e423a8517d2ea804d40bece8ec4929e6ff7f73b9`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Tencent Hy License 1.0.
