# Hy4-flash on 1× RTX PRO 6000 Blackwell (Tessera · EXLR8 bit350-v3)

![Recipe Card](docs/card.png)

Native single-GPU CUDA inference for **Tencent Hy4-flash (220B-A12B)** — 155.5B MoE backbone, 63.5B Engram table, 0.43B native BF16 vision tower, and 0.85B built-in **DFly2** speculative drafter — on **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** at full **1M (`1,048,576`) context** using [Tessera](https://github.com/kindlingai/tessera).

## Results

Measured 2026-12-01 on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (96 GB, `sm_120`) using `bench.py --effort no_think`:

- **Decode (`C=1`, DFly2 `k=5`):** **`161.5 tok/s`** code (**3.13×** vs `51.6 tok/s` non-speculative), **`75.8 tok/s`** prose, **`195.8 tok/s`** structured, **`212.7 tok/s`** counting (`TTFT ~111 ms`).
- **Cold Prefill:** **`1,627 tok/s`** at 8K (`5.05 s`), **`1,292 tok/s`** at 32K (`25.34 s`), **`622 tok/s`** at 128K (`210.68 s`).
- **Memory & Boot:** **`91,988 / 97,887 MiB`** live VRAM (**`5.76 GiB`** free headroom) with full `1M` FP8 KV + DFly2 + vision-bf16 loaded; **`40.7 s`** warm boot.
- **Verification:** Exact greedy parity between `--mtp 5` and `--mtp 0` (`443/443` chars), 100% passkey recall on ~28.7K-token needle, native vision + DFly2 E2E verified (`72.25 tok/s`).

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
  --manifest bit350-v3 \
  --kv-dtype fp8 \
  --max-model-len 1048576 \
  --kv-cache-tokens 1048576 \
  --slots 1 \
  --mtp 5 \
  --served-model-name hy4-flash
```

## What you need

- **1× NVIDIA RTX PRO 6000 Blackwell (96 GB)** (`sm_120`)
- **~128 GB** host RAM (or fast local NVMe for the 84 GB Engram table)
- **~252 GB** free NVMe for the full EXLR8 pack (or ~147 GB for `dense` + `index` + `k3` + `k4` + `engram`)
- **Tessera** (`kindlingai/tessera` with PR #1514 + PR #1515 / `v0.4.18+`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `bit350-v3` | Empirical KL-guided 3.50 bpw routed + K4 shared + BF16 dense (`78.93 GB` VRAM) |
| `--kv-dtype` | `fp8` | FP8 MLA latent KV cache (`8.90 GB` for 1M tokens) |
| `--max-model-len` | `1048576` | Full native 1M context |
| `--kv-cache-tokens` | `1048576` | 1M pooled FP8 KV capacity |
| `--slots` | `1` | Single 1M slot (DFly2 speculative path) |
| `--mtp` | `5` | Built-in 0.85B DFly2 speculative drafter (k=5) |

## Other sizes

- Running on a single DGX Spark? See the [1× DGX Spark Tessera recipe](../../../dgx-spark/1x/exlr8-tessera/README.md).
- Running across two DGX Sparks? See the [2× DGX Spark TP=2 Tessera recipe](../../../dgx-spark/2x/exlr8-tessera/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`5a8e9123ad371dba2371ad363d090c15666e21ad`) + PR [#1514](https://github.com/kindlingai/tessera/pull/1514) + PR [#1515](https://github.com/kindlingai/tessera/pull/1515) (`v0.4.18+`)
- Weights: [kindlingai/Hy4-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Hy4-flash-exlr8-k2-k3-k4) (`e423a8517d2ea804d40bece8ec4929e6ff7f73b9`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Tencent Hy License 1.0.
