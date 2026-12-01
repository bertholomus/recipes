# Hy4-flash on 2× DGX Spark TP=2 (Tessera · EXLR8 k4)

![Recipe Card](docs/card.png)

Native tensor-parallel (`TP=2`) CUDA inference for **Tencent Hy4-flash (220B-A12B)** — 155.5B MoE backbone (all-K4 EXLR8), 63.5B Engram table, and 0.43B native BF16 vision tower — across **two NVIDIA DGX Sparks (256 GB total)** linked over ConnectX-7 RoCEv2 (`--sums arx`) with **4 concurrent 1M-context slots (`4,194,304` FP8 KV tokens)** using [Tessera](https://github.com/kindlingai/tessera).

## Results

Measured 2026-12-01 on 2× NVIDIA DGX Spark (GB10, 128 GB each, `sm_121`) over dual-lane 200GbE ConnectX-7 RoCEv2 (`--moe tp --sums arx`) using `bench.py --effort no_think`:

- **Continuous-Batched Concurrency (`4×1M` slots):** **`14.6 tok/s`** (`C=1`, `0.21 s` TTFT), **`24.3 tok/s`** (`C=2`, `0.58 s` TTFT), **`34.3 tok/s`** (`C=4`, `0.55 s` p50 TTFT).
- **Cold Prefill:** **`668 tok/s`** at 8K (`12.32 s`), **`487 tok/s`** at 32K (`67.23 s`), **`193 tok/s`** at 128K (`677.90 s`).
- **Single-Stream Decode (`4×1M`, non-speculative):** **`14.8 tok/s`** code, **`14.7 tok/s`** prose, **`15.0 tok/s`** structured, **`15.5 tok/s`** counting.
- **Optional DFly2 (`--slots 1 --mtp 5`, short-context decode):** Measured on the same 2× Spark pair at **`47.2 tok/s`** code, **`22.2 tok/s`** prose, **`59.4 tok/s`** structured, **`64.5 tok/s`** counting *(note: long-context `>= 8K` TP=2 `--mtp 5` awaits deterministic MoE prefill reduction in `cuda-rocm-trellis/src/prefill.cu`; use the default `4×1M` config for full 1M long-context serving)*.
- **Memory, Boot & Verification:** **`56.6 s`** warm boot; **`30 GiB`** lowest `MemAvailable` per Spark post-128K prefill; 100% passkey recall on ~28.7K-token needle; `0` suspect replies.

## Quickstart

1. Install **Tessera** (`v0.4.18+`, or build `kindlingai/tessera` with PR [#1514](https://github.com/kindlingai/tessera/pull/1514), PR [#1515](https://github.com/kindlingai/tessera/pull/1515), and PR [#1517](https://github.com/kindlingai/tessera/pull/1517)) on both DGX Sparks:

```bash
curl -fsSL https://github.com/kindlingai/tessera/releases/latest/download/install.sh | sh
```

2. Download the pinned EXLR8 weights ([kindlingai/Hy4-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Hy4-flash-exlr8-k2-k3-k4)) onto both nodes:

```bash
hf download kindlingai/Hy4-flash-exlr8-k2-k3-k4 \
  --revision e423a8517d2ea804d40bece8ec4929e6ff7f73b9 \
  --local-dir ./Hy4-flash-exlr8
```

3. Start **Rank 1** (worker) and **Rank 0** (coordinator serving OpenAI API on `:8100`). Replace peer IPs and `--verbs` HCAs/GIDs (`show_gids`) with your ConnectX-7 links:

```bash
# On Node 2 (rank 1):
tesserax --model ./Hy4-flash-exlr8 serve \
  --manifest k4 --kv-dtype fp8 \
  --max-model-len 1048576 --kv-cache-tokens 4194304 --slots 4 \
  --moe tp --sums arx \
  --rank 1 --peers <NODE0_IP>:29500,<NODE1_IP>:29500 \
  --verbs <NODE1_HCA0>:<GID>,<NODE1_HCA1>:<GID>

# On Node 1 (rank 0, serves OpenAI API on :8100):
tesserax --model ./Hy4-flash-exlr8 serve \
  --host 0.0.0.0 --port 8100 \
  --manifest k4 --kv-dtype fp8 \
  --max-model-len 1048576 --kv-cache-tokens 4194304 --slots 4 \
  --moe tp --sums arx \
  --rank 0 --peers <NODE0_IP>:29500,<NODE1_IP>:29500 \
  --verbs <NODE0_HCA0>:<GID>,<NODE0_HCA1>:<GID> \
  --served-model-name hy4-flash
```

## What you need

- **2× NVIDIA DGX Spark (GB10, 128 GB each, 256 GB total)** linked over ConnectX-7 RoCEv2 (`sm_121`)
- **~175 GB** free local NVMe per node for `dense` + `index` + `k4` + `engram` (or ~252 GB for the full pack)
- **Tessera** (`kindlingai/tessera` with PR #1514 + PR #1515 + PR #1517 / `v0.4.18+`)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--manifest` | `k4` | All-K4 routed & shared + BF16 dense (sharded TP=2 across 2 Sparks) |
| `--kv-dtype` | `fp8` | FP8 MLA latent KV cache (`~35.6 GB` per Spark for 4M tokens) |
| `--max-model-len` | `1048576` | Full native 1M context per slot |
| `--kv-cache-tokens` | `4194304` | 4×1M pooled FP8 KV capacity (`30 GiB` OS headroom per Spark) |
| `--slots` | `4` | 4 concurrent continuous-batched 1M slots |
| `--moe` | `tp` | Tensor-parallel MoE sharding across 2 ranks |
| `--sums` | `arx` | GPU-direct RoCEv2 all-reduce over ConnectX-7 (`--verbs`) |

## Other sizes

- Running on a single Spark? See the [1× DGX Spark Tessera recipe](../../1x/exlr8-tessera/README.md) (`38.9 tok/s` code with DFly2).
- Running on a 96 GB workstation GPU? See the [1× RTX PRO 6000 Tessera recipe](../../../rtx-pro-6000/1x/exlr8-tessera/README.md) (`161.5 tok/s` code with DFly2).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) `main` (`5a8e9123ad371dba2371ad363d090c15666e21ad`) + PR [#1514](https://github.com/kindlingai/tessera/pull/1514) + PR [#1515](https://github.com/kindlingai/tessera/pull/1515) + PR [#1517](https://github.com/kindlingai/tessera/pull/1517) (`v0.4.18+`)
- Weights: [kindlingai/Hy4-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/Hy4-flash-exlr8-k2-k3-k4) (`e423a8517d2ea804d40bece8ec4929e6ff7f73b9`)

## License

Recipe files are Apache-2.0. Model weights are governed by the Tencent Hy License 1.0.
