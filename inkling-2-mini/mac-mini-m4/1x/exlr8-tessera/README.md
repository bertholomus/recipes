# Inkling-2-Mini EXLR8 bit225 on 1× Mac mini (M4)

![Recipe Card](docs/card.png)

Native Apple Silicon Metal inference for **Thinking Machines Lab Inkling-2-Mini (`26.4B-A3.4B` looped MoE, 24 physical / 48 virtual layers, 1M native context)** in **EXLR8 `bit225`** on a stock **24 GB Apple Mac mini (M4)** using [Tessera](https://github.com/kindlingai/tessera) with `262,144`-token FP8 paged KV cache, `4` concurrent slots, multi-turn prefix caching (`--reuse-prefix`), and the bundled `279 MB` melded **DFlash2** speculative drafter (`--draft <model-dir> --spec-adaptive`).

## Results

All single-stream decode values below are quiet `n = 5` streaming pure-decode medians (excluding TTFT), measured on a stock 24 GB Apple Mac mini (M4, `120 GB/s`, `19.07 GB` Metal working set) with Tessera Metal (`#1536`, `#1537`, `#1538`, `#1539`, `#1540`):

- **Single-Stream Decode (`C = 1`, `n = 5` quiet medians):** **`25.4 tok/s`** code (`21.1–27.9`, `3.91` accept/step), **`20.0 tok/s`** prose (`18.7–20.7`), **`20.9 tok/s`** structured JSON (`19.8–21.6`), **`27.1 tok/s`** math (`25.5–29.1`, `4.38` accept/step), **`18.4 tok/s`** CJK (`17.6–21.0`). No-draft baseline on identical FP8 KV is `13.0–14.2 tok/s` (**`1.47×–1.92×` lossless speculative speedup**).
- **Concurrent Batched Decode (`C = 1..4` & `6`-on-`4`):** **`27.9 tok/s`** (`C = 1`) → **`22.8 tok/s`** (`C = 2`, `13.3/s` median) → **`33.9 tok/s`** (`C = 4`, `10.6/s` median); `6/6` queued requests complete cleanly on `4` slots at **`33.3 tok/s`** aggregate.
- **Context & Prefill:** Full **`262,144`-token** FP8 paged KV pool fits cleanly inside `19.07 GB` Metal working set (`tesserax size`, text-only: `weights 9.56 GB + KV 5.32 GB + scratch 1.07 GB = 16.88 GB <= 19.07 GB`, `fits: true`, `+2.19 GB` headroom for the `279 MB` melded drafter). Cold prefill: **`157.1 tok/s`** at `4,715` tok, **`155.8 tok/s`** at `9,395` tok, **`134.3 tok/s`** at `36,976` tok (`37K` needle recall **PASS**).
- **Multi-Turn Prefix Caching (`--reuse-prefix`):** **`100%`** prefix hit on `4,116`-token multi-turn continuation, cutting warm TTFT from **`22.60 s → 0.42 s`** (**`53.8×`** faster).
- **Quality & Agentic Hygiene:** **`10/10 PASS`** Known-Answer QA (`19.8–30.2 tok/s`, live Python execution & strict JSON checks), **`3/3 PASS`** `forge engine dialect-probe` (`chat_clean`, `forced_tool_call`, `sse_stream_clean`), **`2/2 PASS`** tool calling (`finish_reason="tool_calls"`), `95/95` `SHA256SUMS` verified, published EXLR8 `bit225` eval **`KL 0.036584`** vs BF16 / **`93.10%`** across 1,362 tasks.
- **Stability & Boot:** **`24.0–27.5 s`** full target + melded DFlash2 boot (`10.5 s` weight load); **`16/16 OK`, `0` errors** in sustained `C = 2` soak with zero swap growth and zero OOMs.

## Quickstart

1. Build **Tessera** (Metal is the default backend on macOS). Until [#1536](https://github.com/kindlingai/tessera/pull/1536)–[#1540](https://github.com/kindlingai/tessera/pull/1540) land, build the branch these numbers were measured on ([bertholomus/tessera `inkling2-mac24`](https://github.com/bertholomus/tessera/tree/inkling2-mac24) @ `661c3b40`, the build the five PRs were split from):
```bash
git clone --branch inkling2-mac24 https://github.com/bertholomus/tessera.git
cd tessera && git checkout 661c3b40463b38a6264b6b25b8f8a7884402b758
cargo build --release --bin tesserax
```

2. Download the EXLR8 `bit225` weights (includes the bundled `279 MB` `dflash2-melded.safetensors` drafter) from [kindlingai/inkling-2-mini-exlr8-bit225](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225) (`15.81 GB` on disk):

```bash
hf download kindlingai/inkling-2-mini-exlr8-bit225 \
  --revision 13a7cf934dfa21be1c3bc897c76a3bc967bee98f \
  --local-dir ./inkling-2-mini-exlr8-bit225
```

3. Launch the OpenAI-compatible server on port `8100` (or run `./serve.sh` / `tesserax --recipe ./recipe.toml`):

```bash
tesserax --model ./inkling-2-mini-exlr8-bit225 serve \
  --host 0.0.0.0 --port 8100 \
  --served-model-name inkling-2-mini \
  --head-dtype q4_0 \
  --kv-dtype fp8 \
  --max-model-len 262144 \
  --kv-cache-tokens 262144 \
  --slots 4 \
  --max-batch-rows 512 \
  --reuse-prefix \
  --draft ./inkling-2-mini-exlr8-bit225 --spec-adaptive
```

## What you need

- **1× Apple Mac mini (M4, 24 GB+ unified memory)** (works on any 24 GB+ Apple Silicon Mac)
- **16 GB** free disk space (`15.81 GB` weights + bundled melded drafter)
- **Tessera** ([kindlingai/tessera](https://github.com/kindlingai/tessera), macOS Metal build)

## Settings

| Flag | Value | Purpose |
|---|---|---|
| `--head-dtype` | `q4_0` | Group-32 Q4_0 unembed head (`259 MB` vs `922 MB` BF16, aligned to `k = 2304`) |
| `--kv-dtype` | `fp8` | Native Metal FP8 E4M3 paged KV cache (`flash_sunk_metal` & `sunk_dec_metal`) |
| `--max-model-len` / `--kv-cache-tokens` | `262144` / `262144` | `256K` paged KV pool inside `24 GB` unified memory (`5.32 GB` KV) |
| `--slots` / `--max-batch-rows` | `4` / `512` | Up to 4 concurrent streams with FP16 MMA trellis prefill (`157 tok/s`) |
| `--reuse-prefix` | enabled | Exact-tail multi-turn prefix caching (`100%` hit, `22.6 s → 0.42 s` warm TTFT) |
| `--draft` / `--spec-adaptive` | `<model-dir>` / enabled | Bundled `279 MB` `dflash2-melded.safetensors` with `embed_norm` + `valid_vocab` |

### Vision status

`model-nonexperts.safetensors` already bundles all `422` `model.visual.*` vision tensors, so no extra weight download is needed once `inkling2_vision` lands in Tessera. This recipe serves text-only today, matching the Mac mini M4 Pro recipe.

## Other sizes

- Running on a Mac mini M4 Pro (64 GB)? See [Inkling-2-Mini on 1× Mac mini (M4 Pro)](../../../mac-mini-m4-pro/1x/exlr8-tessera/README.md).
- Running on DGX Spark or RTX 5090? See [1× DGX Spark](../../../dgx-spark/1x/exlr8-tessera/README.md) and [1× RTX 5090](../../../rtx-5090/1x/exlr8-tessera/README.md).

## Help

Open an issue on [kindlingai/tessera](https://github.com/kindlingai/tessera/issues) or [kindlingai/recipes](https://github.com/kindlingai/recipes/issues).

## Engine pin

- Engine: [kindlingai/tessera](https://github.com/kindlingai/tessera) Metal backend with PRs [#1536](https://github.com/kindlingai/tessera/pull/1536) (`Inkling2Offer::mixed_widths`), [#1537](https://github.com/kindlingai/tessera/pull/1537) (`flash_sunk_metal`/`sunk_dec_metal` FP8 + paged KV), [#1538](https://github.com/kindlingai/tessera/pull/1538) (`MeldedOffer` + `embed_norm` + `q4_0` draft head repack), [#1539](https://github.com/kindlingai/tessera/pull/1539) (uniform PMCGX FP16 MMA trellis kernels), and [#1540](https://github.com/kindlingai/tessera/pull/1540) (2-lane coalesced `Q4_0` `block_metal` decode).
- Weights: [kindlingai/inkling-2-mini-exlr8-bit225](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-bit225) (`13a7cf934dfa21be1c3bc897c76a3bc967bee98f`).

## License

MIT (recipe). Model weights remain subject to their upstream Thinking Machines Lab license.
