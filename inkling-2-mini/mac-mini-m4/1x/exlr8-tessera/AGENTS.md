# Agent Notes
- Native Tessera Metal binary recipe for Apple Silicon Mac mini (M4, 24 GB) — no Docker image required.
- Keep EXLR8 `bit225`, `q4_0` head, FP8 paged KV, `262144` context, `4` slots, `--reuse-prefix`, `lanes_metal` shape tuning (`mrow_simds=2`, `wide_simds=4`), and `--draft <model-dir> --spec-adaptive` (`dflash2-melded.safetensors`) flags synchronized with `kindling.json` and `recipe.toml`.
- Requires Tessera Metal build with merged PRs `#1536`, `#1538`, `#1539` plus `#1537` (`flash_sunk_metal`/`sunk_dec_metal` FP8 + paged KV), `#1540` (coalesced `Q4_0` + 64-col `M=3..8` MMA `block_metal`), `#1586` (`inkling2_vision`), and `#1588` (`tiled` 64x64 `apple9` prefill).
- Multimodal vision (`inkling2_vision`) is active out of the box using the `422` `model.visual.*` tensors already bundled in `model-nonexperts.safetensors`.
