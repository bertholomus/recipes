# Agent Notes
- Native Tessera Metal binary recipe for Apple Silicon Mac mini (M4, 24 GB) — no Docker image required.
- Keep EXLR8 `bit225`, `q4_0` head, FP8 paged KV, `262144` context, `4` slots, `--reuse-prefix`, and `--draft <model-dir> --spec-adaptive` (`dflash2-melded.safetensors`) flags synchronized with `kindling.json` and `recipe.toml`.
- Requires Tessera Metal build with PRs #1536 (`Inkling2Offer::mixed_widths`), #1537 (`flash_sunk_metal`/`sunk_dec_metal` FP8 + paged KV), #1538 (`MeldedOffer` + `embed_norm` + `q4_0` draft head repack), #1539 (uniform PMCGX FP16 MMA trellis kernels), and #1540 (2-lane coalesced `Q4_0` `block_metal` decode).
- Text-only in Tessera today (`422` `model.visual.*` tensors are bundled in `model-nonexperts.safetensors`, but `inkling2_vision` is not yet wired in Tessera).
