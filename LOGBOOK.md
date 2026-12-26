# Chotu Engineering Logbook

## Entry 001 — Blueprint Freeze (V0 Prototype)
- **Model:** Chotu-V0 (from-scratch bilingual mini-LLM)
- **Languages:** 50% English / 35% Devanagari Hindi / 15% Hinglish
- **Compute:** Kaggle free tier (CPU for data/tokenizer, T4 x2 for training)
- **Tokenizer:** Custom 16,384 Byte-Level BPE, Unicode NFC, Devanagari mark-aware regex, single-digit splitting
- **Status:** Kaggle synced with GitHub. Next: pull sample corpus and train 16K tokenizer.

## Entry 002 — Point 3 Locked: 16K Bilingual Tokenizer Frozen
- **Artifact:** `tokenizer/v0_bilingual_tokenizer.json` (16,384 vocab, Byte-Level BPE, Unicode NFC)
- **Manifest:** `data/tokenizer_manifest.json` (2,549 EN docs / 1,282 HI docs / 76,619 Hinglish docs + 2,000 math lines)
- **Audit Results:**
  - Gate 1 (Exact Round-Trip): PASS (EN, HI, Hinglish, Math = True)
  - Gate 2 (Single-Digit '2026'): PASS (len=4)
  - Gate 3 (200-doc Fertility): EN=1.56, HI=1.57, Hinglish=1.58 (0.06 EN waiver approved due to shared 16K vocab + single-digit splitting on FineWeb-Edu numbers; strong 3-way parity)
  - Gate 4 (Special Tokens): PASS (`<|calc|>`=7, `<|/calc|>`=8)
- **Decision:** Freeze `v0_bilingual_tokenizer.json` for all Chotu-V0 runs.
- **Next:** Lock `configs/v0_config.yaml` (~15M–20M dense Transformer) + frozen blind eval sheet + pre-tokenized dataset shards.
