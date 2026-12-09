# Verification report – 18/11/2026

## VERIFIED source data and evaluator

| Artifact | SHA-256 | 
|---|---|
| `data/train.jsonl` | `ba267cd227359e6803eee523d65de2f97de33b92d1a9067afc4503eb9587c863` |
| `data/dev.jsonl` | `7869c17378f23cc0ebf5ebc2932f414999ec6db8d8f3074a729e15bf9ee29462` |
| `data/tier2_testcase_50_new.jsonl` | `d064d65c0a457101a724370a8ced99029ea1323216d0004d3363bded645e74aa` |
| `vendor/person1_evaluator/tier2_eval_independent.py` | `b7d164107b2f997772dcdf236a4a7d8182244b5842bfe1a234a062a7cee1a4a6` |

All checks are SHA of byte-for-byte original files in attached project.

## Measured on canonical full-sentence Dev (1,385 rows / 5,359 gold)

| spaCy seed | TP | FP | FN | micro-F1 | macro-F1 | Changed sentence prediction sets vs source |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 3,252 | 1,562 | 2,107 | 63.93% | 39.56% | **0 / 1,385** |
| 42 | 3,328 | 1,676 | 2,031 | 64.23% | 37.69% | **0 / 1,385** |
| 2026 | 3,336 | 1,681 | 2,023 | 64.30% | 39.63% | **0 / 1,385** |

Running exact supplied evaluator from actual model predictions reproduces source scores and per-sentence mention sets. Dev was used to select model-best and is **not** independent holdout.

## Separate experiment: character sliding window 2,000/300

| spaCy seed | TP | FP | FN | micro-F1 | macro-F1 |
|---|---:|---:|---:|---:|---:|
| 1 | 3,253 | 1,566 | 2,106 | 63.92% | 39.57% |
| 42 | 3,331 | 1,681 | 2,028 | 64.24% | 37.72% |
| 2026 | 3,336 | 1,689 | 2,023 | 64.25% | 39.62% |

Window adapter supports correct global offsets and exact duplicate suppression, but **does not** reproduce original production beam-search score or Tier 4 aggregation. These results are research-only and **not comparable to production test F1**.

## Software verification

- 26/26 unit/integration tests passed; check `artifacts/verification/pytest.log`.
- Three actual checkpoints load, 21 labels each, smoke inference on raw texts.
- Input/output Unicode offsets, label allowlist, null score semantics, fail-loud, SHA of 3 datasets + canonical evaluator.
- Verified 3 seed historical dev predictions exact 0 differ over 1,385 sentence records per seed.
- Diagnostic-only legacy Run B scores reconstructed using supplied evaluator (never used for model selection).
- Runtime Python 3.13, spaCy 3.8.11; checkpoint training compatibility 3.8.16 => warning W095 recorded. Strict model-version replay should use training-version-matched env.

## Limits and open gates

**BLOCKED**: no trained and verified P2 E0/E1 checkpoint, no signed G3, no raw P2 full release/traces needed to close G2R, no independent holdout, no Tier 3 confidence raw beam/posterior, no approved production rollback. This is a tested Tier 2 research integration; **not** a finished production replacement.
