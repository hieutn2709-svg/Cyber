# CaliSTIX: paired development audit, 13 December 2026

[Phiếu đối chiếu G3 và phương án kiểm thử độc lập (16/12/2026)](G3_REVIEW_VI.md)

This is an inference experiment on a **completed pilot**, not a new training run or an independent test. Run `4bf5628c94d340ebad23f5471cd761e6` used RoBERTa-base + softmax, seed 1, two epochs, 3,526 updates, and no skipped batches. We verified the final weights and export against the run status before loading the model. Replaying the original truncation policy matched every archived prediction list (1,385/1,385).

| Dev policy | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original 256-token prefix | 1,737 | 1,422 | 3,622 | 54.99 | 32.41 | 40.78 | 26.64 |
| 256 tokens, overlap 128 | 3,042 | 2,566 | 2,317 | 54.24 | 56.76 | 55.48 | 32.12 |
| spaCy seed 1, [earlier reproduction](../2026-12-08/) | 3,252 | 1,562 | 2,107 | 67.55 | 60.68 | 63.93 | 39.56 |

Scores are percentages over the same dev set. The new policy recovered 1,307 of 2,462 clipped gold mentions. With two other hits and four lost hits, the net gain was 1,305 TP, at a cost of 1,144 net additional FP. Only 19 of 20 long rows changed. The 1,365 short rows did not change. spaCy and RoBERTa used different checkpoint selection policies. See the [working manuscript](../../paper/context_coverage_results.md) for exact methods and limitations.

## What the files show

- [Window audit](window_audit.json), [20 long rows](long_rows.csv) and [21 labels by configuration](per_label.csv): exact typed spans, no denominator filtering. The three spaCy configurations come from the prior reproduction, not a new fit.
- [Cross-split screen](overlap.json): zero whole-row duplicates, but 767 complete training rows of at least 80 characters occur verbatim inside 30 longer dev rows. Of 1,305 net new hits, 932 (71.42%) lie entirely in these passages. The association is descriptive; it does not demonstrate memorization. Unflagged text is not an independent holdout.
- Tokenizer checks: [RoBERTa](roberta_preflight.json), [SecureBERT](securebert_preflight.json) and [BERT](bert_preflight.json) test gold-to-BIO-to-span reconstruction at 512/128, not prediction F1. The first two recovered all 34,271 mentions. Six and two legacy overlap events, respectively, remain to be reviewed.
- [BERT shadow replay](bert_shadow.json): the raw mapping missed 10 train and 3 dev mentions. A post hoc, text-only projection extended 19 token boundaries on 12 rows. It recovered all 13 mentions with no new loss or collision. It leaves the data and original offsets intact. Validate on unseen text, including negative cases, before using this rule in a protocol.

## Reproduce from the repository root

Use the existing, privately held pilot folder containing `STATUS.json`, `RUN_IDENTITY.json` and `P2_TRANSFORMER_NER_INTEGRATION_READY.zip`. Set `PILOT` to that folder and `OUT` and `EXPORT` to fresh paths outside the repository. The verified environment was Python 3.13.18, PyTorch 2.14.1+cu130, CUDA Tesla T4, transformers 4.57.3 and tokenizers 0.22.1. The tokenizer scripts require the pinned revisions in `preflight_offsets.py` in cache or access to their upstream repositories.

```bash
python -B calistix/tests/test_window_dev.py
python -B calistix/tests/test_dev_diagnostics.py
USE_TF=0 python calistix/scripts/window_dev.py --pilot "$PILOT" --output "$OUT"
# Only after the verified replay succeeds, extract the same archive for the remaining checks.
python -m zipfile -e "$PILOT/P2_TRANSFORMER_NER_INTEGRATION_READY.zip" "$EXPORT"
python calistix/scripts/overlap_screen.py "$EXPORT" --trace "$OUT/WINDOW_PREDICTIONS.jsonl" --output "$OUT/OVERLAP.txt"
USE_TF=0 python calistix/scripts/preflight_offsets.py --kit "$EXPORT" --output "$OUT/tokenizer_review"
USE_TF=0 python calistix/scripts/bert_shadow.py --kit "$EXPORT" --output "$OUT/tokenizer_review/bert_shadow.txt"
```

Expect `DEV_WINDOW_AUDIT_COMPLETE` in `STATE.json`. The screen pins the exact trace hash and rejects different predictions. For a text-only screen, omit `--trace`; paired metrics will then be absent. The tokenizer and overlap files with a .txt suffix contain JSON. Keep predictions and checkpoints outside Git. Compare counts and hashes of inputs, not elapsed times or replay timestamps.

| Original file | SHA-256 |
|---|---|
| Pilot ZIP | `dbb69b9587d92542bfc2b794197e2b8d308fa4518092b806e2a3f5853095136e` |
| AUDIT.json | `5c42068b027ee0f924b293ee52ab856d451691032d6955ddca99a00c707c5915` |
| WINDOW_PREDICTIONS.jsonl | `b1535e38cc7ab1c82bc49d7d5eae0274d4e8eca956d2fe534aaf8bd58b88530a` |
| OVERLAP.txt | `72aba87e82dd5a86c104d5cfc901e7479158b804a65eede0baad8ee542b5c699` |
| bert_shadow.txt | `f9d65bb2e21a1f848921aad7b9d6daa764e8dd1f1ccef4f4e1034926ef3cdd4f` |

**Decision: G3 NO_GO; official E0 NOT_RUN.** Before the nine official runs, independently review offset handling, lock the eight critical labels and obtain the three required approvals for the protocol. Recover report identities and group duplicate or related reports before splitting, or obtain an independently annotated corpus. Do not select a holdout retrospectively from this development set. No relation extraction or confidence calibration results are claimed.
